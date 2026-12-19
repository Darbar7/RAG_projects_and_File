import os
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# 1. Page Config & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Telangana Scholarship & Scheme RAG Assistant",
    page_icon="🎓",
    layout="wide",
)

DATA_DIR = Path(__file__).parent / "ts_corpus"
COLLECTION_NAME = "telangana_schemes_2026_27"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"

QUARANTINE_PATTERNS = [
    r"g\.?o\.?\s*ms\.?\s*no\.?\s*54",
    r"government of andhra pradesh",
    r"apsocialwelfare\.cgg\.gov\.in",
]

PMS_LIMITS = {
    ("SC", None): 250_000,
    ("ST", None): 200_000,
    ("DW", None): 100_000,
    ("BC", "rural"): 150_000,
    ("BC", "urban"): 200_000,
    ("EBC", "rural"): 150_000,
    ("EBC", "urban"): 200_000,
    ("MINORITY", "rural"): 150_000,
    ("MINORITY", "urban"): 200_000,
}

RAG_SYSTEM_PROMPT = """
You are a Telangana-only Government Schemes & Scholarships RAG Assistant (Academic Year 2026-27).
Answer using ONLY the retrieved context and the Python Rule Check Result.
Rules:
1. Ignore/quarantine any Andhra Pradesh rules (e.g., G.O. Ms. No. 54 / apsocialwelfare.cgg.gov.in).
2. Cite the exact source PDF/document name for every factual claim.
3. If Rule Check Result is "Need more information", clearly ask ONE concise question for the missing field(s) and summarize any relevant thresholds present in context.
4. If a scheme, rate, or deadline is marked DISPUTED, UNVERIFIED, or [CONFIRM ON PORTAL], explicitly state that uncertainty and do not invent a final figure.
5. Never ask for or store Aadhaar numbers, bank account numbers, or passwords.
""".strip()

PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    (
        "human",
        "Rule Check Result: {rule_result}\n\n"
        "<context>\n{context}\n</context>\n\n"
        "Question: {question}\n"
        "Answer:",
    ),
])


# ---------------------------------------------------------------------------
# 2. Load & Index (Cached Once per App Container)
# ---------------------------------------------------------------------------
def is_quarantined(text: str, filename: str) -> bool:
    blob = f"{filename}\n{text[:2000]}".lower()
    return any(re.search(pat, blob) for pat in QUARANTINE_PATTERNS)


@st.cache_resource(show_spinner="Indexing Telangana documents (first run only)...")
def load_pipeline():
    docs: list[Document] = []
    if DATA_DIR.exists():
        paths = [p for p in DATA_DIR.rglob("*") if p.suffix.lower() in {".pdf", ".md"}]
        for path in paths:
            if path.suffix.lower() == ".md":
                text = path.read_text(encoding="utf-8", errors="ignore")
            else:
                with fitz.open(path) as pdf:
                    text = "\n\n".join(
                        f"[Page {i+1}]\n{page.get_text('text')}"
                        for i, page in enumerate(pdf)
                    )
            if not text.strip() or is_quarantined(text, path.name):
                continue

            lower = text.lower()
            if any(k in lower for k in ["status disputed", "amount disputed", "uncertain"]):
                status = "disputed"
            elif any(k in lower for k in ["[confirm on portal]", "not verified"]):
                status = "unverified"
            else:
                status = "verified"

            scheme_type = (
                "general_welfare"
                if "all_telangana_schemes_complete_guide" in path.name.lower()
                else "student_scholarship"
            )
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": path.name,
                        "state": "Telangana",
                        "academic_year": "2026-27",
                        "scheme_type": scheme_type,
                        "verification_status": status,
                    },
                )
            )

    if not docs:
        return None, None, []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{c.metadata['source']}::{i}"

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    # In-memory Chroma avoids stale duplicate chunks across cloud restarts
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
    )
    bm25 = BM25Okapi([re.findall(r"\w+", c.page_content.lower()) for c in chunks])
    return vector_store, bm25, chunks


def get_llm(api_key: str) -> ChatGroq:
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0.2,
        max_tokens=1200,
        api_key=api_key,
    )


# ---------------------------------------------------------------------------
# 3. Hybrid Retrieval (RRF) & Rule Gate
# ---------------------------------------------------------------------------
def hybrid_retrieve(
    query: str,
    vector_store: Chroma,
    bm25: BM25Okapi,
    chunks: list[Document],
    k: int = 4,
    rrf_k: int = 60,
    scheme_type: str | None = None,
) -> list[Document]:
    chroma_filter = (
        {"$and": [{"state": "Telangana"}, {"scheme_type": scheme_type}]}
        if scheme_type
        else {"state": "Telangana"}
    )
    dense_docs = vector_store.similarity_search(query, k=k * 2, filter=chroma_filter)

    q_tokens = re.findall(r"\w+", query.lower())
    bm25_scores = bm25.get_scores(q_tokens)
    ranked_idx = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)

    sparse_docs: list[Document] = []
    for i in ranked_idx:
        d = chunks[i]
        if d.metadata.get("state") != "Telangana":
            continue
        if scheme_type and d.metadata.get("scheme_type") != scheme_type:
            continue
        sparse_docs.append(d)
        if len(sparse_docs) >= k * 2:
            break

    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    for rank, d in enumerate(dense_docs, 1):
        cid = d.metadata["chunk_id"]
        doc_map[cid] = d
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, d in enumerate(sparse_docs, 1):
        cid = d.metadata["chunk_id"]
        doc_map[cid] = d
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    return [doc_map[cid] for cid in sorted(scores, key=scores.get, reverse=True)[:k]]


def check_pms_eligibility(profile: dict[str, Any] | None) -> dict[str, Any]:
    if not profile:
        return {"verdict": "General Q&A"}
    cat = (profile.get("category") or "").upper()
    area = (profile.get("area") or "").lower() or None
    income = profile.get("family_income")
    quota = (profile.get("quota") or "convener").lower()

    if not cat or income is None:
        return {"verdict": "Need more information", "missing": ["category", "family_income"]}
    if quota in {"management", "spot", "sponsored"}:
        return {"verdict": "Not eligible", "reason": f"{quota} quota excluded from ePASS PMS."}
    if cat in {"BC", "EBC", "MINORITY"} and area not in {"rural", "urban"}:
        return {"verdict": "Need more information", "missing": ["area (rural or urban)"]}

    limit = PMS_LIMITS.get((cat, area)) or PMS_LIMITS.get((cat, None))
    if limit is None:
        return {"verdict": "Need more information", "missing": ["supported_category"]}
    if income <= limit:
        return {
            "verdict": "Appears eligible",
            "limit": limit,
            "note": "Confirm domicile, bonafide status, and latest GO on ePASS.",
        }
    return {"verdict": "Not eligible", "limit": limit, "reason": f"Income Rs.{income:,} > Rs.{limit:,}."}


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"Source: {d.metadata.get('source')} [status={d.metadata.get('verification_status')}]\n"
        f"{d.page_content}"
        for d in docs
    )


# ---------------------------------------------------------------------------
# 4. UI Layout
# ---------------------------------------------------------------------------
st.title("🎓 Telangana Scholarship & Scheme Eligibility Assistant")
st.caption("AY 2026-27 • Hybrid RAG (BM25 + Dense RRF) + Rule Gate • Student Project Demo (confirm on telanganaepass.cgg.gov.in)")

# Resolve Groq API Key
groq_key = st.secrets.get("GROQ_API_KEY", "") if hasattr(st, "secrets") else ""
if not groq_key:
    groq_key = os.environ.get("GROQ_API_KEY", "")

with st.sidebar:
    st.header("Optional Profile Check (PMS)")
    use_profile = st.checkbox("Run Post-Matric Income Rule Check", value=True)
    category = st.selectbox("Category", ["BC", "EBC", "MINORITY", "SC", "ST", "DW"])
    area_choice = st.selectbox("Area", ["Not specified", "rural", "urban"])
    income = st.number_input("Annual Family Income (₹)", min_value=0, value=170_000, step=10_000)
    quota = st.selectbox("Admission Quota", ["convener", "management", "spot", "sponsored"])
    scheme_filter = st.selectbox(
        "Corpus Filter",
        ["student_scholarship", "general_welfare", "All Telangana"],
    )
    st.info("Privacy: No profiles or personal details are saved. Never enter Aadhaar or bank details.")

if not groq_key:
    st.error("Missing `GROQ_API_KEY`. Add it in Streamlit Cloud → Settings → Secrets (or `.streamlit/secrets.toml` locally).")
    st.stop()

vector_store, bm25, chunks = load_pipeline()
if vector_store is None:
    st.warning("No Telangana PDFs/MDs found in `./ts_corpus`. Add your cleaned PDFs and redeploy.")
    st.stop()

question = st.text_input(
    "Ask a question about Telangana scholarships or schemes:",
    value="Am I eligible for Telangana Post-Matric Scholarship?",
)

if st.button("Check Eligibility & Retrieve", type="primary"):
    profile = None
    if use_profile:
        profile = {
            "category": category,
            "area": None if area_choice == "Not specified" else area_choice,
            "family_income": int(income),
            "quota": quota,
        }

    s_type = None if scheme_filter == "All Telangana" else scheme_filter
    rule_result = check_pms_eligibility(profile)
    docs = hybrid_retrieve(question, vector_store, bm25, chunks, k=4, scheme_type=s_type)

    with st.spinner("Generating cited explanation..."):
        llm = get_llm(groq_key)
        chain = (
            {
                "context": lambda _: format_docs(docs),
                "rule_result": lambda _: str(rule_result),
                "question": RunnablePassthrough(),
            }
            | PROMPT
            | llm
            | StrOutputParser()
        )
        answer = chain.invoke(question)

    verdict_text = rule_result.get("verdict", "General Q&A")
    if "Not eligible" in verdict_text:
        st.error(f"**Verdict:** {verdict_text}")
    elif "Need more information" in verdict_text:
        st.warning(f"**Verdict:** {verdict_text}")
    else:
        st.success(f"**Verdict:** {verdict_text}")

    st.markdown("### Answer")
    st.write(answer)

    st.markdown("### Retrieved Sources")
    sources = sorted({d.metadata.get("source", "unknown") for d in docs})
    for src in sources:
        st.markdown(f"- `{src}`")

    with st.expander("View Rule Gate Output & Top Chunks"):
        st.json(rule_result)
        for i, d in enumerate(docs, 1):
            st.markdown(f"**Rank {i}** — `{d.metadata.get('source')}` (`{d.metadata.get('verification_status')}`)")
            st.text(d.page_content[:500])