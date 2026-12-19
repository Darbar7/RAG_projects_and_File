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
# 1. Page Config & Custom UI Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TS Scholarship & Scheme AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Global layout polish */
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%);
        border: 1px solid rgba(129, 140, 248, 0.35);
        border-radius: 18px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(99, 102, 241, 0.22);
        border: 1px solid rgba(165, 180, 252, 0.4);
        color: #c7d2fe;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.85rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 0.45rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0;
    }

    /* KPI Metric Strip */
    .metric-card {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 0.95rem 1.15rem;
        text-align: left;
    }
    .metric-label {
        font-size: 0.76rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #f1f5f9;
    }

    /* Answer & Source Cards */
    .answer-card {
        background: #0f172a;
        border: 1px solid rgba(99, 102, 241, 0.35);
        border-left: 5px solid #6366f1;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
        line-height: 1.65;
        color: #e2e8f0;
    }
    .source-pill {
        display: inline-block;
        background: #1e293b;
        border: 1px solid rgba(148, 163, 184, 0.28);
        color: #e2e8f0;
        padding: 0.35rem 0.75rem;
        border-radius: 10px;
        font-size: 0.84rem;
        margin: 0.25rem 0.35rem 0.25rem 0;
    }
    .status-verified {
        color: #4ade80;
        font-weight: 700;
        font-size: 0.76rem;
    }
    .status-unverified {
        color: #fbbf24;
        font-weight: 700;
        font-size: 0.76rem;
    }
    .status-disputed {
        color: #f87171;
        font-weight: 700;
        font-size: 0.76rem;
    }
    .footer-note {
        text-align: center;
        color: #64748b;
        font-size: 0.82rem;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
    }

    /* Primary Button Polish */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #4f46e5 0%, #6366f1 100%);
        border: none;
        border-radius: 10px;
        font-weight: 600;
        padding: 0.55rem 1.4rem;
        transition: all 0.2s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        filter: brightness(1.1);
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. Constants & System Prompt
# ---------------------------------------------------------------------------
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
Answer using ONLY the retrieved context and the Python Rule Check Result (when provided).
Rules:
1. Ignore/quarantine any Andhra Pradesh rules (e.g., G.O. Ms. No. 54 / apsocialwelfare.cgg.gov.in).
2. Cite the exact source PDF/document name for every factual claim.
3. Give clear, well-structured, factual answers with bullet points when helpful.
4. If a scheme, rate, or deadline is marked DISPUTED, UNVERIFIED, or [CONFIRM ON PORTAL], state that uncertainty clearly and do not invent a final figure.
5. Never ask for or store Aadhaar numbers, bank account numbers, or passwords.
""".strip()

PROMPT = ChatPromptTemplate.from_messages([
    ("system", RAG_SYSTEM_PROMPT),
    (
        "human",
        "Rule Check Context: {rule_result}\n\n"
        "<context>\n{context}\n</context>\n\n"
        "Question: {question}\n"
        "Answer:",
    ),
])


# ---------------------------------------------------------------------------
# 3. Document Loading & Hybrid Indexing (Cached Once)
# ---------------------------------------------------------------------------
def is_quarantined(text: str, filename: str) -> bool:
    blob = f"{filename}\n{text[:2000]}".lower()
    return any(re.search(pat, blob) for pat in QUARANTINE_PATTERNS)


@st.cache_resource(show_spinner="Indexing Telangana documents (first run only)...")
def load_pipeline():
    docs: list[Document] = []
    quarantined_count = 0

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
            if not text.strip():
                continue
            if is_quarantined(text, path.name):
                quarantined_count += 1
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
        return None, None, [], 0, quarantined_count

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
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
    )
    bm25 = BM25Okapi([re.findall(r"\w+", c.page_content.lower()) for c in chunks])
    return vector_store, bm25, chunks, len(docs), quarantined_count


def get_llm(api_key: str) -> ChatGroq:
    return ChatGroq(
        model=GROQ_MODEL,
        temperature=0.2,
        max_tokens=1200,
        api_key=api_key,
    )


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
    return {
        "verdict": "Not eligible",
        "limit": limit,
        "reason": f"Income Rs.{income:,} exceeds Rs.{limit:,}.",
    }


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"Source: {d.metadata.get('source')} [status={d.metadata.get('verification_status')}]\n"
        f"{d.page_content}"
        for d in docs
    )


def status_badge_html(status: str) -> str:
    s = (status or "unknown").lower()
    if s == "verified":
        return '<span class="status-verified">● VERIFIED</span>'
    if s == "disputed":
        return '<span class="status-disputed">● DISPUTED</span>'
    return '<span class="status-unverified">● CONFIRM ON PORTAL</span>'


# ---------------------------------------------------------------------------
# 4. Secrets & Pipeline Init
# ---------------------------------------------------------------------------
groq_key = ""
if hasattr(st, "secrets"):
    groq_key = st.secrets.get("GROQ_API_KEY", "") or st.secrets.get("groq", "")
if not groq_key:
    groq_key = os.environ.get("GROQ_API_KEY", "")

vector_store, bm25, chunks, doc_count, quarantined_count = load_pipeline()

# ---------------------------------------------------------------------------
# 5. Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Assistant Controls")
    scheme_filter = st.selectbox(
        "Corpus Scope",
        ["student_scholarship", "general_welfare", "All Telangana"],
        help="Filter retrieval to scholarships, general welfare guides, or all Telangana documents.",
    )
    top_k = st.slider("Retrieved Chunks (k)", min_value=2, max_value=8, value=4)

    st.divider()
    st.markdown("### 🧾 Optional Eligibility Check")
    use_profile = st.toggle("Enable Post-Matric Rule Gate", value=False)
    category = st.selectbox("Category", ["BC", "EBC", "MINORITY", "SC", "ST", "DW"], disabled=not use_profile)
    area_choice = st.selectbox("Area", ["rural", "urban", "Not specified"], disabled=not use_profile)
    income = st.number_input(
        "Annual Family Income (₹)",
        min_value=0,
        value=170_000,
        step=10_000,
        disabled=not use_profile,
    )
    quota = st.selectbox(
        "Admission Quota",
        ["convener", "management", "spot", "sponsored"],
        disabled=not use_profile,
    )

    st.divider()
    st.caption(
        "🔒 **Privacy First:** Queries and optional profile checks run in memory only. "
        "Never enter Aadhaar numbers, bank account details, or passwords."
    )

# ---------------------------------------------------------------------------
# 6. Hero Header & KPI Strip
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">TELANGANA STATE • AY 2026–27 • HYBRID RAG</div>
        <h1 class="hero-title">🎓 Telangana Scholarship & Scheme Assistant</h1>
        <p class="hero-subtitle">
            Cited answers over Telangana ePASS scholarships, Shaadi Mubarak, Gruha Jyothi, and welfare guides —
            powered by BM25 + Dense Vector RRF retrieval and an optional deterministic rule gate.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Active TS Docs</div>'
        f'<div class="metric-value">{doc_count}</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Indexed Chunks</div>'
        f'<div class="metric-value">{len(chunks)}</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Retrieval</div>'
        '<div class="metric-value">Hybrid RRF</div></div>',
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Quarantined Non-TS</div>'
        f'<div class="metric-value">{quarantined_count}</div></div>',
        unsafe_allow_html=True,
    )

if not groq_key:
    st.error("Missing `GROQ_API_KEY`. Add it in Streamlit Cloud → Settings → Secrets (or `.streamlit/secrets.toml` locally).")
    st.stop()

if vector_store is None:
    st.warning("No Telangana PDFs/MDs found in `./ts_corpus`. Add your cleaned PDFs and redeploy.")
    st.stop()

# ---------------------------------------------------------------------------
# 7. Quick-Ask Starter Chips & Query Bar
# ---------------------------------------------------------------------------
if "query_text" not in st.session_state:
    st.session_state.query_text = "How much did a PG student get in scholarship?"

st.markdown("#### Quick Questions")
q_cols = st.columns(4)
starters = [
    ("🎓 PG Scholarship", "How much did a PG student get in scholarship?"),
    ("💍 Shaadi Mubarak", "What is the Shaadi Mubarak grant amount and income limit?"),
    ("⚡ Gruha Jyothi", "What happens under Gruha Jyothi if usage crosses 200 units?"),
    ("⚠️ Rejection Reasons", "What are the common reasons for ePASS scholarship rejection?"),
]
for col, (label, text) in zip(q_cols, starters):
    if col.button(label, use_container_width=True):
        st.session_state.query_text = text

question = st.text_input(
    "Ask anything about Telangana scholarships or welfare schemes:",
    key="query_text",
    placeholder="e.g., What are the MTF rates for Group I hostel students?",
)

run_clicked = st.button("🔎 Search & Generate Answer", type="primary")

# ---------------------------------------------------------------------------
# 8. Execute RAG Pipeline & Render Results
# ---------------------------------------------------------------------------
if run_clicked and question.strip():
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
    docs = hybrid_retrieve(question, vector_store, bm25, chunks, k=top_k, scheme_type=s_type)

    with st.spinner("Searching Telangana corpus and generating cited answer..."):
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

    # Show verdict ONLY when the user explicitly turned on the rule gate
    verdict_text = rule_result.get("verdict", "General Q&A")
    if use_profile and verdict_text not in {"General Q&A", "Need more information"}:
        if "Not eligible" in verdict_text:
            st.error(f"**Eligibility Rule Check:** {verdict_text} — {rule_result.get('reason', '')}")
        else:
            st.success(f"**Eligibility Rule Check:** {verdict_text} (Limit: ₹{rule_result.get('limit', 0):,})")

    tab_ans, tab_src, tab_debug = st.tabs(["💡 Answer", "📚 Cited Sources", "🔍 Retrieved Chunks"])

    with tab_ans:
        st.markdown(f'<div class="answer-card">{answer}</div>', unsafe_allow_html=True)
        unique_sources = sorted({d.metadata.get("source", "unknown") for d in docs})
        pills = "".join(f'<span class="source-pill">📄 {s}</span>' for s in unique_sources)
        st.markdown(f"**Sources used:**<br>{pills}", unsafe_allow_html=True)

    with tab_src:
        seen = set()
        for d in docs:
            src = d.metadata.get("source", "unknown")
            if src in seen:
                continue
            seen.add(src)
            status_html = status_badge_html(d.metadata.get("verification_status", "unverified"))
            st.markdown(
                f"- **`{src}`** &nbsp;|&nbsp; Scope: `{d.metadata.get('scheme_type')}` &nbsp;|&nbsp; {status_html}",
                unsafe_allow_html=True,
            )

    with tab_debug:
        if use_profile:
            st.markdown("**Rule Gate Output**")
            st.json(rule_result)
        for i, d in enumerate(docs, 1):
            st.markdown(
                f"**Rank {i}** — `{d.metadata.get('source')}` "
                f"(`{d.metadata.get('verification_status')}`)"
            )
            st.code(d.page_content[:500], language="text")

st.markdown(
    '<div class="footer-note">'
    'Telangana Scholarship & Welfare Scheme RAG Assistant • Built with LangChain, Chroma, BM25 & Groq • '
    'Always verify final eligibility and deadlines on <strong>telanganaepass.cgg.gov.in</strong>.'
    '</div>',
    unsafe_allow_html=True,
)