import re
from pathlib import Path
from typing import Any

import fitz
import streamlit as st
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.http import models as qdrant_models
from rank_bm25 import BM25Okapi

# -------------------------------------------------------------------
# App configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Telangana Government Schemes & Scholarships",
    page_icon="📚",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "ts_govt_file"
QDRANT_DIR = BASE_DIR / "qdrant_ts_rag"
COLLECTION_NAME = "telangana_schemes_2026_27"

# Keep this model the same in the Colab notebook and this Streamlit app.
# It is an English-focused embedding model; non-English questions are
# translated to English with Groq before retrieval.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"

QUARANTINE_PATTERNS = [
    r"g\.?o\.?\s*ms\.?\s*no\.?\s*54",
    r"government of andhra pradesh",
    r"apsocialwelfare\.cgg\.gov\.in",
]

LANGUAGES = ["English", "Telugu", "Hindi"]
LANGUAGE_NAMES = {
    "English": "English",
    "Telugu": "Telugu",
    "Hindi": "Hindi",
}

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


def get_groq_key() -> str:
    key = st.secrets.get("GROQ_API_KEY", "")
    if not key:
        key = st.secrets.get("groq", "")
    return key


def read_source_documents(data_dir: Path) -> list[Document]:
    """Read PDF/Markdown files and apply the notebook's Telangana checks."""
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Corpus folder not found: {data_dir}. Add a 'ts_govt_file' "
            "folder beside app.py and put your PDF/MD files inside it."
        )

    docs: list[Document] = []
    paths = sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".md"}
    )

    for path in paths:
        try:
            if path.suffix.lower() == ".md":
                text = path.read_text(encoding="utf-8", errors="ignore")
            else:
                with fitz.open(path) as pdf:
                    text = "\n\n".join(
                        f"[Page {page_no + 1}]\n{page.get_text('text')}"
                        for page_no, page in enumerate(pdf)
                    )
        except Exception as exc:
            st.warning(f"Could not read {path.name}: {exc}")
            continue

        if not text.strip():
            continue

        header_probe = f"{path.name}\n{text[:2000]}".lower()
        if any(re.search(pattern, header_probe) for pattern in QUARANTINE_PATTERNS):
            st.warning(f"Skipped non-Telangana document: {path.name}")
            continue

        lower = text.lower()
        if any(term in lower for term in ["status disputed", "amount disputed", "uncertain"]):
            verification_status = "disputed"
        elif any(term in lower for term in ["[confirm on portal]", "not verified"]):
            verification_status = "unverified"
        else:
            verification_status = "verified"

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
                    "verification_status": verification_status,
                },
            )
        )

    return docs


def check_pms_eligibility(profile: dict[str, Any] | None) -> dict[str, Any]:
    if not profile:
        return {"verdict": "General Q&A"}

    category = (profile.get("category") or "").upper()
    area = (profile.get("area") or "").lower() or None
    income = profile.get("family_income")
    quota = (profile.get("quota") or "convener").lower()

    if not category or income is None:
        return {"verdict": "Need more information", "missing": ["category", "family income"]}
    if quota in {"management", "spot", "sponsored"}:
        return {"verdict": "Not eligible", "reason": f"{quota} quota is excluded from ePASS PMS."}
    if category in {"BC", "EBC", "MINORITY"} and area not in {"rural", "urban"}:
        return {"verdict": "Need more information", "missing": ["area (rural or urban)"]}

    limit = PMS_LIMITS.get((category, area))
    if limit is None:
        limit = PMS_LIMITS.get((category, None))
    if limit is None:
        return {"verdict": "Need more information", "missing": ["supported category"]}

    if income <= limit:
        return {"verdict": "Appears eligible based on the configured income rule", "limit": limit}
    return {
        "verdict": "Not eligible based on the configured income rule",
        "limit": limit,
        "reason": f"Family income Rs.{income:,} exceeds Rs.{limit:,}.",
    }


@st.cache_resource(show_spinner="Reading documents and building the Qdrant index...")
def build_rag_resources(data_dir_string: str, groq_key: str):
    """Build local persistent Qdrant + BM25 once per Streamlit process."""
    data_dir = Path(data_dir_string)
    documents = read_source_documents(data_dir)
    if not documents:
        raise ValueError(
            f"No readable PDF or Markdown files found in {data_dir}. "
            "Check your ts_govt_file folder."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}::{index}"

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    # Qdrant runs locally in persistent mode. Streamlit Cloud's filesystem
    # is ephemeral, so the collection is rebuilt after a cold restart.
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        path=str(QDRANT_DIR),
        collection_name=COLLECTION_NAME,
        force_recreate=True,
    )

    tokenized_chunks = [re.findall(r"\w+", chunk.page_content.lower()) for chunk in chunks]
    bm25_index = BM25Okapi(tokenized_chunks)

    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0.2,
        max_tokens=1200,
        api_key=groq_key,
    )

    return vector_store, bm25_index, chunks, llm


def translate_query_to_english(question: str, language: str, llm) -> str:
    """Use Groq for lightweight query translation instead of loading NLLB."""
    if language == "English":
        return question

    prompt = (
        "Translate the user's question into clear English for document search. "
        "Return only the translated question. Do not answer it.\n\n"
        f"Language: {language}\nQuestion: {question}"
    )
    response = llm.invoke(prompt)
    return response.content if isinstance(response.content, str) else str(response.content)


def hybrid_retrieve(
    query: str,
    vector_store,
    bm25_index,
    chunks: list[Document],
    k: int = 4,
    rrf_k: int = 60,
    scheme_type: str | None = None,
) -> list[Document]:
    conditions = [
        qdrant_models.FieldCondition(
            key="metadata.state",
            match=qdrant_models.MatchValue(value="Telangana"),
        )
    ]
    if scheme_type:
        conditions.append(
            qdrant_models.FieldCondition(
                key="metadata.scheme_type",
                match=qdrant_models.MatchValue(value=scheme_type),
            )
        )

    qdrant_filter = qdrant_models.Filter(must=conditions)
    dense_docs = vector_store.similarity_search(
        query,
        k=min(k * 2, max(1, len(chunks))),
        filter=qdrant_filter,
    )

    query_tokens = re.findall(r"\w+", query.lower())
    sparse_scores = bm25_index.get_scores(query_tokens)
    ranked_indices = sorted(
        range(len(chunks)),
        key=lambda index: sparse_scores[index],
        reverse=True,
    )

    sparse_docs: list[Document] = []
    for index in ranked_indices:
        doc = chunks[index]
        if doc.metadata.get("state") != "Telangana":
            continue
        if scheme_type and doc.metadata.get("scheme_type") != scheme_type:
            continue
        sparse_docs.append(doc)
        if len(sparse_docs) >= k * 2:
            break

    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for rank, doc in enumerate(dense_docs, start=1):
        chunk_id = doc.metadata["chunk_id"]
        doc_map[chunk_id] = doc
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    for rank, doc in enumerate(sparse_docs, start=1):
        chunk_id = doc.metadata["chunk_id"]
        doc_map[chunk_id] = doc
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    ordered_ids = sorted(scores, key=scores.get, reverse=True)
    return [doc_map[chunk_id] for chunk_id in ordered_ids[:k]]


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"Source: {doc.metadata.get('source')} "
        f"[status={doc.metadata.get('verification_status')}]\n"
        f"{doc.page_content}"
        for doc in docs
    )


def answer_question(
    question: str,
    language: str,
    profile: dict[str, Any] | None,
    scheme_type: str | None,
    resources,
):
    vector_store, bm25_index, chunks, llm = resources
    english_query = translate_query_to_english(question, language, llm)

    rule_result = check_pms_eligibility(profile)
    retrieved_docs = hybrid_retrieve(
        english_query,
        vector_store,
        bm25_index,
        chunks,
        k=4,
        scheme_type=scheme_type,
    )

    if not retrieved_docs:
        return (
            "I could not find relevant information in the provided Telangana documents. "
            "Please try a more specific question.",
            [],
            rule_result,
        )

    context = format_context(retrieved_docs)
    language_instruction = (
        "Answer in simple English." if language == "English"
        else f"Answer in {LANGUAGE_NAMES[language]}."
    )

    prompt = f"""
You are a Telangana Government Schemes and Scholarships assistant for academic year 2026-27.
Answer using ONLY the retrieved context and the rule-check result.
{language_instruction}

Rules:
- Use only the provided context. Do not invent scheme details, amounts, eligibility rules, or deadlines.
- Cite the exact source document filename for factual claims.
- Clearly label information as disputed or unverified when the source status says so.
- If the context does not contain the answer, say that the provided documents do not contain enough information.
- Never ask for or store Aadhaar numbers, bank account numbers, or passwords.
- If the rule result says more information is needed, ask one concise question for the missing field.

Rule Check Result:
{rule_result}

Retrieved context:
<context>
{context}
</context>

User question:
{question}

Answer:
"""
    response = llm.invoke(prompt)
    answer = response.content if isinstance(response.content, str) else str(response.content)
    sources = sorted({doc.metadata.get("source", "unknown") for doc in retrieved_docs})
    return answer, sources, rule_result


# -------------------------------------------------------------------
# Streamlit UI
# -------------------------------------------------------------------
st.title("📚 Telangana Government Schemes & Scholarships")
st.caption("Ask questions about Telangana schemes and scholarships using the connected documents.")
st.markdown("**Project done ~ Darbar.N**")

with st.sidebar:
    st.header("⚙️ Settings")
    language = st.selectbox("Response language", LANGUAGES, index=0)
    scheme_choice = st.selectbox(
        "Document category",
        ["All documents", "Student scholarships", "General welfare schemes"],
    )
    scheme_type = {
        "All documents": None,
        "Student scholarships": "student_scholarship",
        "General welfare schemes": "general_welfare",
    }[scheme_choice]

    st.divider()
    st.subheader("Optional PMS eligibility check")
    enable_profile = st.checkbox("Include my eligibility details")
    profile = None
    if enable_profile:
        category = st.selectbox("Category", ["SC", "ST", "DW", "BC", "EBC", "MINORITY"])
        area = None
        if category in {"BC", "EBC", "MINORITY"}:
            area = st.selectbox("Area", ["Rural", "Urban"]).lower()
        family_income = st.number_input(
            "Annual family income (₹)",
            min_value=0,
            value=100000,
            step=10000,
        )
        quota = st.selectbox("Admission quota", ["Convener", "Management", "Spot", "Sponsored"])
        profile = {
            "category": category,
            "area": area,
            "family_income": int(family_income),
            "quota": quota.lower(),
        }

question = st.chat_input("Ask about a Telangana government scheme or scholarship...")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📄 Sources"):
                for source in message["sources"]:
                    st.write(f"- {source}")
        if message.get("rule_result"):
            with st.expander("Eligibility rule check"):
                st.json(message["rule_result"])

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    api_key = get_groq_key()
    if not api_key:
        st.error("GROQ_API_KEY is missing. Add it under Streamlit Cloud → App settings → Secrets.")
    else:
        try:
            with st.spinner("Searching Qdrant and preparing your answer..."):
                resources = build_rag_resources(str(DATA_DIR), api_key)
                answer, sources, rule_result = answer_question(
                    question=question,
                    language=language,
                    profile=profile,
                    scheme_type=scheme_type,
                    resources=resources,
                )

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "rule_result": rule_result,
                }
            )
            with st.chat_message("assistant"):
                st.markdown(answer)
                if sources:
                    with st.expander("📄 Sources"):
                        for source in sources:
                            st.write(f"- {source}")
                with st.expander("Eligibility rule check"):
                    st.json(rule_result)

        except Exception as exc:
            st.error(f"Application error: {exc}")
            st.info(
                "Check that ts_govt_file contains readable PDF/MD files, "
                "GROQ_API_KEY is configured, and the dependencies are installed."
            )

st.caption("Answers are based on the indexed documents. Please verify important eligibility and deadline details on official portals.")
