import os
import re
import shutil
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import streamlit as st
import torch
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.http import models as qdrant_models
from rank_bm25 import BM25Okapi
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ==========================================
# PAGE CONFIG & CUSTOM PORTAL STYLING
# ==========================================
st.set_page_config(
    page_title="Telangana Schemes & Scholarships Portal",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS inspired by your reference portal layout (Georgia.gov style)
st.markdown(
    """
    <style>
    /* Global Clean Background */
    .stApp {
        background-color: #f4f7f8;
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    /* Remove default Streamlit top padding */
    .block-container {
        padding-top: 0rem !important;
        padding-bottom: 4rem !important;
        max-width: 1200px;
    }
    /* Top Official Utility Bar (Deep Teal) */
    .utility-bar {
        background-color: #0b3c49;
        color: #ffffff;
        padding: 8px 28px;
        font-size: 0.85rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-radius: 0 0 0 0;
        margin-left: -1rem;
        margin-right: -1rem;
    }
    /* White Secondary Navigation Bar */
    .nav-bar {
        background-color: #ffffff;
        padding: 14px 28px;
        border-bottom: 1px solid #e0e6e8;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-left: -1rem;
        margin-right: -1rem;
        margin-bottom: 0px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    }
    .nav-brand {
        font-weight: 800;
        font-size: 1.25rem;
        color: #0b3c49;
        letter-spacing: 0.5px;
    }
    .nav-links {
        color: #2c4a52;
        font-size: 0.92rem;
        font-weight: 600;
    }
    .nav-links span {
        margin-left: 20px;
    }
    /* Hero Banner with Overlapping White Welcome Card */
    .hero-wrapper {
        position: relative;
        background: linear-gradient(135deg, #0b3c49 0%, #155d6e 55%, #0e4a59 100%);
        padding: 48px 36px;
        border-radius: 0 0 8px 8px;
        margin-bottom: 28px;
        color: white;
        overflow: hidden;
    }
    .hero-card {
        background-color: #ffffff;
        color: #102a30;
        padding: 28px 32px;
        max-width: 680px;
        border-radius: 4px;
        box-shadow: 0 10px 28px rgba(0,0,0,0.18);
        border-left: 5px solid #0b3c49;
    }
    .hero-card h1 {
        font-family: Georgia, serif;
        font-size: 2.1rem;
        margin: 0 0 10px 0;
        color: #0b3c49;
        font-weight: 700;
    }
    .hero-card p {
        font-size: 1.02rem;
        color: #415a60;
        margin: 0 0 14px 0;
        line-height: 1.5;
    }
    .hero-badge {
        display: inline-block;
        border: 1px solid #0b3c49;
        color: #0b3c49;
        padding: 6px 14px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        border-radius: 2px;
    }
    /* Chat Bubble / Assistant Header Card */
    .chat-header-box {
        background-color: #1b3644;
        color: #ffffff;
        padding: 12px 18px;
        border-radius: 6px 6px 0 0;
        font-weight: 600;
        font-size: 0.98rem;
        margin-top: 10px;
    }
    /* Footer */
    .custom-footer {
        margin-top: 40px;
        padding: 18px 0;
        text-align: center;
        border-top: 1px solid #d4dde0;
        color: #3a5258;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# CONSTANTS & MULTILINGUAL UI TEXT
# ==========================================
BASE_DIR = Path(__file__).resolve().parent


def resolve_corpus_dir(base_dir: Path) -> Path:
    candidates = [
        base_dir / "ts_govt_file",
        base_dir / "ts_govt_file" / "ts_corpus",
        base_dir / "ts_corpus",
    ]
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return base_dir / "ts_govt_file"


DATA_DIR = resolve_corpus_dir(BASE_DIR)
QUARANTINE_DIR = BASE_DIR / "ts_quarantine"
PERSIST_DIR = str(BASE_DIR / "qdrant_ts_rag")
COLLECTION_NAME = "telangana_schemes_2026_27"

DATA_DIR.mkdir(parents=True, exist_ok=True)
QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

QUARANTINE_PATTERNS = [
    r"g\.?o\.?\s*ms\.?\s*no\.?\s*54",
    r"government of andhra pradesh",
    r"apsocialwelfare\.cgg\.gov\.in",
]

LANGUAGE_CODES = {
    "English": "eng_Latn",
    "Hindi": "hin_Deva",
    "Telugu": "tel_Telu",
}

UI_TEXT = {
    "English": {
        "utility_left": "Official AI Information Guide — Telangana Schemes & Scholarships (AY 2026-27)",
        "hero_title": 'Welcome to "Telangana Schemes & Scholarships Portal"',
        "hero_subtitle": "Your trusted AI assistant for ePASS Post-Matric, Pre-Matric, Overseas Scholarships, and Telangana welfare schemes. Ask questions in English, Hindi, or Telugu.",
        "hero_cta": "SERVICES A–Z • SCHEMES • ELIGIBILITY",
        "chat_header": "Telangana.Gov AI Assistant — Ask me anything about eligibility, deadlines & rules",
        "chat_placeholder": "How can I help you today? (e.g., Am I eligible for ePASS PMS?)",
        "sources_label": "Sources Cited",
        "rule_label": "Rule Gate Verdict",
    },
    "Hindi": {
        "utility_left": "आधिकारिक एआई सूचना गाइड — तेलंगाना योजनाएं और छात्रवृत्तियां (AY 2026-27)",
        "hero_title": '"तेलंगाना योजनाएं और छात्रवृत्ति पोर्टल" में आपका स्वागत है',
        "hero_subtitle": "ई-पास पोस्ट-मैट्रिक, प्री-मैट्रिक, विदेशी छात्रवृत्ति और तेलंगाना कल्याण योजनाओं के लिए आपका विश्वसनीय एआई सहायक।",
        "hero_cta": "सेवाएं A–Z • योजनाएं • पात्रता",
        "chat_header": "Telangana.Gov एआई सहायक — पात्रता, अंतिम तिथि और नियमों के बारे में पूछें",
        "chat_placeholder": "मैं आज आपकी क्या मदद कर सकता हूँ?",
        "sources_label": "उद्धृत स्रोत",
        "rule_label": "नियम जांच परिणाम",
    },
    "Telugu": {
        "utility_left": "అధికారిక AI సమాచార మార్గదర్శి — తెలంగాణ పథకాలు & స్కాలర్‌షిప్‌లు (AY 2026-27)",
        "hero_title": '"తెలంగాణ పథకాలు మరియు స్కాలర్‌షిప్‌ల పోర్టల్" కు స్వాగతం',
        "hero_subtitle": "ePASS పోస్ట్-మ్యాట్రిక్, ప్రీ-మ్యాట్రిక్, ఓవర్సీస్ స్కాలర్‌షిప్‌లు మరియు తెలంగాణ సంక్షేమ పథకాల కోసం మీ విశ్వసనీయ AI సహాయకుడు.",
        "hero_cta": "సేవలు A–Z • పథకాలు • అర్హత",
        "chat_header": "Telangana.Gov AI అసిస్టెంట్ — అర్హత, చివరి తేదీలు & నియమాల గురించి అడగండి",
        "chat_placeholder": "నేను ఈరోజు మీకు ఎలా సహాయపడగలను?",
        "sources_label": "ఆధారాలు / వనరులు",
        "rule_label": "నియమ తనిఖీ ఫలితం",
    },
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

RAG_SYSTEM_PROMPT = """
You are a Telangana-only Government Schemes & Scholarships RAG Assistant (Academic Year 2026-27).
Answer using ONLY the retrieved context and the Python Rule Check Result.
Rules:
1. Ignore/quarantine any Andhra Pradesh rules (e.g., G.O. Ms. No. 54 / apsocialwelfare.cgg.gov.in).
2. Cite the exact source PDF/document name for every factual claim.
3. If Rule Check Result is "Need more information", ask ONE concise question for the missing field(s) and list any thresholds present in context.
4. If a scheme, rate, or deadline is marked DISPUTED, UNVERIFIED, or [CONFIRM ON PORTAL], state that uncertainty clearly and do not invent a final figure.
5. Never ask for or store Aadhaar numbers, bank account numbers, or passwords.
""".strip()

# ==========================================
# CACHED MODELS & HELPERS
# ==========================================
def get_groq_key() -> str | None:
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    if "groq" in st.secrets:
        return st.secrets["groq"]
    return os.environ.get("GROQ_API_KEY")


@st.cache_resource(show_spinner="Loading translation model (NLLB-200)...")
def load_translation_model():
    model_name = "facebook/nllb-200-distilled-600M"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()
    return tokenizer, model, device


def translate_text(text: str, source_language: str, target_language: str) -> str:
    if not text or source_language == target_language:
        return text
    tokenizer, model, device = load_translation_model()
    tokenizer.src_lang = LANGUAGE_CODES[source_language]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(LANGUAGE_CODES[target_language])
    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=1024,
        )
    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_ts_documents(data_dir: Path, quarantine_dir: Path) -> list[Document]:
    docs: list[Document] = []
    supported_exts = {".pdf", ".md", ".txt"}
    paths = [
        p
        for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in supported_exts and not p.name.startswith("~$")
    ]
    for path in paths:
        if path.suffix.lower() in {".md", ".txt"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        else:
            try:
                with fitz.open(path) as pdf:
                    text = "\n\n".join(
                        f"[Page {i+1}]\n{page.get_text('text')}" for i, page in enumerate(pdf)
                    )
            except Exception:
                continue
        if not text.strip():
            continue

        header_probe = f"{path.name}\n{text[:2000]}".lower()
        if any(re.search(pat, header_probe) for pat in QUARANTINE_PATTERNS):
            dest = quarantine_dir / path.name
            if not dest.exists():
                shutil.move(str(path), str(dest))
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
        rel_source = str(path.relative_to(data_dir)).replace("\\", "/")
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": rel_source,
                    "state": "Telangana",
                    "academic_year": "2026-27",
                    "scheme_type": scheme_type,
                    "verification_status": status,
                },
            )
        )
    return docs


@st.cache_resource(show_spinner="Indexing Telangana documents in Qdrant + BM25...")
def build_index():
    documents = load_ts_documents(DATA_DIR, QUARANTINE_DIR)
    if not documents:
        return None, None, []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"{c.metadata['source']}::{i}"

    embedding_model = load_embedding_model()
    persist_path = Path(PERSIST_DIR)
    if persist_path.exists():
        shutil.rmtree(persist_path)

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embedding_model,
        path=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        force_recreate=True,
    )
    bm25 = BM25Okapi([re.findall(r"\w+", c.page_content.lower()) for c in chunks])
    return vector_store, bm25, chunks


def check_pms_eligibility(profile: dict[str, Any] | None) -> dict[str, Any]:
    if not profile or not profile.get("use_profile"):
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
        return {"verdict": "Appears eligible", "limit": limit}
    return {"verdict": "Not eligible", "limit": limit, "reason": f"Income Rs.{income:,} > Rs.{limit:,}."}


def hybrid_retrieve(query, vector_store, bm25, chunks, k=4, rrf_k=60, scheme_type=None):
    conditions = [
        qdrant_models.FieldCondition(
            key="metadata.state", match=qdrant_models.MatchValue(value="Telangana")
        )
    ]
    if scheme_type and scheme_type != "All":
        conditions.append(
            qdrant_models.FieldCondition(
                key="metadata.scheme_type", match=qdrant_models.MatchValue(value=scheme_type)
            )
        )
    dense_docs = vector_store.similarity_search(
        query, k=k * 2, filter=qdrant_models.Filter(must=conditions)
    )

    q_tokens = re.findall(r"\w+", query.lower())
    bm25_scores = bm25.get_scores(q_tokens)
    ranked_idx = sorted(range(len(chunks)), key=lambda i: bm25_scores[i], reverse=True)

    sparse_docs = []
    for i in ranked_idx:
        d = chunks[i]
        if d.metadata.get("state") != "Telangana":
            continue
        if scheme_type and scheme_type != "All" and d.metadata.get("scheme_type") != scheme_type:
            continue
        sparse_docs.append(d)
        if len(sparse_docs) >= k * 2:
            break

    scores, doc_map = {}, {}
    for rank, d in enumerate(dense_docs, 1):
        cid = d.metadata["chunk_id"]
        doc_map[cid] = d
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, d in enumerate(sparse_docs, 1):
        cid = d.metadata["chunk_id"]
        doc_map[cid] = d
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    return [doc_map[cid] for cid in sorted(scores, key=scores.get, reverse=True)[:k]]


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"Source: {d.metadata.get('source')} [status={d.metadata.get('verification_status')}]\n{d.page_content}"
        for d in docs
    )


# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.markdown("### 🌐 Language / भाषा / భాష")
    language = st.selectbox("Select Response Language", ["English", "Hindi", "Telugu"])

    st.divider()
    st.markdown("### 🗂️ Scheme Filter")
    scheme_filter = st.selectbox(
        "Filter Document Type",
        ["All", "student_scholarship", "general_welfare"],
    )

    st.divider()
    st.markdown("### 📋 Optional Eligibility Check")
    use_profile = st.checkbox("Enable PMS Rule-Gate Check", value=False)
    profile = {"use_profile": use_profile}
    if use_profile:
        profile["category"] = st.selectbox("Category", ["BC", "SC", "ST", "EBC", "MINORITY", "DW"])
        profile["area"] = st.selectbox("Area", ["", "rural", "urban"]) or None
        profile["family_income"] = st.number_input("Annual Family Income (₹)", min_value=0, value=150000, step=10000)
        profile["quota"] = st.selectbox("Admission Quota", ["convener", "management", "spot", "sponsored"])

    st.divider()
    st.markdown("### 📤 Upload Scheme PDFs / MDs")
    uploaded_files = st.file_uploader("Add documents to corpus", type=["pdf", "md", "txt"], accept_multiple_files=True)
    if uploaded_files:
        for uf in uploaded_files:
            (DATA_DIR / uf.name).write_bytes(uf.read())
        build_index.clear()
        st.success(f"Added {len(uploaded_files)} file(s). Index refreshed!")

    st.caption(f"Corpus folder: `{DATA_DIR.relative_to(BASE_DIR)}`")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# PORTAL HEADER & HERO BANNER (REFERENCE UI)
# ==========================================
txt = UI_TEXT[language]

st.markdown(
    f"""
    <div class="utility-bar">
        <div>🏛️ {txt['utility_left']}</div>
        <div>🌐 <b>{language}</b> &nbsp;|&nbsp; 📋 Schemes &nbsp;|&nbsp; 🔍 Search</div>
    </div>
    <div class="nav-bar">
        <div class="nav-brand">TELANGANA.SCHEMES.AI</div>
        <div class="nav-links">
            <span>Services A–Z</span>
            <span>Scholarships</span>
            <span>Welfare Guides</span>
            <span>Help</span>
        </div>
    </div>
    <div class="hero-wrapper">
        <div class="hero-card">
            <h1>{txt['hero_title']}</h1>
            <p>{txt['hero_subtitle']}</p>
            <span class="hero-badge">{txt['hero_cta']} &nbsp; →</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# MAIN RAG ASSISTANT INTERFACE
# ==========================================
st.markdown(f'<div class="chat-header-box">💬 {txt["chat_header"]}</div>', unsafe_allow_html=True)

groq_api_key = get_groq_key()
if not groq_api_key:
    st.error("Missing `GROQ_API_KEY`. Please add it to `.streamlit/secrets.toml` or Streamlit Cloud Secrets.")
    st.stop()

vector_store, bm25, chunks = build_index()
if vector_store is None:
    st.warning(
        f"No Telangana scheme documents found in `{DATA_DIR.relative_to(BASE_DIR)}/`. "
        "Please upload PDFs or Markdown files in the sidebar."
    )
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"📎 {txt['sources_label']} ({len(msg['sources'])})"):
                st.write(f"**{txt['rule_label']}:** `{msg.get('verdict', 'General Q&A')}`")
                for s in msg["sources"]:
                    st.write(f"- {s}")

user_prompt = st.chat_input(txt["chat_placeholder"])
if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching Telangana schemes & generating answer..."):
            english_q = translate_text(user_prompt, language, "English")
            rule_result = check_pms_eligibility(profile)
            docs = hybrid_retrieve(
                english_q,
                vector_store,
                bm25,
                chunks,
                k=4,
                scheme_type=scheme_filter,
            )

            llm = ChatGroq(
                model="openai/gpt-oss-120b",
                temperature=0.2,
                max_tokens=1200,
                api_key=groq_api_key,
            )
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", RAG_SYSTEM_PROMPT),
                (
                    "human",
                    "Rule Check Result: {rule_result}\n\n"
                    "<context>\n{context}\n</context>\n\n"
                    "Question: {question}\nAnswer:",
                ),
            ])
            chain = (
                {
                    "context": lambda _: format_docs(docs),
                    "rule_result": lambda _: str(rule_result),
                    "question": RunnablePassthrough(),
                }
                | prompt_template
                | llm
                | StrOutputParser()
            )

            answer_en = chain.invoke(english_q)
            final_answer = translate_text(answer_en, "English", language)
            sources = sorted({d.metadata.get("source", "unknown") for d in docs})

            st.markdown(final_answer)
            with st.expander(f"📎 {txt['sources_label']} ({len(sources)})"):
                st.write(f"**{txt['rule_label']}:** `{rule_result.get('verdict')}`")
                for s in sources:
                    st.write(f"- {s}")

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": final_answer,
                    "sources": sources,
                    "verdict": rule_result.get("verdict"),
                }
            )

# ==========================================
# FOOTER (REQUIRED: CREATED BY DARBAR.N)
# ==========================================
st.markdown(
    """
    <div class="custom-footer">
        <strong>Created by (DARBAR.N)</strong> &nbsp;|&nbsp; Telangana Schemes &amp; Scholarships Multilingual RAG Assistant (AY 2026-27)
    </div>
    """,
    unsafe_allow_html=True,
)