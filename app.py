import os
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import streamlit as st
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# NLLB-200 language codes (same model family used in the Colab notebook).
LANGUAGE_CODES = {
    "English": "eng_Latn",
    "తెలుగు (Telugu)": "tel_Telu",
    "हिन्दी (Hindi)": "hin_Deva",
}

UI_TEXT = {
    "English": {
        "controls": "⚙️ Assistant Controls", "scope": "Corpus Scope", "chunks": "Retrieved Chunks (k)",
        "eligibility": "🧾 Optional Eligibility Check", "gate": "Enable Post-Matric Rule Gate",
        "category": "Category", "area": "Area", "income": "Annual Family Income (₹)", "quota": "Admission Quota",
        "quick": "Quick Questions", "ask": "Ask anything about Telangana scholarships or welfare schemes:",
        "search": "🔎 Search & Generate Answer", "answer": "💡 Answer", "sources": "📚 Cited Sources",
        "debug": "🔍 Retrieved Chunks", "spinner": "Searching Telangana documents and generating your answer...",
        "privacy": "🔒 **Privacy First:** Queries and optional profile checks run in memory only. Never enter Aadhaar numbers, bank account details, or passwords.",
        "source_used": "**Sources used:**", "rule": "**Eligibility Rule Check:**",
    },
    "తెలుగు (Telugu)": {
        "controls": "⚙️ సహాయక నియంత్రణలు", "scope": "పత్రాల పరిధి", "chunks": "తిరిగి పొందే భాగాలు (k)",
        "eligibility": "🧾 ఐచ్ఛిక అర్హత తనిఖీ", "gate": "పోస్ట్-మెట్రిక్ నియమ తనిఖీని ప్రారంభించండి",
        "category": "వర్గం", "area": "ప్రాంతం", "income": "వార్షిక కుటుంబ ఆదాయం (₹)", "quota": "ప్రవేశ కోటా",
        "quick": "త్వరిత ప్రశ్నలు", "ask": "తెలంగాణ స్కాలర్‌షిప్‌లు లేదా సంక్షేమ పథకాల గురించి అడగండి:",
        "search": "🔎 సమాధానం వెతికి రూపొందించండి", "answer": "💡 సమాధానం", "sources": "📚 ఆధార పత్రాలు",
        "debug": "🔍 తిరిగి పొందిన భాగాలు", "spinner": "తెలంగాణ పత్రాలను వెతికి సమాధానం రూపొందిస్తోంది...",
        "privacy": "🔒 **గోప్యత ముఖ్యం:** ప్రశ్నలు మరియు ఐచ్ఛిక వివరాలు మెమరీలో మాత్రమే ప్రాసెస్ అవుతాయి. ఆధార్, బ్యాంక్ ఖాతా వివరాలు లేదా పాస్‌వర్డ్‌లను నమోదు చేయవద్దు.",
        "source_used": "**ఉపయోగించిన ఆధారాలు:**", "rule": "**అర్హత నియమ తనిఖీ:**",
    },
    "हिन्दी (Hindi)": {
        "controls": "⚙️ सहायक नियंत्रण", "scope": "दस्तावेज़ का दायरा", "chunks": "प्राप्त अंश (k)",
        "eligibility": "🧾 वैकल्पिक पात्रता जाँच", "gate": "पोस्ट-मैट्रिक नियम जाँच चालू करें",
        "category": "श्रेणी", "area": "क्षेत्र", "income": "वार्षिक पारिवारिक आय (₹)", "quota": "प्रवेश कोटा",
        "quick": "त्वरित प्रश्न", "ask": "तेलंगाना छात्रवृत्ति या कल्याण योजनाओं के बारे में पूछें:",
        "search": "🔎 खोजें और उत्तर बनाएँ", "answer": "💡 उत्तर", "sources": "📚 उद्धृत स्रोत",
        "debug": "🔍 प्राप्त अंश", "spinner": "तेलंगाना दस्तावेज़ खोजे जा रहे हैं और उत्तर बनाया जा रहा है...",
        "privacy": "🔒 **गोपनीयता पहले:** प्रश्न और वैकल्पिक प्रोफ़ाइल जाँच केवल मेमोरी में संसाधित होती हैं। आधार, बैंक खाता विवरण या पासवर्ड दर्ज न करें।",
        "source_used": "**उपयोग किए गए स्रोत:**", "rule": "**पात्रता नियम जाँच:**",
    },
}

# Complete translations for labels that were previously hard-coded in English.
UI_TEXT["English"].update({
    "metric_docs":"Active TS Docs","metric_chunks":"Indexed Chunks","metric_retrieval":"Retrieval","metric_quarantine":"Quarantined Non-TS",
    "starter_pg":"🎓 PG Scholarship","starter_shaadi":"💍 Shaadi Mubarak","starter_gruha":"⚡ Gruha Jyothi","starter_reject":"⚠️ Rejection Reasons",
    "placeholder":"e.g., What are the MTF rates for Group I hostel students?",
    "missing_key":"Missing GROQ_API_KEY. Add it in Streamlit Cloud → Settings → Secrets.",
    "no_docs":"No Telangana PDFs/MDs found in ./ts_govt_file. Add your cleaned documents and redeploy.",
    "translation_error":"Translation failed. Check translation dependencies and retry.",
    "generation_error":"Answer generation failed. Check your Groq API key and model access.",
    "rule_output":"Rule Gate Output",
    "footer":"Telangana Scholarship & Welfare Scheme RAG Assistant • Built with LangChain, Qdrant, BM25 & Groq • Always verify eligibility and deadlines on telanganaepass.cgg.gov.in."
})
UI_TEXT["हिन्दी (Hindi)"].update({
    "metric_docs":"सक्रिय तेलंगाना दस्तावेज़","metric_chunks":"इंडेक्स किए गए अंश","metric_retrieval":"खोज प्रणाली","metric_quarantine":"अलग रखे गए गैर-तेलंगाना दस्तावेज़",
    "starter_pg":"🎓 स्नातकोत्तर छात्रवृत्ति","starter_shaadi":"💍 शादी मुबारक","starter_gruha":"⚡ गृह ज्योति","starter_reject":"⚠️ अस्वीकृति के कारण",
    "placeholder":"उदाहरण: ग्रुप I के छात्रावास विद्यार्थियों के लिए MTF दरें क्या हैं?",
    "missing_key":"GROQ_API_KEY उपलब्ध नहीं है। इसे Streamlit Cloud → Settings → Secrets में जोड़ें।",
    "no_docs":"./ts_govt_file में तेलंगाना PDF/MD दस्तावेज़ नहीं मिले। दस्तावेज़ जोड़कर फिर से deploy करें।",
    "translation_error":"अनुवाद विफल हुआ। अनुवाद dependencies जाँचकर फिर प्रयास करें।",
    "generation_error":"उत्तर बनाने में समस्या हुई। अपनी Groq API key और model access जाँचें।",
    "rule_output":"पात्रता नियम परिणाम",
    "footer":"तेलंगाना छात्रवृत्ति और कल्याण योजना सहायक • अंतिम पात्रता और समय-सीमा telanganaepass.cgg.gov.in पर जाँचें।"
})
UI_TEXT["తెలుగు (Telugu)"].update({
    "metric_docs":"క్రియాశీల తెలంగాణ పత్రాలు","metric_chunks":"ఇండెక్స్ చేసిన భాగాలు","metric_retrieval":"సమాచార సేకరణ","metric_quarantine":"తెలంగాణకు చెందని వేరు చేసిన పత్రాలు",
    "starter_pg":"🎓 పీజీ స్కాలర్‌షిప్","starter_shaadi":"💍 షాదీ ముబారక్","starter_gruha":"⚡ గృహ జ్యోతి","starter_reject":"⚠️ దరఖాస్తు తిరస్కరణ కారణాలు",
    "placeholder":"ఉదా: గ్రూప్ I హాస్టల్ విద్యార్థులకు MTF ఎంత?",
    "missing_key":"GROQ_API_KEY కనబడలేదు. Streamlit Cloud → Settings → Secrets లో జోడించండి.",
    "no_docs":"./ts_govt_file లో తెలంగాణ PDF/MD పత్రాలు కనబడలేదు. పత్రాలను జోడించి మళ్లీ deploy చేయండి.",
    "translation_error":"అనువాదం విఫలమైంది. Translation dependencies తనిఖీ చేసి మళ్లీ ప్రయత్నించండి.",
    "generation_error":"సమాధానం రూపొందించడంలో సమస్య. Groq API key మరియు model access తనిఖీ చేయండి.",
    "rule_output":"అర్హత నియమ ఫలితం",
    "footer":"తెలంగాణ స్కాలర్‌షిప్‌లు మరియు సంక్షేమ పథకాల సహాయకుడు • తుది అర్హత, గడువులను telanganaepass.cgg.gov.in లో ధృవీకరించండి."
})


@st.cache_resource(show_spinner=False)
def get_translator():
    """Load NLLB-200 once using model classes (no deprecated translation pipeline)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model_name = "facebook/nllb-200-distilled-600M"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # Streamlit Cloud commonly runs on CPU; use GPU automatically when available.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def translate_text(text: str, source_language: str, target_language: str) -> str:
    """Translate between English, Telugu and Hindi with NLLB-200."""
    if not text or source_language == target_language:
        return text

    import torch

    tokenizer, model, device = get_translator()
    source_code = LANGUAGE_CODES[source_language]
    target_code = LANGUAGE_CODES[target_language]

    tokenizer.src_lang = source_code
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    target_token_id = tokenizer.convert_tokens_to_ids(target_code)

    with torch.inference_mode():
        generated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=target_token_id,
            max_new_tokens=512,
            num_beams=4,
        )

    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0].strip()

# ---------------------------------------------------------------------------
# 1. Page Config & Custom UI Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Telangana Schemes & Scholarships | English • తెలుగు • हिन्दी",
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

    /* Subtle project watermark */
    .project-watermark {
        position: fixed;
        right: 18px;
        bottom: 12px;
        z-index: 999;
        color: #94a3b8;
        opacity: 0.62;
        font-size: 0.76rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        pointer-events: none;
        user-select: none;
        text-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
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
DATA_DIR = Path(__file__).parent / "ts_govt_file"
QDRANT_DIR = Path(__file__).parent / "qdrant_storage_v2"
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
    # Local Qdrant persistent storage. The index is created once per app process
    # because load_pipeline() is cached with st.cache_resource.
    QDRANT_DIR.mkdir(parents=True, exist_ok=True)
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        path=str(QDRANT_DIR),
        collection_name=COLLECTION_NAME,
        force_recreate=True,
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
    vector_store: QdrantVectorStore,
    bm25: BM25Okapi,
    chunks: list[Document],
    k: int = 4,
    rrf_k: int = 60,
    scheme_type: str | None = None,
) -> list[Document]:
    # LangChain Qdrant stores Document metadata under the "metadata" payload key.
    must_conditions = [
        models.FieldCondition(
            key="metadata.state",
            match=models.MatchValue(value="Telangana"),
        )
    ]
    if scheme_type:
        must_conditions.append(
            models.FieldCondition(
                key="metadata.scheme_type",
                match=models.MatchValue(value=scheme_type),
            )
        )
    qdrant_filter = models.Filter(must=must_conditions)
    dense_docs = vector_store.similarity_search(
        query,
        k=k * 2,
        filter=qdrant_filter,
    )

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
    # Dedicated language section: users can choose English, Hindi, or Telugu.
    st.markdown("### 🌐 Language Selection / भाषा चयन / భాష ఎంపిక")
    language_options = ["English", "हिन्दी (Hindi)", "తెలుగు (Telugu)"]
    selected_language = st.radio(
        "Choose your language",
        options=language_options,
        index=0,
        key="selected_language",
    )
    labels = UI_TEXT[selected_language]
    st.divider()
    st.markdown(f"## {labels['controls']}")
    scheme_filter = st.selectbox(
        labels["scope"],
        ["student_scholarship", "general_welfare", "All Telangana"],
        help="Filter retrieval to scholarships, general welfare guides, or all Telangana documents.",
    )
    top_k = st.slider(labels["chunks"], min_value=2, max_value=8, value=4)

    st.divider()
    st.markdown(f"### {labels['eligibility']}")
    use_profile = st.toggle(labels["gate"], value=False)
    category = st.selectbox(labels["category"], ["BC", "EBC", "MINORITY", "SC", "ST", "DW"], disabled=not use_profile)
    area_choice = st.selectbox(labels["area"], ["rural", "urban", "Not specified"], disabled=not use_profile)
    income = st.number_input(
        labels["income"],
        min_value=0,
        value=170_000,
        step=10_000,
        disabled=not use_profile,
    )
    quota = st.selectbox(
        labels["quota"],
        ["convener", "management", "spot", "sponsored"],
        disabled=not use_profile,
    )

    st.divider()
    st.caption(labels["privacy"])

# ---------------------------------------------------------------------------
# 6. Hero Header & KPI Strip
# ---------------------------------------------------------------------------
hero_titles = {
    "English": ("🎓 Telangana Government Schemes & Scholarship Assistant", "Ask any questions in English, తెలుగు, or हिन्दी and get accurate, source-cited answers about Telangana scholarships and government welfare schemes."),
    "తెలుగు (Telugu)": ("🎓 తెలంగాణ ప్రభుత్వ పథకాలు & స్కాలర్‌షిప్‌ల సహాయకుడు", "తెలుగు, హిందీ లేదా ఇంగ్లీష్‌లో ఏవైనా ప్రశ్నలు అడిగి, తెలంగాణ స్కాలర్‌షిప్‌లు మరియు ప్రభుత్వ సంక్షేమ పథకాల గురించి ఆధారాలతో కూడిన సమాధానాలను పొందండి."),
    "हिन्दी (Hindi)": ("🎓 तेलंगाना सरकारी योजनाएँ और छात्रवृत्ति सहायक", "अंग्रेज़ी, తెలుగు या हिंदी में कोई भी सवाल पूछें और तेलंगाना की छात्रवृत्तियों तथा सरकारी कल्याण योजनाओं पर स्रोतों सहित सटीक जवाब पाएँ।"),
}
hero_title, hero_subtitle = hero_titles[selected_language]
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-badge">TELANGANA STATE • AY 2026–27 • MULTILINGUAL HYBRID RAG</div>
        <h1 class="hero-title">{hero_title}</h1>
        <p class="hero-subtitle">{hero_subtitle}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{labels["metric_docs"]}</div>'
        f'<div class="metric-value">{doc_count}</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{labels["metric_chunks"]}</div>'
        f'<div class="metric-value">{len(chunks)}</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">{labels["metric_retrieval"]}</div>'
        '<div class="metric-value">Hybrid RRF</div></div>',
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{labels["metric_quarantine"]}</div>'
        f'<div class="metric-value">{quarantined_count}</div></div>',
        unsafe_allow_html=True,
    )

if not groq_key:
    st.error(labels["missing_key"])
    st.stop()

if vector_store is None:
    st.warning(labels["no_docs"])
    st.stop()

# ---------------------------------------------------------------------------
# 7. Quick-Ask Starter Chips & Query Bar
# ---------------------------------------------------------------------------
if "query_text" not in st.session_state:
    st.session_state.query_text = "How much did a PG student get in scholarship?"

st.markdown(f"#### {labels['quick']}")
q_cols = st.columns(4)
starters = [
    (labels["starter_pg"], "How much did a PG student get in scholarship?"),
    (labels["starter_shaadi"], "What is the Shaadi Mubarak grant amount and income limit?"),
    (labels["starter_gruha"], "What happens under Gruha Jyothi if usage crosses 200 units?"),
    (labels["starter_reject"], "What are the common reasons for ePASS scholarship rejection?"),
]
for col, (label, text) in zip(q_cols, starters):
    if col.button(label, use_container_width=True):
        st.session_state.query_text = text

question = st.text_input(
    labels["ask"],
    key="query_text",
    placeholder=labels["placeholder"],
)

run_clicked = st.button(labels["search"], type="primary")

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

    try:
        # The source documents and retrieval index are English, so translate the query first.
        try:
            english_question = translate_text(question, selected_language, "English")
        except Exception as translation_exc:
            st.error(f"{labels['translation_error']} Details: {translation_exc}")
            st.stop()
        docs = hybrid_retrieve(english_question, vector_store, bm25, chunks, k=top_k, scheme_type=s_type)

        with st.spinner(labels["spinner"]):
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
            answer_english = chain.invoke(english_question)

        # Return the generated answer in the language selected by the user.
        try:
            answer = translate_text(answer_english, "English", selected_language)
        except Exception as translation_exc:
            st.error(f"{labels['translation_error']} Details: {translation_exc}")
            st.stop()
    except Exception as generation_exc:
        st.error(f"{labels['generation_error']} Details: {generation_exc}")
        st.stop()

    # Show verdict ONLY when the user explicitly turned on the rule gate
    verdict_text = rule_result.get("verdict", "General Q&A")
    if use_profile and verdict_text not in {"General Q&A", "Need more information"}:
        if "Not eligible" in verdict_text:
            st.error(f"**Eligibility Rule Check:** {verdict_text} — {rule_result.get('reason', '')}")
        else:
            st.success(f"**Eligibility Rule Check:** {verdict_text} (Limit: ₹{rule_result.get('limit', 0):,})")

    tab_ans, tab_src, tab_debug = st.tabs([labels["answer"], labels["sources"], labels["debug"]])

    with tab_ans:
        st.markdown(answer)
        unique_sources = sorted({d.metadata.get("source", "unknown") for d in docs})
        pills = "".join(f'<span class="source-pill">📄 {s}</span>' for s in unique_sources)
        st.markdown(f"{labels['source_used']}<br>{pills}", unsafe_allow_html=True)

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
            st.markdown("**" + labels["rule_output"] + "**")
            st.json(rule_result)
        for i, d in enumerate(docs, 1):
            st.markdown(
                f"**Rank {i}** — `{d.metadata.get('source')}` "
                f"(`{d.metadata.get('verification_status')}`)"
            )
            st.code(d.page_content[:500], language="text")

st.markdown(
    f'<div class="footer-note">{labels["footer"]}</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="project-watermark">Project done ~ Darbar.N</div>',
    unsafe_allow_html=True,
)
