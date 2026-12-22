import os
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fitz  # PyMuPDF
import altair as alt
import pandas as pd
import streamlit as st
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

st.set_page_config(page_title="Telangana Schemes & Scholarships Portal", page_icon="🏛️", layout="wide")

st.markdown("""
<style>
.block-container {max-width:1100px; padding-top:3.5rem; padding-bottom:7rem;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,rgba(11,60,73,.12),rgba(123,47,247,.10));}
[data-testid="stSidebar"] [role="radiogroup"] label {width:100%; padding:9px 12px; margin-bottom:4px;
    border-radius:10px; border:1px solid rgba(128,128,128,.25);}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background:rgba(123,47,247,.18); border-color:#7b2ff7; font-weight:700;}
[data-testid="stChatMessage"] {border:1px solid rgba(128,128,128,.22); border-radius:16px; padding:14px 18px;}
[data-testid="stExpander"] details {border-radius:12px;}
.stButton button {border-radius:999px;}
.hero {background:linear-gradient(120deg,#0b3c49,#0f7c80 60%,#7b2ff7); color:#fff; padding:34px 38px;
       border-radius:20px; border-bottom:6px solid #f2b134; margin-bottom:16px;
       box-shadow:0 12px 30px rgba(11,60,73,.25);}
.hero h1 {font-family:Georgia,serif; font-size:2rem; color:#fff; margin:0;}
.hero p {margin:8px 0 0;}
.watermark {position:fixed; right:14px; bottom:64px; z-index:1000000; pointer-events:none;
            background:#0b3c49; color:#fff; opacity:.75; padding:3px 10px;
            border-radius:4px; font-size:.8rem;}
</style>
<div class="watermark">Developed ~ DARBAR.N</div>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
CANDIDATES = [BASE_DIR / "ts_govt_file", BASE_DIR / "ts_corpus"]
DATA_DIR = next((p for p in CANDIDATES if p.is_dir()), CANDIDATES[0])
QUARANTINE_DIR = BASE_DIR / "ts_quarantine"
DATA_DIR.mkdir(exist_ok=True)
QUARANTINE_DIR.mkdir(exist_ok=True)

QUARANTINE_PATTERNS = [r"g\.?o\.?\s*ms\.?\s*no\.?\s*54", r"government of andhra pradesh",
                       r"apsocialwelfare\.cgg\.gov\.in"]

UI = {
    "English": ("Telangana Schemes & Scholarships Portal",
                "Ask about ePASS, overseas scholarships and welfare schemes (AY 2026-27).",
                "Am I eligible for ePASS PMS?"),
    "Hindi": ("तेलंगाना योजनाएं और छात्रवृत्ति पोर्टल",
              "ई-पास, विदेशी छात्रवृत्ति और कल्याण योजनाओं के बारे में पूछें (AY 2026-27)।",
              "मैं आपकी क्या मदद कर सकता हूँ?"),
    "Telugu": ("తెలంగాణ పథకాలు & స్కాలర్‌షిప్‌ల పోర్టల్",
               "ePASS, ఓవర్సీస్ స్కాలర్‌షిప్‌లు, సంక్షేమ పథకాల గురించి అడగండి (AY 2026-27).",
               "నేను మీకు ఎలా సహాయపడగలను?"),
}

TEXT = {'note': ['Independent information guide, not an official government website', 'स्वतंत्र सूचना गाइड, आधिकारिक सरकारी वेबसाइट नहीं', 'స్వతంత్ర సమాచార మార్గదర్శి, అధికారిక ప్రభుత్వ వెబ్\u200cసైట్ కాదు'], 'dtype': ['Document type', 'दस्तावेज़ का प्रकार', 'పత్రం రకం'], 'pms': ['Enable PMS eligibility check', 'PMS पात्रता जांच चालू करें', 'PMS అర్హత తనిఖీని ప్రారంభించండి'], 'cat': ['Category', 'श्रेणी', 'వర్గం'], 'area': ['Area', 'क्षेत्र', 'ప్రాంతం'], 'income': ['Annual family income (₹)', 'वार्षिक पारिवारिक आय (₹)', 'వార్షిక కుటుంబ ఆదాయం (₹)'], 'quota': ['Admission quota', 'प्रवेश कोटा', 'ప్రవేశ కోటా'], 'upload': ['Add documents', 'दस्तावेज़ जोड़ें', 'పత్రాలను జోడించండి'], 'added': ['Files added', 'जोड़ी गई फ़ाइलें', 'జోడించిన ఫైళ్లు'], 'clear': ['Clear chat history', 'चैट इतिहास मिटाएं', 'చాట్ చరిత్రను తొలగించండి'], 'chat': ['Assistant', 'सहायक', 'సహాయకుడు'], 'dash': ['Dashboard', 'डैशबोर्ड', 'డాష్\u200cబోర్డ్'], 'search': ['Search', 'खोज', 'శోధన'], 'docs': ['Documents', 'दस्तावेज़', 'పత్రాలు'], 'passages': ['Searchable passages', 'खोज योग्य अंश', 'శోధించదగిన భాగాలు'], 'verified': ['Verified', 'सत्यापित', 'ధృవీకరించినవి'], 'check': ['Need checking', 'जांच आवश्यक', 'తనిఖీ అవసరం'], 'bystatus': ['Documents by status', 'स्थिति के अनुसार दस्तावेज़', 'స్థితి ప్రకారం పత్రాలు'], 'bytype': ['Documents by type', 'प्रकार के अनुसार दस्तावेज़', 'రకం ప్రకారం పత్రాలు'], 'limits': ['PMS family income limits (₹ per year)', 'PMS पारिवारिक आय सीमा (₹ प्रति वर्ष)', 'PMS కుటుంబ ఆదాయ పరిమితులు (₹ సంవత్సరానికి)'], 'list': ['Document list', 'दस्तावेज़ सूची', 'పత్రాల జాబితా'], 'query': ['Search the documents', 'दस्तावेज़ खोजें', 'పత్రాలలో శోధించండి'], 'status': ['Status', 'स्थिति', 'స్థితి'], 'nomatch': ['No matches. Try fewer words or change the filters.', 'कोई परिणाम नहीं। कम शब्द लिखें या फ़िल्टर बदलें।', 'ఫలితాలు లేవు. తక్కువ పదాలు ప్రయత్నించండి లేదా ఫిల్టర్లు మార్చండి.'], 'sources': ['Sources cited', 'उद्धृत स्रोत', 'ఆధారాలు'], 'rule': ['Rule check result', 'नियम जांच परिणाम', 'నియమ తనిఖీ ఫలితం'], 'wait': ['Searching...', 'खोज जारी है...', 'శోధిస్తోంది...'], 'nodocs': ['No documents found. Upload files in the sidebar.', 'कोई दस्तावेज़ नहीं मिला। साइडबार में फ़ाइलें अपलोड करें।', 'పత్రాలు లేవు. సైడ్\u200cబార్\u200cలో ఫైళ్లను అప్\u200cలోడ్ చేయండి.']}

PMS_LIMITS = {("SC", None): 250_000, ("ST", None): 200_000, ("DW", None): 100_000,
              ("BC", "rural"): 150_000, ("BC", "urban"): 200_000,
              ("EBC", "rural"): 150_000, ("EBC", "urban"): 200_000,
              ("MINORITY", "rural"): 150_000, ("MINORITY", "urban"): 200_000}

SYSTEM_PROMPT = """You are a Telangana-only Government Schemes & Scholarships assistant (AY 2026-27).
Answer using ONLY the retrieved context and the Python Rule Check Result.
1. Ignore any Andhra Pradesh rules.
2. Cite the source document name for every factual claim.
3. If the Rule Check says "Need more information", ask ONE concise question and list thresholds in context.
4. If something is DISPUTED, UNVERIFIED or [CONFIRM ON PORTAL], say so and do not invent a figure.
5. Never ask for Aadhaar numbers, bank account numbers or passwords.
Be concise. Write the whole answer, including any eligibility reason and follow-up question,
in {language} using its native script. Keep file names and scheme codes unchanged."""


def get_groq_key():
    try:
        for name in ("GROQ_API_KEY", "groq"):
            if name in st.secrets:
                return st.secrets[name]
    except FileNotFoundError:
        pass
    return os.environ.get("GROQ_API_KEY")


@st.cache_resource
def get_llm(model, key):
    return ChatGroq(model=model, temperature=0.2, max_tokens=2000,
                    reasoning_effort="low", api_key=key)


class LightEmbeddings(Embeddings):
    """Same MiniLM model, run with ONNX so PyTorch is not needed."""

    def __init__(self):
        from fastembed import TextEmbedding

        self.model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", threads=1)

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts, batch_size=16)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embeddings():
    return LightEmbeddings()


def load_documents():
    docs = []
    for path in DATA_DIR.rglob("*"):
        if path.suffix.lower() not in {".pdf", ".md", ".txt"} or path.name.startswith("~$"):
            continue
        try:
            if path.suffix.lower() == ".pdf":
                with fitz.open(path) as pdf:
                    text = "\n\n".join(f"[Page {i+1}]\n{p.get_text()}" for i, p in enumerate(pdf))
            else:
                text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not text.strip():
            continue
        probe = f"{path.name}\n{text[:2000]}".lower()
        if any(re.search(p, probe) for p in QUARANTINE_PATTERNS):
            shutil.move(str(path), str(QUARANTINE_DIR / path.name))
            continue
        low = text.lower()
        if any(k in low for k in ("status disputed", "amount disputed", "uncertain")):
            status = "disputed"
        elif any(k in low for k in ("[confirm on portal]", "not verified")):
            status = "unverified"
        else:
            status = "verified"
        general = "all_telangana_schemes_complete_guide" in path.name.lower()
        docs.append(Document(page_content=text, metadata={
            "source": path.relative_to(DATA_DIR).as_posix(),
            "state": "Telangana",
            "scheme_type": "general_welfare" if general else "student_scholarship",
            "verification_status": status}))
    return docs


@st.cache_resource(show_spinner="Reading documents...")
def build_index():
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=120)
    unique = {d.page_content: d for d in load_documents()}  # skip duplicate files
    chunks = splitter.split_documents(list(unique.values()))
    if not chunks:
        return None, []
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    bm25 = BM25Okapi([re.findall(r"\w+", c.page_content.lower()) for c in chunks])
    return bm25, chunks


@st.cache_resource(show_spinner="Preparing smart search (first question only)...")
def build_vectors():
    from langchain_qdrant import QdrantVectorStore

    return QdrantVectorStore.from_documents(
        build_index()[1], load_embeddings(), location=":memory:", collection_name="ts_schemes")


def keyword_search(query, bm25, chunks, scheme_type="All", statuses=None, limit=8):
    scores = bm25.get_scores(re.findall(r"\w+", query.lower()))
    words = re.findall(r"\w+", query.lower())
    hits = []
    for i in sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True):
        d = chunks[i]
        if scheme_type != "All" and d.metadata["scheme_type"] != scheme_type:
            continue
        if statuses is not None and d.metadata["verification_status"] not in statuses:
            continue
        if not any(w in d.page_content.lower() for w in words):
            continue
        hits.append(d)
        if len(hits) == limit:
            break
    return hits


def hybrid_retrieve(query, bm25, chunks, scheme_type, k=4):
    from qdrant_client.http import models as qm

    store = build_vectors()
    flt = None
    if scheme_type != "All":
        flt = qm.Filter(must=[qm.FieldCondition(
            key="metadata.scheme_type", match=qm.MatchValue(value=scheme_type))])
    dense = store.similarity_search(query, k=k * 2, filter=flt)
    sparse = keyword_search(query, bm25, chunks, scheme_type, limit=k * 2)
    scores, found = {}, {}
    for results in (dense, sparse):
        for rank, d in enumerate(results, 1):
            cid = d.metadata["chunk_id"]
            found[cid] = d
            scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)
    return [found[c] for c in sorted(scores, key=scores.get, reverse=True)[:k]]


def check_pms(profile):
    if not profile:
        return {"verdict": "General Q&A"}
    cat, area, income = profile["category"], profile["area"], profile["income"]
    if profile["quota"] != "convener":
        return {"verdict": "Not eligible", "reason": f"{profile['quota']} quota excluded from ePASS PMS."}
    limit = PMS_LIMITS.get((cat, area)) or PMS_LIMITS.get((cat, None))
    if limit is None:
        return {"verdict": "Need more information", "missing": ["area (rural or urban)"]}
    return {"verdict": "Appears eligible" if income <= limit else "Not eligible", "limit": limit}


VALUES = {
    "rural": ("Rural", "ग्रामीण", "గ్రామీణ"),
    "urban": ("Urban", "शहरी", "పట్టణ"),
    "any": ("Any", "कोई भी", "ఏదైనా"),
    "": ("Select", "चुनें", "ఎంచుకోండి"),
    "convener": ("Convener", "कन्वीनर", "కన్వీనర్"),
    "management": ("Management", "प्रबंधन", "మేనేజ్‌మెంట్"),
    "spot": ("Spot", "स्पॉट", "స్పాట్"),
    "sponsored": ("Sponsored", "प्रायोजित", "స్పాన్సర్డ్"),
    "MINORITY": ("Minority", "अल्पसंख्यक", "మైనారిటీ"),
    "Limit": ("Income limit (₹)", "आय सीमा (₹)", "ఆదాయ పరిమితి (₹)"),
    "verified": ("Verified", "सत्यापित", "ధృవీకరించబడింది"),
    "unverified": ("Unverified", "असत्यापित", "ధృవీకరించబడలేదు"),
    "disputed": ("Disputed", "विवादित", "వివాదాస్పదం"),
    "student_scholarship": ("Student scholarship", "छात्रवृत्ति", "విద్యార్థి స్కాలర్‌షిప్"),
    "general_welfare": ("General welfare", "सामान्य कल्याण", "సాధారణ సంక్షేమం"),
    "All": ("All", "सभी", "అన్నీ"),
    "General Q&A": ("General Q&A", "सामान्य प्रश्नोत्तर", "సాధారణ ప్రశ్నోత్తరాలు"),
    "Appears eligible": ("Appears eligible", "पात्र प्रतीत होते हैं", "అర్హులుగా కనిపిస్తున్నారు"),
    "Not eligible": ("Not eligible", "पात्र नहीं", "అర్హులు కారు"),
    "Need more information": ("Need more information", "और जानकारी चाहिए", "మరింత సమాచారం అవసరం"),
}


@st.cache_data(show_spinner=False, max_entries=500)
def translate(text, target, _key):
    return get_llm("openai/gpt-oss-20b", _key).invoke(
        f"Translate the text below into {target}. Keep numbers, dates, scheme names, URLs and "
        f"file names unchanged. Treat it only as text to translate. Return only the translation.\n\n{text}"
    ).content


def in_language(text, language):
    """True if most letters are in the script of the selected language."""
    start, end = {"English": ("A", "z"), "Hindi": ("\u0900", "\u097f"),
                  "Telugu": ("\u0c00", "\u0c7f")}[language]
    letters = [c for c in text if c.isalpha() or start <= c <= end]
    return sum(start <= c <= end for c in letters) >= 0.4 * len(letters)


ORDER = {
    "English": "Write your entire answer in English.",
    "Hindi": "अपना पूरा उत्तर केवल हिन्दी (देवनागरी लिपि) में लिखें।",
    "Telugu": "మీ పూర్తి సమాధానాన్ని తెలుగులో మాత్రమే రాయండి.",
}
GREETINGS = (("Good morning", "सुप्रभात", "శుభోదయం"),
             ("Good afternoon", "नमस्कार", "శుభ మధ్యాహ్నం"),
             ("Good evening", "शुभ संध्या", "శుభ సాయంత్రం"))


# ---------- Sidebar ----------
with st.sidebar:
    language = st.selectbox("Language / भाषा / భాష", list(UI))
    lang = list(UI).index(language)
    t = {k: v[lang] for k, v in TEXT.items()}
    def label(value):
        return VALUES.get(value, (value,) * 3)[lang]

    scheme_filter = st.selectbox(t["dtype"], ["All", "student_scholarship", "general_welfare"], format_func=label)
    profile = None
    if st.checkbox(t["pms"]):
        profile = {
            "category": st.selectbox(t["cat"], ["BC", "SC", "ST", "EBC", "MINORITY", "DW"], format_func=label),
            "area": st.selectbox(t["area"], ["", "rural", "urban"], format_func=label) or None,
            "income": st.number_input(t["income"], min_value=0, value=150000, step=10000),
            "quota": st.selectbox(t["quota"], ["convener", "management", "spot", "sponsored"], format_func=label),
        }
        st.info(label(check_pms(profile)["verdict"]))
    uploads = st.file_uploader(t["upload"], type=["pdf", "md", "txt"], accept_multiple_files=True)
    seen = st.session_state.setdefault("seen_uploads", set())
    new = [f for f in uploads or [] if f.file_id not in seen]
    if new:
        for f in new:
            (DATA_DIR / Path(f.name).name).write_bytes(f.getvalue())
            seen.add(f.file_id)
        build_index.clear()
        build_vectors.clear()
        st.success(f"{t['added']}: {len(new)}")
    if st.button(t["clear"]):
        st.session_state.messages = []

title, subtitle, placeholder = UI[language]
PAGES = {"dash": ("📊 Dashboard", "📊 डैशबोर्ड", "📊 డాష్‌బోర్డ్"),
         "chat": ("💬 Assistant", "💬 सहायक", "💬 సహాయకుడు"),
         "search": ("🔍 Search", "🔍 खोज", "🔍 శోధన"),
         "about": ("ℹ️ About", "ℹ️ परिचय", "ℹ️ గురించి")}
page = st.sidebar.radio("☰", list(PAGES), format_func=lambda p: PAGES[p][lang], key="page")
logos = sorted(p for p in (BASE_DIR / "assets").glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
if logos:
    for col, logo in zip(st.columns(8), logos):
        col.image(str(logo), width=90)
st.caption("🏛️ " + t["note"])
st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

if page == "about":
    st.write((
        "An independent AI guide to Telangana schemes and scholarships (AY 2026-27). "
        "It is not an official government website. Developed by DARBAR.N.",
        "तेलंगाना योजनाओं और छात्रवृत्तियों के लिए एक स्वतंत्र AI गाइड (AY 2026-27)। "
        "यह आधिकारिक सरकारी वेबसाइट नहीं है। निर्माता: DARBAR.N.",
        "తెలంగాణ పథకాలు, స్కాలర్‌షిప్‌ల కోసం స్వతంత్ర AI మార్గదర్శి (AY 2026-27). "
        "ఇది అధికారిక ప్రభుత్వ వెబ్‌సైట్ కాదు. రూపకర్త: DARBAR.N.")[lang])
    st.stop()

key = get_groq_key()
if not key:
    st.error("Add GROQ_API_KEY to .streamlit/secrets.toml.")
    st.stop()

bm25, chunks = build_index()
if not chunks:
    st.warning(t["nodocs"])
    st.stop()

hour = datetime.now(timezone(timedelta(hours=5, minutes=30))).hour
greeting = GREETINGS[0 if hour < 12 else 1 if hour < 17 else 2][lang]
st.markdown(f'<div style="background:linear-gradient(90deg,#7b2ff7,#f107a3,#ff8a00);color:#fff;'
            f'padding:14px 24px;border-radius:10px;font-size:1.5rem;font-weight:700">'
            f'👋 {greeting}!</div>', unsafe_allow_html=True)


# ---------- Dashboard ----------
if page == "dash":
    files = pd.DataFrame([c.metadata for c in chunks]).drop_duplicates("source")
    ok = int((files.verification_status == "verified").sum())
    cards = [(t["docs"], len(files), "#2563eb,#06b6d4", "📚"),
             (t["passages"], len(chunks), "#7c3aed,#db2777", "🧩"),
             (t["verified"], ok, "#059669,#65a30d", "✅"),
             (t["check"], len(files) - ok, "#ea580c,#dc2626", "⚠️")]
    for col, (name, value, colors, icon) in zip(st.columns(4), cards):
        col.markdown(f'<div style="background:linear-gradient(135deg,{colors});color:#fff;'
                     f'padding:18px;border-radius:14px;margin-bottom:12px">{icon} {name}<br>'
                     f'<span style="font-size:2.2rem;font-weight:800">{value}</span></div>',
                     unsafe_allow_html=True)

    def counts(column):
        data = files[column].map(label).value_counts().reset_index()
        data.columns = ["name", "count"]
        return alt.Chart(data).encode(color=alt.Color(
            "name:N", title=None, scale=alt.Scale(scheme="set1"), legend=alt.Legend(orient="bottom")),
            tooltip=["name", "count"])

    left, right = st.columns(2)
    left.subheader(t["bystatus"])
    left.altair_chart(counts("verification_status").mark_arc(innerRadius=60).encode(theta="count:Q"))
    right.subheader(t["bytype"])
    right.altair_chart(counts("scheme_type").mark_bar(cornerRadius=6).encode(
        x=alt.X("name:N", title=None), y=alt.Y("count:Q", title=None)))
if page == "dash":
    st.markdown('<div style="text-align:center;font-size:1.6rem;font-weight:800;opacity:.45;'
                'letter-spacing:2px;padding:24px 0">Developed ~ DARBAR.N</div>',
                unsafe_allow_html=True)

# ---------- Search ----------
if page == "search":
    query = st.text_input(t["query"], placeholder=placeholder)
    statuses = st.multiselect(t["status"], ["verified", "unverified", "disputed"],
                              default=["verified", "unverified", "disputed"],
                              format_func=label)
    if query:
        english = query
        if not query.isascii():
            try:
                english = translate(query, "English", key)
            except Exception as e:
                st.warning(str(e))
        hits = keyword_search(english, bm25, chunks, scheme_filter, statuses, limit=5)
        if not hits:
            st.info(t["nomatch"])
        for d in hits:
            with st.expander(f"{d.metadata['source']} ({label(d.metadata['verification_status'])})"):
                text = d.page_content
                if language != "English":
                    try:
                        with st.spinner(t["wait"]):
                            text = translate(text, language, key)
                    except Exception as e:
                        st.warning(str(e))
                st.text(text)

def show_translated(text):
    if not in_language(text, language):
        try:
            text = translate(text, language, key)
        except Exception as e:
            st.warning(str(e))
    st.markdown(text)


# ---------- Chat (streaming) ----------
messages = st.session_state.setdefault("messages", [])
prompt = st.chat_input(placeholder,
                       on_submit=lambda: st.session_state.update(page="chat"))

if page == "chat":
    for m in messages:
        with st.chat_message(m["role"]):
            show_translated(m["content"])
            if m.get("sources"):
                st.caption(f"{t['rule']}: {label(m['verdict'])} | {t['sources']}: " + ", ".join(m["sources"]))
    if prompt:
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            show_translated(prompt)
        with st.chat_message("assistant"):
            try:
                search_q = prompt
                with st.spinner(t["wait"]):
                    if language != "English":
                        search_q = get_llm("openai/gpt-oss-20b", key).invoke(
                            f"Translate to English. Return only the translation:\n{prompt}").content
                    docs = hybrid_retrieve(search_q, bm25, chunks, scheme_filter)
                context = "\n\n".join(
                    f"Source: {d.metadata['source']} [status={d.metadata['verification_status']}]\n{d.page_content}"
                    for d in docs)
                chain = ChatPromptTemplate.from_messages([
                    ("system", SYSTEM_PROMPT),
                    ("human", "Rule Check Result: {rule}\n\n<context>\n{context}\n</context>\n\nQuestion: {question}\n\n{order}"),
                ]) | get_llm("openai/gpt-oss-120b", key) | StrOutputParser()
                box = st.empty()
                answer = box.write_stream(chain.stream({
                    "language": language, "rule": str(check_pms(profile)),
                    "context": context, "question": search_q, "order": ORDER[language]}))
                if not in_language(answer, language):
                    with st.spinner(t["wait"]):
                        answer = translate(answer, language, key)
                    box.markdown(answer)
                sources = sorted({d.metadata["source"] for d in docs})
                verdict = check_pms(profile)["verdict"]
                st.caption(f"{t['rule']}: {label(verdict)} | {t['sources']}: " + ", ".join(sources))
                messages.append({"role": "assistant", "content": answer, "sources": sources, "verdict": verdict})
            except Exception as e:
                st.error(f"Could not get an answer: {e}. Please try again.")