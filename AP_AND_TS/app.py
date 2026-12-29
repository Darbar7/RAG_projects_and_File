import base64
import json
import os
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

import rag

NAME = "PrajaSetu AI"
LOGO = Path(__file__).parent / "logo.svg"
LANGUAGES = {"English": "en", "Telugu": "te", "Hindi": "hi"}
def bridge(color):
    """Faint bridge arches repeated along the bottom of the page."""
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='360' height='180' fill='none' "
           f"stroke='{color}' stroke-width='3' stroke-opacity='.16'>"
           "<path d='M0 160Q180 -20 360 160M0 160H360M60 110V160M120 80V160M180 70V160"
           "M240 80V160M300 110V160'/></svg>")
    return f'url("data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}") repeat-x bottom'


# background, panel, text, accent
THEMES = {
    "Default": (bridge("#1E3A8A") + ",linear-gradient(180deg,#EFF6FF,#FFFFFF 55%,#FFEDD5)",
                "#FFFFFF", "#172554", "#1E3A8A"),
    "Light": ("#FFFFFF", "#F3F4F6", "#111827", "#1E3A8A"),
    "Dark": (bridge("#7DD3FC") + ",linear-gradient(180deg,#0B1026,#111C44 60%,#1E1B4B)",
             "#1B2550", "#F1F5F9", "#38BDF8"),
}

st.set_page_config(page_title=NAME, page_icon=str(LOGO), layout="centered")


def secret(name, default=""):
    if os.getenv(name):
        return os.getenv(name)
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def apply_theme(theme, size):
    bg, panel, text, accent = THEMES[theme]
    st.markdown(f"""<style>
.stApp {{background:{bg};background-attachment:fixed;color:{text};}}
[data-testid="stHeader"], [data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {{background:transparent;}}
[data-testid="stSidebar"], [data-testid="stChatMessage"], [data-testid="stExpander"] details,
[data-testid="stPopoverBody"], [data-testid="stChatInput"] > div, [data-testid="stAudioInput"] > div,
[data-baseweb="select"] > div, [data-baseweb="popover"] ul, .stButton button,
[data-testid="stPopover"] button {{background:{panel};color:{text};}}
[data-testid="stChatInput"] textarea {{color:{text};-webkit-text-fill-color:{text};}}
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp label,
[data-baseweb="popover"] li, [data-testid="stCaptionContainer"] {{color:{text};}}
.stButton button, [data-testid="stPopover"] button {{border:1px solid {accent};border-radius:12px;}}
[data-testid="stChatMessage"] {{border-radius:16px;padding:1rem;}}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li {{font-size:{size};}}
[data-testid="stAudioInput"] * {{color:{text} !important;}}
[data-testid="stAudioInput"] span, [data-testid="stAudioInput"] time,
[data-testid="stAudioInputWaveformTimeCode"] {{background:transparent !important;}}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Reading scholarship documents. The first run takes a few minutes.")
def get_store():
    return rag.build_store()


def get_llm(key):
    return ChatGoogleGenerativeAI(
        model=secret("GEMINI_MODEL", "gemini-3.5-flash-lite"), google_api_key=key)


def ask(llm, content):
    return (llm | StrOutputParser()).invoke([HumanMessage(content=content)]).strip()


def transcribe(llm, wav):
    return ask(llm, [
        {"type": "text", "text": "Write down exactly what is said, in the spoken language. Return only the words."},
        {"type": "media", "mime_type": "audio/wav", "data": base64.b64encode(wav).decode()},
    ])


def speak(text, lang, autoplay=False):
    """Read text aloud with the browser's own voice, so no extra package is needed."""
    clean = text.replace("*", "").replace("#", "").replace("|", " ")
    data = json.dumps(clean).replace("<", "\\u003c")
    show = getattr(st, "iframe", components.html)
    show(f"""<button onclick="play()">Play answer</button>
<button onclick="speechSynthesis.cancel()">Stop</button>
<script>
function play() {{
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance({data});
  u.lang = "{lang}-IN";
  speechSynthesis.speak(u);
}}
{"play();" if autoplay else ""}
</script>""", height=40)


def show_sources(sources):
    with st.expander("Sources"):
        for name, page, state, text in sources:
            st.markdown(f"**{state}: {name}**, page {page}")
            st.caption(text)


messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.image(str(LOGO), width=72)
    st.subheader(NAME)
    if st.button("New chat", use_container_width=True):
        messages.clear()
    with st.popover("Settings", use_container_width=True):
        theme = st.radio("Theme", list(THEMES), horizontal=True)
        size = st.select_slider("Text size", ["Small", "Medium", "Large"], value="Medium")
        language = st.selectbox("Answer language", list(LANGUAGES))
        voice_reply = st.toggle("Read answers aloud")
        show_src = st.toggle("Show sources", value=True)
    choice = st.radio("State", ["Both", "Andhra Pradesh", "Telangana"])

apply_theme(theme, {"Small": "0.9rem", "Medium": "1rem", "Large": "1.15rem"}[size])

left, right = st.columns([1, 6], vertical_alignment="center")
left.image(str(LOGO), width=72)
right.title(NAME)
st.write("Your guide to scholarships and government schemes in Andhra Pradesh and Telangana.")

api_key = secret("GOOGLE_API_KEY")
if not api_key:
    st.error("Add GOOGLE_API_KEY in the app's Secrets, then reload.")
    st.stop()
store, chunks, errors = get_store()
if store is None:
    st.error("No documents found in data/AP and data/TS.")
    st.stop()

states = {"Both": ["AP", "TS"], "Andhra Pradesh": ["AP"], "Telangana": ["TS"]}[choice]

suggestion = None
if not messages:
    for col, example in zip(st.columns(3), [
            "Who can apply for post-matric scholarship?",
            "Which documents do I need?",
            "What is the family income limit?"]):
        if col.button(example, use_container_width=True):
            suggestion = example

for m in messages:
    with st.chat_message(m["role"], avatar=str(LOGO) if m["role"] == "assistant" else None):
        st.markdown(m["content"])
        if voice_reply and m.get("lang"):
            speak(m["content"], m["lang"])
        if show_src and m.get("sources"):
            show_sources(m["sources"])

recording = st.audio_input("Ask by voice")
question = st.chat_input("Ask about a scholarship or scheme") or suggestion
llm = get_llm(api_key)

# A recording stays in the widget across reruns, so handle each one once.
if recording and not question:
    wav = recording.getvalue()
    if hash(wav) != st.session_state.get("last_audio"):
        try:
            with st.spinner("Listening"):
                question = transcribe(llm, wav)
            st.session_state.last_audio = hash(wav)
        except Exception as e:
            st.error(f"Could not understand the recording. Record it again. ({e})")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=str(LOGO)):
        try:
            # Documents are searched in English.
            query = question if question.isascii() else ask(
                llm, f"Translate to English. Return only the translation: {question}")
            docs = rag.retrieve(store, query, states)
            prompt = rag.make_prompt(query, states, docs) + f"\nWrite the answer in {language}."
            answer = st.write_stream((llm | StrOutputParser()).stream(prompt))
        except Exception as e:
            st.error(f"Could not get an answer. Check the API key and quota, then ask again. ({e})")
        else:
            sources = [(d.metadata["source_file"], d.metadata["page"],
                        d.metadata["state"], d.page_content) for d in docs]
            if voice_reply:
                speak(answer, LANGUAGES[language], autoplay=True)
            if show_src:
                show_sources(sources)
            messages += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer, "sources": sources, "lang": LANGUAGES[language]}]