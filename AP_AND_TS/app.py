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
FOLDER = Path(__file__).parent
# Fall back to an emoji if an image was not uploaded with the app.
LOGO = str(FOLDER / "logo.png") if (FOLDER / "logo.png").exists() else None
ICON = str(FOLDER / "icon.png") if (FOLDER / "icon.png").exists() else "🎓"
LANGUAGES = {"English": "en", "Telugu": "te", "Hindi": "hi"}
def nature(sky, sun, far, near, water):
    """A hills-and-river landscape across the bottom of the page."""
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 420' preserveAspectRatio='xMidYMax slice'>"
           f"<circle cx='1160' cy='120' r='52' fill='{sun}'/>"
           f"<path fill='{far}' d='M0 270Q220 130 470 250T900 220T1440 190V420H0Z'/>"
           f"<path fill='{near}' d='M0 330Q260 240 560 340T1100 300T1440 320V420H0Z'/>"
           f"<path fill='{water}' d='M0 385Q360 355 720 388T1440 378V420H0Z'/></svg>")
    data = base64.b64encode(svg.encode()).decode()
    return f'url("data:image/svg+xml;base64,{data}") center bottom / 100% 55% no-repeat, {sky}'


# background, panel, text, accent
THEMES = {
    "Default": (nature("linear-gradient(180deg,#BAE6FD,#F0FDF4 70%)", "#FBBF24", "#BBF7D0", "#86EFAC", "#7DD3FC"),
                "#FFFFFF", "#14321F", "#15803D"),
    "Light": ("#FFFFFF", "#F3F4F6", "#111827", "#15803D"),
    "Dark": (nature("linear-gradient(180deg,#07111F,#132A3A 75%)", "#E2E8F0", "#14392F", "#0D2B22", "#0B3048"),
             "#1F2A30", "#F1F5F9", "#4ADE80"),
}

st.set_page_config(page_title=NAME, page_icon=ICON, layout="centered")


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
[data-testid="stChatInput"] > div {{border-radius:26px;box-shadow:0 8px 24px rgba(0,0,0,.18);}}
[data-testid="stChatInput"] button {{color:{text};}}
[data-testid="stChatInputSubmitButton"] {{background:#C2603C !important;color:#fff !important;border-radius:12px;}}
[data-testid="stTextInput"] input, [data-testid="stTextInput"] div[data-baseweb] {{background:{panel};color:{text};}}
[data-testid="stTextInput"] div {{background-color:{panel} !important;color:{text};}}
[data-testid="stTextInput"] input::placeholder {{color:{text};-webkit-text-fill-color:{text};opacity:.6;}}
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


chats = st.session_state.setdefault("chats", [[]])
st.session_state.setdefault("current", 0)

with st.sidebar:
    if LOGO:
        st.image(LOGO, width="stretch")
    st.subheader(NAME)
    if st.button("New chat", icon=":material/add:", width="stretch") and chats[st.session_state.current]:
        chats.append([])
        st.session_state.current = len(chats) - 1
    find = st.text_input("Search chats", placeholder="Search chats", label_visibility="collapsed",
                         icon=":material/search:").lower()
    for i in reversed(range(len(chats))):
        if chats[i] and find in " ".join(m["content"] for m in chats[i]).lower():
            if st.button(chats[i][0]["content"][:32], key=f"chat{i}", width="stretch"):
                st.session_state.current = i
    messages = chats[st.session_state.current]
    with st.popover("Settings", width="stretch"):
        theme = st.radio("Theme", list(THEMES), horizontal=True)
        size = st.select_slider("Text size", ["Small", "Medium", "Large"], value="Medium")
        language = st.selectbox("Answer language", list(LANGUAGES))
        voice_reply = st.toggle("Read answers aloud")
        show_src = st.toggle("Show sources", value=True)
    choice = st.radio("State", ["Both", "Andhra Pradesh", "Telangana"])

apply_theme(theme, {"Small": "0.9rem", "Medium": "1rem", "Large": "1.15rem"}[size])

left, right = st.columns([2, 5], vertical_alignment="center")
if LOGO:
    left.image(LOGO, width="stretch")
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
        if col.button(example, width="stretch"):
            suggestion = example

for m in messages:
    with st.chat_message(m["role"], avatar=ICON if m["role"] == "assistant" else None):
        st.markdown(m["content"])
        if voice_reply and m.get("lang"):
            speak(m["content"], m["lang"])
        if show_src and m.get("sources"):
            show_sources(m["sources"])

entry = st.chat_input("Ask about a scholarship or scheme", accept_file=True,
                      file_type=["pdf", "png", "jpg", "jpeg"], accept_audio=True)
llm = get_llm(api_key)
question, files = suggestion, []
if entry:
    question, files = entry.text, entry.files
    if entry.audio:
        try:
            with st.spinner("Listening"):
                question = f"{question} {transcribe(llm, entry.audio.getvalue())}".strip()
        except Exception as e:
            st.error(f"Could not understand the recording. Record it again. ({e})")
    if files and not question:
        question = "Which scholarships could this document be relevant to?"

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=ICON):
        try:
            # Documents are searched in English.
            query = question if question.isascii() else ask(
                llm, f"Translate to English. Return only the translation: {question}")
            docs = rag.retrieve(store, query, states)
            prompt = rag.make_prompt(query, states, docs) + f"\nWrite the answer in {language}."
            parts = [{"type": "text", "text": prompt}]
            if files:
                parts[0]["text"] += "\nThe student also attached a file. Use it only for details about the student."
                parts += [{"type": "media", "mime_type": f.type,
                           "data": base64.b64encode(f.getvalue()).decode()} for f in files]
            answer = st.write_stream((llm | StrOutputParser()).stream([HumanMessage(content=parts)]))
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
            st.session_state.redraw = True

# Rerun once so a new chat appears in the sidebar straight away.
if st.session_state.pop("redraw", False):
    st.rerun()