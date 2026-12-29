import base64
import asyncio
import json
import os
import re
from pathlib import Path

import edge_tts
import streamlit as st
import streamlit.components.v1 as components
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

import rag
from catalogue import greeting_answer, list_answer
from scene import background

NAME = "PrajaSetu AI"
FOLDER = Path(__file__).parent
# Fall back to an emoji if an image was not uploaded with the app.
LOGO = str(FOLDER / "logo.png") if (FOLDER / "logo.png").exists() else None
ICON = str(FOLDER / "icon.png") if (FOLDER / "icon.png").exists() else "🎓"
LANGUAGES = {"English": "en", "Telugu": "te", "Hindi": "hi"}
# background, panel, text, accent
THEMES = {
    "Default": (background("day"), "#FFFFFF", "#10261A", "#15803D"),
    "Light": ("linear-gradient(#FFFFFFB8,#FFFFFFB8) fixed," + background("day"), "#F8FAFC", "#111827", "#15803D"),
    "Sunset": (background("sunset"), "#FFF7ED", "#3B1D0F", "#C2410C"),
    "Dark": (background("night"), "#17222B", "#F1F5F9", "#4ADE80"),
}
# voice name -> Microsoft neural voice id, for each answer language
VOICES = {
    "English": {"Neerja (India, female)": "en-IN-NeerjaNeural", "Prabhat (India, male)": "en-IN-PrabhatNeural",
                "Jenny (US, female)": "en-US-JennyNeural", "Guy (US, male)": "en-US-GuyNeural",
                "Sonia (UK, female)": "en-GB-SoniaNeural", "Ryan (UK, male)": "en-GB-RyanNeural"},
    "Telugu": {"Shruti (female)": "te-IN-ShrutiNeural", "Mohan (male)": "te-IN-MohanNeural"},
    "Hindi": {"Swara (female)": "hi-IN-SwaraNeural", "Madhur (male)": "hi-IN-MadhurNeural"},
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
.stApp {{background:{bg};color:{text};}}
[data-testid="stMainBlockContainer"] {{background:color-mix(in srgb, {panel} 82%, transparent);border-radius:24px;
margin-top:3.5rem;padding:1.5rem 2rem 2rem;backdrop-filter:blur(6px);box-shadow:0 12px 40px rgba(0,0,0,.18);}}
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
[data-testid="stPopoverBody"] :is(p, label, span, div, button),
[data-testid="stSidebar"] :is(p, label), [data-testid="stSliderTickBar"] *,
[data-baseweb="popover"] [role="option"], [data-baseweb="popover"] [role="option"] *,
[data-testid="stExpander"] :is(summary, summary *, p),
[data-testid="stHeader"] :is(button, a, span, svg) {{color:{text} !important;}}
[data-baseweb="select"] > div, [data-baseweb="select"] > div *, [data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] div[role="group"], [data-baseweb="popover"] [role="listbox"],
[role="listbox"] {{background-color:{panel} !important;color:{text} !important;}}
[data-testid="stSelectbox"] svg, [data-testid="stHeader"] svg {{fill:{text};}}
[data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] * {{color:{text} !important;}}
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


@st.cache_data(show_spinner="Preparing the voice", max_entries=50)
def neural_audio(text, voice, speed):
    async def collect():
        audio = b""
        async for part in edge_tts.Communicate(text, voice, rate=f"{speed:+d}%").stream():
            if part["type"] == "audio":
                audio += part["data"]
        return audio
    return asyncio.run(collect())


def read_aloud(text, lang, voice, speed, autoplay=False):
    """Neural voice first; the browser's own voice if that service fails."""
    clean = re.sub(r"https?://\S+|[*#|`_>]", " ", text)
    try:
        st.audio(neural_audio(clean, voice, speed), format="audio/mp3", autoplay=autoplay)
    except Exception:
        speak(text, lang, autoplay)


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
    if st.button("Clear chat", icon=":material/delete:", width="stretch"):
        chats[st.session_state.current].clear()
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
        voice = VOICES[language][st.selectbox("Voice", list(VOICES[language]))]
        speed = st.slider("Reading speed (%)", -30, 30, -5, step=5)
        show_src = st.toggle("Show sources", value=True)
        if st.button("Delete all chats", width="stretch"):
            chats[:] = [[]]
            st.session_state.current = 0
            st.rerun()
    choice = st.radio("State", ["Both", "Andhra Pradesh", "Telangana"])
    st.divider()
    st.caption("**Darbar** | Creator of PrajaSetu AI  \nB.Tech Graduate Engineer")

apply_theme(theme, {"Small": "0.9rem", "Medium": "1rem", "Large": "1.15rem"}[size])

left, right, map_col = st.columns([2, 5, 1.6], vertical_alignment="center")
if LOGO:
    left.image(LOGO, width="stretch")
right.title(NAME)
if (FOLDER / "map.svg").exists():
    map_col.image((FOLDER / "map.svg").read_text(), width="stretch")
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
            read_aloud(m["content"], m["lang"], voice, speed)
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
            listing = greeting_answer(query) or list_answer(query, states) if language == "English" and not files else None
            docs = [] if listing else rag.retrieve(store, query, states)
            prompt = rag.make_prompt(query, states, docs) + f"\nWrite the answer in {language}."
            parts = [{"type": "text", "text": prompt}]
            if files:
                parts[0]["text"] += "\nThe student also attached a file. Use it only for details about the student."
                parts += [{"type": "media", "mime_type": f.type,
                           "data": base64.b64encode(f.getvalue()).decode()} for f in files]
            if listing:
                st.markdown(listing)
                answer = listing
            else:
                answer = st.write_stream((llm | StrOutputParser()).stream([HumanMessage(content=parts)]))
        except Exception as e:
            st.error(f"Could not get an answer. Check the API key and quota, then ask again. ({e})")
        else:
            sources = [(d.metadata["source_file"], d.metadata["page"],
                        d.metadata["state"], d.page_content) for d in docs]
            if voice_reply:
                read_aloud(answer, LANGUAGES[language], voice, speed, autoplay=True)
            if show_src and sources:
                show_sources(sources)
            messages += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer, "sources": sources, "lang": LANGUAGES[language]}]
            st.session_state.redraw = True

# Rerun once so a new chat appears in the sidebar straight away.
if st.session_state.pop("redraw", False):
    st.rerun()