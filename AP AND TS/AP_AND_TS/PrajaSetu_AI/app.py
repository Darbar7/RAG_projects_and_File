from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import streamlit as st

from services.auth_service import AuthService, AuthError
from services.branding import apply_branding, render_hero, render_page_heading
from services.library import load_library
from services.i18n import LANG, CHIP_QUERIES, GREETINGS, THANKS, REPLIES
from services.rag_engine import RAGPipelineAdapter, transcribe_audio, synthesize_speech

BASE_DIR = Path(__file__).parent
MARK = BASE_DIR / "assets" / "prajasetu_mark.png"
APP_NAME = "PrajaSetu AI"
CREATOR = "DARBAR N (AI Eng)"
PAGES = {"Home": "home", "Knowledge workspace": "workspace", "My account": "account", "About": "about"}
PAGE_ICONS = {"Home": ":material/chat_bubble:", "Knowledge workspace": ":material/folder_open:",
              "My account": ":material/person:", "About": ":material/info:"}
STATES = {"Both AP & Telangana": "BOTH", "Andhra Pradesh (AP)": "AP",
          "Telangana (TS)": "TS", "All uploaded documents": "ALL"}
MAX_BYTES = 15 * 1024 * 1024

st.set_page_config(page_title=APP_NAME, page_icon=str(MARK), layout="centered",
                   initial_sidebar_state="auto")


def tr(key: str):
    lang = st.session_state.get("language", "English")
    return LANG.get(lang, LANG["English"]).get(key, LANG["English"].get(key, key))


def init_state() -> None:
    defaults = {
        "language": "English", "docs": [], "chunks": [], "query_count": 0,
        "messages": [], "history": [], "pending_query": None,
        "auth_user": None, "auth_pending": None,
        "response_language": "Selected interface language",
        "mic_round": 0, "page": "Home", "state_filter": "Both AP & Telangana",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "library_loaded" not in st.session_state:
        docs, chunks = load_library()
        st.session_state.docs, st.session_state.chunks = list(docs), list(chunks)
        st.session_state.library_loaded = True


def go(page: str) -> None:
    st.session_state.page = page


def new_chat() -> None:
    st.session_state.messages = []
    st.session_state.page = "Home"


def queue_query(text: str) -> None:
    st.session_state.pending_query = text


def render_sidebar() -> None:
    with st.sidebar:
        st.image(str(MARK), width=110)
        st.markdown("### PrajaSetu **:orange[AI]**")
        st.button(tr("new"), icon=":material/add:", type="primary",
                  use_container_width=True, on_click=new_chat)
        for page, key in PAGES.items():
            active = st.session_state.page == page
            st.button(tr(key), icon=PAGE_ICONS[page], key=f"nav_{key}{'_active' if active else ''}",
                      use_container_width=True, on_click=go, args=(page,))

        questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
        if questions:
            st.caption(tr("recent"))
            for question in questions[-6:][::-1]:
                st.caption("· " + question[:48].replace("\n", " "))

        st.divider()
        st.selectbox(tr("language"), ["English", "हिन्दी", "తెలుగు"], key="language")
        st.caption("Light / Dark: ⋮ menu → Settings → Theme")
        st.caption(f"{len(st.session_state.docs)} documents · Created by {CREATOR}")


def index_files(files, jurisdiction: str) -> None:
    if any(f.size > MAX_BYTES for f in files):
        st.error("Each file must be smaller than 15 MB.")
        return
    try:
        count = RAGPipelineAdapter().add_files(files, jurisdiction)
    except Exception as exc:
        st.error(f"Document processing failed: {exc}")
        return
    if count:
        st.toast(f"Indexed {count} document(s).", icon="📄")
    else:
        st.warning("No readable text found. Scanned PDFs need OCR before upload.")


def state_for(query: str) -> str:
    """With "Both" selected, a state named in the question narrows the search."""
    chosen = STATES[st.session_state.state_filter]
    if chosen != "BOTH":
        return chosen
    text = query.lower()
    ap = bool(re.search(r"\bap\b|andhra|ఆంధ్ర|आंध्र", text))
    ts = bool(re.search(r"\b(ts|tg)\b|telangana|తెలంగాణ|तेलंगाना", text))
    if ap != ts:
        state = "AP" if ap else "TS"
        if any(c["state"] == state for c in st.session_state.chunks):
            return state
    return chosen


def localize(message: dict) -> None:
    """Rewrite an assistant message in the currently selected language."""
    if message["role"] != "assistant":
        return
    lang = st.session_state.language
    kind = message.get("kind")
    if kind in ("greet", "thanks"):
        message["content"] = REPLIES[lang][kind]
        return
    if kind == "no_docs":
        message["content"] = tr("no_docs")
        return
    target = (lang if st.session_state.response_language == "Selected interface language"
              else "Document language")
    versions = message.setdefault("versions", {})
    if target not in versions:  # generate once per language, then reuse
        with st.spinner(tr("thinking")):
            versions[target] = RAGPipelineAdapter().generate_answer(
                message["question"], message["sources"], target)
    message["content"], message["grounded"] = versions[target]


def answer_query(query: str) -> None:
    """Retrieve, generate and append one question/answer pair to the chat."""
    st.session_state.messages.append({"role": "user", "content": query})
    words = " ".join(query.lower().strip(" .!?,").split())
    if words in GREETINGS or words in THANKS:
        kind = "greet" if words in GREETINGS else "thanks"
        st.session_state.messages.append({"role": "assistant", "content": REPLIES[st.session_state.language][kind],
                                          "sources": [], "grounded": None, "question": query, "kind": kind})
        return
    st.session_state.query_count += 1
    if not st.session_state.chunks:
        st.session_state.messages.append({"role": "assistant", "content": tr("no_docs"),
                                          "sources": [], "grounded": None, "question": query, "kind": "no_docs"})
        return
    with st.spinner(tr("thinking")):
        engine = RAGPipelineAdapter()
        sources = engine.retrieve(query, state_filter=state_for(query))
        language = (st.session_state.language
                    if st.session_state.response_language == "Selected interface language"
                    else "Document language")
        answer, grounded = engine.generate_answer(query, sources, language)
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources,
                                      "grounded": grounded, "question": query,
                                      "versions": {language: (answer, grounded)}, "autoplay": True})
    if st.session_state.auth_user:
        st.session_state.history.insert(0, {"time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                                            "question": query, "answer": answer[:2500]})
        st.session_state.history = st.session_state.history[:40]


def handle_submission(value) -> None:
    """Turn a composer submission (text, voice and/or files) into an indexed upload and a question."""
    if value.files:
        code = STATES[st.session_state.state_filter]
        index_files(value.files, code if code in {"AP", "TS"} else "GENERAL")
    query = (value.text or "").strip()
    if query:
        answer_query(query)


def voice_input() -> None:
    """Answer as soon as a recording stops, in the selected language."""
    label = {"English": "🎙️ Ask by voice", "हिन्दी": "🎙️ बोलकर पूछें",
             "తెలుగు": "🎙️ మాట్లాడి అడగండి"}[st.session_state.language]
    audio = st.audio_input(label, key=f"mic_{st.session_state.mic_round}")
    if audio is None:
        return
    st.session_state.mic_round += 1  # fresh recorder, so a clip is handled only once
    with st.spinner("Transcribing your voice…"):
        text = transcribe_audio(audio.getvalue(), st.session_state.language)
    if not text:
        st.toast("Voice could not be transcribed. Check GROQ_API_KEY, or type the question.", icon="🎙️")
        return
    answer_query(text)
    st.rerun()


def render_message(index: int, message: dict) -> None:
    if message["role"] == "user":
        with st.chat_message("user", avatar=":material/person:"):
            st.text(message["content"])
        return
    with st.chat_message("assistant", avatar=str(MARK)):
        if message["grounded"] is False and message["sources"]:
            st.caption("⚠️ Source preview mode. Verify details with the official department.")
        elif message["grounded"]:
            st.caption("✅ Answer generated from your documents.")
        st.markdown(message["content"])
        if message.pop("autoplay", False):
            speech = synthesize_speech(re.sub(r"[*#_`>|]", "", message["content"]), st.session_state.language)
            if speech:
                st.audio(speech, format="audio/mpeg", autoplay=True)
        if not message["sources"]:
            return
        with st.expander("📚 " + tr("sources")):
            for number, source in enumerate(message["sources"], start=1):
                st.markdown(f"**{number}. {source['state']} · {source['source']} · page {source['page']}**")
                st.caption(source["text"][:1400])
        export = (f"# PrajaSetu AI\n\n**Question:** {message['question']}\n\n{message['content']}\n\n## Sources\n"
                  + "\n".join(f"- {s['state']}: {s['source']}, page {s['page']}" for s in message["sources"]))
        left, right = st.columns(2)
        left.download_button("Download", export, "prajasetu_answer.md", "text/markdown",
                             icon=":material/download:", key=f"dl_{index}", use_container_width=True)
        if right.button(tr("read"), icon=":material/volume_up:", key=f"tts_{index}", use_container_width=True):
            speech = synthesize_speech(message["content"], st.session_state.language)
            if speech:
                st.audio(speech, format="audio/mpeg", autoplay=True)
            else:
                st.info("Speech output requires gTTS and internet access.")


def composer():
    return st.chat_input(tr("ask_short"), key="composer", accept_file="multiple",
                         file_type=["pdf", "docx", "txt", "md"], accept_audio=False)


def render_filters() -> None:
    left, right = st.columns(2)
    # Assigning the value back keeps it when the widget is not on screen (other pages).
    with left:
        st.session_state.state_filter = st.selectbox(
            "Jurisdiction", list(STATES), label_visibility="collapsed",
            index=list(STATES).index(st.session_state.state_filter))
    with right:
        options = ["Selected interface language", "Document language"]
        st.session_state.response_language = st.selectbox(
            "Answer language", options, label_visibility="collapsed",
            index=options.index(st.session_state.response_language))


def render_home() -> None:
    queued, st.session_state.pending_query = st.session_state.pending_query, None

    if not st.session_state.messages and not queued:
        render_hero(MARK, tr("greet"), tr("welcome_sub"))
        with st.container(key="hero_composer"):
            value = composer()
        voice_input()
        render_filters()
        with st.container(key="chips", horizontal=True, horizontal_alignment="center"):
            for number, (label, query) in enumerate(zip(tr("chips"), CHIP_QUERIES)):
                st.button(label, key=f"chip_{number}", on_click=queue_query, args=(query,))
        st.markdown(
            "<p class='ps-note'>Independent information service, not an official government portal. "
            "Verify eligibility and dates on official websites. Do not share Aadhaar, bank, password "
            "or medical details.</p>", unsafe_allow_html=True)
        if value:
            # Store and rerun so the hero is replaced by the conversation.
            handle_submission(value)
            if st.session_state.messages:
                st.rerun()
        return

    render_filters()
    value = composer()  # at top level this stays pinned to the bottom of the page
    for index, message in enumerate(st.session_state.messages):
        localize(message)
        render_message(index, message)
    before = len(st.session_state.messages)
    if queued:
        answer_query(queued)
    if value:
        handle_submission(value)
    for index in range(before, len(st.session_state.messages)):
        render_message(index, st.session_state.messages[index])
    voice_input()


def render_workspace() -> None:
    render_page_heading("Knowledge library", "Official documents power reliable answers",
                        "Upload government orders, scheme guidelines, FAQs and application instructions.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Documents", len(st.session_state.docs))
    k2.metric("Searchable chunks", len(st.session_state.chunks))
    k3.metric("Questions", st.session_state.query_count)
    with st.container(border=True):
        selected = st.selectbox("Document jurisdiction", ["Andhra Pradesh (AP)", "Telangana (TS)", "Central Government", "General / Unknown"])
        uploaded = st.file_uploader("Choose PDF, Word, TXT or Markdown files", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
        if st.button("Process and index documents", type="primary", disabled=not uploaded):
            index_files(uploaded, {"Andhra Pradesh (AP)": "AP", "Telangana (TS)": "TS",
                                   "Central Government": "CENTRAL", "General / Unknown": "GENERAL"}[selected])
    if RAGPipelineAdapter().gemini_key:
        st.success("Gemini API key detected.")
    else:
        st.warning("Offline retrieval mode: configure GEMINI_API_KEY to generate AI answers.")


def render_account() -> None:
    render_page_heading("Citizen account", "Your PrajaSetu space",
                        "Sign in to keep a session history, or continue as a guest.")
    auth = AuthService()
    current_user = st.session_state.auth_user
    if current_user:
        st.success(f"Signed in as {current_user.get('name') or current_user.get('identifier')}")
        with st.form("profile_form"):
            new_name = st.text_input("Display name", value=current_user.get("name", ""))
            new_phone = st.text_input("Mobile number", value=current_user.get("phone", ""))
            save_profile = st.form_submit_button("Update profile")
        if save_profile:
            st.session_state.auth_user["name"] = new_name
            st.session_state.auth_user["phone"] = new_phone
            st.success("Profile updated for this session.")
        st.markdown("### " + tr("history"))
        if st.session_state.history:
            for item in st.session_state.history:
                with st.expander(f"{item['time']} · {item['question'][:90]}"):
                    st.write(item["answer"])
        else:
            st.caption("No questions saved in this session.")
        if st.button(tr("logout")):
            st.session_state.auth_user = None
            st.session_state.history = []
            st.rerun()
    elif not auth.channels():
        st.info("Sign-in is coming soon. You can use chat, voice and document upload without an account.")
    else:
        mode = st.radio("Account action", ["Create account", "Sign in", "Forgot password"], horizontal=True)
        with st.form("auth_form"):
            name = st.text_input("Full name") if mode == "Create account" else ""
            identifier_type = st.radio("Verification channel", auth.channels(), horizontal=True)
            identifier = st.text_input("Email address" if identifier_type == "Email" else "Mobile number")
            password = st.text_input("Password", type="password")
            confirm = st.text_input("Confirm password", type="password") if mode == "Create account" else ""
            submit_auth = st.form_submit_button("Continue")
        if submit_auth:
            try:
                if mode == "Create account":
                    if len(password) < 10:
                        raise AuthError("Use a password with at least 10 characters.")
                    if password != confirm:
                        raise AuthError("Passwords do not match.")
                    auth.register(identifier, identifier_type.lower(), password, name)
                    st.session_state.auth_pending = {"identifier": identifier, "channel": identifier_type.lower(), "purpose": "signup"}
                    st.success("Account created. A verification code has been initiated.")
                elif mode == "Sign in":
                    auth.start_login(identifier, identifier_type.lower(), password)
                    st.session_state.auth_pending = {"identifier": identifier, "channel": identifier_type.lower(), "purpose": "login"}
                    st.success("Password accepted. A verification code has been initiated.")
                else:
                    auth.start_password_reset(identifier, identifier_type.lower())
                    st.session_state.auth_pending = {"identifier": identifier, "channel": identifier_type.lower(), "purpose": "reset"}
                    st.success("If the account exists, a reset code has been initiated.")
            except AuthError as exc:
                st.error(str(exc))
        pending = st.session_state.auth_pending
        if pending:
            st.markdown("#### Verify your one-time password")
            st.caption(f"Verification channel: {pending['channel']} · {pending['identifier']} · expires in 5 minutes.")
            with st.form("otp_form"):
                code = st.text_input(tr("otp"), max_chars=6)
                new_password = st.text_input("New password", type="password") if pending["purpose"] == "reset" else ""
                verify = st.form_submit_button(tr("verify_otp"))
            if verify:
                try:
                    if pending["purpose"] == "reset":
                        if len(new_password) < 10:
                            raise AuthError("New password must contain at least 10 characters.")
                        auth.complete_password_reset(pending["identifier"], code, new_password)
                        st.session_state.auth_pending = None
                        st.success("Password reset completed. Please sign in.")
                    else:
                        user = auth.verify_otp(pending["identifier"], code)
                        st.session_state.auth_user = user
                        st.session_state.auth_pending = None
                        st.success(f"Welcome to PrajaSetu AI, {user.get('name') or 'citizen'}!")
                        st.balloons()
                        st.rerun()
                except AuthError as exc:
                    st.error(str(exc))


def render_about() -> None:
    render_page_heading("About the platform", "One bridge to public information",
                        "Schemes, scholarships, welfare benefits and citizen services of Andhra Pradesh and Telangana.")
    a1, a2 = st.columns(2)
    with a1:
        st.markdown("### What you can explore")
        st.write("Scholarships and education support · farmer schemes · women and child welfare · pensions and healthcare · jobs and skills · certificates and citizen services.")
        st.markdown("### How answers are prepared")
        st.code("Official documents → Text extraction → Chunking → State tagging → Retrieval → Optional LLM → Answer + citations", language="text")
    with a2:
        st.markdown("### Responsible use")
        st.write("Answers depend on the uploaded documents and may be incomplete or outdated. Check current rules, deadlines and application links with the responsible department. PrajaSetu AI is not an official government portal.")
        st.markdown("### Technology")
        st.write("Python · Streamlit · pypdf · Gemini API adapter · Supabase REST adapter · Groq Whisper adapter · gTTS")
    st.markdown("### Official government portals")
    p1, p2, p3 = st.columns(3)
    p1.link_button("Andhra Pradesh Government ↗", "https://www.ap.gov.in/", use_container_width=True)
    p2.link_button("Telangana Government ↗", "https://www.telangana.gov.in/", use_container_width=True)
    p3.link_button("National Portal of India ↗", "https://www.india.gov.in/", use_container_width=True)
    st.markdown(f"**Created by {CREATOR}**")
    st.caption("Independent citizen information project · Not affiliated with any government department.")


init_state()
# Keep the language choice when the sidebar is redrawn.
st.session_state.language = st.session_state.language
apply_branding()
render_sidebar()
{"Home": render_home, "Knowledge workspace": render_workspace,
 "My account": render_account, "About": render_about}[st.session_state.page]()