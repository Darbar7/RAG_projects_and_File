import os

import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

import rag

st.set_page_config(page_title="AP & TS Scholarship Assistant", page_icon="🎓")


def secret(name, default=""):
    if os.getenv(name):
        return os.getenv(name)
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


@st.cache_resource(show_spinner="Reading scholarship documents. The first run takes a few minutes.")
def get_store():
    return rag.build_store()


def show_sources(sources):
    if sources:
        with st.expander("Passages searched"):
            for name, page, state, text in sources:
                st.markdown(f"**{state}: {name}**, page {page}")
                st.caption(text)


st.title("AP & TS Scholarship Assistant")
st.write("Ask about scholarships and government schemes in Andhra Pradesh and Telangana.")

api_key = secret("GOOGLE_API_KEY")
if not api_key:
    st.error("Add GOOGLE_API_KEY in the app's Secrets, then reload.")
    st.stop()

store, chunks, errors = get_store()
if store is None:
    st.error("No documents found. Put your PDF, DOCX or DOC files in data/AP and data/TS.")
    st.stop()

messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    choice = st.radio("State", ["Both", "Andhra Pradesh", "Telangana"])
    if st.button("Clear chat"):
        messages.clear()
    st.caption(f"{len(chunks)} passages indexed")
    if errors:
        with st.expander("Files that could not be read"):
            st.write(errors)
    st.caption("Check the official portal before you apply.")

states = {"Both": ["AP", "TS"], "Andhra Pradesh": ["AP"], "Telangana": ["TS"]}[choice]

for m in messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))

question = st.chat_input("Example: What is the income limit for post-matric scholarship?")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            docs = rag.retrieve(store, question, states)
            llm = ChatGoogleGenerativeAI(
                model=secret("GEMINI_MODEL", "gemini-3.5-flash-lite"), google_api_key=api_key)
            answer = st.write_stream(
                (llm | StrOutputParser()).stream(rag.make_prompt(question, states, docs)))
        except Exception as e:
            st.error(f"Could not get an answer. Check the API key and quota, then ask again. ({e})")
        else:
            sources = [(d.metadata["source_file"], d.metadata["page"],
                        d.metadata["state"], d.page_content) for d in docs]
            show_sources(sources)
            messages += [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer, "sources": sources}]
