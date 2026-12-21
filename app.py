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