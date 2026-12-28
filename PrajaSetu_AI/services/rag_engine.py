from __future__ import annotations

import io
import math
import os
import re
import zipfile
from xml.etree import ElementTree
from collections import Counter
from pathlib import Path
from typing import Any

import requests
import streamlit as st


def _secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default) or default)
    except Exception:
        return os.getenv(name, default)


class RAGPipelineAdapter:
    """Session-scoped PDF/TXT/MD RAG adapter with optional Gemini generation."""

    CHUNK_SIZE = 1200
    OVERLAP = 180
    MAX_CHUNKS = 20000

    STOPWORDS = frozenset(
        "a an and are am be by can do does for from get how i in is it me my of on or "
        "the to what when where which who whom whose why will with "
        "list show tell give about please all".split()
    )

    @staticmethod
    def stem(word: str) -> str:
        """So that eligible/eligibility and scholarship/scholarships match."""
        if word.isascii() and len(word) > 4:
            word = word.rstrip("s")
            return word[:6] if len(word) > 6 else word
        return word

    def __init__(self) -> None:
        self.gemini_key = _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY")
        self.model = _secret("GEMINI_MODEL", "gemini-2.5-flash")

    @staticmethod
    def split_text(text: str) -> list[str]:
        text = re.sub(r"\s+", " ", text).strip()
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + RAGPipelineAdapter.CHUNK_SIZE, len(text))
            if end < len(text):
                boundary = text.rfind(". ", start + int(RAGPipelineAdapter.CHUNK_SIZE * .6), end)
                if boundary > start:
                    end = boundary + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= len(text):
                break
            start = max(end - RAGPipelineAdapter.OVERLAP, start + 1)
        return chunks

    @staticmethod
    def extract(file: Any) -> list[tuple[str, str]]:
        raw = file.getvalue()
        extension = Path(file.name).suffix.lower()
        if extension == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            return [(page.extract_text() or "", str(i + 1)) for i, page in enumerate(reader.pages)]
        if extension in {".txt", ".md"}:
            return [(raw.decode("utf-8", errors="replace"), "N/A")]
        if extension == ".docx":
            w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                tree = ElementTree.fromstring(archive.read("word/document.xml"))
            lines = ("".join(t.text or "" for t in p.iter(w + "t")) for p in tree.iter(w + "p"))
            return [("\n".join(line for line in lines if line), "N/A")]
        raise ValueError("Supported formats: PDF, DOCX, TXT and MD.")

    def add_files(self, files: list[Any], selected_state: str) -> int:
        added = 0
        for file in files:
            name = file.name
            upper = name.upper()
            if "ANDHRA" in upper or re.search(r"(^|[_\-\s])AP([_\-\s.]|$)", upper):
                jurisdiction = "AP"
            elif "TELANGANA" in upper or re.search(r"(^|[_\-\s])TS([_\-\s.]|$)", upper):
                jurisdiction = "TS"
            else:
                jurisdiction = selected_state

            passages = []
            for page_text, page_no in self.extract(file):
                for chunk in self.split_text(page_text):
                    passages.append({
                        "text": chunk, "source": name, "page": page_no,
                        "state": jurisdiction,
                    })
            if len(st.session_state.chunks) + len(passages) > self.MAX_CHUNKS:
                raise ValueError("Session chunk limit reached. Upload fewer or smaller files.")
            if passages:
                st.session_state.chunks.extend(passages)
                st.session_state.docs.append({
                    "name": name, "state": jurisdiction, "chunks": len(passages)
                })
                added += 1
        return added

    @staticmethod
    def tokens(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9\u0900-\u097F\u0C00-\u0C7F]+", text.lower())

    def to_english(self, query: str) -> str:
        """The documents are searched by words, so translate Hindi/Telugu questions first."""
        if not self.gemini_key or not re.search(r"[\u0900-\u097F\u0C00-\u0C7F]", query):
            return query
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
                headers={"x-goog-api-key": self.gemini_key},
                json={"contents": [{"parts": [{"text":
                    "Translate this question into English. Reply with the translation only.\n" + query}]}]},
                timeout=30,
            )
            response.raise_for_status()
            return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as exc:
            st.warning(f"Could not translate the question for search ({type(exc).__name__}).")
            return query

    def retrieve(self, query: str, state_filter: str = "BOTH", top_k: int = 8) -> list[dict]:
        words = set(self.tokens(self.to_english(query)))
        terms = {self.stem(w) for w in (words - self.STOPWORDS) or words}
        if not terms:
            return []
        # BM25: rare words count more, and repeating one word stops adding much.
        counted = [(p, Counter(self.stem(t) for t in self.tokens(p["text"]))) for p in st.session_state.chunks]
        average = sum(sum(c.values()) for _, c in counted) / max(1, len(counted))
        found = {t: sum(1 for _, c in counted if t in c) for t in terms}
        weight = {t: math.log(1 + (len(counted) - n + .5) / (n + .5)) for t, n in found.items()}
        ranked = []
        for passage, counts in counted:
            if state_filter == "AP" and passage["state"] != "AP":
                continue
            if state_filter == "TS" and passage["state"] != "TS":
                continue
            if state_filter == "BOTH" and passage["state"] not in {"AP", "TS", "CENTRAL", "GENERAL"}:
                continue
            length = sum(counts.values())
            score = sum(weight[t] * counts[t] * 2.2 / (counts[t] + 1.2 * (.25 + .75 * length / max(1, average)))
                        for t in terms if t in counts)
            if score > 0:
                ranked.append({**passage, "score": score})
        ranked.sort(key=lambda item: item["score"], reverse=True)

        if state_filter == "BOTH":
            ap = [p for p in ranked if p["state"] == "AP"][:3]
            ts = [p for p in ranked if p["state"] == "TS"][:3]
            other = [p for p in ranked if p["state"] in {"CENTRAL", "GENERAL"}][:2]
            combined = ap + ts + other
            combined += [p for p in ranked if p not in combined][: max(0, top_k - len(combined))]
            combined.sort(key=lambda item: item["score"], reverse=True)
            return combined[:top_k] if combined else ranked[:top_k]
        return ranked[:top_k]

    def generate_answer(self, query: str, passages: list[dict], language: str) -> tuple[str, bool]:
        if not passages:
            return (
                {
                    "हिन्दी": "दस्तावेज़ों में संबंधित जानकारी नहीं मिली। प्रश्न को थोड़ा बदलकर पूछें।",
                    "తెలుగు": "పత్రాలలో సంబంధిత సమాచారం దొరకలేదు. ప్రశ్నను కొంచెం మార్చి అడగండి.",
                }.get(language, "I could not find relevant information in the indexed documents. "
                                "Upload official scheme guidelines or broaden your question."),
                False,
            )
        context = "\n\n".join(
            f"[Jurisdiction: {p['state']} | Source: {p['source']} | Page: {p['page']}]\n{p['text']}"
            for p in passages
        )
        language_rule = {
            "English": "Answer in clear English.",
            "हिन्दी": "उत्तर सरल हिंदी में दें।",
            "తెలుగు": "సమాధానాన్ని సరళమైన తెలుగులో ఇవ్వండి.",
            "Document language": "Answer in the language used by the source documents.",
        }.get(language, "Answer in clear English.")

        if not self.gemini_key:
            excerpts = "\n\n".join(
                f"**{p['state']} — {p['source']} (page {p['page']})**\n{p['text'][:850]}"
                for p in passages
            )
            return (
                "Gemini is not configured. This is a retrieved-source preview, not an AI-generated answer.\n\n"
                + excerpts,
                False,
            )

        prompt = f"""You are PrajaSetu AI, an informational assistant for Andhra Pradesh,
Telangana and relevant central-government citizen services.

Use ONLY the source context below. Never invent scheme names, eligibility, income limits,
deadlines, benefits, documents, application links or procedures. Clearly separate AP,
Telangana and Central Government rules. If the context does not contain enough evidence,
say exactly what is missing. Do not claim to be a government department. Include citations
using the source filename and page. Distinguish current facts from information whose date
is not shown. {language_rule}

Question: {query}

Retrieved source context:
{context}

Provide a clear answer with headings where useful:
1. What the scheme/service is
2. Eligibility and benefits (only if supported)
3. How to apply / documents (only if supported)
4. Important limitations and official verification reminder
5. Source citations
"""
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.gemini_key}"
        )
        try:
            response = requests.post(
                endpoint,
                json={
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.15, "maxOutputTokens": 4000},
                },
                timeout=60,
            )
            response.raise_for_status()
            answer = response.json()["candidates"][0]["content"]["parts"][0]["text"]
            return answer, True
        except Exception as exc:
            return (
                f"AI generation failed ({type(exc).__name__}). Here are the retrieved source excerpts instead:\n\n"
                + context[:6000],
                False,
            )


def transcribe_audio(audio_bytes: bytes, language: str) -> str | None:
    api_key = _secret("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY is missing from Streamlit Secrets.")
        return None
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": ("question.wav", audio_bytes, "audio/wav")},
            data={
                "model": "whisper-large-v3-turbo",
                "language": {"English": "en", "हिन्दी": "hi", "తెలుగు": "te"}.get(language, "en"),
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json().get("text", "").strip() or None
    except requests.RequestException as exc:
        status = getattr(exc.response, "status_code", None)
        st.error(f"Groq transcription failed: {status or type(exc).__name__}")
        return None


def synthesize_speech(text: str, language: str) -> bytes | None:
    try:
        from gtts import gTTS
        output = io.BytesIO()
        code = {"English": "en", "हिन्दी": "hi", "తెలుగు": "te"}.get(language, "en")
        gTTS(text=text[:4500], lang=code).write_to_fp(output)
        return output.getvalue()
    except Exception:
        return None
