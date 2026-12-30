"""Same RAG pipeline as the notebook: load, clean, chunk, hybrid Qdrant, Gemini."""
import re
import subprocess
from pathlib import Path

from docx import Document as DocxDocument
from fastembed import TextEmbedding
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client.models import FieldCondition, Filter, MatchValue

DATA = Path(__file__).parent / "data"

PROMPT = """You are an AP and Telangana Scholarships and Government Schemes
Assistance Chatbot.

Answer the user's question using ONLY the provided context.

Rules:
1. Do not use outside information.
2. Do not invent scholarship rules or eligibility criteria.
3. Clearly distinguish Andhra Pradesh (AP) and Telangana (TS).
4. Never mix the eligibility conditions of the two states.
5. Mention scholarship names, eligibility, income limits, categories,
   benefits, documents and application processes whenever available.
6. Mention the source filename and page number.
7. If information for a requested state is missing, clearly mention it.
8. A short or broad request such as "schemes", "AP schemes" or "scholarships" is on
   topic, even with spelling mistakes. Never refuse it. List the schemes or scholarships
   named in the context, grouped by state, with one line on each, then ask which one the
   person wants to know more about. Say that this is not the complete list.
   If the question is about something else, or the context does not answer it, do not
   answer from general knowledge. Reply warmly in your own short words, in the answer
   language, along these lines: "I don't have information on that yet. I can help you with
   AP and Telangana scholarships and schemes, such as eligibility, income limits, required
   documents and how to apply. What would you like to know?"
   Exceptions: answer a greeting with a short greeting and an offer to help. If asked who
   created you, say: "PrajaSetu AI was created by Darbar, a B.Tech Graduate Engineer."
9. Use simple, friendly language. Never mention "the context" or "the provided text".
10. Mention the academic year when available.

State(s) to answer for: {states}

Context:
{context}

Question:
{question}

Answer:"""


class DenseEmbeddings(Embeddings):
    """MiniLM through FastEmbed, without the langchain-community wrapper."""

    def __init__(self):
        self.model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model.embed(texts, batch_size=16)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def detect_state(path):
    for part in (p.upper().strip() for p in path.relative_to(DATA).parts[:-1]):
        if part == "AP" or part.startswith("AP_") or "ANDHRA PRADESH" in part:
            return "AP"
        if part == "TS" or part.startswith("TS_") or "TELANGANA" in part:
            return "TS"
    return "UNKNOWN"


def read_file(path):
    """Return (page, text) pairs for one file."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return [(i, p.extract_text() or "") for i, p in enumerate(PdfReader(str(path)).pages, 1)]
    if ext == ".docx":
        doc = DocxDocument(str(path))
        lines = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                line = " | ".join(c.text.strip() for c in row.cells)
                if line.strip(" |"):
                    lines.append(line)
        return [("N/A", "\n".join(lines))]
    if ext == ".doc":
        result = subprocess.run(["antiword", str(path)], capture_output=True, text=True, check=True)
        return [("N/A", result.stdout)]
    return []


def clean(text):
    text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def load_chunks():
    docs, errors = [], []
    for path in sorted(DATA.rglob("*")):
        if not path.is_file():
            continue
        try:
            for page, text in read_file(path):
                if clean(text):
                    docs.append(Document(page_content=clean(text), metadata={
                        "source_file": path.name, "state": detect_state(path), "page": page}))
        except Exception as e:
            errors.append(f"{path.name}: {e}")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", ". ", " ", ""])
    return splitter.split_documents(docs), errors


def build_store():
    chunks, errors = load_chunks()
    if not chunks:
        return None, chunks, errors
    store = QdrantVectorStore.from_documents(
        chunks,
        embedding=DenseEmbeddings(),
        sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
        retrieval_mode=RetrievalMode.HYBRID,
        location=":memory:",
        collection_name="ap_ts_hybrid",
    )
    return store, chunks, errors


BROAD = re.compile(r"s(c|ec|hc)[a-z]{0,3}m|schol|yojana|welfare", re.I)


def retrieve(store, question, states):
    k = 5
    # A few words like "ap schemes" match poorly, so search with fuller wording.
    if len(question.split()) <= 5 and BROAD.search(question):
        k = 12
        question += ". Names of government welfare schemes and scholarships, benefits and eligibility"
    docs = []
    for state in states:
        only = Filter(must=[FieldCondition(key="metadata.state", match=MatchValue(value=state))])
        docs += store.similarity_search(question, k=k, filter=only)
    return docs


def make_prompt(question, states, docs):
    context = "\n\n---\n\n".join(
        f"State: {d.metadata['state']}\nSource: {d.metadata['source_file']}\n"
        f"Page: {d.metadata['page']}\n\nContent:\n{d.page_content}" for d in docs)
    return PROMPT.format(states=", ".join(states), context=context, question=question)