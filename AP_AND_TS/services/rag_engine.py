import io

try:
    from gtts import gTTS
except Exception:
    gTTS = None


class RAGPipelineAdapter:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def query(self, question, *args, **kwargs):
        return {
            "answer": "RAG backend is not configured yet in services/rag_engine.py.",
            "sources": [],
        }

    def __call__(self, question, *args, **kwargs):
        return self.query(question, *args, **kwargs)


def transcribe_audio(*args, **kwargs):
    return ""


def synthesize_audio_bytes(text, language="English"):
    if not text or gTTS is None:
        return None
    lang_map = {"English": "en", "Hindi": "hi", "Telugu": "te"}
    lang = lang_map.get(language, "en")
    try:
        buf = io.BytesIO()
        gTTS(text=str(text)[:4500], lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


def synthesize_speech(text, language="English", *args, **kwargs):
    return synthesize_audio_bytes(text, language=language)
