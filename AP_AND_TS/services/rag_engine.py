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
