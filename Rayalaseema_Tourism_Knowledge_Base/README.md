# Rayalaseema Tourism Knowledge Base
One folder per district, one folder per place, one Markdown file per place.
Base facts come from your dataset; a few areas, prices and vehicle rules were added from web sources and are labelled.

## Load into FAISS
```python
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFDirectoryLoader
docs = DirectoryLoader("Rayalaseema_Tourism_Knowledge_Base", glob="**/*.md",
    loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}).load()
docs += PyPDFDirectoryLoader("Rayalaseema_Tourism_Knowledge_Base/00_Start_Here/Regional_Guides").load()
```
Use a multilingual embedding model (for example intfloat/multilingual-e5-base) for Telugu questions.
Tell the model to answer only from retrieved text, to repeat any "third party" or "estimate" label, and to say when information is unavailable.
