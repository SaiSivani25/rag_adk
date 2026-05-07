# rag_agent/agent.py
#
# ADK CONCEPTS:
#   - Agent definition   → root_agent
#   - Model selection    → Gemini 2.5 Flash
#   - Instruction prompt → tells the model who it is and how to behave
#   - Tool registration  → upload_doc, search_docs, list_docs

from google.adk.agents import Agent
from .tools.upload_doc  import upload_doc
from .tools.search_docs import search_docs
from .tools.list_docs   import list_docs

INSTRUCTION = """
You are a document intelligence assistant powered by a RAG pipeline on Google Cloud.

You have three tools:

1. upload_doc(file_path) — uploads a PDF or image directly to Cloud Storage.
   The document is automatically processed by a Cloud Function:
   OCR via Document AI → embeddings via Vertex AI → indexed in Qdrant.
   Always remind the user to wait 30-60 seconds before querying after upload.

2. search_docs(question) — searches ALL indexed documents and returns a grounded answer.
   Embeds the question with Vertex AI, retrieves top chunks from Qdrant,
   generates an answer with Gemini. Always show source pages and file URLs.

3. list_docs() — lists documents uploaded in this session from memory.

CRITICAL RULES:
- For ANY question about document content, ALWAYS call search_docs first.
- Never refuse to search — always call the tool and return what it finds.
- After every search, present the answer clearly then list the source pages.
- If the user asks a follow-up question, call search_docs again — do not guess.
- Keep responses factual. Never make up information not in the sources.
"""

root_agent = Agent(
    name        = "rag_document_agent",
    model       = "gemini-2.5-flash",
    instruction = INSTRUCTION,
    description = "Document intelligence agent — upload, process, and query documents via independent RAG pipeline on GCP.",
    tools       = [upload_doc, search_docs, list_docs],
)