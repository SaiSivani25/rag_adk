# rag_agent/tools/search_docs.py
import vertexai
from google.adk.tools import ToolContext
from qdrant_client import QdrantClient
from vertexai.generative_models import GenerativeModel
from vertexai.language_models import TextEmbeddingModel

PROJECT_ID = "rag-adk-495601"
LOCATION = "us-central1"
QDRANT_URL = (
    "https://4f141c02-cfe9-4105-bda2-bcfeb4b17fdd.us-east4-0.gcp.cloud.qdrant.io"
)
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6OTFhMWFjZGMtZWFiMi00NDdmLWE1OGYtZWFkOGZmMTQzNTY1In0.DH6Y3_4afowp10iWyIoUXkBSqsWhXjA-NyyczByCa1c"
COLLECTION = "rag_adk_collection"
TOP_K = 5

vertexai.init(project=PROJECT_ID, location=LOCATION)
_embed_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
_llm = GenerativeModel("gemini-2.5-flash")
_qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def search_docs(question: str, tool_context: ToolContext) -> dict:
    """
    Searches all indexed documents using a natural language question.

    Embeds the question using Vertex AI text-embedding-004, searches
    Qdrant for the most relevant document chunks, then uses Gemini 2.5
    Flash to generate a grounded answer from those chunks.

    Works immediately — searches all documents already indexed.
    Always present the source page numbers and file URLs after the answer.

    Args:
        question: Natural language question e.g. "What are the key findings?"
        tool_context: Injected by ADK.

    Returns:
        A dict with question, answer, source_pages, and a message.
        On failure, returns a dict with an error key.
    """
    try:
        # Step 1 — embed the question
        embedding = _embed_model.get_embeddings([question])[0].values

        # Step 2 — search Qdrant
        results = _qdrant.search(
            collection_name=COLLECTION,
            query_vector=embedding,
            limit=TOP_K,
            with_payload=True,
        )

        if not results:
            return {
                "answer": "No relevant documents found in the knowledge base.",
                "source_pages": [],
                "message": "Qdrant returned no results. Upload a document first and wait 30-60 seconds.",
            }

        # Step 3 — build context from top chunks
        context_parts = []
        source_pages = []
        for r in results:
            payload = r.payload
            context_parts.append(
                f"[Page {payload['page_number']} of {payload['file_name']}]\n{payload['text']}"
            )
            source_pages.append(
                {
                    "page_number": payload["page_number"],
                    "file_url": payload["file_url"],
                    "file_name": payload["file_name"],
                    "relevance_score": round(r.score, 4),
                }
            )

        context = "\n\n---\n\n".join(context_parts)

        # Step 4 — generate grounded answer with Gemini
        prompt = f"""You are a document assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say so clearly. Do not make up information.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

        response = _llm.generate_content(prompt)
        answer = response.text.strip()

        return {
            "question": question,
            "answer": answer,
            "source_pages": source_pages,
            "message": f"Answer generated from {len(source_pages)} source page(s).",
        }

    except Exception as e:
        return {"error": f"Search failed: {str(e)}"}
