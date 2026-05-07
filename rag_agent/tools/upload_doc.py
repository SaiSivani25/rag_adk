# rag_agent/tools/upload_doc.py
import os

from google.adk.tools import ToolContext
from google.cloud import storage

GCS_BUCKET = "rag-adk-docs"
PROJECT_ID = "rag-adk-495601"

_storage_client = storage.Client(project=PROJECT_ID)


def upload_doc(file_path: str, tool_context: ToolContext) -> dict:
    """
    Uploads a document (PDF or image) directly to Google Cloud Storage.

    The document is automatically processed by a Cloud Function which
    runs OCR via Document AI, generates Vertex AI embeddings, and
    indexes everything in Qdrant. Processing takes 30-60 seconds.

    Always remind the user to wait 30-60 seconds before querying.

    Args:
        file_path: Full local path to the document e.g. C:/Users/shivani/report.pdf
                   Supported formats: PDF, JPG, PNG.
        tool_context: Injected by ADK. Stores file info in session state.

    Returns:
        A dict with file_name, gcs_uri, file_url, and a status message.
        On failure, returns a dict with an error key.
    """
    try:
        file_name = os.path.basename(file_path.replace("\\", "/"))

        supported = (".pdf", ".jpg", ".jpeg", ".png")
        if not file_name.lower().endswith(supported):
            return {
                "error": f"Unsupported file type: '{file_name}'. Please upload a PDF, JPG, or PNG."
            }

        bucket = _storage_client.bucket(GCS_BUCKET)
        blob = bucket.blob(file_name)
        blob.upload_from_filename(file_path)

        gcs_uri = f"gs://{GCS_BUCKET}/{file_name}"
        file_url = f"https://storage.googleapis.com/{GCS_BUCKET}/{file_name}"

        uploaded_docs = tool_context.state.get("uploaded_docs", [])
        uploaded_docs.append(
            {"file_name": file_name, "gcs_uri": gcs_uri, "file_url": file_url}
        )
        tool_context.state["uploaded_docs"] = uploaded_docs

        return {
            "status": "uploaded",
            "file_name": file_name,
            "gcs_uri": gcs_uri,
            "file_url": file_url,
            "message": f"'{file_name}' uploaded to Cloud Storage successfully. The Cloud Function is now processing it — OCR, embedding, and indexing takes 30-60 seconds. Query after that.",
        }

    except FileNotFoundError:
        return {
            "error": f"File not found: '{file_path}'. Check the full path and try again."
        }
    except Exception as e:
        return {"error": f"Upload failed: {str(e)}"}
