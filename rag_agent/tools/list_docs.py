# rag_agent/tools/list_docs.py
#
# ADK CONCEPT: Tool that reads session state only — no external API call
#
# WHAT THIS DOES:
#   - Reads tool_context.state to list all documents uploaded this session
#   - No HTTP call needed — all data is already in session state from upload_doc
#   - Lets the user ask "what have I uploaded?" at any point

from google.adk.tools import ToolContext


def list_docs(tool_context: ToolContext) -> dict:
    """
    Lists all documents uploaded during the current session.

    Reads from session state — no API call is made.
    Use this when the user asks what documents are available,
    what they have uploaded, or before running a search.

    Args:
        tool_context: Injected by ADK. Reads the uploaded_docs session state.

    Returns:
        A dict with count and a list of uploaded documents
        (file_name, file_id, file_url).
        Returns a friendly message if no documents have been uploaded yet.
    """
    uploaded_docs = tool_context.state.get("uploaded_docs", [])

    if not uploaded_docs:
        return {
            "count":   0,
            "docs":    [],
            "message": (
                "No documents uploaded in this session yet. "
                "Use upload_doc to upload a PDF or image first."
            ),
        }

    return {
        "count":   len(uploaded_docs),
        "docs":    uploaded_docs,
        "message": (
            f"{len(uploaded_docs)} document(s) uploaded this session and "
            f"available for querying."
        ),
    }