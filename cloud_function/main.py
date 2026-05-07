# cloud_function/main.py
#
# Cloud Function triggered when a file is uploaded to gs://rag-adk-docs
# Pipeline: GCS upload → Document AI OCR → Vertex AI embed → Qdrant insert
#
# DEPLOY COMMAND (run from cloud_function/ directory):
#   gcloud functions deploy rag-adk-processor \
#     --gen2 \
#     --runtime=python311 \
#     --region=us-central1 \
#     --source=. \
#     --entry-point=process_document \
#     --trigger-event-filters="type=google.cloud.storage.object.v1.finalized" \
#     --trigger-event-filters="bucket=rag-adk-docs" \
#     --set-env-vars="PROJECT_ID=rag-adk-495601,PROCESSOR_ID=9202b556f9c6763f,COLLECTION_NAME=rag_adk_collection,QDRANT_URL=https://4f141c02-cfe9-4105-bda2-bcfeb4b17fdd.us-east4-0.gcp.cloud.qdrant.io,QDRANT_API_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6OTFhMWFjZGMtZWFiMi00NDdmLWE1OGYtZWFkOGZmMTQzNTY1In0.DH6Y3_4afowp10iWyIoUXkBSqsWhXjA-NyyczByCa1c" \
#     --memory=1Gi \
#     --timeout=300s \
#     --project=rag-adk-495601

import os
import uuid
import functions_framework
from google.cloud import documentai, storage
import vertexai
from vertexai.language_models import TextEmbeddingModel
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

PROJECT_ID     = os.environ["PROJECT_ID"]
PROCESSOR_ID   = os.environ["PROCESSOR_ID"]
QDRANT_URL     = os.environ["QDRANT_URL"]
QDRANT_API_KEY = os.environ["QDRANT_API_KEY"]
COLLECTION     = os.environ.get("COLLECTION_NAME", "rag_adk_collection")
LOCATION       = "us-central1"
DOC_AI_LOC     = "us"
EMBED_MODEL    = "text-embedding-004"
VECTOR_DIM     = 768

storage_client = storage.Client()
docai_client   = documentai.DocumentProcessorServiceClient(
    client_options={"api_endpoint": f"{DOC_AI_LOC}-documentai.googleapis.com"}
)
qdrant_client  = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

vertexai.init(project=PROJECT_ID, location=LOCATION)
embed_model = TextEmbeddingModel.from_pretrained(EMBED_MODEL)


def _ensure_collection():
    existing = [c.name for c in qdrant_client.get_collections().collections]
    if COLLECTION not in existing:
        qdrant_client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"Created Qdrant collection: {COLLECTION}")


def _run_ocr(bucket_name: str, file_name: str, file_url: str) -> list[dict]:
    processor_name = (
        f"projects/{PROJECT_ID}/locations/{DOC_AI_LOC}"
        f"/processors/{PROCESSOR_ID}"
    )
    blob    = storage_client.bucket(bucket_name).blob(file_name)
    content = blob.download_as_bytes()

    mime_type = "application/pdf"
    if file_name.lower().endswith((".jpg", ".jpeg")):
        mime_type = "image/jpeg"
    elif file_name.lower().endswith(".png"):
        mime_type = "image/png"

    raw_doc = documentai.RawDocument(content=content, mime_type=mime_type)
    request = documentai.ProcessRequest(name=processor_name, raw_document=raw_doc)
    result  = docai_client.process_document(request=request)
    document = result.document

    pages = []
    for i, page in enumerate(document.pages):
        page_text = ""
        for segment in page.paragraphs:
            for ref in segment.layout.text_anchor.text_segments:
                start = int(ref.start_index) if ref.start_index else 0
                end   = int(ref.end_index)
                page_text += document.text[start:end] + " "
        if page_text.strip():
            pages.append({
                "page_number": i + 1,
                "text":        page_text.strip(),
                "file_url":    file_url,
                "file_name":   file_name,
            })
    return pages


def _embed_texts(texts: list[str]) -> list[list[float]]:
    embeddings = embed_model.get_embeddings(texts)
    return [e.values for e in embeddings]


def _insert_into_qdrant(pages: list[dict], embeddings: list[list[float]]):
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={
                "page_number": page["page_number"],
                "text":        page["text"],
                "file_url":    page["file_url"],
                "file_name":   page["file_name"],
            },
        )
        for page, embedding in zip(pages, embeddings)
    ]
    qdrant_client.upsert(collection_name=COLLECTION, points=points)
    print(f"Inserted {len(points)} pages into '{COLLECTION}'")


@functions_framework.cloud_event
def process_document(cloud_event):
    data        = cloud_event.data
    bucket_name = data["bucket"]
    file_name   = data["name"]

    print(f"Processing: gs://{bucket_name}/{file_name}")

    supported = (".pdf", ".jpg", ".jpeg", ".png")
    if not file_name.lower().endswith(supported):
        print(f"Skipping unsupported file type: {file_name}")
        return

    file_url = f"https://storage.googleapis.com/{bucket_name}/{file_name}"

    _ensure_collection()

    print("Running OCR...")
    pages = _run_ocr(bucket_name, file_name, file_url)
    if not pages:
        print("No text extracted.")
        return
    print(f"Extracted {len(pages)} pages")

    print("Embedding...")
    all_embeddings = []
    for i in range(0, len(pages), 5):
        batch = pages[i:i + 5]
        all_embeddings.extend(_embed_texts([p["text"] for p in batch]))
    print(f"Generated {len(all_embeddings)} embeddings")

    print("Inserting into Qdrant...")
    _insert_into_qdrant(pages, all_embeddings)
    print(f"Done: {file_name} — {len(pages)} pages indexed")