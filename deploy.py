# deploy.py
#
# Deploys the RAG Document Agent to Vertex AI Agent Engine.
#
# RUN ONCE from the project root:
#   python deploy.py
#
# REQUIREMENTS:
#   - gcloud auth application-default login (already done)
#   - Vertex AI API enabled (confirmed)
#   - GCS staging bucket created (confirmed)
#   - pip install -r requirements.txt (already done)

import vertexai
from vertexai import agent_engines
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from rag_agent.agent import root_agent

# Config 
PROJECT_ID     = "rag-qdrantvb-shivani"
LOCATION       = "us-central1"
STAGING_BUCKET = "gs://rag-adk-staging-556864534593"

# ── Init Vertex AI 
vertexai.init(
    project        = PROJECT_ID,
    location       = LOCATION,
    staging_bucket = STAGING_BUCKET,
)

# Wrap agent in AdkApp here — not in agent.py 
app = agent_engines.AdkApp(agent=root_agent)

#  Deploy 
print("Deploying to Vertex AI Agent Engine...")
print("This takes 5-10 minutes — do not cancel.")

remote_agent = agent_engines.create(
    app,
    requirements=[
        "google-adk>=1.0.0",
        "google-cloud-aiplatform[agent_engines,adk]>=1.112",
        "requests>=2.31.0",
        "pydantic==2.13.3",
        "cloudpickle==3.1.2",
    ],
    display_name="RAG Document Agent",
    description="Document intelligence agent — upload and query documents via RAG pipeline on GCP.",
)

print("\n Deployment complete.")
print(f"Resource name: {remote_agent.resource_name}")
print(f"\nOpen Vertex AI console to test:")
print(f"https://console.cloud.google.com/vertex-ai/agents?project={PROJECT_ID}")