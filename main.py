"""
main.py
-------
Starts everything:
  1. Creates data directories
  2. Launches the Pathway pipeline in a background thread
  3. Starts the FastAPI server (blocks)

Run:  python main.py
Then: streamlit run app.py   (in a second terminal)
"""

import os
import time
import uvicorn
import numpy

from config import RESUME_DIR, JD_DIR, FEEDBACK_DIR, API_PORT

# Ensure data directories exist
for d in [RESUME_DIR, JD_DIR, FEEDBACK_DIR]:
    os.makedirs(d, exist_ok=True)

print("📂 Data directories ready")

# Start Pathway pipeline in background
from pathway_pipeline import pipeline
engine_name = getattr(pipeline, "engine_name", "pathway")
print(f"⚙️  Initializing ingestion engine ({engine_name})…")
if engine_name != "pathway":
    print("⚠️  Pathway runtime unavailable on this platform. Using local fallback ingestion.")
    pathway_error = getattr(pipeline, "pathway_error", None)
    if pathway_error:
        print(f"ℹ️  Pathway import detail: {pathway_error}")

pipeline.build()
print("🚀 Starting ingestion engine…")
pipeline_thread = pipeline.run_in_thread()
print(f"✅ Ingestion engine running ({engine_name})")

# Give Pathway a moment to initialise before accepting API traffic
time.sleep(2)

print(f"🌐 Starting FastAPI on port {API_PORT}…")
uvicorn.run("api:app", host="0.0.0.0", port=API_PORT, reload=False)
