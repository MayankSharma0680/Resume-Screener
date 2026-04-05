"""
api.py
------
FastAPI backend — bridges the Pathway pipeline with the Streamlit UI.
Endpoints:
  GET  /candidates           — list all ingested candidates
  GET  /rank?jd=<text>       — rank candidates against a JD
  GET  /candidate/{id}       — fetch one candidate profile
  POST /feedback             — submit recruiter feedback
  POST /upload/resume        — upload a resume via HTTP
  POST /upload/jd            — upload a job description via HTTP
  GET  /health               — heartbeat
"""

import os
import json
import shutil
import aiofiles
from pathlib import Path

from fastapi import FastAPI, Query, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ranker import store
from config import RESUME_DIR, JD_DIR, TOP_K

app = FastAPI(title="Resume Screening RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Models ----

class FeedbackPayload(BaseModel):
    candidate_id: str
    boost: float   # positive = prefer, negative = deprioritise


# ---- Endpoints ----

@app.get("/health")
def health():
    return {"status": "ok", "candidates_indexed": store.count()}


@app.get("/candidates")
def list_candidates():
    all_candidates = store.get_all()
    return {
        "total": len(all_candidates),
        "candidates": [
            {
                "candidate_id": c.get("candidate_id"),
                "name": c.get("name", ""),
                "skills": c.get("skills", []),
                "total_experience_years": c.get("total_experience_years", 0),
                "summary": c.get("summary", "")[:200],
            }
            for c in all_candidates
        ],
    }


@app.get("/rank")
def rank_candidates(
    jd: str = Query(..., description="Full job description text"),
    top_k: int = Query(TOP_K, ge=1, le=50),
):
    if not jd.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty")

    ranked = store.rank_against_jd(jd, top_k=top_k)
    return {"job_description_snippet": jd[:200], "ranked_candidates": ranked}


@app.get("/candidate/{candidate_id:path}")
def get_candidate(candidate_id: str):
    profile = store.get(candidate_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return profile


@app.post("/feedback")
def submit_feedback(payload: FeedbackPayload):
    store.apply_feedback(payload.candidate_id, payload.boost)
    return {"status": "feedback applied", "candidate_id": payload.candidate_id}


@app.post("/upload/resume")
async def upload_resume(file: UploadFile = File(...)):
    allowed = {".pdf", ".csv", ".txt"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    dest = Path(RESUME_DIR) / file.filename
    async with aiofiles.open(dest, "wb") as out:
        content = await file.read()
        await out.write(content)

    return {"status": "uploaded", "filename": file.filename,
            "message": "Pathway will index this file automatically"}


@app.post("/upload/jd")
async def upload_jd(file: UploadFile = File(...)):
    dest = Path(JD_DIR) / file.filename
    async with aiofiles.open(dest, "wb") as out:
        content = await file.read()
        await out.write(content)

    return {"status": "uploaded", "filename": file.filename}