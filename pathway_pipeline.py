"""
pathway_pipeline.py
-------------------
Real-time RAG pipeline.

If Pathway is available (Linux/macOS), this module builds a native Pathway
streaming graph.

On unsupported platforms (for example Windows, where pip installs a Pathway
stub package), it falls back to a local file-watcher loop so the app can still
run end-to-end.
"""

import json
import platform
import threading
import time
from pathlib import Path
from typing import Any

from pdf_extractor import load_resume_file
from resume_processor import extract_structured_info
from embedder import embed_text
from ranker import store
from config import RESUME_DIR, JD_DIR, FEEDBACK_DIR, PATHWAY_PORT


_IS_WINDOWS = platform.system().lower().startswith("windows")
_PATHWAY_IMPORT_ERROR: Exception | None = None
if _IS_WINDOWS:
    pw = None
    KNNIndex = Any
    _PATHWAY_AVAILABLE = False
    _PATHWAY_IMPORT_ERROR = ModuleNotFoundError(
        "Pathway is unsupported on native Windows Python. Use WSL2 or Docker for full Pathway support."
    )
else:
    try:
        import pathway as pw
        from pathway.stdlib.ml.index import KNNIndex  # type: ignore[import-not-found]
        _PATHWAY_AVAILABLE = True
    except Exception as exc:
        pw = None
        KNNIndex = Any
        _PATHWAY_AVAILABLE = False
        _PATHWAY_IMPORT_ERROR = exc


def _pathway_udf(func):
    if _PATHWAY_AVAILABLE:
        return pw.udf(func)
    return func


# ---------------------------------------------------------------------------
# UDFs (User-Defined Functions) — pure Python, called inside Pathway tables
# ---------------------------------------------------------------------------

@_pathway_udf
def parse_and_embed_resume(raw_bytes: bytes, filename: str) -> dict:
    """
    Pathway UDF: convert raw file bytes → embedded resume dict.
    This runs inside the streaming computation graph.
    """
    import tempfile, os

    # Write bytes to a temp file so our file-type-aware loader can read it
    suffix = Path(filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    try:
        records = load_resume_file(tmp_path)
    finally:
        os.unlink(tmp_path)

    results = []
    for rec in records:
        structured = extract_structured_info(rec["raw_text"], rec["filename"])
        # Build a rich text blob for embedding
        embed_input = (
            f"Name: {structured.get('name', '')} | "
            f"Skills: {', '.join(structured.get('skills', []))} | "
            f"Experience: {structured.get('total_experience_years', 0)} years | "
            f"Summary: {structured.get('summary', '')} | "
            f"Education: {json.dumps(structured.get('education', []))}"
        )
        vector = embed_text(embed_input)
        results.append({
            "candidate_id": structured["candidate_id"],
            "structured": json.dumps(structured),
            "embed_input": embed_input,
            "vector": vector,
        })

    # Return the first record (for CSV multi-row files, Pathway re-invokes per chunk)
    return results[0] if results else {
        "candidate_id": filename,
        "structured": "{}",
        "embed_input": "",
        "vector": embed_text(""),
    }


@_pathway_udf
def embed_jd(text: str) -> dict:
    """Embed a job description string."""
    vector = embed_text(text[:4000])
    return {"jd_text": text, "vector": vector}


@_pathway_udf
def parse_feedback(raw: str) -> dict:
    """Parse recruiter feedback JSON."""
    try:
        return json.loads(raw)
    except Exception:
        return {"raw": raw}


# ---------------------------------------------------------------------------
# Schema definitions
# ---------------------------------------------------------------------------

if _PATHWAY_AVAILABLE:
    class ResumeSchema(pw.Schema):
        data: bytes
        _metadata: dict


    class TextSchema(pw.Schema):
        data: str
        _metadata: dict
else:
    class ResumeSchema:
        pass


    class TextSchema:
        pass


# ---------------------------------------------------------------------------
# Pipeline builder
# ---------------------------------------------------------------------------

class ResumeScreeningPipeline:
    def __init__(self):
        self._use_pathway = _PATHWAY_AVAILABLE
        self._pathway_error = _PATHWAY_IMPORT_ERROR

        self._resume_index: Any = None
        self._jd_table = None
        self._feedback_table = None
        self._resume_table = None

        self._resume_mtimes: dict[str, float] = {}
        self._feedback_mtimes: dict[str, float] = {}
        self._stop_event = threading.Event()
        self._mirror_thread: threading.Thread | None = None

    def build(self):
        """Construct the Pathway graph or initialize the local fallback."""

        if not self._use_pathway:
            self._ingest_once()
            return self

        # --- Ingest resumes (binary: PDF or CSV) ---
        raw_resumes = pw.io.fs.read(
            RESUME_DIR,
            format="binary",
            mode="streaming",
            with_metadata=True,
        )

        # Parse + embed each resume
        processed = raw_resumes.select(
            filename=pw.this._metadata["path"],
            parsed=parse_and_embed_resume(pw.this.data, pw.this._metadata["path"]),
        ).select(
            candidate_id=pw.this.parsed["candidate_id"],
            structured=pw.this.parsed["structured"],
            embed_input=pw.this.parsed["embed_input"],
            vector=pw.this.parsed["vector"],
        )

        self._resume_table = processed

        # Build live KNN index over resume embeddings
        self._resume_index = KNNIndex(
            processed.vector,
            processed,
            n_dimensions=384,   # all-MiniLM-L6-v2 output dim
            n_and=10,
        )

        # --- Ingest job descriptions ---
        raw_jds = pw.io.fs.read(
            JD_DIR,
            format="plaintext_by_file",
            mode="streaming",
            with_metadata=True,
        )
        self._jd_table = raw_jds.select(
            jd_id=pw.this._metadata["path"],
            jd_text=pw.this.data,
            embedded=embed_jd(pw.this.data),
        )

        # --- Ingest recruiter feedback ---
        raw_feedback = pw.io.fs.read(
            FEEDBACK_DIR,
            format="plaintext_by_file",
            mode="streaming",
            with_metadata=True,
        )
        self._feedback_table = raw_feedback.select(
            feedback_id=pw.this._metadata["path"],
            feedback=parse_feedback(pw.this.data),
        )

        # Keep API-backed in-memory store populated from existing files.
        self._ingest_once()

        return self

    def run_in_thread(self):
        """Start Pathway or the local watcher loop in a background daemon thread."""
        if self._use_pathway:
            if self._mirror_thread is None or not self._mirror_thread.is_alive():
                # Mirror file updates into CandidateStore used by API health/ranking endpoints.
                self._mirror_thread = threading.Thread(target=self._local_watch_loop, daemon=True)
                self._mirror_thread.start()

            thread = threading.Thread(target=pw.run, daemon=True)
            thread.start()
            return thread

        thread = threading.Thread(target=self._local_watch_loop, daemon=True)
        thread.start()
        return thread

    @property
    def engine_name(self) -> str:
        return "pathway" if self._use_pathway else "local-fallback"

    @property
    def pathway_error(self) -> str | None:
        if not self._pathway_error:
            return None
        return str(self._pathway_error)

    def _local_watch_loop(self):
        while not self._stop_event.is_set():
            self._ingest_once()
            time.sleep(2)

    def _ingest_once(self):
        self._ingest_resumes()
        self._ingest_feedback()

    def _ingest_resumes(self):
        resume_dir = Path(RESUME_DIR)
        resume_dir.mkdir(parents=True, exist_ok=True)

        for path in resume_dir.iterdir():
            if not path.is_file():
                continue

            ext = path.suffix.lower()
            if ext not in {".pdf", ".csv", ".txt"}:
                continue

            mtime = path.stat().st_mtime
            cache_key = str(path)
            if self._resume_mtimes.get(cache_key) == mtime:
                continue

            self._resume_mtimes[cache_key] = mtime
            for profile in self._profiles_from_resume(path):
                store.upsert(profile["candidate_id"], profile)

    def _profiles_from_resume(self, path: Path) -> list[dict]:
        if path.suffix.lower() == ".txt":
            records = [{"filename": path.name, "raw_text": path.read_text(encoding="utf-8")}]
        else:
            records = load_resume_file(str(path))

        profiles: list[dict] = []
        for rec in records:
            structured = extract_structured_info(rec["raw_text"], rec["filename"])
            candidate_id = structured.get("candidate_id", rec["filename"])
            structured["candidate_id"] = candidate_id

            raw_skills = structured.get("skills", [])
            if isinstance(raw_skills, list):
                skills_text = ", ".join(raw_skills)
            else:
                skills_text = str(raw_skills)

            embed_input = (
                f"Name: {structured.get('name', '')} | "
                f"Skills: {skills_text} | "
                f"Experience: {structured.get('total_experience_years', 0)} years | "
                f"Summary: {structured.get('summary', '')} | "
                f"Education: {json.dumps(structured.get('education', []))}"
            )

            profiles.append({
                **structured,
                "candidate_id": candidate_id,
                "embed_input": embed_input,
                "vector": embed_text(embed_input),
            })

        return profiles

    def _ingest_feedback(self):
        feedback_dir = Path(FEEDBACK_DIR)
        feedback_dir.mkdir(parents=True, exist_ok=True)

        for path in feedback_dir.iterdir():
            if not path.is_file() or path.suffix.lower() not in {".json", ".txt"}:
                continue

            mtime = path.stat().st_mtime
            cache_key = str(path)
            if self._feedback_mtimes.get(cache_key) == mtime:
                continue

            self._feedback_mtimes[cache_key] = mtime
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                candidate_id = payload.get("candidate_id")
                boost = float(payload.get("boost", 0.0))
            except Exception:
                continue

            if candidate_id:
                store.apply_feedback(candidate_id, boost)

    @property
    def index(self) -> Any:
        return self._resume_index

    @property
    def jd_table(self):
        return self._jd_table

    @property
    def feedback_table(self):
        return self._feedback_table


# Singleton pipeline instance shared with the API layer
pipeline = ResumeScreeningPipeline()