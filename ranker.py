"""
ranker.py
---------
Stateful in-memory candidate store that:
  - Holds all parsed candidate profiles
  - Retrieves nearest neighbours from the Pathway index
  - Delegates final ranking + explanation to Groq
  - Applies any re-weighting from recruiter feedback
"""

import json
import threading
from dataclasses import dataclass, field
from typing import Optional

from embedder import embed_text, cosine_similarity
from resume_processor import rank_candidates_with_groq
from config import TOP_K


@dataclass
class CandidateStore:
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _profiles: dict[str, dict] = field(default_factory=dict)  # candidate_id → profile
    _feedback: dict[str, float] = field(default_factory=dict)  # candidate_id → score boost

    def upsert(self, candidate_id: str, profile: dict):
        with self._lock:
            self._profiles[candidate_id] = profile

    def apply_feedback(self, candidate_id: str, boost: float):
        """Recruiter can upvote/downvote — stored as a score delta."""
        with self._lock:
            self._feedback[candidate_id] = boost

    def get_all(self) -> list[dict]:
        with self._lock:
            return list(self._profiles.values())

    def get(self, candidate_id: str) -> Optional[dict]:
        with self._lock:
            return self._profiles.get(candidate_id)

    def count(self) -> int:
        with self._lock:
            return len(self._profiles)

    def rank_against_jd(self, jd_text: str, top_k: int = TOP_K) -> list[dict]:
        """
        Two-stage ranking:
          Stage 1 — cosine similarity shortlist (fast, no LLM)
          Stage 2 — Groq LLM deep ranking of shortlist
        """
        with self._lock:
            profiles = list(self._profiles.values())

        if not profiles:
            return []

        # Stage 1: vector shortlist
        jd_vec = embed_text(jd_text[:4000])
        scored = []
        for p in profiles:
            vec = p.get("vector", [])
            if not vec:
                continue
            sim = cosine_similarity(jd_vec, vec)
            # Apply recruiter feedback boost
            boost = self._feedback.get(p["candidate_id"], 0.0)
            scored.append((sim + boost, p))

        scored.sort(key=lambda x: x[0], reverse=True)
        shortlist = [p for _, p in scored[:top_k * 2]]

        # Stage 2: Groq LLM ranking of shortlist
        groq_ranked = rank_candidates_with_groq(jd_text, shortlist, top_k=top_k)

        # Merge Groq scores back with profile data
        id_to_profile = {p["candidate_id"]: p for p in shortlist}
        enriched = []
        for item in groq_ranked:
            cid = item.get("candidate_id", "")
            profile = id_to_profile.get(cid, {})
            enriched.append({**item, "profile": profile})

        return enriched


# Global singleton — shared across API and pipeline
store = CandidateStore()