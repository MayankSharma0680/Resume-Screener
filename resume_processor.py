import json
import re
from groq_client import chat

_EXTRACT_SYSTEM = """
You are a resume parser. Given raw resume text, extract structured information
and return ONLY valid JSON with these keys:
  name, email, phone, location,
  skills (list of strings),
  experience (list of {title, company, duration_years (float), description}),
  education (list of {degree, institution, year}),
  total_experience_years (float),
  summary (2-3 sentence overview).
Return nothing else — no markdown, no explanation.
""".strip()

_RANK_SYSTEM = """
You are an expert technical recruiter.
Given a job description and a list of candidate profiles (JSON), rank the candidates
from best to worst fit. For each candidate return:
  rank (int), candidate_id (str), score (0-100 int),
  matched_skills (list), missing_skills (list),
  reasoning (2-3 sentences explaining the ranking).
Return ONLY a JSON array — no markdown, no prose.
""".strip()


def extract_structured_info(raw_text: str, filename: str) -> dict:
    """Use Groq to parse raw resume text into a structured dict."""
    try:
        result = chat(_EXTRACT_SYSTEM, f"FILENAME: {filename}\n\nRESUME TEXT:\n{raw_text[:6000]}")
        # Strip accidental markdown fences
        result = re.sub(r"```json|```", "", result).strip()
        data = json.loads(result)
        data["candidate_id"] = filename
        return data
    except (json.JSONDecodeError, Exception) as e:
        # Graceful fallback so the pipeline never crashes on a bad parse
        return {
            "candidate_id": filename,
            "name": filename,
            "skills": [],
            "experience": [],
            "education": [],
            "total_experience_years": 0.0,
            "summary": raw_text[:300],
            "parse_error": str(e),
        }


def rank_candidates_with_groq(
    job_description: str,
    candidates: list[dict],
    top_k: int = 10,
) -> list[dict]:
    """Ask Groq to rank a shortlist of candidates against a JD."""
    if not candidates:
        return []

    # Truncate each candidate profile to keep context manageable
    slim_candidates = []
    for c in candidates[:top_k]:
        slim_candidates.append({
            "candidate_id": c.get("candidate_id", "unknown"),
            "name": c.get("name", ""),
            "skills": c.get("skills", []),
            "total_experience_years": c.get("total_experience_years", 0),
            "summary": c.get("summary", "")[:400],
            "education": c.get("education", []),
        })

    user_msg = (
        f"JOB DESCRIPTION:\n{job_description[:2000]}\n\n"
        f"CANDIDATES:\n{json.dumps(slim_candidates, indent=2)}"
    )

    try:
        result = chat(_RANK_SYSTEM, user_msg, temperature=0.1)
        result = re.sub(r"```json|```", "", result).strip()
        return json.loads(result)
    except Exception as e:
        return [{"error": str(e), "candidates": [c["candidate_id"] for c in slim_candidates]}]