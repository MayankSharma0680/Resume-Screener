"""
app.py
------
Streamlit recruiter dashboard.
Run with:  streamlit run app.py
"""

import streamlit as st
import httpx
import json
import time
from pathlib import Path

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Resume Screener — Real-Time RAG",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Real-Time Resume Screening")
st.caption("Powered by Pathway · Groq · HuggingFace")

# ---- Sidebar ----
with st.sidebar:
    st.header("Upload")

    uploaded_resume = st.file_uploader(
        "Drop a resume (PDF, CSV, or TXT)", type=["pdf", "csv", "txt"]
    )
    if uploaded_resume and st.button("Upload resume"):
        r = httpx.post(
            f"{API_BASE}/upload/resume",
            files={"file": (uploaded_resume.name, uploaded_resume.getvalue())},
        )
        if r.status_code == 200:
            st.success("Resume uploaded — indexing in real time ✅")
        else:
            st.error(r.text)

    st.divider()

    uploaded_jd = st.file_uploader("Drop a job description (TXT)", type=["txt"])
    if uploaded_jd and st.button("Upload JD"):
        r = httpx.post(
            f"{API_BASE}/upload/jd",
            files={"file": (uploaded_jd.name, uploaded_jd.getvalue())},
        )
        if r.status_code == 200:
            st.success("Job description uploaded ✅")
        else:
            st.error(r.text)

    st.divider()

    # Health / stats
    try:
        health = httpx.get(f"{API_BASE}/health", timeout=3).json()
        indexed = health.get("candidates_indexed", 0)
        st.metric("Candidates indexed", indexed)
        st.success("Pipeline live")
        if indexed == 0:
            st.info("Upload at least one resume to start indexing candidates.")
    except Exception:
        st.error("API offline — start main.py first")

# ---- Main panel ----
tabs = st.tabs(["🏆 Rank Candidates", "👤 Browse Candidates", "📊 Pipeline Insights"])

# Tab 1: Rank
with tabs[0]:
    st.subheader("Rank against a job description")
    jd_text = st.text_area(
        "Paste the full job description here",
        height=220,
        placeholder="We are looking for a senior ML engineer with 5+ years of experience in PyTorch...",
    )
    top_k = st.slider("Number of top candidates", 3, 20, 5)

    if st.button("🚀 Rank now", use_container_width=True):
        if not jd_text.strip():
            st.warning("Please paste a job description first.")
        else:
            with st.spinner("Fetching + re-ranking…"):
                try:
                    r = httpx.get(
                        f"{API_BASE}/rank",
                        params={"jd": jd_text, "top_k": top_k},
                        timeout=60,
                    )
                    data = r.json()
                except Exception as e:
                    st.error(f"API error: {e}")
                    data = None

            if data and "ranked_candidates" in data:
                ranked = data["ranked_candidates"]
                st.success(f"{len(ranked)} candidates ranked")

                for item in ranked:
                    rank = item.get("rank", "?")
                    score = item.get("score", 0)
                    name = item.get("profile", {}).get("name", item.get("candidate_id", "Unknown"))
                    reasoning = item.get("reasoning", "")
                    matched = item.get("matched_skills", [])
                    missing = item.get("missing_skills", [])

                    with st.expander(f"#{rank}  {name}  —  Score: {score}/100"):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("**✅ Matched skills**")
                            st.write(", ".join(matched) if matched else "—")
                        with col2:
                            st.markdown("**⚠️ Missing skills**")
                            st.write(", ".join(missing) if missing else "—")

                        st.markdown(f"**Reasoning:** {reasoning}")

                        # Recruiter feedback
                        cid = item.get("candidate_id", "")
                        fb_col1, fb_col2 = st.columns(2)
                        with fb_col1:
                            if st.button("👍 Upvote", key=f"up_{cid}"):
                                httpx.post(
                                    f"{API_BASE}/feedback",
                                    json={"candidate_id": cid, "boost": 0.1},
                                )
                                st.toast("Feedback saved")
                        with fb_col2:
                            if st.button("👎 Downvote", key=f"dn_{cid}"):
                                httpx.post(
                                    f"{API_BASE}/feedback",
                                    json={"candidate_id": cid, "boost": -0.1},
                                )
                                st.toast("Feedback saved")

# Tab 2: Browse
with tabs[1]:
    st.subheader("All indexed candidates")
    if st.button("🔄 Refresh"):
        pass  # triggers re-run

    try:
        r = httpx.get(f"{API_BASE}/candidates", timeout=10)
        cands = r.json().get("candidates", [])
        for c in cands:
            with st.expander(f"{c.get('name', c['candidate_id'])}  •  {c.get('total_experience_years', 0)} yrs exp"):
                st.write("**Skills:**", ", ".join(c.get("skills", [])))
                st.write("**Summary:**", c.get("summary", ""))
    except Exception as e:
        st.error(f"Could not load candidates: {e}")

# Tab 3: Pipeline stats
with tabs[2]:
    st.subheader("Live pipeline metrics")
    placeholder = st.empty()
    for _ in range(3):
        try:
            h = httpx.get(f"{API_BASE}/health", timeout=3).json()
            placeholder.metric("Indexed candidates", h.get("candidates_indexed", 0))
        except Exception:
            placeholder.warning("API offline")
        time.sleep(2)
        st.rerun()