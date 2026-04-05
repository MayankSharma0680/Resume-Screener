import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY     = os.getenv("GROQ_API_KEY")
HF_MODEL         = os.getenv("HF_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RESUME_DIR       = os.getenv("RESUME_DIR", "./data/resumes")
JD_DIR           = os.getenv("JD_DIR", "./data/job_descriptions")
FEEDBACK_DIR     = os.getenv("FEEDBACK_DIR", "./data/feedback")
PATHWAY_PORT     = int(os.getenv("PATHWAY_PORT", 8765))
API_PORT         = int(os.getenv("API_PORT", 8000))
GROQ_MODEL       = "llama-3.3-70b-versatile"
TOP_K            = 10