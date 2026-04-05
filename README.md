
# Resume Screening RAG System

## Overview
This project is a **Real-Time Resume Screening System** using **Retrieval-Augmented Generation (RAG)**.

It continuously ingests resumes and job descriptions, processes them, and dynamically ranks candidates based on relevance.

---

## Features
- Real-time resume ingestion
- Resume parsing using LLM (Groq)
- Semantic search using embeddings
- Two-stage candidate ranking

- Streamlit UI dashboard

---

## Tech Stack
- Python
- FastAPI
- Streamlit
- Pathway
- Groq API (LLM)
- Sentence Transformers

---

## Project Structure
```
.
├── main.py
├── data
  ├── resumes
├── api.py
├── app.py
├── pathway_pipeline.py
├── resume_processor.py
├── embedder.py
├── ranker.py
├── pdf_extractor.py
├── config.py
├── requirements.txt
```

---

## Setup Instructions(Linux OS/ WSL)

### 1. Clone Repository
```bash
git clone <your_repo_url>
cd <your_repo_name>
```

---

### 2. Create Virtual Environment
```bash
python3 -m venv venv

# Activate (bash)
source venv/bin/activate

# Activate (Powershell)
venv\Scripts\activate
```

---

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

### 4. Set Environment Variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_api_key_here
```



---

### 5. Run Backend + Pipeline
```bash
python main.py
```

This will:
- Create required folders
- Start ingestion pipeline
- Start FastAPI server at: http://localhost:8000

---

### 6. Run Frontend (Streamlit)
Open a new terminal:

```bash
streamlit run app.py
```

Streamlit UI will open at:
http://localhost:8501

---

## How to Use

1. Open Streamlit UI  
2. Upload resumes (PDF)  
3. Upload job description  
4. Click **"Rank now"**  
5. View ranked candidates  
6. Check:
   - matched skills
   - missing skills
   - reasoning  


---

## How It Works

### Step 1 - Ingestion
Files are placed in:
- `data/resumes/`
- `data/job_descriptions/`

Automatically detected by pipeline.

---

### Step 2 - Resume Parsing
- Extracts structured data:
  - name
  - skills
  - experience
  - education
- Done using Groq LLM

---

### Step 3 - Embedding
- Converts text → vector embeddings
- Uses Sentence Transformers

---

### Step 4 - Ranking

#### Stage 1: Vector Similarity
- Cosine similarity between JD and resumes

#### Stage 2: LLM Ranking
- Groq evaluates:
  - skill match
  - gaps
  - reasoning

---



---

## API Endpoints

| Endpoint | Description |
|----------|------------|
| GET /candidates | List all candidates |
| GET /rank | Rank candidates using JD |
| GET /candidate/{id} | Get candidate details |
| POST /upload/resume | Upload resume |
| POST /upload/jd | Upload job description |


---



This will:
- Add job description
- Add resumes one by one


---

## Notes
- Pathway will not work natively on Windows
  - Uses fallback mode automatically
- Requires internet for Groq API
- Large models may take time on first run

---
