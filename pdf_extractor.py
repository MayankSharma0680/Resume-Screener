import pdfplumber
import csv
import json
import os
from pathlib import Path


def extract_text_from_pdf(filepath: str) -> str:
    """Extract raw text from a PDF resume."""
    text_parts = []
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_from_csv(filepath: str) -> list[dict]:
    """Extract resume records from a CSV file (one row = one candidate)."""
    records = []
    with open(filepath, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(dict(row))
    return records


def load_resume_file(filepath: str) -> list[dict]:
    """
    Unified loader — returns a list of raw resume dicts.
    Each dict has keys: filename and raw_text (for PDF/TXT), or fields (for CSVs).
    """
    ext = Path(filepath).suffix.lower()
    filename = Path(filepath).name

    if ext == ".pdf":
        raw_text = extract_text_from_pdf(filepath)
        return [{"filename": filename, "raw_text": raw_text, "source": "pdf"}]

    elif ext == ".csv":
        rows = extract_from_csv(filepath)
        results = []
        for i, row in enumerate(rows):
            raw_text = " | ".join(f"{k}: {v}" for k, v in row.items())
            results.append({
                "filename": f"{filename}::row_{i}",
                "raw_text": raw_text,
                "source": "csv",
                "structured": row,
            })
        return results

    elif ext == ".txt":
        raw_text = Path(filepath).read_text(encoding="utf-8", errors="ignore")
        return [{"filename": filename, "raw_text": raw_text, "source": "txt"}]

    else:
        raise ValueError(f"Unsupported file type: {ext}")