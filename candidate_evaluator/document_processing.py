import io
import json
import re

import fitz
import docx
from PIL import Image

try:
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

from groq import Groq
from json_repair import repair_json

from .config import MODEL_VERSION
from .text_processing import normalize_extracted_text

def extract_text_with_ocr(uploaded_file) -> str:
    if uploaded_file is None:
        return ""
    file_ext = uploaded_file.name.split(".")[-1].lower()
    text = ""
    if file_ext == "pdf":
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        for page in doc:
            page_text = page.get_text("text", sort=True)
            if len(page_text.strip()) < 20 and HAS_OCR:
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                page_text = pytesseract.image_to_string(img)
            text += page_text + "\n"
        return normalize_extracted_text(text)
    elif file_ext == "docx":
        doc = docx.Document(uploaded_file)
        paragraphs_text = [para.text for para in doc.paragraphs if para.text.strip()]
        tables_text = [
            " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
            for table in doc.tables
            for row in table.rows
        ]
        return normalize_extracted_text(
            "\n".join(paragraphs_text + [t for t in tables_text if t])
        )
    elif file_ext == "txt":
        return normalize_extracted_text(
            uploaded_file.read().decode("utf-8", errors="ignore")
        )
    elif file_ext in ["png", "jpg", "jpeg"] and HAS_OCR:
        img = Image.open(uploaded_file)
        return normalize_extracted_text(pytesseract.image_to_string(img))
    return text


def extract_jd_requirements(jd_text: str, groq_api_key: str) -> dict:
    system_prompt = "Extract key quantitative criteria and core domains from the Job Description into strict JSON. Return ONLY JSON."
    user_prompt = f"""Analyze this Job Description and extract:
1. "minimum_experience_years": float number representing minimum years required. If not specified, return 0.0.
2. "critical_keywords": list of top 3 critical technical skills or tools required.

JD TEXT:
{jd_text}

Return JSON: {{"minimum_experience_years": 0.0, "critical_keywords": ["python", "sql"]}}
"""
    try:
        client = Groq(api_key=groq_api_key.strip())
        completion = client.chat.completions.create(
            model=MODEL_VERSION,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=250,
        )
        content = completion.choices[0].message.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        parsed = json.loads(repair_json(content))
        return {
            "minimum_experience_years": float(
                parsed.get("minimum_experience_years", 0.0) or 0.0
            ),
            "critical_keywords": parsed.get("critical_keywords", []),
        }
    except Exception:
        match = re.search(r"(\d+)\+?\s*years?", jd_text, re.IGNORECASE)
        val = float(match.group(1)) if match else 0.0
        return {"minimum_experience_years": val, "critical_keywords": []}


def extract_universal_evidence(cv_text: str) -> dict:
    lines = [line.strip() for line in cv_text.split("\n") if len(line.strip()) > 25]
    return {"Key Experience Excerpts": lines[:5]}

