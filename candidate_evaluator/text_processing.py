import json
import re

from groq import Groq
from json_repair import repair_json

from .config import MODEL_VERSION

def normalize_extracted_text(text: str) -> str:
    """Separates jammed date ranges (e.g., 05/201405/2018 -> 05/2014 - 05/2018) and cleans spacing."""
    if not text:
        return ""
    text = re.sub(r"(\b\d{1,2}/\d{4})(\d{1,2}/\d{4}\b)", r"\1 - \2", text)
    text = re.sub(
        r"(\b\d{1,2}/\d{4})(Present|Current|Till Date|To Date|Ongoing)\b",
        r"\1 - \2",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"([A-Za-z])(\d{1,2}/\d{4})", r"\1 \2", text)
    return text


def mask_language_independent_pii(text: str) -> str:
    """Masks emails, phones, URLs, and govt IDs locally before sending text to LLM."""
    if not text:
        return ""
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]", text
    )
    text = re.sub(
        r"\b(?:\+\d{1,3}[-.\s]?)?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}\b",
        "[REDACTED_PHONE]",
        text,
    )
    text = re.sub(
        r"\[REDACTED_PHONE\](?:\s*[\/\-,]\s*\[REDACTED_PHONE\])+",
        "[REDACTED_PHONE]",
        text,
    )
    text = re.sub(
        r"https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&//=]*)",
        "[REDACTED_URL]",
        text,
    )
    text = re.sub(
        r"\b(?:linkedin\.com|github\.com|twitter\.com|facebook\.com|gitlab\.com)/[a-zA-Z0-9_\-/]+",
        "[REDACTED_URL]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_GOVT_ID]", text)
    text = re.sub(r"\b[A-Z]{5}\d{4}[A-Z]{1}\b", "[REDACTED_GOVT_ID]", text)
    text = re.sub(r"\b\d{4}\s?\d{4}\s?\d{4}\b", "[REDACTED_GOVT_ID]", text)
    text = re.sub(
        r"\b[A-CEGHJ-PR-TW-Z]{1}[A-CEGHJ-NPR-TW-Z]{1}\s?\d{6}\s?[A-D]{1}\b",
        "[REDACTED_GOVT_ID]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b\d{8}[A-Z]{1}\b", "[REDACTED_GOVT_ID]", text, flags=re.IGNORECASE)
    return text


# ------------------------------------------------------------------------------
# FAST LANGUAGE PRE-CHECK (TO SHOW TRANSLATION SPINNER ONLY WHEN NEEDED)
# ------------------------------------------------------------------------------
def detect_language_fast(text: str, groq_api_key: str) -> str:
    """Accurately detects English vs non-English across any CV or JD layout."""
    if not text or not text.strip():
        return "English"

    sample = text[:2000].lower()
    english_markers = [
        "experience",
        "education",
        "skills",
        "summary",
        "work",
        "project",
        "responsibilities",
        "requirements",
        "developer",
        "engineer",
        "architect",
        "manager",
        "consultant",
        "university",
        "bachelor",
        "master",
        "present",
        "the",
        "and",
        "with",
        "for",
        "using",
    ]
    matches = sum(1 for word in english_markers if re.search(rf"\b{word}\b", sample))
    non_ascii_ratio = sum(1 for c in sample if ord(c) > 127) / max(len(sample), 1)

    if matches >= 3 and non_ascii_ratio < 0.05:
        return "English"

    if not groq_api_key:
        return "English"

    try:
        client = Groq(api_key=groq_api_key.strip())
        completion = client.chat.completions.create(
            model=MODEL_VERSION,
            messages=[
                {
                    "role": "system",
                    "content": "Identify the primary language of the text. Reply with ONLY one word: the language name (e.g., English, Spanish, German, French).",
                },
                {"role": "user", "content": text[:1000]},
            ],
            temperature=0.0,
            max_tokens=10,
        )
        lang = completion.choices[0].message.content.strip().split()[0].replace(".", "")
        return lang if lang else "English"
    except Exception:
        return "English"


# ------------------------------------------------------------------------------
# UNIVERSAL MULTILINGUAL TRANSLATION & STRUCTURED TIMELINE EXTRACTION
# ------------------------------------------------------------------------------
def translate_and_extract_cv_structure(
    text: str, groq_api_key: str, is_english: bool = True
) -> tuple[str, str, dict]:
    empty_timeline = {
        "fulltime_roles": [],
        "internship_roles": [],
        "education_entries": [],
        "stated_total_experience_years": 0.0,
    }

    if not text or not text.strip():
        return "", "English", empty_timeline

    if not groq_api_key:
        return text, "Unknown (No API Key)", empty_timeline

    if is_english:
        system_prompt = (
            "You are an expert HR data parser. Extract all employment and education timelines into strict JSON. "
            "CRITICAL RULES:\n"
            "- Normalize all start and end dates to 'MM/YYYY' or 'YYYY', using 'Present' for ongoing roles/studies.\n"
            "- If a single string contains two dates (e.g. '05/2014 - 05/2018'), split them properly into 'start' and 'end'.\n"
            "- 'fulltime_roles': Include ALL paid full-time, contract, or consulting roles.\n"
            "- 'internship_roles': Include ONLY formal internships, apprenticeships, or industrial traineeships.\n"
            "- 'education_entries': Include university degrees/diplomas ONLY.\n"
            "- STRICT EXCLUSIONS: NEVER include academic projects, personal projects, hackathons, awards, or certifications in roles.\n"
            "- 'stated_total_experience_years': Extract explicit years if stated (e.g., '14+ years' -> 14.0), else 0.0.\n"
            "Return ONLY valid JSON."
        )
        user_prompt = f"""Extract structured timelines from this English CV:

--- CV TEXT ---
{text[:8000]}

Return ONLY valid JSON matching this exact schema:
{{
  "fulltime_roles": [
    {{"title": "Job Title", "company": "Company Name", "start": "MM/YYYY or YYYY", "end": "MM/YYYY or YYYY or Present"}}
  ],
  "internship_roles": [
    {{"title": "Intern Title", "company": "Company Name", "start": "MM/YYYY or YYYY", "end": "MM/YYYY or YYYY or Present"}}
  ],
  "education_entries": [
    {{"degree": "Degree Name", "institution": "University Name", "start": "MM/YYYY or YYYY", "end": "MM/YYYY or YYYY or Present"}}
  ],
  "stated_total_experience_years": 0.0
}}
"""
    else:
        system_prompt = (
            "You are an expert multilingual HR data parser and translator. "
            "Extract structured timeline intervals FIRST, then translate the entire text accurately into English. "
            "CRITICAL RULES:\n"
            "- Preserve any existing redaction tokens like [REDACTED_EMAIL], [REDACTED_PHONE], [REDACTED_URL], [REDACTED_GOVT_ID] intact.\n"
            "- Translate all dates into standard English formats ('MM/YYYY', 'YYYY', or 'Present').\n"
            "- 'fulltime_roles': Include ALL paid full-time, contract, or consulting roles.\n"
            "- 'internship_roles': Include ONLY formal internships or traineeships.\n"
            "- 'education_entries': Include degrees/diplomas ONLY.\n"
            "Return ONLY valid JSON."
        )
        user_prompt = f"""Extract structured timelines and translate this CV into English:

--- CV TEXT ---
{text[:6000]}

Return ONLY valid JSON matching this exact schema:
{{
  "detected_language": "Language Name (e.g., Spanish, German, French)",
  "fulltime_roles": [
    {{"title": "Job Title", "company": "Company Name", "start": "MM/YYYY or YYYY", "end": "MM/YYYY or YYYY or Present"}}
  ],
  "internship_roles": [
    {{"title": "Intern Title", "company": "Company Name", "start": "MM/YYYY or YYYY", "end": "MM/YYYY or YYYY or Present"}}
  ],
  "education_entries": [
    {{"degree": "Degree Name", "institution": "University Name", "start": "MM/YYYY or YYYY", "end": "MM/YYYY or YYYY or Present"}}
  ],
  "stated_total_experience_years": 0.0,
  "translated_text": "Complete English translation of the CV..."
}}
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
            max_tokens=4096,
        )
        content = completion.choices[0].message.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        parsed = json.loads(repair_json(content))
        detected_lang = (
            "English" if is_english else parsed.get("detected_language", "English")
        )
        translated_text = text if is_english else parsed.get("translated_text", text)

        if (
            not is_english
            and len(text) > 6000
            and "english" not in detected_lang.lower()
        ):
            full_prompt = f"Translate the following {detected_lang} document to English, preserving any [REDACTED_*] tokens. Output ONLY the translated text:\n\n{text}"
            full_completion = client.chat.completions.create(
                model=MODEL_VERSION,
                messages=[
                    {"role": "system", "content": "You are a professional translator."},
                    {"role": "user", "content": full_prompt},
                ],
                temperature=0.0,
                max_tokens=4096,
            )
            translated_text = full_completion.choices[0].message.content.strip()

        timeline_data = {
            "fulltime_roles": parsed.get("fulltime_roles", []) or [],
            "internship_roles": parsed.get("internship_roles", []) or [],
            "education_entries": parsed.get("education_entries", []) or [],
            "stated_total_experience_years": float(
                parsed.get("stated_total_experience_years", 0.0) or 0.0
            ),
        }
        return translated_text, detected_lang, timeline_data
    except Exception as e:
        st.warning(f"⚠️ Timeline extraction fallback triggered: {e}")
        return text, "English" if is_english else "English (Fallback)", empty_timeline


def detect_and_translate_jd(text: str, groq_api_key: str) -> tuple[str, str]:
    if not text or not text.strip():
        return "", "English"
    if not groq_api_key:
        return text, "Unknown (No API Key)"

    system_prompt = (
        "Detect the language of the Job Description and translate it to professional English if it is not in English. "
        'Return ONLY valid JSON: {"detected_language": "English", "translated_text": "..."}'
    )
    try:
        client = Groq(api_key=groq_api_key.strip())
        completion = client.chat.completions.create(
            model=MODEL_VERSION,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text[:4000]},
            ],
            temperature=0.0,
            max_tokens=2500,
        )
        content = completion.choices[0].message.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        parsed = json.loads(repair_json(content))
        return parsed.get("translated_text", text), parsed.get(
            "detected_language", "English"
        )
    except Exception:
        return text, "English (Fallback)"


# ------------------------------------------------------------------------------
# POST-TRANSLATION PII ANONYMIZATION & MASKING ENGINE (SECURITY LAYER 2 - ENGLISH)
# ------------------------------------------------------------------------------
def mask_pii_in_text(text: str) -> str:
    """Performs deep semantic & linguistic PII masking after English translation."""
    if not text:
        return ""
    text = mask_language_independent_pii(text)

    text = re.sub(
        r"\b[A-Z]{1,2}\d[A-Z0-9]?\s?\d[A-Z]{2}\b",
        "[REDACTED_ADDRESS]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b\d{5}(?:-\d{4})?\b", "[REDACTED_ADDRESS]", text)
    text = re.sub(r"\b\d{6}\b", "[REDACTED_ADDRESS]", text)

    address_keys = r"Address|Location|Residing at|Residential Address|Permanent Address|Current Address"
    text = re.sub(
        rf"\b(?:{address_keys})\s*:\s*[^\n]+",
        "[REDACTED_ADDRESS]",
        text,
        flags=re.IGNORECASE,
    )

    lines = text.split("\n")
    masked_lines = []
    global_address_keywords = [
        "street",
        "st.",
        "avenue",
        "ave",
        "boulevard",
        "blvd",
        "road",
        "rd.",
        "lane",
        "ln.",
        "drive",
        "dr.",
        "way",
        "court",
        "ct.",
        "suite",
        "ste",
        "apartment",
        "apt",
        "building",
        "bldg",
        "flat",
        "floor",
        "house no",
        "plot no",
        "block no",
        "postal",
        "zip code",
    ]
    for line in lines:
        line_lower = line.lower()
        if any(
            re.search(rf"\b{re.escape(kw)}\b", line_lower)
            for kw in global_address_keywords
        ):
            masked_lines.append("[REDACTED_ADDRESS]")
        else:
            masked_lines.append(line)
    text = "\n".join(masked_lines)
    text = re.sub(r"(\[REDACTED_ADDRESS\]\s*[\/\-,]\s*)+", "[REDACTED_ADDRESS] ", text)
    text = re.sub(
        r"\b(?:Candidate Name|Full Name|Name)\s*:\s*[A-Za-z\s.]+",
        "[REDACTED_NAME]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:DOB|Date of Birth|Birth Date)\s*:\s*[^\n]+",
        "[REDACTED_DEMOGRAPHIC]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:Age)\s*:\s*\d{1,2}\s*(?:years|yrs)?",
        "[REDACTED_DEMOGRAPHIC]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:Gender|Sex)\s*:\s*(?:Male|Female|Other|M|F)",
        "[REDACTED_DEMOGRAPHIC]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:Marital Status)\s*:\s*(?:Single|Married|Unmarried|Divorced)",
        "[REDACTED_DEMOGRAPHIC]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:Passport No|Passport Number)\s*:\s*[A-Z0-9]+",
        "[REDACTED_GOVT_ID]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:Nationality)\s*:\s*[A-Za-z\s]+",
        "[REDACTED_DEMOGRAPHIC]",
        text,
        flags=re.IGNORECASE,
    )
    return text


# ------------------------------------------------------------------------------
# DATABASE INIT
# ------------------------------------------------------------------------------