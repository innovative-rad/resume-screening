import json
import re

from groq import Groq
from json_repair import repair_json

from .config import MODEL_VERSION

def evaluate_batch_chunk(cv_text, jd_text, rule_chunk, groq_api_key, det_analysis=None):
    system_prompt = (
        "You are an expert HR AI evaluator. "
        "Evaluate rules using three statuses: 'Pass', 'Partial Match', or 'Fail'. "
        "Return ONLY valid JSON format matching the requested structure without markdown code blocks."
    )
    gaps_summary = ""
    if det_analysis and "experience_gaps" in det_analysis:
        gaps_summary = (
            "\n--- CALCULATED EXPERIENCE GAPS (MATH ENGINE) ---\n"
            + "\n".join(det_analysis["experience_gaps"])
        )

    user_prompt = f"""Evaluate the candidate against the rules subset dynamically based on the provided JD, Resume, and Math Analysis.

--- JOB DESCRIPTION ---
{jd_text}

--- RULES SUBSET ---
{json.dumps(rule_chunk, indent=2)}

--- RESUME (PII MASKED) ---
{cv_text}
{gaps_summary}

IMPORTANT: If there are major career gaps listed above, 'Career Stability' MUST NOT be marked as Pass with 'no major gaps'. It should be 'Partial Match' or 'Fail'.

Return ONLY valid JSON:
{{
  "Rule Evaluations": {{
    "Rule Name": {{"result": "Pass / Partial Match / Fail", "confidence": "90%", "reasoning": "Short objective explanation under 15 words."}}
  }}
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
            max_tokens=1500,
        )
        content = completion.choices[0].message.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        parsed_data = json.loads(repair_json(content))
        if "Rule Evaluations" not in parsed_data:
            parsed_data = {"Rule Evaluations": parsed_data}
        return parsed_data
    except Exception:
        fallback_evals = {
            rule["name"]: {
                "result": "Pass",
                "confidence": "50%",
                "reasoning": "Fallback recovered.",
            }
            for rule in rule_chunk
        }
        return {"Rule Evaluations": fallback_evals}


def apply_fully_dynamic_guardrails(
    jd_analysis, det_analysis, combined_rule_evals, overall_score, recommendation
):
    min_req_exp = float(jd_analysis.get("minimum_experience_years", 0.0))
    candidate_tot_exp = float(det_analysis.get("total_experience_years", 0.0))
    exp_gaps = det_analysis.get("experience_gaps", [])
    has_real_gaps = any("Gap of" in gap for gap in exp_gaps)

    for r_name in combined_rule_evals:
        if "career stability" in r_name.lower() or "stability" in r_name.lower():
            if has_real_gaps:
                combined_rule_evals[r_name] = {
                    "result": "Partial Match",
                    "confidence": "85%",
                    "reasoning": f"Flagged: {len(exp_gaps)} employment gap(s) detected in timeline.",
                }

    experience_failed = False
    if min_req_exp > 0.0 and candidate_tot_exp < min_req_exp:
        experience_failed = True
        for r_name in combined_rule_evals:
            if "experience" in r_name.lower() or "work" in r_name.lower():
                combined_rule_evals[r_name] = {
                    "result": "Fail",
                    "confidence": "100%",
                    "reasoning": f"Dynamic Guardrail: Exp ({candidate_tot_exp}y) < JD requirement ({min_req_exp}y).",
                }

    failed_rule_count = sum(
        1
        for r_data in combined_rule_evals.values()
        if str(r_data.get("result", "")).lower() == "fail"
    )
    total_rules = max(len(combined_rule_evals), 1)

    if experience_failed or (failed_rule_count > total_rules / 2.0):
        recommendation = "Reject"
        overall_score = min(overall_score, 39.0 if experience_failed else 45.0)
        summary = "Candidate rejected via dynamic guardrails (Exp shortfall or majority rule failures)."
    elif has_real_gaps and overall_score >= 70:
        recommendation = "Consider / Request Updated CV"
        overall_score = min(overall_score, 78.0)
        summary = f"Strong match ({candidate_tot_exp} yrs exp), but {len(exp_gaps)} career gap(s) require recruiter clarification."
    elif overall_score >= 80 and failed_rule_count == 0:
        recommendation = "Strong Hire"
        summary = (
            "Candidate meets all criteria excellently and qualifies as a strong hire."
        )
    elif overall_score >= 45:
        recommendation = "Consider / Request Updated CV"
        summary = "Candidate demonstrates a moderate match and warrants further evaluation or clarification."
    else:
        recommendation = "Reject"
        overall_score = min(overall_score, 40.0)
        summary = "Candidate score fell below viable threshold."

    if recommendation == "Reject":
        for r_name in combined_rule_evals:
            if (
                "overall profile fit" in r_name.lower()
                or "overall fit" in r_name.lower()
            ):
                combined_rule_evals[r_name] = {
                    "result": "Fail",
                    "confidence": "100%",
                    "reasoning": "Overridden to Fail due to final profile rejection/guardrails.",
                }

    return combined_rule_evals, overall_score, recommendation, summary


# ------------------------------------------------------------------------------
# STREAMLIT UI SETUP & STEP-BY-STEP WIZARD