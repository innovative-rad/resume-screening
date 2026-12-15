import datetime
import io

import docx


def format_time_gap(years: float | int | None) -> str:
    if years is None:
        return "0 Months"
    total_months = max(0, round(float(years) * 12))
    yrs, mos = divmod(total_months, 12)
    parts = []
    if yrs:
        parts.append(f"{yrs} {'Year' if yrs == 1 else 'Years'}")
    if mos:
        parts.append(f"{mos} {'Month' if mos == 1 else 'Months'}")
    return " ".join(parts) if parts else "0 Months"


def generate_in_memory_word_report(
    candidate_name,
    recruiter_id,
    overall_score,
    recommendation,
    det_analysis,
    rule_evals,
    evidence_map,
):
    det_analysis = det_analysis or {}
    rule_evals = rule_evals or {}

    doc = docx.Document()
    doc.add_heading("Universal Candidate Evaluation Report", level=0)
    doc.add_heading("1. Executive Summary", level=1)
    doc.add_paragraph(f"Candidate Name: {candidate_name}")
    doc.add_paragraph(f"Evaluated By: {recruiter_id}")
    doc.add_paragraph(
        f"Evaluation Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )
    doc.add_paragraph(f"Overall Match Score: {overall_score} / 100")
    doc.add_paragraph(f"Final Recommendation: {recommendation}")

    doc.add_heading("2. Universal Timeline & Detailed Metrics", level=1)
    doc.add_paragraph(
        f"Full-Time Experience: {format_time_gap(det_analysis.get('fulltime_experience_years', 0.0))}"
    )
    doc.add_paragraph(
        f"Internship Experience: {format_time_gap(det_analysis.get('internship_experience_years', 0.0))}"
    )
    doc.add_paragraph(
        f"Calculated Total Experience: {format_time_gap(det_analysis.get('total_experience_years', 0.0))}"
    )
    doc.add_paragraph(
        f"Education-to-Job Gap: {det_analysis.get('education_to_job_gap', '0 Months')}"
    )

    doc.add_heading("3. Evaluation Rules Matrix", level=1)
    table = doc.add_table(rows=1, cols=4)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text, hdr_cells[1].text, hdr_cells[2].text, hdr_cells[3].text = (
        "Rule Name",
        "Result",
        "Confidence",
        "Reasoning",
    )
    for r_name, r_data in rule_evals.items():
        r_data = r_data or {}
        row_cells = table.add_row().cells
        row_cells[0].text = str(r_name)
        row_cells[1].text = str(r_data.get("result", ""))
        row_cells[2].text = str(r_data.get("confidence", ""))
        row_cells[3].text = str(r_data.get("reasoning", ""))

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio
