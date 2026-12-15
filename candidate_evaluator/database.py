import datetime
import sqlite3
import re

from .config import DB_PATH, MONTH_MAP


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(evaluations)")
    columns = [row[1] for row in cursor.fetchall()]
    if columns and "cv_source_name" not in columns:
        cursor.execute("DROP TABLE IF EXISTS evaluations")
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            recruiter_id TEXT,
            candidate_name TEXT,
            overall_score REAL,
            recommendation TEXT,
            human_override TEXT,
            override_notes TEXT,
            cv_source_name TEXT,
            jd_source_name TEXT,
            dynamic_rule_config TEXT,
            deterministic_analysis TEXT,
            ai_evaluations TEXT,
            evidence_snippets TEXT,
            model_version TEXT,
            logic_version TEXT
        )
    """)
    conn.commit()
    conn.close()


# ------------------------------------------------------------------------------
# HELPER & DETERMINISTIC MATH ENGINE
# ------------------------------------------------------------------------------
def format_time_gap(value):
    try:
        if isinstance(value, str) and not value.replace(".", "", 1).isdigit():
            return value
        val = float(value)
        if val < 1.0 and val > 0:
            months = round(val * 12)
            return f"{months} Month" if months <= 1 else f"{months} Months"
        elif val >= 1.0:
            return f"{val:.1f} Yrs"
        else:
            return "0.0 Yrs"
    except (ValueError, TypeError):
        return str(value)


def _normalize_year(y_str: str) -> int | None:
    y = int(y_str)
    if len(y_str) == 2:
        y = 1900 + y if y >= 70 else 2000 + y
    return y if 1950 <= y <= 2035 else None


def parse_date_str(date_str: str, is_end: bool = False):
    if not date_str:
        return None

    s = str(date_str).strip().lower()
    s = re.sub(r"[`'’‘]", "", s)

    # 1. Present / ongoing markers
    if any(
        re.search(rf"\b{kw}\b", s)
        for kw in [
            "present",
            "current",
            "till date",
            "to date",
            "continuing",
            "ongoing",
            "now",
            "today",
        ]
    ):
        return datetime.datetime.now()

    # 2. If a range string slipped into a single field (e.g., "05/2018 - 07/2024" or "2018 to 2022")
    range_parts = re.split(r"\s*(?:–|—|-|to|until|through)\s*", s)
    if len(range_parts) >= 2 and any(re.search(r"\d{2,4}", p) for p in range_parts):
        target_part = range_parts[-1] if is_end else range_parts[0]
        if target_part != s:
            return parse_date_str(target_part, is_end=is_end)

    # 3. Quarter formats like "Q1 2022" or "2022 Q3"
    q_match = re.search(r"\bq([1-4])\b.*?(\b\d{4}\b)", s) or re.search(
        r"(\b\d{4}\b).*?\bq([1-4])\b", s
    )
    if q_match:
        groups = q_match.groups()
        q_num = int(groups[0] if groups[0] in ["1", "2", "3", "4"] else groups[1])
        yr = _normalize_year(
            groups[1] if groups[0] in ["1", "2", "3", "4"] else groups[0]
        )
        if yr:
            q_month = {
                1: 1 if not is_end else 3,
                2: 4 if not is_end else 6,
                3: 7 if not is_end else 9,
                4: 10 if not is_end else 12,
            }[q_num]
            return datetime.datetime(yr, q_month, 1)

    # 4. YYYY-MM or YYYY/MM or YYYY.MM
    ym_match = re.search(r"\b(19\d{2}|20\d{2})[/\-.](\d{1,2})\b", s)
    if ym_match:
        yr = _normalize_year(ym_match.group(1))
        mo = int(ym_match.group(2))
        if yr and 1 <= mo <= 12:
            return datetime.datetime(yr, mo, 1)

    # 5. MM/YYYY or MM-YYYY or MM.YYYY (including 2-digit year)
    my_match = re.search(r"\b(\d{1,2})[/\-.](\d{2,4})\b", s)
    if my_match:
        mo = int(my_match.group(1))
        yr = _normalize_year(my_match.group(2))
        if yr and 1 <= mo <= 12:
            return datetime.datetime(yr, mo, 1)

    # 6. English month name/abbreviation + Year (e.g., "May 2020", "Sept 2019", "2020 Aug")
    for m_key, m_val in MONTH_MAP.items():
        if re.search(rf"\b{re.escape(m_key)}\b", s):
            yr_match = re.search(r"\b(\d{2,4})\b", s)
            if yr_match:
                yr = _normalize_year(yr_match.group(1))
                if yr:
                    return datetime.datetime(yr, m_val, 1)

    # 7. Standalone 4-digit year (e.g., "2018")
    yr_only = re.search(r"\b(19\d{2}|20\d{2})\b", s)
    if yr_only:
        yr = _normalize_year(yr_only.group(1))
        if yr:
            return datetime.datetime(yr, 12 if is_end else 1, 1)

    return None


def calculate_deterministic_timeline(timeline_data: dict) -> dict:
    def build_intervals(role_list):
        intervals = []
        for item in role_list:
            start_dt = parse_date_str(item.get("start", ""), is_end=False)
            end_dt = parse_date_str(item.get("end", ""), is_end=True)
            if start_dt and end_dt and start_dt <= end_dt:
                months = (
                    (end_dt.year - start_dt.year) * 12
                    + (end_dt.month - start_dt.month)
                    + 1
                )
                if 0 < months <= 600:
                    intervals.append((start_dt, end_dt))
        return intervals

    def merge_intervals(intervals):
        if not intervals:
            return []
        intervals = sorted(intervals, key=lambda x: x[0])
        merged = [list(intervals[0])]
        for start, end in intervals[1:]:
            if start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    ft_periods = build_intervals(timeline_data.get("fulltime_roles", []))
    in_periods = build_intervals(timeline_data.get("internship_roles", []))
    merged_ft = merge_intervals(ft_periods)
    merged_in = merge_intervals(in_periods)

    ft_months = sum(
        (e.year - s.year) * 12 + (e.month - s.month) + 1 for s, e in merged_ft
    )
    in_months = sum(
        (e.year - s.year) * 12 + (e.month - s.month) + 1 for s, e in merged_in
    )

    total_years = round(ft_months / 12.0, 1)
    intern_years = round(in_months / 12.0, 1)

    stated_exp = float(timeline_data.get("stated_total_experience_years", 0.0) or 0.0)
    if total_years == 0.0 and stated_exp > 0.0:
        total_years = round(stated_exp, 1)

    exp_gaps = []
    for i in range(len(merged_ft) - 1):
        curr_end = merged_ft[i][1]
        next_start = merged_ft[i + 1][0]
        if next_start > curr_end:
            gap_m = (
                (next_start.year - curr_end.year) * 12
                + (next_start.month - curr_end.month)
                - 1
            )
            if gap_m >= 3:
                exp_gaps.append(
                    f"Gap of {gap_m} months between {curr_end.strftime('%b %Y')} and {next_start.strftime('%b %Y')}"
                )

    if not exp_gaps:
        exp_gaps = ["No major experience gaps found"]

    edu_end_dates = [
        parse_date_str(edu.get("end", ""), is_end=True)
        for edu in timeline_data.get("education_entries", [])
    ]
    edu_end_dates = [d for d in edu_end_dates if d]
    edu_end_date = max(edu_end_dates) if edu_end_dates else None
    education_to_job_gap_str = "0 Months (Seamless)"
    all_work_starts = [s for s, _ in merged_ft] + [s for s, _ in merged_in]

    if edu_end_date and all_work_starts:
        first_work_start = min(all_work_starts)
        if first_work_start > edu_end_date:
            total_gap_months = (
                (first_work_start.year - edu_end_date.year) * 12
                + (first_work_start.month - edu_end_date.month)
                - 1
            )
            if total_gap_months >= 2:
                years = total_gap_months // 12
                months = total_gap_months % 12
                parts = []
                if years > 0:
                    parts.append(f"{years} {'Year' if years == 1 else 'Years'}")
                if months > 0:
                    parts.append(f"{months} {'Month' if months == 1 else 'Months'}")
                education_to_job_gap_str = (
                    " ".join(parts) if parts else "0 Months (Seamless)"
                )

    return {
        "internship_experience_years": intern_years,
        "fulltime_experience_years": total_years,
        "total_experience_years": total_years,
        "experience_gaps": exp_gaps,
        "education_gaps": ["No education gaps found"],
        "education_to_job_gap": education_to_job_gap_str,
    }
