"""Aggregate all flashcards from learning_course/*.md into a single CSV.

Parses '## 🃏 Flashcards' sections of theory/project days and
'## 🃏 Блок 2' Markdown tables of review days. Writes:
  learning_course/flashcards/all_flashcards.csv

Schema: day, topic, question, answer, difficulty
"""
import csv
import glob
import os
import re


COURSE_DIR = os.path.join(os.path.dirname(__file__))
OUT_CSV = os.path.join(COURSE_DIR, "flashcards", "all_flashcards.csv")


def parse_day(filepath: str):
    """Extract day number and topic slug from filename."""
    basename = os.path.basename(filepath)
    m = re.match(r"(\d+)_(.+)\.md", basename)
    if not m:
        return None, None
    return int(m.group(1)), m.group(2)


def extract_flashcard_sections(content: str):
    """Find all sections containing flashcard tables.

    Catches:
      - '## 🃏 Flashcards' (theory/project days)
      - '## 🃏 Блок 2: Flashcard ...' (review days)
    """
    sections = []
    # Theory/project: '## 🃏 Flashcards[...optional suffix...]' until next '##'
    for m in re.finditer(
        r"## 🃏 Flashcards[^\n]*\n+(.*?)(?=\n## |\Z)",
        content,
        flags=re.DOTALL,
    ):
        sections.append(m.group(1))
    # Review days: '## 🃏 Блок N:' until next '## ' (excluding 🃏 subsections)
    for m in re.finditer(
        r"## 🃏 Блок \d+[^\n]*\n+(.*?)(?=\n## [^🃏]|\Z)",
        content,
        flags=re.DOTALL,
    ):
        sections.append(m.group(1))
    return sections


def parse_table_rows(section: str):
    """Parse Markdown table; return [(question, answer), ...]."""
    rows = []
    for line in section.split("\n"):
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if len(parts) < 2:
            continue
        first = parts[0]
        # Skip header / separator rows
        if first in ("Q", "#", "---", ":---", "---:") or first.startswith("-"):
            continue
        if first.lower() in ("q", "question", "питання"):
            continue
        # Some review tables have columns: # | Q | A — strip leading number
        if first.isdigit() and len(parts) >= 3:
            question, answer = parts[1], parts[2]
        else:
            question, answer = parts[0], parts[1]
        if not question or not answer:
            continue
        rows.append((question, answer))
    return rows


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    rows_out = []
    md_files = sorted(glob.glob(os.path.join(COURSE_DIR, "[0-9]*_*.md")))
    for fp in md_files:
        day, topic = parse_day(fp)
        if day is None:
            continue
        with open(fp, "r", encoding="utf-8") as f:
            content = f.read()
        sections = extract_flashcard_sections(content)
        for section in sections:
            for q, a in parse_table_rows(section):
                rows_out.append({
                    "day": day,
                    "topic": topic,
                    "question": q,
                    "answer": a,
                    "difficulty": "medium",
                })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["day", "topic", "question", "answer", "difficulty"],
        )
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"Wrote {len(rows_out)} flashcards to {OUT_CSV}")


if __name__ == "__main__":
    main()
