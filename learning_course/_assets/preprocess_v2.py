#!/usr/bin/env python3
"""Preprocess Markdown for the redesigned PDF.

Differences from v1 (preprocess_for_pdf.py):
- Keeps the *section-prefix* emojis (🔁 ✨ 🧒 📚 🔑 💻 🧠 🎤 ❓ 🃏 📖 🔗
  🎯 ⏱ 📋 🛠 📝 🎓 🔥 🎨) so the Lua filter can identify section types.
- Strips decorative emojis from body text (📌 💡 🔙 🔜 etc.).
- Replaces arrows and a few other glyphs with ASCII fallbacks where
  Charter lacks a glyph.
- Extracts metadata (day number, topic, type, time, phase) and emits
  it as a JSON sidecar on stderr — so the shell driver can pass it
  via -V flags to pandoc.

CLI:
    preprocess_v2.py INPUT.md
prints cleaned Markdown to stdout, JSON metadata to stderr (last line).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# --- Section-prefix emojis we MUST keep --------------------------------
SECTION_EMOJIS = {
    "🔁", "✨", "🧒", "📚", "🔑", "💻", "🧠", "🎤",
    "❓", "🃏", "📖", "🔗", "🎯", "⏱", "📋", "🛠",
    "📝", "🎓", "🔥", "🎨",
}

# Decorative emojis we want to remove from body text.
DECORATIVE_PATTERN = re.compile(
    r"[\U0001F300-\U0001F5FF"
    r"\U0001F600-\U0001F64F"
    r"\U0001F680-\U0001F6FF"
    r"\U0001F1E0-\U0001F1FF"
    r"\U0001F900-\U0001F9FF"
    r"\U0001F000-\U0001F02F"   # mahjong / playing-card glyphs (🃏 sits here)
    r"\U0001F0A0-\U0001F0FF"   # extended playing cards
    r"\U0001F7E0-\U0001F7FF"   # colored circles / squares
    r"\U00002B00-\U00002BFF"   # arrows, large squares
    r"\U00002300-\U000023FF"   # misc technical (⏭ ⏱ etc.)
    r"\U00002600-\U000027BF]"
)

# Math/special symbols not in Charter that we replace with ASCII fallbacks.
SYMBOL_MAP = {
    "\ufe0f": "",      # variation selector (emoji presentation)
    "\u200d": "",      # zero-width joiner
    "↔": " <-> ",
    "⟺": " <=> ",
    "⟹": " ==> ",
    "⟸": " <== ",
    "№": "No.",
    "⁰": "^0", "¹": "^1", "²": "^2", "³": "^3", "⁴": "^4",
    "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9",
    "₀": "_0", "₁": "_1", "₂": "_2", "₃": "_3", "₄": "_4",
    "₅": "_5", "₆": "_6", "₇": "_7", "₈": "_8", "₉": "_9",
    "⁻": "-",
    "⇄": " <-> ",
    "≡": " == ",
    "≪": " << ",
    "≫": " >> ",
    "⊗": " (x) ",
    "⏭": ">>",
    "⬜": "[ ]",
    "⬛": "[X]",
    "∝": " ~ ",
    "∈": " in ",
    "∉": " not in ",
    "∀": " for all ",
    "∃": " exists ",
    "∅": " empty set ",
    "∪": " U ",
    "∩": " ∩ ",       # this one is in Charter? leave as-is
    "⊆": " subset= ",
    "⊂": " subset ",
    "∇": " grad ",
    "∂": " d ",
    "∑": " sum ",
    "∏": " prod ",
    "√": " sqrt",
    "∞": " inf ",
    "𝒪": "O",
    "𝒫": "P",
    "𝓛": "L",
    "ℝ": "R",
    "ℕ": "N",
    "ℤ": "Z",
    "ℚ": "Q",
    "ℂ": "C",
}

ARROW_MAP = {
    "→": " -> ",
    "←": " <- ",
    "↑": " ^ ",
    "↓": " v ",
    "⇒": " => ",
    "⇐": " <= ",
    "≈": " ~ ",
    "≠": " != ",
    "≤": " <= ",
    "≥": " >= ",
    "×": "x",
    "·": " * ",
    "•": "-",
    "‖": "||",
}

# Map day-number ranges to phase numbers + colors + names.
PHASE_TABLE = [
    (range(1, 9),   1, "B8D4E0", "Foundations"),
    (range(9, 12),  2, "C8B8D4", "Math + Calibration"),
    (range(12, 32), 3, "C0D4B8", "Active Learning"),
    (range(32, 37), 4, "E8C8A8", "Statistics"),
    (range(37, 48), 5, "D4A89C", "Databricks Pipeline"),
    (range(48, 55), 6, "D4C088", "PhD Synthesis"),
]

DAY_HEADER_RE = re.compile(r"^#\s*День\s*(\d+)\s*(?:\[[^\]]*\])?\s*[:.]?\s*(.*)$", re.MULTILINE)


def detect_type(filename: str, title: str) -> str:
    """Return the day type label, uppercase, Ukrainian."""
    name = filename.lower()
    tlow = title.lower()
    if "project" in name or "проєкт" in tlow:
        return "ПРОЄКТ"
    if "review" in name or "review" in tlow or "огляд" in tlow:
        return "REVIEW"
    if "math" in name or "матем" in tlow:
        return "МАТЕМАТИКА"
    return "ТЕОРІЯ"


def detect_time(filename: str, day_type: str) -> str:
    if day_type == "ПРОЄКТ":
        return "120 хв"
    if day_type == "REVIEW":
        return "60 хв"
    return "90 хв"


def phase_for(day_num: int) -> tuple[int, str, str]:
    for rng, pnum, color, name in PHASE_TABLE:
        if day_num in rng:
            return pnum, color, name
    return 1, "B8D4E0", "Foundations"


def strip_decorative_emojis(text: str) -> str:
    """Remove all emojis EXCEPT a section-prefix emoji at start of H2 line.

    Section emojis appearing mid-paragraph (e.g. "> 🎯 TL;DR:") are decorative
    and Charter font cannot render them. We protect H2-prefix emojis line
    by line.
    """
    out_lines = []
    for line in text.split("\n"):
        if line.startswith("## "):
            # Strip emojis in the rest of the heading line ONLY beyond the
            # first emoji that is in SECTION_EMOJIS.
            after_hash = line[3:]
            # If the heading begins with a section emoji, keep that emoji
            # but strip ANY other emoji in the line.
            kept_prefix = ""
            rest = after_hash
            for emoji in SECTION_EMOJIS:
                if after_hash.startswith(emoji):
                    kept_prefix = emoji
                    rest = after_hash[len(emoji):]
                    break
            rest = DECORATIVE_PATTERN.sub("", rest)
            out_lines.append("## " + kept_prefix + rest)
        else:
            out_lines.append(DECORATIVE_PATTERN.sub("", line))
    return "\n".join(out_lines)


def replace_arrows(text: str) -> str:
    for a, b in ARROW_MAP.items():
        text = text.replace(a, b)
    return text


def replace_symbols(text: str) -> str:
    for a, b in SYMBOL_MAP.items():
        text = text.replace(a, b)
    return text


def clean_md(text: str) -> str:
    text = strip_decorative_emojis(text)
    text = replace_arrows(text)
    text = replace_symbols(text)
    # Normalize heading hash spacing (always exactly one space)
    text = re.sub(r"^(#+) +", r"\1 ", text, flags=re.MULTILINE)
    # Ensure blank line BEFORE bullet lists (so pandoc parses them)
    text = re.sub(r"(^## .+$)\n(- )", r"\1\n\n\2", text, flags=re.MULTILINE)
    text = re.sub(r"(^### .+$)\n(- )", r"\1\n\n\2", text, flags=re.MULTILINE)
    text = re.sub(r"(^## .+$)\n(\d+\. )", r"\1\n\n\2", text, flags=re.MULTILINE)
    return text


def extract_metadata(text: str, filename: str) -> dict:
    m = DAY_HEADER_RE.search(text)
    day_num = 0
    title = ""
    topic = ""
    if m:
        day_num = int(m.group(1))
        title_full = m.group(2).strip()
        # Title may be "Sentiment classification та IMDb як бенчмарк".
        # We don't have a clean topic field, so we treat the title as topic
        # and let the H1 in the document act as the main title.
        title = title_full
        topic = title_full
    p_num, p_color, p_name = phase_for(day_num)
    day_type = detect_type(filename, title)
    day_time = detect_time(filename, day_type)
    return {
        "daynum": f"{day_num:02d}",
        "daytopic": topic,
        "daytype": day_type,
        "daytime": day_time,
        "phasenum": str(p_num),
        "phasecolor": p_color,
        "phasename": p_name,
    }


def main():
    if len(sys.argv) != 2:
        print("usage: preprocess_v2.py INPUT.md", file=sys.stderr)
        sys.exit(2)
    path = Path(sys.argv[1])
    raw = path.read_text(encoding="utf-8")
    meta = extract_metadata(raw, path.name)
    cleaned = clean_md(raw)
    sys.stdout.write(cleaned)
    # Emit metadata as last line on stderr in a recognizable form.
    sys.stderr.write("META_JSON: " + json.dumps(meta, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
