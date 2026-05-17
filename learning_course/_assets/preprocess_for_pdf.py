#!/usr/bin/env python3
"""Preprocess Markdown for PDF: strip emojis, fix arrows, clean whitespace."""
import re
import sys

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U0001F900-\U0001F9FF"
    "\U0001F000-\U0001F02F"
    "\U0001F0A0-\U0001F0FF"
    "\U0001F300-\U0001F3FF"
    "\U00002600-\U000027BF"
    "\U0001F200-\U0001F2FF"
    "]+",
    flags=re.UNICODE,
)

ARROW_MAP = {"→": " -> ", "←": " <- ", "↑": " ^ ", "↓": " v ", "⇒": " => ", "⇐": " <= "}

def preprocess(text: str) -> str:
    text = EMOJI_PATTERN.sub("", text)
    for a, b in ARROW_MAP.items():
        text = text.replace(a, b)
    text = re.sub(r"^(#+) +", r"\1 ", text, flags=re.MULTILINE)
    text = re.sub(r"\*\* +", "**", text)
    text = re.sub(r" +\*\*", "**", text)
    return text

if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        print(preprocess(f.read()))
