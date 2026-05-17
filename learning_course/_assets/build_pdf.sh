#!/usr/bin/env bash
# Build one PDF for a single learning_course day file.
# Usage: build_pdf.sh INPUT.md OUTPUT.pdf
set -euo pipefail

INPUT="${1:?need input md file}"
OUTPUT="${2:?need output pdf file}"

export PATH="/Library/TeX/texbin:$PATH"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ASSETS="$ROOT/learning_course/_assets"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

CLEAN_MD="$TMPDIR/clean.md"
META_FILE="$TMPDIR/meta.json"

# Run preprocessor: stdout = cleaned md, stderr contains "META_JSON: {...}"
python3 "$ASSETS/preprocess_v2.py" "$INPUT" > "$CLEAN_MD" 2> "$TMPDIR/stderr.log"

# Extract metadata line
grep '^META_JSON: ' "$TMPDIR/stderr.log" | sed 's/^META_JSON: //' > "$META_FILE"

# Parse JSON via python and export each field on its own line.
python3 - "$META_FILE" > "$TMPDIR/meta.env" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
for k in ("daynum", "daytopic", "daytype", "daytime", "phasenum", "phasecolor", "phasename"):
    print(f"{k.upper()}::{m[k]}")
PYEOF

DAYNUM=$(awk -F'::' '/^DAYNUM::/{print $2}' "$TMPDIR/meta.env")
DAYTOPIC=$(awk -F'::' '/^DAYTOPIC::/{sub(/^DAYTOPIC::/, ""); print}' "$TMPDIR/meta.env")
DAYTYPE=$(awk -F'::' '/^DAYTYPE::/{print $2}' "$TMPDIR/meta.env")
DAYTIME=$(awk -F'::' '/^DAYTIME::/{sub(/^DAYTIME::/, ""); print}' "$TMPDIR/meta.env")
PHASENUM=$(awk -F'::' '/^PHASENUM::/{print $2}' "$TMPDIR/meta.env")
PHASECOLOR=$(awk -F'::' '/^PHASECOLOR::/{print $2}' "$TMPDIR/meta.env")
PHASENAME=$(awk -F'::' '/^PHASENAME::/{sub(/^PHASENAME::/, ""); print}' "$TMPDIR/meta.env")

# Extract title from H1 if present (first line starting with "# ").
TITLE=$(awk 'NR==1 && /^# /{sub(/^# */, ""); print; exit}' "$CLEAN_MD")
if [ -z "$TITLE" ]; then
  TITLE="День ${DAYNUM}"
fi

# LaTeX-escape special characters in any field interpolated into raw TeX.
# pandoc -V passes the value through as a raw LaTeX string.
latex_escape() {
  printf '%s' "$1" | sed -e 's/\\/\\textbackslash{}/g' \
                         -e 's/&/\\&/g' \
                         -e 's/%/\\%/g' \
                         -e 's/#/\\#/g' \
                         -e 's/_/\\_/g' \
                         -e 's/\$/\\$/g'
}
TITLE=$(latex_escape "$TITLE")
DAYTOPIC=$(latex_escape "$DAYTOPIC")
PHASENAME_ESC=$(latex_escape "$PHASENAME")

# Build a small extra header that defines the metadata commands and the
# PhaseColor color (so we don't have to escape it through pandoc -V).
EXTRA_HDR="$TMPDIR/extra_header.tex"
cat > "$EXTRA_HDR" <<EOF
\\definecolor{PhaseColor}{HTML}{${PHASECOLOR}}
\\renewcommand{\\DayNum}{${DAYNUM}}
\\renewcommand{\\DayTopic}{${DAYTOPIC}}
\\renewcommand{\\DayType}{${DAYTYPE}}
\\renewcommand{\\DayTime}{${DAYTIME}}
\\renewcommand{\\PhaseNum}{${PHASENUM}}
\\renewcommand{\\PhaseName}{${PHASENAME_ESC}}
EOF
# Strip H1 from the body so it doesn't appear twice (title page + first section).
BODY_MD="$TMPDIR/body.md"
awk 'NR==1 && /^# /{next} {print}' "$CLEAN_MD" > "$BODY_MD"

pandoc "$BODY_MD" \
  --pdf-engine=xelatex \
  --include-in-header="$ASSETS/pdf_design.tex" \
  --include-in-header="$EXTRA_HDR" \
  --lua-filter="$ASSETS/section_filter.lua" \
  -V mainfont="Charter" \
  -V sansfont="Avenir Next" \
  -V monofont="Menlo" \
  -V lang=uk-UA \
  -V geometry:paperwidth=210mm,paperheight=297mm \
  -V geometry:top=2.2cm,bottom=2.2cm,inner=2.5cm,outer=3.8cm \
  -V colorlinks=true \
  -V linkcolor=LinkColor \
  -V title="$TITLE" \
  --toc --toc-depth=2 \
  -o "$OUTPUT"
