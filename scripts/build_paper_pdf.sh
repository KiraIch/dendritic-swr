#!/usr/bin/env bash
# Build paper/PAPER_SUBMISSION.pdf from paper/PAPER_SUBMISSION.md (pandoc + tectonic).
# Usage: scripts/build_paper_pdf.sh [mainfont]
# Default font is Latin Modern (best text extraction for reviewers); pass a system font name to override.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FONT="${1:-}"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT
cp -r "${ROOT}/paper/figures" "${TMP}/figures"
python3 -I - "${ROOT}" "${TMP}" "${FONT}" <<'PY'
import sys
root, tmp, FONT = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(f"{root}/paper/PAPER_SUBMISSION.md", encoding="utf8").read()
body = s[: s.index("## References")]
lines = body.split("\n")
title = lines[0].lstrip("# ").strip()
body = "\n".join(lines[1:])
body = body[body.index("## Abstract"):]
import re
if not FONT:
    for a, b in [("(↓", "(lower is better"), ("(↑", "(higher is better"), ("↑", "up"), ("↓", "down"), ("≈", "approx. "), ("≥", ">="), ("≤", "<="), ("λ", "lambda"), ("α", "alpha"), ("β", "beta"), ("−", "-"), ("→", "->")]:
        body = body.replace(a, b)
body = re.sub(r"!\[Figure \d\]\(", "![](", body)
hdr = f'''---
title: "{title}"
author: "ChiaAn Lin (corresponding: ntuhibiki@gmail.com; ORCID 0009-0008-2034-1781)"
bibliography: {root}/papers/references.bib
link-citations: true
geometry: margin=2.2cm
fontsize: 10pt
colorlinks: true
header-includes:
  - \\usepackage{{xurl}}
  - \\emergencystretch=3em
  - \\sloppy
---

*Master Program for Health and Intelligent Medicine, National Taiwan University*

'''
open(f"{tmp}/paper.md", "w", encoding="utf8").write(hdr + body + "\n\n# References\n\n::: {#refs}\n:::\n")
PY
cd "${TMP}"
FONT_ARGS=()
[ -n "${FONT}" ] && FONT_ARGS=(-V mainfont="${FONT}")
pandoc paper.md --lua-filter "${ROOT}/scripts/breakable_code.lua" --citeproc --pdf-engine=tectonic "${FONT_ARGS[@]+"${FONT_ARGS[@]}"}" -o "${ROOT}/paper/PAPER_SUBMISSION.pdf"
echo "wrote ${ROOT}/paper/PAPER_SUBMISSION.pdf (font: ${FONT:-Latin Modern})"
