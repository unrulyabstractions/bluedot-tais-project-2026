#!/usr/bin/env python
"""Render each Table in post.tex as a standalone PNG (booktabs, matching the paper),
so the LessWrong markdown can embed them as images instead of fragile md tables."""
import re, subprocess, os, sys

TEX = open("post.tex").read()
OUT = "figures"
SC = "/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad/tbl"
os.makedirs(SC, exist_ok=True)

# (label, output basename, varwidth)
TABLES = [
    ("tab:orgs",    "table_organisms", "17cm"),
    ("tab:sources", "table_sources",   "12cm"),
    ("tab:drift",   "table_drift",     "13cm"),
    ("tab:excess",  "table_excess",    "13cm"),
    ("tab:field",   "table_field",     "14cm"),
]

PRE = r"""\documentclass[border=8pt,varwidth=%s]{standalone}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage[T1]{fontenc}
\begin{document}
\centering
%s
\end{document}
"""

for label, base, vw in TABLES:
    # grab the whole table environment containing this label
    m = re.search(r"\\begin\{table\}.*?" + re.escape(label) + r".*?\\end\{table\}", TEX, re.S)
    block = m.group(0)
    tabular = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", block, re.S).group(0)
    cap = re.search(r"\\caption\{(.*?)\}\s*\\label", block, re.S).group(1).strip()
    body = ("{\\small\n" + tabular + "\n}\n\\\\[7pt]\n{\\footnotesize " + cap + "\\par}")
    src = PRE % (vw, body)
    tf = f"{SC}/{base}.tex"
    open(tf, "w").write(src)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        "-output-directory", SC, tf], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAILED {base}:\n" + r.stdout[-1500:]); sys.exit(1)
    # to PNG (paper/figures) at 220 dpi
    subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile",
                    f"{SC}/{base}.pdf", f"{OUT}/{base}"], check=True)
    print(f"wrote {OUT}/{base}.png")
