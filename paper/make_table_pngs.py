#!/usr/bin/env python
"""Render each Table in post.tex as a standalone PNG (booktabs, matching the paper),
so the LessWrong markdown can embed them as images instead of fragile md tables."""
import re, subprocess, os, sys

TEX = open("post.tex").read()
OUT = "figures/tables"
SC = "/private/tmp/claude-501/-Users-unrulyabstractions-work-bluedot-tais-project-2026/ed6a979c-ae8f-45e2-acda-060778dc8276/scratchpad/tbl"
os.makedirs(SC, exist_ok=True)

# (label, output basename)
TABLES = [
    ("tab:orgs",    "table_organisms"),
    ("tab:sources", "table_sources"),
    ("tab:drift",   "table_drift"),
    ("tab:excess",  "table_excess"),
    ("tab:field",   "table_field"),
]

# Size the caption minipage to the table's OWN width (via a savebox), so nothing is
# clipped and the caption wraps to the table width.
PRE = r"""\documentclass[border=8pt]{standalone}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{url}
\usepackage[T1]{fontenc}
\newsavebox\tbox
\begin{document}
\sbox\tbox{\small %s}%%
\begin{minipage}{\wd\tbox}
\usebox\tbox
\\[7pt]
{\footnotesize %s\par}
\end{minipage}
\end{document}
"""

# each table environment as its own minimal block, then pick the one holding each label
BLOCKS = re.findall(r"\\begin\{table\}.*?\\end\{table\}", TEX, re.S)

# table numbers so \ref{} in captions resolves (standalone has no cross-refs)
NUM = {lab: str(i + 1) for i, (lab, _) in enumerate(TABLES)}

for label, base in TABLES:
    block = next(b for b in BLOCKS if label in b)
    tabular = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", block, re.S).group(0)
    cap = re.search(r"\\caption\{(.*?)\}\s*\\label", block, re.S).group(1).strip()
    cap = re.sub(r"\\ref\{(tab:[a-z]+)\}", lambda m: NUM.get(m.group(1), "?"), cap)
    src = PRE % (tabular, cap)
    tf = f"{SC}/{base}.tex"
    open(tf, "w").write(src)
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                        "-output-directory", SC, tf], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"FAILED {base}:\n" + r.stdout[-1200:]); continue
    # to PNG (paper/figures) at 220 dpi
    subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile",
                    f"{SC}/{base}.pdf", f"{OUT}/{base}"], check=True)
    print(f"wrote {OUT}/{base}.png")
