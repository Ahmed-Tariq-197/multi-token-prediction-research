# Paper (IEEE two-column draft)

```powershell
# needs a LaTeX install with IEEEtran (MiKTeX/TeX Live) -- Ubuntu: apt install latexmk texlive-publishers texlive-latex-recommended
Set-Location paper
latexmk -pdf main.tex          # or: pdflatex main; bibtex main; pdflatex main; pdflatex main
```
* Red `[TODO: ...]` marks everything that is not yet measured or decided. **Never replace a TODO with a number that did not
  come from `scripts/aggregate_results.py`.** Search for `TODO` before every submission: none may remain.
* Table II is generated: `python scripts/aggregate_results.py --runs runs --out results/phase1` writes
  `results/phase1/results_table.tex`, which `main.tex` picks up automatically (placeholder otherwise).
* `references.bib` records provenance per entry: `[read]` (opened and read), `[listed]` (confirmed via another paper's
  reference list), `[memory]` (**verify before submission**).
* Build artifacts (`*.aux`, `*.pdf`, ...) are git-ignored; submit the PDF built from the tagged commit.
* Phase 2 requires 4-6 pages excluding references and additional sections (Results, Ablations, Discussion): extend this file.
