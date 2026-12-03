# Paper

`main.tex` is the technical report, in arXiv-ready LaTeX. Its tables come from the committed reports and are regenerated with:

```bash
python -m paper.make_tables
```

## Build a PDF

- **Overleaf:** upload `main.tex`, `refs.bib` and the `tables/` folder, then compile with pdfLaTeX.
- **Locally:** `latexmk -pdf main.tex`, or `pdflatex main && bibtex main && pdflatex main && pdflatex main`.

## Before submitting

- Replace `AUTHOR NAME` in `main.tex` with your name.
- **arXiv:**
  - Upload the same files, together with the `.bbl` that the build produces.
  - Suggested primary category: cs.IR.
  - Licence: CC BY 4.0, which matches the repository content licence.

`POST.md` holds plain-language versions for LinkedIn and X.
