import html
import re


# Converts paper/main.tex (the LaTeX subset it uses) into paper/build/paper.html
# for printing to PDF, so the PDF has exactly the text and tables of the LaTeX.
# Run from the repository root:  python -m paper.build_html
# With a name: python -c "from paper.build_html import main; main('Your Name')"
# Then print with a browser, e.g. msedge --headless --print-to-pdf=paper.pdf paper.html

SYMBOLS = [
    (r"\{", "&#123;"), (r"\}", "&#125;"),
    (r"\sqrt{\kappa}", "√κ"), (r"\sqrt\kappa", "√κ"), (r"\bar v", "v̄"), (r"\sigma_D^2", "σ<sub>D</sub><sup>2</sup>"),
    (r"\sigma\!", "σ"), (r"\sigma", "σ"), (r"\gamma_c", "γ<sub>c</sub>"), (r"\beta_c", "β<sub>c</sub>"),
    (r"\tau_q", "τ<sub>q</sub>"), (r"\alpha_q", "α<sub>q</sub>"), (r"x_d", "x<sub>d</sub>"),
    (r"\gamma", "γ"), (r"\beta", "β"), (r"\tau", "τ"), (r"\alpha", "α"), (r"\kappa", "κ"),
    (r"\lambda", "λ"), (r"\times", "×"), (r"\in", "∈"), (r"\ge", "≥"), (r"\mathrm{Var}", "Var"),
    (r"\mathrm{round}", "round"), (r"\text{", "{"), (r"\big(", "("), (r"\big)", ")"),
    (r"\,", " "), (r"\;", " "), (r"\!", ""), ("^{-8}", "<sup>−8</sup>"), (r"10^{-16}", "10<sup>−16</sup>"),
]


def math(expression):
    for old, new in SYMBOLS:
        expression = expression.replace(old, new)
    expression = re.sub(r"_\{?(\w+)\}?", r"<sub>\1</sub>", expression)
    expression = expression.replace("{", "").replace("}", "").replace("-", "−")
    return f"<i>{expression}</i>" if len(expression) < 3 else expression


def load_bib(path):
    entries = {}
    for key, body in re.findall(r"@\w+\{([^,]+),(.*?)\n\}", open(path).read(), re.S):
        fields = dict(re.findall(r"(\w+)\s*=\s*[{\"](.*?)[}\"],?\s*$", body, re.M))
        entries[key] = {k.lower(): v for k, v in fields.items()}
    return entries


def clean(text):
    text = re.sub(r"\{\\[\"'](\w)\}", lambda m: {"a": "ä", "o": "ö", "e": "é", "u": "ü"}.get(m.group(1), m.group(1)), text)
    text = text.replace("{\\\"\\i}", "ï").replace("\\&", "&").replace("{", "").replace("}", "")
    return text


def reference(entry):
    names = [a.strip() for a in clean(entry.get("author", "")).replace("\n", " ").split(" and ")]
    names = [" ".join(reversed([p.strip() for p in n.split(",", 1)])) if "," in n else n for n in names]
    authors = ", ".join(names[:6]) + (" et al." if len(names) > 6 else "")
    title = clean(entry.get("title", ""))
    title += "" if title.endswith(("?", ".", "!")) else "."
    venue = (entry.get("journal") or entry.get("booktitle") or entry.get("publisher")
             or (f"arXiv:{entry['eprint']}" if "eprint" in entry else ""))
    details = [f"<i>{clean(venue)}</i>"] if venue else []
    if "volume" in entry:
        details.append(entry["volume"] + (f"({entry['number']})" if "number" in entry else ""))
    if "pages" in entry:
        details.append(entry["pages"].replace("--", "–"))
    link = f"https://doi.org/{entry['doi']}" if "doi" in entry else entry.get("url", "")
    return (f"{authors} ({entry.get('year', '')}). {title}" + (" " + ", ".join(details) + "." if details else "")
            + (f' <a href="{link}">{link}</a>' if link else ""))


def inline(text, cites):
    text = text.replace("~", " ").replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
    text = re.sub(r"\$([^$]+)\$", lambda m: "\x00" + math(m.group(1)) + "\x01", text)
    text = text.replace("\\%", "%").replace("\\&", "&amp;").replace("\\_", "_").replace("\\'e", "é").replace("Touch\\'e", "Touché")

    def cite(match):
        keys = [k.strip() for k in match.group(1).split(",")]
        numbers = []
        for key in keys:
            if key not in cites:
                cites.append(key)
            numbers.append(str(cites.index(key) + 1))
        return "[" + ", ".join(numbers) + "]"

    text = re.sub(r"\\cite[pt]?\{([^}]+)\}", cite, text)
    text = re.sub(r"\\url\{([^}]+)\}", r'<a href="\1">\1</a>', text)
    text = re.sub(r"\\texttt\{([^}]+)\}", r"<code>\1</code>", text)
    text = re.sub(r"\\textbf\{([^}]+)\}", r"<b>\1</b>", text)
    text = re.sub(r"\\emph\{([^}]+)\}", r"<i>\1</i>", text)
    text = re.sub(r"\\(?:S)\\ref\{[^}]+\}", "§", text)
    text = text.replace("\\S", "§")
    return text.replace("\x00", "").replace("\x01", "")


def table(path, columns, caption, number):
    rows = []
    for line in open(path).read().splitlines():
        cells = [inline(c.strip(), []) for c in line.rstrip("\\ ").split("&")]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    head = "".join(f"<th>{c}</th>" for c in columns)
    return f'<table><caption><b>Table {number}.</b> {caption}</caption><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def main(author_name=None):
    # author_name replaces the AUTHOR NAME placeholder in the PDF only.
    tex = open("paper/main.tex").read()
    if author_name:
        tex = tex.replace("AUTHOR NAME", author_name)
    bib = load_bib("paper/refs.bib")
    title = re.search(r"\\title\{(.*?)\}\n\\author", tex, re.S).group(1).replace("\\\\", "<br>").replace("\\large ", "<span class=\"sub\">").replace("Method", "Method</span>")
    author = re.search(r"\\author\{(.*?)\}\n\\date", tex, re.S).group(1)
    author = re.sub(r"\\small\\url\{([^}]+)\}", r'<a href="\1">\1</a>', author).replace("\\\\", "<br>")
    date = re.search(r"\\date\{(.*?)\}", tex).group(1)
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    plain = re.search(r"\\small\n(\\textbf\{In plain words\.\}.*?)\}\}\n\\end\{center\}", tex, re.S).group(1)
    body = tex.split("\\end{abstract}")[1].split("\\bibliographystyle")[0]

    # Table numbers follow first reference in the text.
    labels = []
    for label in re.findall(r"Table~\\ref\{(tab:\w+)\}", body):
        if label not in labels:
            labels.append(label)

    cites = []
    out = []
    section = 0
    sections = [label for _, label in re.findall(r"\\section\{([^}]+)\}(?:\\label\{([^}]+)\})?", body)]
    for raw in re.split(r"\n\s*\n", body):
        block = raw.strip()
        if not block:
            continue
        block = re.sub(r"\\label\{[^}]+\}", "", block)
        block = re.sub(r"Table~\\ref\{(tab:\w+)\}", lambda m: f"Table {labels.index(m.group(1)) + 1}", block)
        block = re.sub(r"Section~\\ref\{([^}]+)\}", lambda m: f"Section {sections.index(m.group(1)) + 1}", block)
        block = re.sub(r"\s*\(\\S\\ref\{[^}]+\}(--\\ref\{[^}]+\})?\)", "", block)
        heading = re.match(r"\\section(\*?)\{(.+?)\}", block)
        if heading:
            if not heading.group(1):
                section += 1
            number = "" if heading.group(1) else f"{section}&nbsp;&nbsp;"
            out.append(f"<h2>{number}{inline(heading.group(2), cites)}</h2>")
            block = block[heading.end():].strip()
            if not block:
                continue
        block = re.sub(r"\\paragraph\{(.+?)\}", r"\\textbf{\1}", block)
        block = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}",
                       lambda m: "<div class='eq'>" + math(m.group(1).strip().rstrip(",")) + "</div>", block, flags=re.S)
        lines = []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("\\begin{itemize}"):
                lines.append("<ul>")
            elif stripped.startswith("\\begin{enumerate}"):
                lines.append("<ol>")
            elif stripped.startswith("\\end{itemize}"):
                lines.append("</li></ul>")
            elif stripped.startswith("\\end{enumerate}"):
                lines.append("</li></ol>")
            elif stripped.startswith("\\item"):
                previous = lines[-1] if lines else ""
                lines.append(("" if previous in ("<ul>", "<ol>") else "</li>") + "<li>" + stripped[5:].strip())
            elif stripped.startswith(("\\maketitle", "\\clearpage", "\\appendix")):
                continue
            else:
                lines.append(stripped)
        text = inline(" ".join(lines), cites).replace("<ul> </li>", "<ul>").replace("<ol> </li>", "<ol>")
        text = re.sub(r"(<ul>|<ol>)\s*</li>", r"\1", text)
        out.append(text if text.startswith(("<h2", "<ul", "<ol", "<div")) else f"<p>{text}</p>")

    specs = {
        "tab:kappa": ("tables/kappa.tex", ["Stage", "Scope", "median √κ", "median interval", "negl.", "inconcl.", "diff.", "corr"]),
        "tab:evidence": ("tables/evidence.tex", ["Stage", "Task", "SD<sub>E</sub>", "max λ", "median slope", "H1a frozen", "H1a both", "H1b"]),
        "tab:removal": ("tables/removal.tex", ["Stage", "Task", "Design", "M1", "M2", "Holm-sep.", "margin", "max shift", "reversals"]),
    }
    captions = {label: inline(re.sub(r"\\label\{[^}]+\}", "", c), []) for c, label in
                re.findall(r"\\caption\{(.*?)\}\\label\{(tab:\w+)\}", tex, re.S)}
    tables = [table("paper/" + specs[l][0], specs[l][1], captions[l], i + 1) for i, l in enumerate(labels)]
    references = "".join(f"<li>{reference(bib[k])}</li>" for k in cites)

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{re.sub('<[^>]+>', ' ', title)}</title>
<style>
@page {{ size: A4; margin: 22mm 20mm; }}
body {{ font-family: 'Times New Roman', 'Liberation Serif', serif; font-size: 11pt; line-height: 1.38; color: #111; max-width: 170mm; margin: auto; }}
h1 .sub {{ display: block; font-size: 13pt; font-weight: normal; margin-top: 4pt; }}
h1 {{ font-size: 18pt; text-align: center; margin: 0 0 8pt; line-height: 1.25; }}
.author {{ text-align: center; font-size: 10.5pt; margin-bottom: 4pt; }}
.date {{ text-align: center; font-size: 10pt; margin-bottom: 14pt; }}

.plain {{ border: 1pt solid #0b3d91; background: #f3f6fb; padding: 8pt 10pt; margin: 0 4mm 14pt; font-size: 10.5pt; text-align: justify; }}
.abstract {{ margin: 0 8mm 14pt; font-size: 10pt; text-align: justify; }}
.abstract b {{ display: block; text-align: center; margin-bottom: 4pt; }}
h2 {{ font-size: 12.5pt; margin: 16pt 0 6pt; }}
p, li {{ text-align: justify; }}
ul, ol {{ margin: 4pt 0 6pt; padding-left: 18pt; }}
li {{ margin: 2pt 0; }}
code {{ font-family: 'Courier New', monospace; font-size: 9.5pt; }}
a {{ color: #0b3d91; text-decoration: none; word-break: break-all; }}
.eq {{ text-align: center; margin: 8pt 0; font-style: italic; }}
table {{ border-collapse: collapse; width: 100%; font-size: 8.6pt; margin: 10pt 0 16pt; page-break-inside: auto; }}
caption {{ caption-side: top; text-align: left; font-size: 9pt; margin-bottom: 4pt; }}
th {{ border-top: 1.2pt solid #000; border-bottom: 0.6pt solid #000; padding: 3pt 4pt; text-align: left; }}
td {{ padding: 1.6pt 4pt; }}
tbody tr:last-child td {{ border-bottom: 1.2pt solid #000; }}
tr {{ page-break-inside: avoid; }}
ol.refs li {{ font-size: 9.5pt; text-align: left; }}
.appendix {{ page-break-before: always; }}
</style></head><body>
<h1>{title}</h1><div class="author">{author}</div><div class="date">{date}</div>
<div class="plain">{inline(plain.strip(), [])}</div>
<div class="abstract"><b>Abstract</b>{inline(abstract.strip(), cites)}</div>
{''.join(out)}
<h2>References</h2><ol class="refs">{references}</ol>
<div class="appendix"><h2>Appendix A. Tables</h2>{''.join(tables)}</div>
</body></html>"""

    with open("paper/build/paper.html", "w") as file:
        file.write(page)
    print(f"Wrote paper/build/paper.html with {len(cites)} references and {len(tables)} tables")


if __name__ == "__main__":
    main()
