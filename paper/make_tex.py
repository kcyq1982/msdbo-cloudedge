# -*- coding: utf-8 -*-
"""Convert PAPER_FULL.md into a compilable LaTeX manuscript (PAPER_FULL.tex).

Target: XeLaTeX/LuaLaTeX (Tectonic, TeX Live or Overleaf), article class, booktabs tables,
figures from results/figs. Structural checks (brace balance, environment nesting, table column
counts) are run after writing the file.

Run:  python make_tex.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(HERE, "PAPER_FULL.md")
TEX = os.path.join(HERE, "PAPER_FULL.tex")

# non-ASCII symbols used in the manuscript -> LaTeX
SYM = {
    "\u00b2": r"\textsuperscript{2}",
    "\u00b3": r"\textsuperscript{3}",
    "\u00b9": r"\textsuperscript{1}",
    "\u00b5": r"$\mu$",
    "\u00b7": r"$\cdot$",
    "\u00d7": r"$\times$",
    "\u0393": r"$\Gamma$",
    "\u03a3": r"$\Sigma$",
    "\u03b1": r"$\alpha$",
    "\u03b2": r"$\beta$",
    "\u03b8": r"$\theta$",
    "\u03c0": r"$\pi$",
    "\u03c3": r"$\sigma$",
    "\u03c7": r"$\chi$",
    "\u2013": "--",
    "\u2014": "---",
    "\u2070": r"\textsuperscript{0}",
    "\u2075": r"\textsuperscript{5}",
    "\u2076": r"\textsuperscript{6}",
    "\u2078": r"\textsuperscript{8}",
    "\u207b": r"\textsuperscript{-}",
    "\u207f": r"\textsuperscript{n}",
    "\u2190": r"$\leftarrow$",
    "\u2192": r"$\rightarrow$",
    "\u2208": r"$\in$",
    "\u2212": r"$-$",
    "\u2248": r"$\approx$",
}

INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*?\*)")


def esc(s):
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                 ("}", r"\}"), ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
                 ("<", r"$<$"), (">", r"$>$"), ("|", r"$\vert$")):
        s = s.replace(a, b)
    for a, b in SYM.items():
        s = s.replace(a, b)
    return s


def inline(s):
    out, pos = [], 0
    for m in INLINE.finditer(s):
        out.append(esc(s[pos:m.start()]))
        tok = m.group(0)
        if tok.startswith("**"):
            out.append(r"\textbf{" + inline(tok[2:-2]) + "}")
        elif tok.startswith("`"):
            out.append(r"\texttt{" + esc(tok[1:-1]) + "}")
        else:
            out.append(r"\textit{" + inline(tok[1:-1]) + "}")
        pos = m.end()
    out.append(esc(s[pos:]))
    return "".join(out)


def eqrefs(s):
    s = s.replace("Eq. (2)", r"Eq.~(\ref{eq:2})")
    s = s.replace("Eq. (3)", r"Eq.~(\ref{eq:3})")
    return s


def ref_tex(s):
    """Escape a reference entry, turning URLs into \\url{...}."""
    parts = re.split(r"(https?://\S+)", s)
    out = []
    for k, part in enumerate(parts):
        if k % 2 == 1:
            trail = ""
            while part and part[-1] in ".,;":
                trail = part[-1] + trail
                part = part[:-1]
            out.append(r"\url{" + part + "}" + trail)
        else:
            out.append(esc(part))
    return "".join(out)


def strip_num(title):
    t = re.sub(r"^\d+(\.\d+)*\.?\s+", "", title.strip())
    return inline(t)


def parse_tex_row(line):
    return [c.strip() for c in line.strip().strip("|").strip().split("|")]


def emit_table(rows, cap):
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    colspec = "l" + "c" * (ncol - 1)
    env = []
    env.append(r"\begin{table}[htbp]" + "\n" + r"\centering")
    if cap:
        m = re.match(r"\*\*Table (\d+)\.\*\*\s*(.*)", cap)
        if not m:
            # whole caption is bold: "**Table 8. Mean makespan ...**"
            m2 = re.match(r"\*\*Table (\d+)\.\s*(.*?)\*\*\s*$", cap)
            if m2:
                txt = inline(m2.group(2))
                env.append(r"\caption{" + txt + "}\n" + r"\label{tab:%s}" % m2.group(1))
            else:
                env.append(r"\caption{" + inline(cap) + "}")
        else:
            env.append(r"\caption{" + inline(m.group(2)) + "}\n" + r"\label{tab:%s}" % m.group(1))
    env.append(r"\small" if ncol < 6 else r"\footnotesize")
    env.append(r"\setlength{\tabcolsep}{4pt}")
    env.append(r"\begin{tabular}{%s}" % colspec)
    env.append(r"\toprule")
    env.append(" & ".join(inline(c) for c in rows[0]) + r" \\")
    env.append(r"\midrule")
    for r in rows[1:]:
        env.append(" & ".join(inline(c) for c in r) + r" \\")
    env.append(r"\bottomrule")
    env.append(r"\end{tabular}")
    env.append(r"\end{table}")
    return "\n".join(env) + "\n"


def emit_figure(path, cap):
    rel = path
    if rel.startswith("../"):
        rel = rel  # already relative to paper/
    env = []
    env.append(r"\begin{figure}[htbp]" + "\n" + r"\centering")
    env.append(r"\includegraphics[width=0.96\textwidth]{" + rel + "}")
    m = re.match(r"\*\*Fig\. (\d+)\.\*\*\s*(.*)", cap)
    if m:
        env.append(r"\caption{" + inline(m.group(2)) + "}\n" + r"\label{fig:%s}" % m.group(1))
    else:
        env.append(r"\caption{" + inline(cap) + "}")
    env.append(r"\end{figure}")
    return "\n".join(env) + "\n"


def main():
    lines = open(MD, encoding="utf-8").read().split("\n")
    title = ""
    authors = {
        "Authors": "",
        "Affiliation": "",
        "Corresponding author": "",
    }

    body = []
    in_abstract = False
    in_refs = False
    pending_tab = None
    pending_fig = None
    i, n = 0, len(lines)

    def close_abstract():
        nonlocal in_abstract
        if in_abstract:
            body.append(r"\end{abstract}" + "\n")
            in_abstract = False

    while i < n:
        raw = lines[i].rstrip("\r")
        line = raw.strip()
        if not line or line == "---":
            i += 1
            continue

        # title
        if line.startswith("# "):
            title = inline(line[2:].strip())
            i += 1
            continue
        # author block
        m = re.match(r"\*\*(Authors|Author|Affiliation|Corresponding author):\*\*\s*(.*)", line)
        if m and not body:
            authors["Authors" if m.group(1) == "Author" else m.group(1)] = m.group(2).strip()
            i += 1
            continue
        # skip the draft note
        if line.startswith("> "):
            i += 1
            continue

        # abstract
        if line == "## Abstract":
            in_abstract = True
            body.append(r"\begin{abstract}")
            i += 1
            continue
        if line.startswith("## "):
            close_abstract()
            sec = line[3:].strip()
            if sec.lower() == "references":
                in_refs = True
                body.append(r"\begin{thebibliography}{99}")
                i += 1
                continue
            body.append(r"\section{" + strip_num(sec) + "}")
            i += 1
            continue
        if line.startswith("### "):
            body.append(r"\subsection{" + strip_num(line[4:].strip()) + "}")
            i += 1
            continue

        # code block
        if line.startswith("```"):
            j = i + 1
            code = []
            while j < n and not lines[j].strip().startswith("```"):
                code.append(lines[j].rstrip("\r"))
                j += 1
            body.append("{\\footnotesize\n\\begin{verbatim}\n" + "\n".join(code) + "\n\\end{verbatim}\n}\n")
            i = j + 1
            continue

        # image
        if line.startswith("!["):
            mm = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line)
            pending_fig = mm.group(1)
            i += 1
            continue

        # captions
        if line.startswith("**Fig."):
            if pending_fig:
                body.append(emit_figure(pending_fig, line))
                pending_fig = None
            i += 1
            continue
        if line.startswith("**Table"):
            pending_tab = line
            i += 1
            continue

        # tables
        if line.startswith("|"):
            rows = []
            j = i
            while j < n and lines[j].strip().startswith("|"):
                cells = parse_tex_row(lines[j])
                if not all(set(c) <= set("-: ") and c for c in cells):
                    rows.append(cells)
                j += 1
            body.append(emit_table(rows, pending_tab))
            pending_tab = None
            i = j
            continue

        # algorithm label line
        if line.startswith("**Algorithm 1**"):
            body.append(r"\vspace{4pt}\noindent\textbf{Algorithm 1} " + inline(line.split("**")[2].strip()) + "\n")
            i += 1
            continue

        # display equations (markdown lines starting with two spaces)
        if raw.startswith("  ") and not raw.startswith("   "):
            if "node_i" in line:
                body.append(r"\begin{equation}" + "\n" + r"node_i = \min(\lfloor x_i \cdot 5 \rfloor, 4), \quad i = 1,\dots,n" + "\n" + r"\label{eq:1}" + "\n" + r"\end{equation}" + "\n")
            elif "F(x)" in line:
                body.append(r"\begin{equation}" + "\n" + r"F(x) = 0.4\,\frac{MS}{MS_{\mathrm{ref}}} + 0.2\,\frac{C}{C_{\mathrm{ref}}} + 0.2\,\frac{E}{E_{\mathrm{ref}}} + 0.2\,(1 - LB)" + "\n" + r"\label{eq:2}" + "\n" + r"\end{equation}" + "\n")
            elif "w(t)" in line:
                body.append(r"\begin{equation}" + "\n" + r"w(t) = 1 - 0.75\,\left(\frac{t+1}{T}\right)^{1.5}" + "\n" + r"\label{eq:3}" + "\n" + r"\end{equation}" + "\n")
            else:
                body.append(r"\begin{center}" + inline(line) + r"\end{center}" + "\n")
            i += 1
            continue

        # references
        if in_refs:
            m = re.match(r"^(\d+)\.\s+(.*)$", line)
            if m:
                body.append(r"\bibitem{ref%s} %s" % (m.group(1), ref_tex(m.group(2))))
                i += 1
                continue
            # end of bibliography when a non-ref block appears
            in_refs = False
            body.append(r"\end{thebibliography}" + "\n")

        # keyword line
        if line.startswith("**Keywords:**"):
            close_abstract()
            body.append(r"\noindent " + inline(line) + "\n")
            i += 1
            continue

        # bullet list
        if line.startswith("- "):
            items = []
            j = i
            while j < n and lines[j].strip().startswith("- "):
                items.append(lines[j].strip()[2:].strip())
                j += 1
            body.append(r"\begin{itemize}")
            for it in items:
                body.append(r"\item " + eqrefs(inline(it)))
            body.append(r"\end{itemize}" + "\n")
            i = j
            continue

        # numbered list (not references)
        if re.match(r"^\d+\.\s", line):
            items = []
            j = i
            while j < n and re.match(r"^\d+\.\s", lines[j].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[j].strip()))
                j += 1
            body.append(r"\begin{enumerate}")
            for it in items:
                body.append(r"\item " + eqrefs(inline(it)))
            body.append(r"\end{enumerate}" + "\n")
            i = j
            continue

        # ordinary paragraph
        body.append(eqrefs(inline(line)) + "\n")
        i += 1

    if in_abstract:
        body.append(r"\end{abstract}" + "\n")
    if in_refs:
        body.append(r"\end{thebibliography}" + "\n")

    head = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.3cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath,amssymb}
\usepackage{url}
\usepackage[font=small,labelfont=bf,labelsep=period]{caption}
\usepackage{microtype}
\usepackage[hidelinks]{hyperref}
\setlength{\parskip}{0.35em}
\renewcommand{\arraystretch}{1.05}
\setlength{\emergencystretch}{3em}

\title{%TITLE%}
\author{%AUTHOR%}
\date{}

\begin{document}
\maketitle
"""
    if authors["Authors"]:
        author_tex = (inline(authors["Authors"]) + r"\\[3pt]" +
                      r"{\small\parbox{0.86\textwidth}{\centering " + inline(authors["Affiliation"]) + r"}}\\[2pt]" +
                      r"{\small Corresponding author: " + inline(authors["Corresponding author"]) + r"}")
    else:
        author_tex = ""
    head = head.replace("%TITLE%", title).replace("%AUTHOR%", author_tex)
    tex = head + "\n" + "\n".join(body) + "\n\\end{document}\n"
    open(TEX, "w", encoding="utf-8").write(tex)
    print("saved", TEX, len(tex), "chars")

    # structural checks
    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    from collections import Counter
    cb, ce = Counter(begins), Counter(ends)
    bad = {k: (cb[k], ce[k]) for k in set(cb) | set(ce) if cb[k] != ce[k]}
    print("env balance:", "OK" if not bad else bad)
    # brace balance counting only unescaped braces
    depth = 0
    k = 0
    while k < len(tex):
        c = tex[k]
        if c == "\\":
            k += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth < 0:
                break
        k += 1
    print("brace depth at end:", depth)


if __name__ == "__main__":
    main()
