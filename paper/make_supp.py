# -*- coding: utf-8 -*-
"""Build SUPPLEMENTARY.md / SUPPLEMENTARY.docx from the raw benchmark CSVs.

Tables:
  S1  mean (std) of best fitness, 23 classical functions, 9 configurations
  S2  mean (std) of best fitness, 29 CEC2017 functions, 9 configurations
  S3  per-function Wilcoxon signed-rank p-values, MS-DBO vs each other configuration
"""
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import stats as st  # noqa: E402
import make_docx as md  # noqa: E402

from docx import Document  # noqa: E402
from docx.enum.section import WD_ORIENT  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

ALGOS = ["PSO", "GWO", "WOA", "SMA", "DBO", "MSDBO", "MSDBO_noS1", "MSDBO_noS2", "MSDBO_noS3"]
LABEL = {"MSDBO": "MS-DBO", "MSDBO_noS1": "noS1", "MSDBO_noS2": "noS2", "MSDBO_noS3": "noS3"}
TITLE = ("A multi-strategy enhanced dung beetle optimizer for joint task offloading "
         "and resource allocation in cloud-edge collaborative systems")


def load():
    rows = []
    for bf in [os.path.join(RES, "bench_runs_classic.csv"), os.path.join(RES, "bench_runs_cec.csv")]:
        with open(bf, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    data, order = {}, []
    for r in rows:
        f, al = r["func"], r["algo"]
        if f not in order:
            order.append(f)
        data.setdefault((f, al), {})[int(r["run"])] = float(r["best"])
    classic = [f for f in order if not f.startswith("CEC")]
    cec = [f for f in order if f.startswith("CEC")]
    return data, classic, cec


def fmt_ms(vals):
    a = np.asarray(vals, dtype=float)
    m, s = a.mean(), a.std(ddof=1)
    return "%.2e" % m, "%.1e" % s, m


def build_md(data, classic, cec):
    out = []
    out.append("# Supplementary Material")
    out.append("")
    out.append("**Manuscript:** " + TITLE)
    out.append("")
    out.append("This file contains the per-function results behind Tables 2-6 and Table 13 of the main text. "
               "All numbers are computed from the per-run CSV files distributed with the code "
               "(`results/bench_runs_classic.csv`, `results/bench_runs_cec.csv`); the statistical tests are the same "
               "ones used in the manuscript (Friedman on per-function mean ranks with average ranks for ties; "
               "Wilcoxon signed-rank on the paired per-run best fitness, normal approximation with tie correction).")
    out.append("")
    header = "| Function | " + " | ".join(LABEL.get(a, a) for a in ALGOS) + " |"
    sep = "|---|" + "---|" * len(ALGOS)

    def block(caption, funcs, budget):
        out.append("**" + caption + "**")
        out.append("")
        out.append(header)
        out.append(sep)
        for f in funcs:
            means = [float(np.mean(list(data[(f, a)].values()))) for a in ALGOS]
            best = min(means)
            cells = []
            for a, m in zip(ALGOS, means):
                mm, ss, _ = fmt_ms(list(data[(f, a)].values()))
                c = "%s ± %s" % (mm, ss)
                if abs(m - best) <= 1e-12 * max(1.0, abs(best)):
                    c = "**%s**" % c
                cells.append(c)
            out.append("| %s | %s |" % (f, " | ".join(cells)))
        out.append("")
        out.append("*" + budget + "*")
        out.append("")

    block("Table S1. Mean ± standard deviation of the best fitness over 30 independent runs on the 23 classical functions "
          "(D = 30, population 30, 500 iterations; bold = lowest mean among the nine configurations).",
          classic,
          "Configurations: PSO, GWO, WOA, SMA, DBO, the full MS-DBO and its three ablation variants (noS1, noS2, noS3).")
    block("Table S2. Mean ± standard deviation of the best fitness over 10 independent runs on the 29 official CEC2017 functions "
          "F1 and F3–F30 (D = 30, population 30, 200 iterations; bold = lowest mean; values include the function bias, f* = 100–2900).",
          cec,
          "The functions are obtained from opfunu 1.0.1; its classes F1..F29 map to the official numbering as F1, F3–F30 "
          "(the package's F22017 is the shifted-and-rotated Zakharov function, i.e. official F3).")

    # Table S3: per-function wilcoxon p-values
    out.append("**Table S3.** Per-function Wilcoxon signed-rank p-values of MS-DBO against each of the other eight configurations "
               "(* p < 0.05; 30 paired runs for classical functions, 10 for CEC2017).")
    out.append("")
    others = [a for a in ALGOS if a != "MSDBO"]
    out.append("| Function | " + " | ".join("vs " + LABEL.get(a, a) for a in others) + " |")
    out.append("|---|" + "---|" * len(others))
    for f in classic + cec:
        av = data[(f, "MSDBO")]
        cells = []
        for a in others:
            bv = data[(f, a)]
            ks = sorted(set(av) & set(bv))
            p = st.wilcoxon_signed_rank([av[k] for k in ks], [bv[k] for k in ks])
            cells.append("%.2e%s" % (p, "*" if p < 0.05 else ""))
        out.append("| %s | %s |" % (f, " | ".join(cells)))
    out.append("")
    return "\n".join(out) + "\n"


def build_docx(data, classic, cec, md_text):
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.top_margin = sec.bottom_margin = Cm(1.8)

    stl = doc.styles["Normal"]
    stl.font.name = "Times New Roman"
    stl.font.size = Pt(10)
    rpr = stl.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(attr), "Times New Roman")

    # footer page number
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("")
    md._set_run_font(r, "Times New Roman", 9)
    md.add_field(fp, "PAGE")
    for rr in fp.runs:
        md._set_run_font(rr, "Times New Roman", 9)

    md.add_heading(doc, "Supplementary Material", 0)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    md.add_runs(p, "**Manuscript:** " + TITLE, size=10.5)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    md.add_runs(p,
                "This file contains the per-function results behind Tables 2–6 and Table 13 of the main text. "
                "All numbers are computed from the per-run CSV files distributed with the code "
                "(results/bench_runs_classic.csv, results/bench_runs_cec.csv); the statistical tests are the same "
                "ones used in the manuscript (Friedman on per-function mean ranks with average ranks for ties; "
                "Wilcoxon signed-rank on the paired per-run best fitness, normal approximation with tie correction).",
                size=9.5)

    header = ["Function"] + [LABEL.get(a, a) for a in ALGOS]

    def wide_table(caption, funcs, budget):
        md.add_caption(doc, caption, "table")
        t = doc.add_table(rows=len(funcs) + 1, cols=len(header))
        t.style = doc.styles["Table Grid"]
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        md._set_table_borders(t)
        md._set_cell_margins(t, top=10, bottom=10, left=40, right=40)
        for j, h in enumerate(header):
            c = t.cell(0, j)
            c.width = Cm(2.6 if j == 0 else 2.55)
            par = c.paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(0)
            md.add_runs(par, h, size=8, bold=True)
            md._cell_bottom_border(c)
        md._row_header(t.rows[0])
        md._row_cant_split(t.rows[0])
        for i, f in enumerate(funcs, start=1):
            means = [float(np.mean(list(data[(f, a)].values()))) for a in ALGOS]
            best = min(means)
            c0 = t.cell(i, 0)
            c0.width = Cm(2.6)
            p0 = c0.paragraphs[0]
            p0.paragraph_format.space_after = Pt(0)
            md.add_runs(p0, f, size=7.5)
            for j, a in enumerate(ALGOS, start=1):
                cell = t.cell(i, j)
                cell.width = Cm(2.55)
                par = cell.paragraphs[0]
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                mm, ss, m = fmt_ms(list(data[(f, a)].values()))
                is_best = abs(m - best) <= 1e-12 * max(1.0, abs(best))
                r1 = par.add_run(mm)
                md._set_run_font(r1, "Times New Roman", 7.5, bold=is_best)
                r1.add_break()
                r2 = par.add_run("(" + ss + ")")
                md._set_run_font(r2, "Times New Roman", 7.5, bold=False)
            md._row_cant_split(t.rows[i])
        # keep header + first rows together
        for i in range(min(4, len(funcs) + 1)):
            for cell in t.rows[i].cells:
                for pp in cell.paragraphs:
                    pp.paragraph_format.keep_with_next = True
        sp = doc.add_paragraph()
        sp.paragraph_format.space_after = Pt(2)
        pp = doc.add_paragraph()
        md.add_runs(pp, budget, size=8.5, italic=True)

    wide_table("Table S1. Mean ± standard deviation of the best fitness over 30 independent runs on the 23 classical functions "
               "(D = 30, population 30, 500 iterations; bold = lowest mean among the nine configurations).",
               classic,
               "Configurations: PSO, GWO, WOA, SMA, DBO, the full MS-DBO and its three ablation variants (noS1, noS2, noS3).")
    wide_table("Table S2. Mean ± standard deviation of the best fitness over 10 independent runs on the 29 official CEC2017 functions "
               "F1 and F3–F30 (D = 30, population 30, 200 iterations; bold = lowest mean; values include the function bias, f* = 100–2900).",
               cec,
               "Functions obtained from opfunu 1.0.1; its classes F1..F29 map to the official numbering F1, F3–F30 "
               "(the package's F22017 is the shifted-and-rotated Zakharov function, i.e. official F3).")

    # Table S3
    others = [a for a in ALGOS if a != "MSDBO"]
    md.add_caption(doc, "Table S3. Per-function Wilcoxon signed-rank p-values of MS-DBO against each of the other eight configurations "
                        "(* p < 0.05; 30 paired runs for classical functions, 10 for CEC2017).", "table")
    hdr = ["Function"] + ["vs " + LABEL.get(a, a) for a in others]
    t = doc.add_table(rows=len(classic) + len(cec) + 1, cols=len(hdr))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    md._set_table_borders(t)
    md._set_cell_margins(t, top=8, bottom=8, left=40, right=40)
    for j, h in enumerate(hdr):
        c = t.cell(0, j)
        c.width = Cm(3.0 if j == 0 else 2.85)
        par = c.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_after = Pt(0)
        md.add_runs(par, h, size=8, bold=True)
        md._cell_bottom_border(c)
    md._row_header(t.rows[0])
    md._row_cant_split(t.rows[0])
    for i, f in enumerate(classic + cec, start=1):
        c0 = t.cell(i, 0)
        c0.width = Cm(3.0)
        p0 = c0.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        md.add_runs(p0, f, size=7.5)
        av = data[(f, "MSDBO")]
        for j, a in enumerate(others, start=1):
            cell = t.cell(i, j)
            cell.width = Cm(2.85)
            par = cell.paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(0)
            bv = data[(f, a)]
            ks = sorted(set(av) & set(bv))
            p = st.wilcoxon_signed_rank([av[k] for k in ks], [bv[k] for k in ks])
            md.add_runs(par, "%.2e%s" % (p, "*" if p < 0.05 else ""), size=7.5)
        md._row_cant_split(t.rows[i])
    for i in range(min(4, len(classic) + len(cec) + 1)):
        for cell in t.rows[i].cells:
            for pp in cell.paragraphs:
                pp.paragraph_format.keep_with_next = True

    cp = doc.core_properties
    cp.title = "Supplementary Material"
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = ""
    cp.subject = ""
    cp.keywords = ""
    cp.category = ""
    cp.revision = 1
    out = os.path.join(HERE, "SUPPLEMENTARY.docx")
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    data, classic, cec = load()
    md_text = build_md(data, classic, cec)
    with open(os.path.join(HERE, "SUPPLEMENTARY.md"), "w", encoding="utf-8") as f:
        f.write(md_text)
    print("saved SUPPLEMENTARY.md", len(md_text), "chars;", len(classic), "classic,", len(cec), "cec")
    build_docx(data, classic, cec, md_text)
