# -*- coding: utf-8 -*-
"""Build PAPER_FULL.docx from PAPER_FULL.md with python-docx.

Run:  python make_docx.py        (writes paper/PAPER_FULL.docx)
"""
import os
import re
import sys

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
MD = os.path.join(HERE, "PAPER_FULL.md")
OUT = os.path.join(HERE, "PAPER_FULL.docx")

BODY_FONT = "Times New Roman"
MONO_FONT = "Consolas"
TOKEN = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\*[^*\s][^*]*?\*)")


# --------------------------------------------------------------------------
# low-level helpers
# --------------------------------------------------------------------------
def _set_run_font(run, name=BODY_FONT, size=None, bold=None, italic=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_runs(par, text, size=10.5, bold=False, italic=False):
    """Append runs to `par`, parsing **bold**, *italic* and `code`."""
    pos = 0
    for m in TOKEN.finditer(text):
        if m.start() > pos:
            r = par.add_run(text[pos:m.start()])
            _set_run_font(r, BODY_FONT, size, bold, italic)
        tok = m.group(0)
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2])
            _set_run_font(r, BODY_FONT, size, True, italic)
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
            _set_run_font(r, MONO_FONT, size - 1.0, bold, italic)
        else:
            r = par.add_run(tok[1:-1])
            _set_run_font(r, BODY_FONT, size, bold, True)
        pos = m.end()
    if pos < len(text):
        r = par.add_run(text[pos:])
        _set_run_font(r, BODY_FONT, size, bold, italic)
    return par


def add_field(par, instr):
    """Insert a Word field (e.g. PAGE) into paragraph `par`."""
    run = par.add_run()
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText")
    i.set(qn("xml:space"), "preserve")
    i.text = " %s " % instr
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    run._r.append(b)
    run._r.append(i)
    run._r.append(e)
    return run


def shade_cell(cell, fill="F2F2F2"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _set_table_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    spec = [("top", "single", 12), ("left", "none", 0), ("bottom", "single", 12),
            ("right", "none", 0), ("insideH", "none", 0), ("insideV", "none", 0)]
    for edge, val, sz in spec:
        el = OxmlElement("w:%s" % edge)
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000" if val != "none" else "auto")
        borders.append(el)
    tblPr.append(borders)


def _cell_bottom_border(cell, sz=6):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), "0")
    b.set(qn("w:color"), "000000")
    borders.append(b)
    tcPr.append(borders)


def _set_cell_margins(table, top=20, bottom=20, left=60, right=60):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement("w:%s" % side)
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def _row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    trPr.append(el)


def _row_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    trPr.append(el)


# --------------------------------------------------------------------------
# block builders
# --------------------------------------------------------------------------
def add_table(doc, md_rows):
    ncol = max(len(r) for r in md_rows)
    rows = [r + [""] * (ncol - len(r)) for r in md_rows]
    header, body = rows[0], rows[1:]

    fs = 8.5 if ncol >= 6 else 9.5
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    _set_table_borders(table)
    _set_cell_margins(table)

    for j, txt in enumerate(header):
        cell = table.cell(0, j)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cell.paragraphs[0].paragraph_format.space_after = Pt(0)
        cell.paragraphs[0].paragraph_format.space_before = Pt(0)
        add_runs(cell.paragraphs[0], txt, size=fs, bold=True)
        _cell_bottom_border(cell)
    _row_header(table.rows[0])
    _row_cant_split(table.rows[0])

    for i, r in enumerate(body, start=1):
        for j, txt in enumerate(r):
            cell = table.cell(i, j)
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.space_before = Pt(0)
            par.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(par, txt, size=fs)
        _row_cant_split(table.rows[i])

    # keep small tables (<= 11 rows) on one page; keep caption/header + first rows together for big ones
    keep = len(rows) - 1 if len(rows) <= 11 else 4
    for i in range(min(keep, len(rows))):
        for cell in table.rows[i].cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = True
    return table


def add_heading(doc, text, level):
    if level == 0:
        h = doc.add_paragraph()
    else:
        h = doc.add_heading(level=level)
    size = {0: 16, 1: 13, 2: 11.5, 3: 10.5}[level]
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 0 else WD_ALIGN_PARAGRAPH.LEFT
    add_runs(h, text, size=size, bold=True)
    return h


def add_caption(doc, text, kind):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.keep_together = True
    if kind == "table":
        pf.space_before = Pt(8)
        pf.space_after = Pt(3)
        pf.keep_with_next = True
    else:
        pf.space_before = Pt(3)
        pf.space_after = Pt(10)
    add_runs(p, text, size=9.5)
    return p


def add_equation(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.space_before = Pt(3)
    pf.space_after = Pt(5)
    add_runs(p, text, size=10.5)
    return p


def add_list_item(doc, marker, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.7)
    pf.first_line_indent = Cm(-0.7)
    pf.space_after = Pt(2)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(marker + " ")
    _set_run_font(r, BODY_FONT, 10.5)
    add_runs(p, text, size=10.5)
    return p


def add_code_block(doc, lines):
    n = len(lines)
    for k, ln in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.left_indent = Cm(0.4)
        pf.line_spacing = 1.0
        pf.keep_together = True
        if k < n - 1:
            pf.keep_with_next = True
        r = p.add_run(ln if ln.strip() else " ")
        _set_run_font(r, MONO_FONT, 8.0)
        # light shading in the paragraph
        pPr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "F5F5F5")
        pPr.append(shd)
    # small spacer after block
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)
    sp.paragraph_format.space_before = Pt(0)
    for r in sp.runs:
        r.font.size = Pt(4)


def add_figure(doc, rel_path):
    path = os.path.normpath(os.path.join(HERE, rel_path))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(15.5))
    return p


def parse_table_row(line):
    return [c.strip() for c in line.strip().strip("|").strip().split("|")]


# --------------------------------------------------------------------------
# main document build
# --------------------------------------------------------------------------
def build():
    text = open(MD, encoding="utf-8").read()
    lines = text.split("\n")

    doc = Document()

    # page setup: A4, 2.0 cm side margins
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    sec.left_margin = sec.right_margin = Cm(2.0)
    sec.header_distance = Cm(1.2)
    sec.footer_distance = Cm(1.2)

    # Normal style
    st = doc.styles["Normal"]
    st.font.name = BODY_FONT
    st.font.size = Pt(10.5)
    rpr = st.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), BODY_FONT)
    pf = st.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.15

    # Heading styles: black Times New Roman, bold
    for name, size in (("Heading 1", 13), ("Heading 2", 11.5), ("Heading 3", 10.5)):
        hs = doc.styles[name]
        hs.font.name = BODY_FONT
        hs.font.size = Pt(size)
        hs.font.bold = True
        hs.element.get_or_add_rPr()
        hr = hs.element.rPr
        rf = hr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            hr.append(rf)
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(attr)) is not None:
                del rf.attrib[qn(attr)]
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(attr), BODY_FONT)
        col = hr.find(qn("w:color"))
        if col is None:
            col = OxmlElement("w:color")
            hr.append(col)
        for attr in ("w:themeColor", "w:themeShade", "w:themeTint"):
            if col.get(qn(attr)) is not None:
                del col.attrib[qn(attr)]
        col.set(qn("w:val"), "000000")

    # running header
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("MS-DBO for joint task offloading and resource allocation in cloud-edge systems")
    _set_run_font(hr, BODY_FONT, 8.5, italic=True)
    # footer with page number
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("")
    _set_run_font(r, BODY_FONT, 9)
    add_field(fp, "PAGE")
    for rr in fp.runs:
        _set_run_font(rr, BODY_FONT, 9)

    n_fig = n_tab = 0
    in_refs = False
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i].rstrip("\r")
        line = raw.strip()

        if not line or line == "---":
            i += 1
            continue

        # code block
        if line.startswith("```"):
            j = i + 1
            code = []
            while j < n and not lines[j].strip().startswith("```"):
                code.append(lines[j].rstrip("\r"))
                j += 1
            add_code_block(doc, code)
            i = j + 1
            continue

        # image
        if line.startswith("!["):
            m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line)
            add_figure(doc, m.group(1))
            n_fig += 1
            i += 1
            continue

        # table block
        if line.startswith("|"):
            rows = []
            j = i
            while j < n and lines[j].strip().startswith("|"):
                cells = parse_table_row(lines[j])
                if not all(set(c) <= set("-: ") and c for c in cells):
                    rows.append(cells)
                j += 1
            add_table(doc, rows)
            n_tab += 1
            # small gap after the table
            gap = doc.add_paragraph()
            gap.paragraph_format.space_after = Pt(2)
            for rr in gap.runs:
                rr.font.size = Pt(4)
            i = j
            continue

        # headings
        if line.startswith("### "):
            add_heading(doc, line[4:].strip(), 2)
            i += 1
            continue
        if line.startswith("## "):
            h = add_heading(doc, line[3:].strip(), 1)
            h.paragraph_format.space_before = Pt(14)
            h.paragraph_format.space_after = Pt(5)
            in_refs = line[3:].strip().lower().startswith("references")
            i += 1
            continue
        if line.startswith("# "):
            h = add_heading(doc, line[2:].strip(), 0)
            h.paragraph_format.space_after = Pt(8)
            i += 1
            continue

        # caption
        if line.startswith("**Fig."):
            add_caption(doc, line, "figure")
            i += 1
            continue
        if line.startswith("**Table"):
            add_caption(doc, line, "table")
            i += 1
            continue

        # blockquote (draft note) -- internal note, omitted from the rendered manuscript
        if line.startswith("> "):
            i += 1
            continue

        # bullets and numbered items
        if line.startswith("- "):
            add_list_item(doc, "•", line[2:].strip())
            i += 1
            continue
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m and in_refs:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.7)
            pf.first_line_indent = Cm(-0.7)
            pf.space_after = Pt(1.5)
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(m.group(1) + ". ")
            _set_run_font(r, BODY_FONT, 9.5)
            add_runs(p, m.group(2).strip(), size=9.5)
            i += 1
            continue
        if m:
            add_list_item(doc, m.group(1) + ".", m.group(2).strip())
            i += 1
            continue

        # equation line (two-space indent in the markdown)
        if raw.startswith("  ") and not raw.startswith("   "):
            add_equation(doc, line)
            i += 1
            continue

        # authors / affiliation block just after the title
        if line.startswith("**Author:**") or line.startswith("**Authors:**") or line.startswith("**Affiliation:**") or line.startswith("**Corresponding author:**"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(1)
            add_runs(p, line, size=10.5)
            i += 1
            continue

        # normal paragraph (join consecutive plain lines)
        buf = [line]
        j = i + 1
        while j < n:
            nxt = lines[j].strip()
            if (not nxt or nxt == "---" or nxt.startswith("#") or nxt.startswith("|")
                    or nxt.startswith("!") or nxt.startswith("```") or nxt.startswith("> ")
                    or nxt.startswith("- ") or nxt.startswith("**Fig.") or nxt.startswith("**Table")
                    or re.match(r"^\d+\.\s", nxt) or lines[j].startswith("  ")):
                break
            buf.append(nxt)
            j += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_runs(p, " ".join(buf), size=10.5)
        i = j

    # footer page field formatting refresh on open
    settings = doc.settings.element
    uf = OxmlElement("w:updateFields")
    uf.set(qn("w:val"), "true")
    settings.append(uf)

    cp = doc.core_properties
    cp.title = "A multi-strategy enhanced dung beetle optimizer for joint task offloading and resource allocation in cloud-edge collaborative systems"
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = ""
    cp.subject = ""
    cp.keywords = ""
    cp.category = ""
    cp.revision = 1

    doc.save(OUT)
    print("saved", OUT, "figures:", n_fig, "tables:", n_tab)


if __name__ == "__main__":
    build()
