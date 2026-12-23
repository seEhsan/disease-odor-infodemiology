#!/usr/bin/env python3
"""
Step 6: Export Publication-Ready Journal Submission Word Document (.docx).

Converts ./paper/manuscript.md into ./paper/manuscript_submission.docx with:
  - Clean academic typography (Times New Roman, 1-inch margins, header & page numbers)
  - Full inline Markdown (**bold**, *italic*, `code`) + LaTeX math ($...$) rendering
    using native Word superscripts/subscripts and italicized statistical symbols
  - Journal-styled Word tables (Tables 1-6) with shaded navy headers, repeating header
    rows, subtle horizontal borders, zebra striping, right-aligned numeric columns,
    and complex-script Arabic font support
  - Embedded 300 DPI figures (Figures 1-4) centered with non-orphaned captions
  - Hanging-indent formatted References with intact DOIs/PMIDs
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
IN_MD = ROOT / "paper" / "manuscript.md"
OUT_DOCX = ROOT / "paper" / "manuscript_submission.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x33, 0x4E, 0x68)
DARK_TEXT = RGBColor(0x1F, 0x29, 0x33)
MUTED = RGBColor(0x52, 0x60, 0x6D)

INLINE_TOKEN_RE = re.compile(
    r"(\$(?:[^$\\]|\\.)+?\$|\*\*[^*]+?\*\*|\*[^*]+?\*|`[^`]+?`)"
)

MATH_SYMBOL_MAP = [
    (r"\\text\{([^}]+)\}", r"\1"),
    (r"\\mathrm\{([^}]+)\}", r"\1"),
    (r"\\chi", "χ"),
    (r"\\kappa", "κ"),
    (r"\\phi", "φ"),
    (r"\\alpha", "α"),
    (r"\\beta", "β"),
    (r"\\Delta", "Δ"),
    (r"\\times", "×"),
    (r"\\ge", "≥"),
    (r"\\le", "≤"),
    (r"\\neq", "≠"),
    (r"\\pm", "±"),
    (r"\\to", "→"),
    (r"\\rightarrow", "→"),
    (r"\\leftrightarrow", "↔"),
    (r"\\cdot", "·"),
    (r"\\%", "%"),
]

MATH_SCRIPT_RE = re.compile(r"(\^\{[^}]+\}|\^[A-Za-z0-9\-]+|_\{[^}]+\}|_[A-Za-z0-9]+)")


def set_run_font(run, name: str = "Times New Roman", size_pt: float = 11.0, bold: bool = False, italic: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), name)
    rFonts.set(qn("w:hAnsi"), name)
    rFonts.set(qn("w:cs"), "Times New Roman")


def add_math_runs(paragraph, expr: str, size_pt: float, base_bold: bool, base_color: RGBColor | None) -> None:
    """Render inline LaTeX math expression as native Word runs with super/subscripts."""
    s = expr.strip()
    for pat, repl in MATH_SYMBOL_MAP:
        s = re.sub(pat, repl, s)
    s = s.replace("-", "−") if re.search(r"\^\{?-", expr) else s

    pos = 0
    for m in MATH_SCRIPT_RE.finditer(s):
        if m.start() > pos:
            chunk = s[pos : m.start()]
            # Italicize single Latin statistical letters (p, V, n, k, df) while keeping digits/operators upright
            for sub_m in re.finditer(r"([A-Za-z]+|[^A-Za-z]+)", chunk):
                tok = sub_m.group(0)
                is_stat_var = tok in ("p", "V", "n", "N", "df", "r", "t", "F", "z", "m")
                r = paragraph.add_run(tok)
                set_run_font(r, size_pt=size_pt, bold=base_bold, italic=is_stat_var, color=base_color)
        token = m.group(0)
        is_sup = token.startswith("^")
        val = token[1:]
        if val.startswith("{") and val.endswith("}"):
            val = val[1:-1]
        val = val.replace("-", "−")
        r = paragraph.add_run(val)
        set_run_font(r, size_pt=size_pt, bold=base_bold, italic=False, color=base_color)
        if is_sup:
            r.font.superscript = True
        else:
            r.font.subscript = True
        pos = m.end()

    if pos < len(s):
        chunk = s[pos:]
        for sub_m in re.finditer(r"([A-Za-z]+|[^A-Za-z]+)", chunk):
            tok = sub_m.group(0)
            is_stat_var = tok in ("p", "V", "n", "N", "df", "r", "t", "F", "z", "m")
            r = paragraph.add_run(tok)
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=is_stat_var, color=base_color)


def add_formatted_text(paragraph, text: str, size_pt: float = 11.0, base_bold: bool = False, base_italic: bool = False, base_color: RGBColor | None = DARK_TEXT) -> None:
    """Parse inline Markdown (**bold**, *italic*, `code`) and $math$ into Word runs."""
    AST_SENTINEL = "\uE000"
    clean = text.replace("&nbsp;", " ").replace("\\*", AST_SENTINEL).replace("\\%", "%")
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(clean):
        if m.start() > pos:
            r = paragraph.add_run(clean[pos : m.start()].replace(AST_SENTINEL, "*"))
            set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic, color=base_color)

        tok = m.group(0)
        if tok.startswith("$") and tok.endswith("$"):
            add_math_runs(paragraph, tok[1:-1].replace(AST_SENTINEL, "*"), size_pt=size_pt, base_bold=base_bold, base_color=base_color)
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Recursively handle math/italic nested inside bold
            add_formatted_text(paragraph, inner, size_pt=size_pt, base_bold=True, base_italic=base_italic, base_color=base_color)
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            add_formatted_text(paragraph, inner, size_pt=size_pt, base_bold=base_bold, base_italic=True, base_color=base_color)
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1].replace(AST_SENTINEL, "*")
            # Keep statistical snippets like `n = 150` in matching serif font; paths/filenames in Consolas
            is_code_path = any(ch in inner for ch in ("/", "_", ".csv", ".json", ".py", ".md", "r/", "["))
            r = paragraph.add_run(inner)
            if is_code_path:
                set_run_font(r, name="Consolas", size_pt=max(8.5, size_pt - 1.5), bold=base_bold, italic=base_italic, color=SLATE)
            else:
                set_run_font(r, name="Times New Roman", size_pt=size_pt, bold=base_bold, italic=base_italic, color=base_color)
        pos = m.end()

    if pos < len(clean):
        r = paragraph.add_run(clean[pos:].replace(AST_SENTINEL, "*"))
        set_run_font(r, size_pt=size_pt, bold=base_bold, italic=base_italic, color=base_color)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top: int = 60, bottom: int = 60, left: int = 90, right: int = 90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="10" w:space="0" w:color="1B365D"/>'
        '  <w:bottom w:val="single" w:sz="10" w:space="0" w:color="1B365D"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="D9E2EC"/>'
        '  <w:left w:val="none"/>'
        '  <w:right w:val="none"/>'
        '  <w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number_field(paragraph) -> None:
    run = paragraph.add_run("Page ")
    set_run_font(run, size_pt=9.0, color=MUTED)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "18")
    rPr.append(sz)
    r.append(rPr)
    fld.append(r)
    paragraph._p.append(fld)


def add_styled_table(doc: Document, md_lines: list[str]) -> None:
    rows_raw = []
    alignments: list[WD_ALIGN_PARAGRAPH] = []
    for line in md_lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    alignments.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif c.endswith(":"):
                    alignments.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    alignments.append(WD_ALIGN_PARAGRAPH.LEFT)
            continue
        rows_raw.append(cells)

    if not rows_raw:
        return

    ncols = len(rows_raw[0])
    while len(alignments) < ncols:
        alignments.append(WD_ALIGN_PARAGRAPH.LEFT)

    table = doc.add_table(rows=len(rows_raw), cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    set_table_borders(table)

    # Compact font for wider tables (Tables 2, 3, 4, 6 have 7-8 cols)
    body_pt = 8.5 if ncols >= 7 else 9.5
    header_pt = 8.5 if ncols >= 7 else 9.5

    for r_idx, row_vals in enumerate(rows_raw):
        tr = table.rows[r_idx]._tr
        trPr = tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))

        for c_idx in range(ncols):
            val = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = table.cell(r_idx, c_idx)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=55, bottom=55, left=75, right=75)

            p = cell.paragraphs[0]
            p.alignment = alignments[c_idx]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08

            if r_idx == 0:
                set_cell_shading(cell, "1B365D")
                add_formatted_text(p, val, size_pt=header_pt, base_bold=True, base_color=RGBColor(0xFF, 0xFF, 0xFF))
            else:
                if r_idx % 2 == 0:
                    set_cell_shading(cell, "F4F7FA")
                add_formatted_text(p, val, size_pt=body_pt, base_color=DARK_TEXT)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(6)


def build_docx() -> None:
    text = IN_MD.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc = Document()

    # Page margins & header/footer
    for section in doc.sections:
        section.top_margin = Inches(0.95)
        section.bottom_margin = Inches(0.95)
        section.left_margin = Inches(0.95)
        section.right_margin = Inches(0.95)
        section.different_first_page_header_footer = True

        hdr_p = section.header.paragraphs[0]
        hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r_hdr = hdr_p.add_run("Cross-Linguistic Infodemiology of Olfactory Disease Biomarkers")
        set_run_font(r_hdr, size_pt=8.5, italic=True, color=MUTED)

        ftr_p = section.footer.paragraphs[0]
        ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_page_number_field(ftr_p)

    # Configure Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.font.color.rgb = DARK_TEXT

    in_references = False
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].rstrip()
        stripped = line.strip()

        # Skip horizontal rules and blank lines
        if not stripped or stripped == "---":
            i += 1
            continue

        # Markdown Table block
        if stripped.startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            add_styled_table(doc, tbl_lines)
            continue

        # Image embed: ![Caption](path)
        m_img = re.match(r"^!\[([^\]]+)\]\(([^)]+)\)$", stripped)
        if m_img:
            caption = m_img.group(1).strip()
            rel_img = m_img.group(2).strip()
            img_path = (IN_MD.parent / rel_img).resolve()
            if img_path.is_file():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(8)
                p_img.paragraph_format.space_after = Pt(4)
                p_img.paragraph_format.keep_with_next = True
                run_img = p_img.add_run()
                run_img.add_picture(str(img_path), width=Inches(6.2))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.space_before = Pt(0)
                p_cap.paragraph_format.space_after = Pt(10)
                add_formatted_text(p_cap, f"**{caption}**", size_pt=9.5, base_italic=True, base_color=SLATE)
            i += 1
            continue

        # H1 — Manuscript Title
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_text(p, stripped[2:].strip(), size_pt=15.5, base_bold=True, base_color=NAVY)
            i += 1
            continue

        # H2 — Major Section Heading
        if stripped.startswith("## "):
            title = stripped[3:].strip()
            in_references = title.lower() == "references"
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            # Bottom subtle border on H2 for journal polish
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="BCCCDC"/></w:pBdr>')
            p._p.get_or_add_pPr().append(pBdr)
            add_formatted_text(p, title, size_pt=13.0, base_bold=True, base_color=NAVY)
            i += 1
            continue

        # H3 — Subsection Heading
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_text(p, stripped[4:].strip(), size_pt=11.5, base_bold=True, base_color=SLATE)
            i += 1
            continue

        # References section items (hanging indent)
        if in_references:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.35)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.12
            add_formatted_text(p, stripped, size_pt=9.5, base_color=DARK_TEXT)
            i += 1
            continue

        # Table title line (e.g. **Table 1. ...** or **Table 3b. ...**)
        if re.match(r"^\*\*Table\s+\d+[a-z]?\.", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_text(p, stripped, size_pt=10.0, base_color=NAVY)
            i += 1
            continue

        # Table footnote line (italicized note starting with *...*)
        if stripped.startswith("*") and stripped.endswith("*") and not stripped.startswith("**"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.1
            add_formatted_text(p, stripped, size_pt=9.0, base_color=MUTED)
            i += 1
            continue

        # Bullet list item
        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_text(p, stripped[2:].strip(), size_pt=10.5, base_color=DARK_TEXT)
            i += 1
            continue

        # Numbered list item
        m_num = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m_num:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.32)
            p.paragraph_format.first_line_indent = Inches(-0.24)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            r_num = p.add_run(f"{m_num.group(1)}. ")
            set_run_font(r_num, size_pt=10.5, bold=True, color=NAVY)
            add_formatted_text(p, m_num.group(2).strip(), size_pt=10.5, base_color=DARK_TEXT)
            i += 1
            continue

        # Standard body paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15
        if stripped.startswith("**Target Domain:**") or stripped.startswith("**Corpus Scope:**"):
            p.paragraph_format.space_after = Pt(2)
            add_formatted_text(p, stripped, size_pt=10.0, base_color=SLATE)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_formatted_text(p, stripped, size_pt=11.0, base_color=DARK_TEXT)
        i += 1

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    doc.core_properties.title = "Infodemiology of Disease-Associated Odors"
    doc.core_properties.created = now_utc
    doc.core_properties.modified = now_utc

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    target = OUT_DOCX
    try:
        doc.save(str(target))
    except PermissionError:
        target = OUT_DOCX.with_name(f"{OUT_DOCX.stem}_updated{OUT_DOCX.suffix}")
        doc.save(str(target))
        print(f"NOTE: {OUT_DOCX.name} is currently open/locked in Word; saved updated version to {target.name}.")
    print(f"Exported publication-ready Word manuscript -> {target} ({target.stat().st_size:,d} bytes)")


if __name__ == "__main__":
    build_docx()
