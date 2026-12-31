# -*- coding: utf-8 -*-
"""Convert the 17-slide speaking script Markdown into a polished, printable
SJTU-styled Word (.docx) document for advisor presentation rehearsal.

Input:
  docs/G1人形机器人行走项目汇报_逐页讲解稿_v16_r2.md
Output:
  docs/G1人形机器人行走项目汇报_逐页讲解稿_v16_r2.docx
"""
import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

REPO = Path(r"D:\Projects\isaac-g1-amp-locomotion")
MD_PATH = REPO / "docs" / "G1人形机器人行走项目汇报_逐页讲解稿_v16_r2.md"
OUT_DOCX = REPO / "docs" / "G1人形机器人行走项目汇报_逐页讲解稿_v16_r2.docx"

# SJTU Academic Palette
HEX_CRIMSON = "9E1B22"
HEX_CRIMSON_DARK = "7A1319"
HEX_CRIMSON_BG = "FDF4F4"
HEX_NAVY = "1E3A5F"
HEX_NAVY_BG = "F1F5FA"
HEX_GRAY_BG = "F6F7F9"
HEX_BORDER = "D5D9E0"
HEX_TEXT = "1F2937"
HEX_MUTED = "4B5563"
HEX_AMBER_BG = "FEF7EE"
HEX_AMBER = "B45309"

RGB_CRIMSON = RGBColor(0x9E, 0x1B, 0x22)
RGB_CRIMSON_DARK = RGBColor(0x7A, 0x13, 0x19)
RGB_NAVY = RGBColor(0x1E, 0x3A, 0x5F)
RGB_TEXT = RGBColor(0x1F, 0x29, 0x37)
RGB_MUTED = RGBColor(0x4B, 0x55, 0x63)
RGB_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RGB_AMBER = RGBColor(0xB4, 0x53, 0x09)


def set_run_fonts(run, size_pt=10.0, bold=False, italic=False, color=RGB_TEXT,
                  cn_font="微软雅黑", en_font="Calibri"):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), en_font)
    rFonts.set(qn("w:hAnsi"), en_font)
    rFonts.set(qn("w:eastAsia"), cn_font)
    rFonts.set(qn("w:cs"), en_font)


def set_para_shading(para, fill_hex):
    pPr = para._p.get_or_add_pPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    pPr.append(shd)


def set_para_borders(para, left=None, bottom=None, top=None, right=None):
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    for side, cfg in [("top", top), ("left", left), ("bottom", bottom), ("right", right)]:
        if cfg is not None:
            color, sz, space = cfg
            el = parse_xml(
                f'<w:{side} {nsdecls("w")} w:val="single" w:sz="{sz}" w:space="{space}" w:color="{color}"/>'
            )
            pBdr.append(el)
    pPr.append(pBdr)


def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=90, bottom=90, left=130, right=130):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color=HEX_BORDER, sz="4"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="none"/>'
        f'  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_CRIMSON}"/>'
        f'  <w:right w:val="none"/>'
        f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="E8EAEE"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def set_cell_left_border_only(cell, color=HEX_CRIMSON, sz="24", fill=HEX_CRIMSON_BG):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:top w:val="none"/>'
        f'  <w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="none"/>'
        f'  <w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    set_cell_shading(cell, fill)


def add_page_number_field(para):
    run_pre = para.add_run("第 ")
    set_run_fonts(run_pre, 8.5, color=RGB_MUTED)

    fld1 = parse_xml(
        f'<w:fldSimple {nsdecls("w")} w:instr="PAGE">'
        f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="微软雅黑"/>'
        f'<w:color w:val="{HEX_MUTED}"/><w:sz w:val="17"/></w:rPr><w:t>1</w:t></w:r>'
        f'</w:fldSimple>'
    )
    para._p.append(fld1)

    run_mid = para.add_run(" 页 / 共 ")
    set_run_fonts(run_mid, 8.5, color=RGB_MUTED)

    fld2 = parse_xml(
        f'<w:fldSimple {nsdecls("w")} w:instr="NUMPAGES">'
        f'<w:r><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="微软雅黑"/>'
        f'<w:color w:val="{HEX_MUTED}"/><w:sz w:val="17"/></w:rPr><w:t>1</w:t></w:r>'
        f'</w:fldSimple>'
    )
    para._p.append(fld2)

    run_suf = para.add_run(" 页")
    set_run_fonts(run_suf, 8.5, color=RGB_MUTED)


def clean_latex(text: str) -> str:
    """Replace inline LaTeX snippets with clean Unicode math symbols."""
    repls = [
        (r"$r_{\text{style}} = \tfrac{1}{2}[r(x,c) + r(\mathcal{M}_x x, \mathcal{M}_c c)]$",
         "r_style = ½ [ r(x, c) + r(Mₓ x, M_c c) ]"),
        (r"$p$", "p"),
        (r"$t$", "t"),
        (r"$r$", "r"),
        (r"$\mathbb{Z}_2$", "Z₂"),
        (r"$\bar{\lambda}$", "λ̄"),
        (r"$\lambda_t$", "λ_t"),
        (" * ", " × "),
    ]
    for src, dst in repls:
        text = text.replace(src, dst)
    # Catch any leftover simple $...$ wrappers
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    return text


INLINE_TOKEN_RE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")


def add_rich_runs(para, raw_text: str, base_pt=10.0, base_color=RGB_TEXT,
                  bold_color=None, force_italic=False, force_bold=False):
    text = clean_latex(raw_text)
    pos = 0
    for m in INLINE_TOKEN_RE.finditer(text):
        if m.start() > pos:
            r = para.add_run(text[pos:m.start()])
            set_run_fonts(r, base_pt, bold=force_bold, italic=force_italic, color=base_color)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Handle inline backticks inside bold
            sub_parts = re.split(r"(`[^`]+`)", inner)
            for sp in sub_parts:
                if not sp:
                    continue
                if sp.startswith("`") and sp.endswith("`"):
                    r = para.add_run(sp[1:-1])
                    set_run_fonts(r, base_pt, bold=True, italic=force_italic,
                                  color=(bold_color or base_color), en_font="Consolas")
                else:
                    r = para.add_run(sp)
                    set_run_fonts(r, base_pt, bold=True, italic=force_italic,
                                  color=(bold_color or base_color))
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            sub_parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", inner)
            for sp in sub_parts:
                if not sp:
                    continue
                if sp.startswith("**") and sp.endswith("**"):
                    r = para.add_run(sp[2:-2].replace("`", ""))
                    set_run_fonts(r, base_pt, bold=True, italic=True,
                                  color=(bold_color or base_color))
                elif sp.startswith("`") and sp.endswith("`"):
                    r = para.add_run(sp[1:-1])
                    set_run_fonts(r, base_pt - 0.2, bold=force_bold, italic=True,
                                  color=RGB_NAVY, en_font="Consolas")
                else:
                    r = para.add_run(sp)
                    set_run_fonts(r, base_pt, bold=force_bold, italic=True, color=base_color)
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            r = para.add_run(inner)
            set_run_fonts(r, base_pt - 0.3, bold=force_bold, italic=force_italic,
                          color=RGB_NAVY, en_font="Consolas")
        pos = m.end()
    if pos < len(text):
        r = para.add_run(text[pos:])
        set_run_fonts(r, base_pt, bold=force_bold, italic=force_italic, color=base_color)


def add_callout_box(doc, paragraphs_text, border_color=HEX_CRIMSON, fill_hex=HEX_CRIMSON_BG,
                    label=None, label_color=RGB_CRIMSON_DARK, body_pt=10.3, space_after_pt=6):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(16.6)
    set_cell_left_border_only(cell, color=border_color, sz="22", fill=fill_hex)
    set_cell_margins(cell, top=95, bottom=95, left=190, right=150)

    # Set table width explicitly
    tblPr = tbl._tbl.tblPr
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="9410" w:type="dxa"/>')
    tblPr.append(tblW)

    # Keep single-row callout together across page breaks
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

    first = True
    if label:
        p = cell.paragraphs[0]
        first = False
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(label)
        set_run_fonts(r, 9.2, bold=True, color=label_color)

    for idx, ptext in enumerate(paragraphs_text):
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4 if idx < len(paragraphs_text) - 1 else 0)
        p.paragraph_format.line_spacing = 1.38
        add_rich_runs(p, ptext, base_pt=body_pt, base_color=RGB_TEXT, bold_color=RGB_CRIMSON_DARK)

    # Small spacer after table
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(space_after_pt)


def render_markdown_table(doc, table_lines):
    rows_data = []
    for ln in table_lines:
        stripped = ln.strip().strip("|")
        cells = [c.strip() for c in stripped.split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        rows_data.append(cells)
    if not rows_data:
        return

    n_rows = len(rows_data)
    n_cols = len(rows_data[0])
    tbl = doc.add_table(rows=n_rows, cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Column widths tuned to A4 content width (~16.6 cm)
    if n_cols == 4:
        col_widths_cm = [3.6, 2.0, 2.1, 8.9]
    elif n_cols == 3:
        col_widths_cm = [4.0, 5.2, 7.4]
    else:
        col_widths_cm = [16.6 / n_cols] * n_cols

    tblPr = tbl._tbl.tblPr
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="9410" w:type="dxa"/>')
    tblPr.append(tblW)

    for r_idx, row in enumerate(rows_data):
        trPr = tbl.rows[r_idx]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for c_idx in range(n_cols):
            val = row[c_idx] if c_idx < len(row) else ""
            cell = tbl.cell(r_idx, c_idx)
            cell.width = Cm(col_widths_cm[c_idx])
            cell.vertical_anchor = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=80, bottom=80, left=110, right=110)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.2
            if r_idx == 0:
                set_cell_shading(cell, HEX_CRIMSON)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_rich_runs(p, val, base_pt=9.6, base_color=RGB_WHITE, force_bold=True)
            else:
                if r_idx % 2 == 0:
                    set_cell_shading(cell, HEX_GRAY_BG)
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == n_cols - 1 else WD_ALIGN_PARAGRAPH.CENTER
                add_rich_runs(p, val, base_pt=9.3, base_color=RGB_TEXT, bold_color=RGB_CRIMSON_DARK)

    # Fix tblGrid column widths for LibreOffice / Word accuracy
    tblGrid = tbl._tbl.find(qn("w:tblGrid"))
    if tblGrid is not None:
        for child in list(tblGrid):
            tblGrid.remove(child)
        for cw in col_widths_cm:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(round(cw * 567))))
            tblGrid.append(gc)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(6)


def build_docx():
    md_text = MD_PATH.read_text(encoding="utf-8")
    lines = md_text.splitlines()

    doc = Document()

    # Page setup: A4
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.9)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.header_distance = Cm(1.1)
    section.footer_distance = Cm(1.0)

    # Header (different first page)
    section.different_first_page_header_footer = True
    hdr = section.header
    hp = hdr.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("Adaptive Sym-VCAMP · Unitree G1 (29-DOF) 17 页汇报逐页讲解稿 (v16_r2)")
    set_run_fonts(hr, 8.3, color=RGB_MUTED)
    set_para_borders(hp, bottom=(HEX_BORDER, "4", "4"))

    # Footer
    ftr = section.footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(fp)

    fp1 = section.first_page_footer.paragraphs[0]
    fp1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number_field(fp1)

    # Default Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.0)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")

    i = 0
    n = len(lines)
    meta_block = []

    while i < n:
        ln = lines[i]
        s = ln.strip()

        # Skip horizontal rules
        if s == "---":
            i += 1
            continue

        # Blank line
        if not s:
            i += 1
            continue

        # Main Document Title (# ...)
        if s.startswith("# "):
            title_text = s[2:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run("SJTU 学术汇报逐页口播讲稿")
            set_run_fonts(r, 9.5, bold=True, color=RGB_CRIMSON)

            pt = doc.add_paragraph()
            pt.paragraph_format.space_before = Pt(0)
            pt.paragraph_format.space_after = Pt(10)
            pt.paragraph_format.line_spacing = 1.25
            rt = pt.add_run(title_text)
            set_run_fonts(rt, 17.5, bold=True, color=RGB_CRIMSON_DARK)
            set_para_borders(pt, bottom=(HEX_CRIMSON, "18", "6"))
            i += 1

            # Collect consecutive top metadata blockquote lines
            while i < n and lines[i].strip().startswith(">"):
                meta_block.append(lines[i].strip()[1:].strip())
                i += 1
            if meta_block:
                add_callout_box(
                    doc, meta_block,
                    border_color=HEX_NAVY, fill_hex=HEX_NAVY_BG,
                    label=None, body_pt=9.4, space_after_pt=8
                )
                meta_block = []
            continue

        # Section Heading (## ...)
        if s.startswith("## "):
            h_text = s[3:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            add_rich_runs(p, h_text, base_pt=13.5, base_color=RGB_CRIMSON_DARK,
                          bold_color=RGB_CRIMSON_DARK, force_bold=True)
            set_para_borders(p, bottom=(HEX_CRIMSON, "8", "3"))
            i += 1
            continue

        # Slide Heading (### ...)
        if s.startswith("### "):
            h_text = s[4:].strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(11)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            set_para_shading(p, HEX_GRAY_BG)
            set_para_borders(p, left=(HEX_CRIMSON, "24", "8"), bottom=(HEX_BORDER, "4", "3"))
            r = p.add_run(h_text)
            set_run_fonts(r, 11.8, bold=True, color=RGB_NAVY)
            i += 1
            continue

        # Markdown Table
        if s.startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            render_markdown_table(doc, tbl_lines)
            continue

        # Standalone Note Blockquote (> ...)
        if s.startswith(">"):
            bq_lines = []
            while i < n and lines[i].strip().startswith(">"):
                content = lines[i].strip()[1:].strip()
                if content:
                    bq_lines.append(content)
                i += 1
            if bq_lines:
                add_callout_box(
                    doc, bq_lines,
                    border_color=HEX_AMBER, fill_hex=HEX_AMBER_BG,
                    label="提示", label_color=RGB_AMBER, body_pt=9.5, space_after_pt=6
                )
            continue

        # Bullet items (- **建议时长** / - **口播正文** / - **视频提示** / - **导师追问 & 应答**)
        if s.startswith("- **建议时长**"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_rich_runs(p, "⏱ " + s[2:].strip(), base_pt=9.5, base_color=RGB_MUTED, bold_color=RGB_CRIMSON)
            i += 1
            continue

        if s.startswith("- **口播正文**"):
            i += 1
            script_paras = []
            while i < n and lines[i].strip().startswith(">"):
                content = lines[i].strip()[1:].strip()
                if content:
                    script_paras.append(content)
                i += 1
            if script_paras:
                add_callout_box(
                    doc, script_paras,
                    border_color=HEX_CRIMSON, fill_hex=HEX_CRIMSON_BG,
                    label="口播正文", label_color=RGB_CRIMSON_DARK, body_pt=10.3, space_after_pt=5
                )
            continue

        if s.startswith("- **视频提示**"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.35)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.28
            set_para_shading(p, HEX_AMBER_BG)
            set_para_borders(p, left=(HEX_AMBER, "16", "6"))
            add_rich_runs(p, "▶ " + s[2:].strip(), base_pt=9.6, base_color=RGB_TEXT, bold_color=RGB_AMBER)
            i += 1
            continue

        if s.startswith("- **导师追问 & 应答**"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run("❓ 导师常见追问 & 一句话应答")
            set_run_fonts(r, 9.6, bold=True, color=RGB_NAVY)
            i += 1
            # Read indented sub-bullets (  - *...*)
            while i < n and (lines[i].startswith("  - ") or lines[i].startswith("    ")):
                sub = lines[i].strip()
                if sub.startswith("- "):
                    sub = sub[2:].strip()
                sp = doc.add_paragraph()
                sp.paragraph_format.left_indent = Cm(0.65)
                sp.paragraph_format.first_line_indent = Cm(-0.30)
                sp.paragraph_format.space_before = Pt(1)
                sp.paragraph_format.space_after = Pt(2.5)
                sp.paragraph_format.line_spacing = 1.28
                is_q = sub.startswith("*问：") or sub.startswith("问：")
                add_rich_runs(
                    sp, ("• " + sub),
                    base_pt=9.5,
                    base_color=(RGB_NAVY if is_q else RGB_TEXT),
                    bold_color=RGB_NAVY,
                    force_bold=is_q
                )
                i += 1
            continue

        # Numbered list items (e.g., Core concepts cheat-sheet at end)
        m_num = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m_num:
            num, body = m_num.group(1), m_num.group(2)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65)
            p.paragraph_format.first_line_indent = Cm(-0.65)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.32
            if int(num) % 2 == 1:
                set_para_shading(p, HEX_GRAY_BG)
            rn = p.add_run(f"{int(num):02d}.  ")
            set_run_fonts(rn, 9.8, bold=True, color=RGB_CRIMSON)
            add_rich_runs(p, body, base_pt=9.8, base_color=RGB_TEXT, bold_color=RGB_NAVY)
            i += 1
            continue

        # Default paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.32
        add_rich_runs(p, s, base_pt=10.0, base_color=RGB_TEXT, bold_color=RGB_CRIMSON_DARK)
        i += 1

    doc.save(str(OUT_DOCX))
    print(f"Successfully built DOCX -> {OUT_DOCX}")


if __name__ == "__main__":
    build_docx()
