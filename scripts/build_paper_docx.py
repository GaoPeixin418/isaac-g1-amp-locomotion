# -*- coding: utf-8 -*-
"""Build a publication-grade Chinese academic journal .docx manuscript from
docs/论文正文_Adaptive_SymVCAMP.md with:
  - A4 margins, SimHei headings, SimSun + Times New Roman body text
  - Three-line academic tables (三线表)
  - 100% NATIVE, EDITABLE Word OMML (<m:oMath>) equations via latex2mathml + Microsoft Office MML2OMML.XSL
    * Display equations (1)-(10): centered OMML + right-aligned equation number in borderless 3-col layout
    * Inline math ($...$): native editable <m:oMath> in paragraphs, headings, captions, tables, and Algorithm 1
  - Bordered Algorithm 1 box with native OMML math symbols
  - All 7 high-DPI figures embedded inline
  - Hanging-indent numbered references [1]-[26]
"""
import os
import re
import docx
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml
from docx.oxml.ns import qn, nsdecls
from lxml import etree
import latex2mathml.converter

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(REPO, "docs")
MD_PATH = os.path.join(DOCS_DIR, "论文正文_Adaptive_SymVCAMP.md")
DOCX_PATH = os.path.join(DOCS_DIR, "论文正文_Adaptive_SymVCAMP.docx")

MML2OMML_XSL = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"
_XSLT_TRANSFORM = etree.XSLT(etree.parse(MML2OMML_XSL))
_OMML_COUNT = {"display": 0, "inline": 0}


def set_run_font(run, zh_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False, italic=False, color=None):
    run.font.name = en_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), zh_font)
    run._element.rPr.rFonts.set(qn("w:ascii"), en_font)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), en_font)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)


def normalize_latex_for_omml(tex: str) -> str:
    """Clean minor LaTeX spacing/sizing macros so latex2mathml + MML2OMML.XSL produce crisp OMML."""
    s = tex.strip()
    # Replace \Big( ... \Big) and \big( ... \big) with \left( ... \right)
    s = re.sub(r"\\(?:Big|big|bigg|Bigg)\s*\(", r"\\left(", s)
    s = re.sub(r"\\(?:Big|big|bigg|Bigg)\s*\)", r"\\right)", s)
    s = re.sub(r"\\(?:Big|big|bigg|Bigg)\s*\[", r"\\left[", s)
    s = re.sub(r"\\(?:Big|big|bigg|Bigg)\s*\]", r"\\right]", s)
    # Remove negative/thin spacing commands that create extra spaces or warnings
    for sp in (r"\!", r"\,", r"\;", r"\:"):
        s = s.replace(sp, " ")
    # Normalize \le / \ge / upright operators / escaped underscores in \text{}
    s = s.replace(r"\le ", r"\leq ").replace(r"\ge ", r"\geq ")
    s = re.sub(r"\\text\{([^{}]*?)\\_([^{}]*?)\}", r"\\text{\1_\2}", s)
    s = re.sub(r"\\max\b", r"\\mathrm{max}", s)
    s = re.sub(r"\\min\b", r"\\mathrm{min}", s)
    return s.strip()


def latex_to_omml_element(tex: str, font_size_pt: float = 10.5):
    """Convert a LaTeX math string to a native Word <m:oMath> lxml element."""
    clean_tex = normalize_latex_for_omml(tex)
    mathml_str = latex2mathml.converter.convert(clean_tex)
    mathml_tree = etree.fromstring(mathml_str.encode("utf-8"))
    omml_tree = _XSLT_TRANSFORM(mathml_tree)
    omml_root = omml_tree.getroot()

    # Set Cambria Math font size on all math runs (<m:r>) for clean visual consistency
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    sz_val = str(int(round(font_size_pt * 2)))  # Word half-points
    for mr in omml_root.findall(f".//{{{m_ns}}}r"):
        rpr = mr.find(f"{{{w_ns}}}rPr")
        if rpr is None:
            rpr = etree.Element(f"{{{w_ns}}}rPr")
            # Insert rPr right after m:rPr if present, else at index 0
            mrpr = mr.find(f"{{{m_ns}}}rPr")
            idx = 1 if mrpr is not None else 0
            mr.insert(idx, rpr)
        if rpr.find(f"{{{w_ns}}}sz") is None:
            sz = etree.SubElement(rpr, f"{{{w_ns}}}sz")
            sz.set(f"{{{w_ns}}}val", sz_val)
        if rpr.find(f"{{{w_ns}}}szCs") is None:
            szcs = etree.SubElement(rpr, f"{{{w_ns}}}szCs")
            szcs.set(f"{{{w_ns}}}val", sz_val)
    return omml_root


def append_inline_omml(p, tex: str, size_pt: float = 10.5):
    omml_el = latex_to_omml_element(tex, font_size_pt=size_pt)
    p._p.append(omml_el)
    _OMML_COUNT["inline"] += 1


def add_display_equation(doc, raw_line: str):
    """Add a centered native Word OMML display equation with right-aligned equation number (n)."""
    inner = raw_line.strip()
    if inner.startswith("$$") and inner.endswith("$$"):
        inner = inner[2:-2].strip()

    # Extract \tag{n}
    tag_num = ""
    m_tag = re.search(r"\\tag\{([^}]+)\}", inner)
    if m_tag:
        tag_num = m_tag.group(1).strip()
        inner = re.sub(r"\s*\\tag\{[^}]+\}\s*", "", inner).strip()

    # Strip trailing punctuation from math string if any (keep inside math or cleanly at end)
    # Borderless 3-column table: [1.5 cm | 12.92 cm centered OMML | 1.5 cm right-aligned (n)] = 15.92 cm (A4 - 2*2.54)
    tbl = doc.add_table(rows=1, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tblPr = tbl._tbl.tblPr
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:bottom w:val="none"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    ))

    widths = [Cm(1.4), Cm(13.12), Cm(1.4)]
    for c_idx, w in enumerate(widths):
        cell = tbl.cell(0, c_idx)
        cell.width = w
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)

    # Center cell: native Word OMML equation
    p_eq = tbl.cell(0, 1).paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    omml_el = latex_to_omml_element(inner, font_size_pt=10.5)
    p_eq._p.append(omml_el)
    _OMML_COUNT["display"] += 1

    # Right cell: equation number (n)
    if tag_num:
        p_num = tbl.cell(0, 2).paragraphs[0]
        p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = p_num.add_run(f"({tag_num})")
        set_run_font(r, zh_font="宋体", en_font="Times New Roman", size_pt=10.5, bold=False)


def _add_text_with_inline_math(p, text, zh_font, en_font, size_pt, bold=False, italic=False):
    """Split text by $...$ inline math and emit normal runs + native OMML <m:oMath> objects."""
    parts = re.split(r"(\$[^$]+\$)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$") and len(part) >= 3:
            tex = part[1:-1]
            append_inline_omml(p, tex, size_pt=size_pt)
        else:
            r = p.add_run(part)
            set_run_font(r, zh_font=zh_font, en_font=en_font, size_pt=size_pt, bold=bold, italic=italic)


def add_formatted_runs(p, text, zh_font="宋体", en_font="Times New Roman", size_pt=10.5, default_bold=False, default_italic=False):
    """Parse **bold**, `code`, *italic*, and inline $math$ cleanly (converting all $math$ to native Word OMML)."""
    # Protect inline $...$ so asterisks inside math (e.g. $q^*$) aren't parsed as markdown bold/italic
    math_slots = []
    def _stash(m):
        math_slots.append(m.group(0))
        return f"@@MATH{len(math_slots)-1}@@"

    stashed = re.sub(r"\$[^$]+\$", _stash, text)

    def _restore(s):
        return re.sub(r"@@MATH(\d+)@@", lambda m: math_slots[int(m.group(1))], s)

    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", stashed)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            inner = _restore(tok[2:-2])
            _add_text_with_inline_math(p, inner, zh_font, en_font, size_pt, bold=True, italic=default_italic)
        elif tok.startswith("`") and tok.endswith("`"):
            inner = _restore(tok[1:-1])
            _add_text_with_inline_math(p, inner, zh_font, en_font, size_pt, bold=default_bold, italic=default_italic)
        else:
            subtoks = re.split(r"(\*[^*]+\*)", tok)
            for st in subtoks:
                if not st:
                    continue
                if st.startswith("*") and st.endswith("*") and len(st) > 2:
                    inner = _restore(st[1:-1])
                    _add_text_with_inline_math(p, inner, zh_font, en_font, size_pt, bold=default_bold, italic=True)
                else:
                    inner = _restore(st)
                    _add_text_with_inline_math(p, inner, zh_font, en_font, size_pt, bold=default_bold, italic=default_italic)


def style_three_line_table(table):
    """Apply Chinese/IEEE academic three-line table (三线表) borders."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="none"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))
        tcPr.append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '</w:tcBorders>'
        ))


# Map raw ASCII/pseudocode math inside Algorithm 1 to proper $LaTeX$ so Algorithm 1 ALSO gets native OMML!
ALGO_MATH_MAP = [
    ("D_ref", r"$\mathcal{D}_{\text{ref}}$"),
    ("λ_base=0.50", r"$\lambda_{\text{base}}=0.50$"),
    ("λ_max=0.78", r"$\lambda_{\max}=0.78$"),
    ("π_θ", r"$\pi_\theta$"),
    ("V_ψ", r"$V_\psi$"),
    ("D_φ", r"$D_\phi$"),
    ("m_0 ← 0", r"$m_0 \leftarrow 0$"),
    ("k = 1, ..., K", r"$k = 1, \dots, K$"),
    ("a_t ~ π_θ(· | o_t, c_t)", r"$a_t \sim \pi_\theta(\cdot \mid o_t, c_t)$"),
    ("x_t", r"$x_t$"),
    ("r_t^{Sym-VCAMP}", r"$r_t^{\text{Sym-VCAMP}}$"),
    ("(ω_{xy,t}, n_{xy,t})", r"$(\omega_{xy,t}, n_{xy,t})$"),
    ("λ_t", r"$\lambda_t$"),
    ("r_t ← λ_t r_t^{task} + (1 - λ_t) r_t^{Sym-VCAMP}",
     r"$r_t \leftarrow \lambda_t r_t^{\text{task}} + (1 - \lambda_t) r_t^{\text{Sym-VCAMP}}$"),
    ("{(x, c), (M x, M_c c)}", r"$\{(x, c), (\mathcal{M}x, \mathcal{M}_c c)\}$"),
    (" φ", r" $\phi$"),
    (" T", r" $\mathcal{T}$"),
]


def add_algorithm_box(doc, code_lines):
    """Render Algorithm 1 in a clean top/bottom-bordered academic box with native OMML math."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '</w:tcBorders>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.2
    for idx, line in enumerate(code_lines):
        if idx > 0:
            p = cell.add_paragraph()
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.2
        ln_tex = line
        # Apply longer replacements first
        for src, dst in sorted(ALGO_MATH_MAP, key=lambda kv: -len(kv[0])):
            if src in ln_tex:
                ln_tex = ln_tex.replace(src, dst)
        _add_text_with_inline_math(p, ln_tex, zh_font="宋体", en_font="Times New Roman",
                                   size_pt=9.5, bold=(idx == 0))


def main():
    with open(MD_PATH, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f.readlines()]

    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.54)
    sec.right_margin = Cm(2.54)

    i = 0
    in_refs = False
    while i < len(lines):
        ln = lines[i].strip()
        if not ln or ln == "---":
            i += 1
            continue

        # 1. Main Title (# ...)
        if ln.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(ln[2:].strip())
            set_run_font(r, zh_font="黑体", en_font="Times New Roman", size_pt=16, bold=True)
            i += 1
            continue

        # 2. English Subtitle
        if i < 6 and ln.startswith("**Adaptive Sym-VCAMP"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(12)
            r = p.add_run(ln.strip("*"))
            set_run_font(r, zh_font="宋体", en_font="Times New Roman", size_pt=11, bold=True)
            i += 1
            continue

        # 3. Section Headings (## / ### / ####)
        if ln.startswith("## "):
            title = ln[3:].strip()
            in_refs = ("参考文献" in title)
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.keep_with_next = True
            if title == "摘要":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_runs(p, title, zh_font="黑体", en_font="Times New Roman", size_pt=13, default_bold=True)
            i += 1
            continue

        if ln.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, ln[4:].strip(), zh_font="黑体", en_font="Times New Roman", size_pt=11.5, default_bold=True)
            i += 1
            continue

        if ln.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, ln[5:].strip(), zh_font="黑体", en_font="Times New Roman", size_pt=10.5, default_bold=True)
            i += 1
            continue

        # 4. Algorithm Code Block (```text ... ```)
        if ln.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i].rstrip("\r\n"))
                i += 1
            add_algorithm_box(doc, code_lines)
            p_sp = doc.add_paragraph()
            p_sp.paragraph_format.space_before = Pt(2)
            p_sp.paragraph_format.space_after = Pt(4)
            i += 1
            continue

        # 5. Display Equations ($$...$$) -> Native Word OMML centered + right-aligned (n)
        if ln.startswith("$$") and ln.endswith("$$"):
            add_display_equation(doc, ln)
            i += 1
            continue

        # 6. Markdown Table (| ... |)
        if ln.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_data = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.match(r"^:?-{2,}:?$", c) for c in cells):
                    continue
                rows_data.append(cells)
            if rows_data:
                ncols = len(rows_data[0])
                tbl = doc.add_table(rows=len(rows_data), cols=ncols)
                for r_idx, r_vals in enumerate(rows_data):
                    for c_idx in range(min(len(r_vals), ncols)):
                        cell = tbl.cell(r_idx, c_idx)
                        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                        p = cell.paragraphs[0]
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                        p.paragraph_format.space_before = Pt(2)
                        p.paragraph_format.space_after = Pt(2)
                        p.paragraph_format.line_spacing = 1.05
                        add_formatted_runs(p, r_vals[c_idx], zh_font="宋体", en_font="Times New Roman",
                                           size_pt=8.2 if ncols >= 9 else 9.0, default_bold=(r_idx == 0))
                style_three_line_table(tbl)
                p_sp = doc.add_paragraph()
                p_sp.paragraph_format.space_before = Pt(2)
                p_sp.paragraph_format.space_after = Pt(4)
            continue

        # 7. Embedded Image (![alt](path))
        m_img = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", ln)
        if m_img:
            rel_path = m_img.group(2)
            img_path = os.path.join(DOCS_DIR, rel_path.replace("/", os.sep))
            if os.path.exists(img_path):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.keep_with_next = True
                run = p.add_run()
                run.add_picture(img_path, width=Cm(15.6))
            else:
                print("WARNING: image not found:", img_path)
            i += 1
            continue

        # 8. Table Title (**表 1 ...**)
        if ln.startswith("**表 "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            add_formatted_runs(p, ln, zh_font="黑体", en_font="Times New Roman", size_pt=9.5, default_bold=True)
            i += 1
            continue

        # 9. Figure Caption (*图 1 ...*)
        if ln.startswith("*图 ") and ln.endswith("*"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p, ln[1:-1], zh_font="宋体", en_font="Times New Roman", size_pt=9.0)
            i += 1
            continue

        # 10. References ([1] ...)
        if in_refs and re.match(r"^\[\d+\]", ln):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.75)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, ln, zh_font="宋体", en_font="Times New Roman", size_pt=9.0)
            i += 1
            continue

        # 11. Numbered / bulleted list items
        if re.match(r"^(\d+\.\s+|-\s+)", ln):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.65)
            p.paragraph_format.first_line_indent = Cm(-0.45)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.25
            add_formatted_runs(p, ln, zh_font="宋体", en_font="Times New Roman", size_pt=10.5)
            i += 1
            continue

        # 12. Standard body paragraph (with 2-char Chinese indent except Keywords)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.25
        if not ln.startswith("**关键词**"):
            p.paragraph_format.first_line_indent = Cm(0.74)
        add_formatted_runs(p, ln, zh_font="宋体", en_font="Times New Roman", size_pt=10.5)
        i += 1

    doc.save(DOCX_PATH)
    print(f"Saved DOCX: {DOCX_PATH} ({os.path.getsize(DOCX_PATH)/1024:.1f} KB)")
    print(f"Native Word OMML objects created: display={_OMML_COUNT['display']}, inline={_OMML_COUNT['inline']}, total={_OMML_COUNT['display'] + _OMML_COUNT['inline']}")


if __name__ == "__main__":
    main()
