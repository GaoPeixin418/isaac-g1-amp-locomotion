# -*- coding: utf-8 -*-
"""Build a publication-grade Chinese academic journal .docx manuscript from
docs/论文正文_Adaptive_SymVCAMP.md with:
  - A4 margins, SimHei headings, SimSun + Times New Roman body text
  - Three-line academic tables (三线表)
  - Clean Unicode mathematical equations (zero raw LaTeX $ signs)
  - Bordered Algorithm 1 box
  - All 5 high-DPI figures embedded inline (including Fig 1 Isaac Sim robot snapshots)
  - Hanging-indent numbered references [1]-[16]
"""
import os
import re
import docx
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(REPO, "docs")
MD_PATH = os.path.join(DOCS_DIR, "论文正文_Adaptive_SymVCAMP.md")
DOCX_PATH = os.path.join(DOCS_DIR, "论文正文_Adaptive_SymVCAMP.docx")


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


def clean_latex_math(text):
    """Convert common LaTeX math macros into clean readable Unicode for Word."""
    s = text
    # Strip display $$...$$ and inline $...$
    s = re.sub(r"\$\$(.*?)\$\$", r"\1", s)
    s = re.sub(r"\$([^$]+)\$", r"\1", s)
    # Remove sizing / spacing commands
    for tok in [r"\left", r"\right", r"\Big", r"\big", r"\!", r"\,", r"\;", r"\qquad", r"\quad"]:
        s = s.replace(tok, " ")
    # Fractions \frac{a}{b} or \tfrac{a}{b} -> (a)/(b)
    s = re.sub(r"\\t?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\t?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    # \text{...} / \mathrm{...} / \mathcal{...} / \mathbb{...}
    s = re.sub(r"\\(?:text|mathrm)\{([^{}]+)\}", r"\1", s)
    s = s.replace(r"\mathbb{Z}_2", "ℤ₂").replace(r"\mathbb{Z}", "ℤ")
    s = s.replace(r"\mathbb{R}", "ℝ").replace(r"\mathbb{E}", "𝔼")
    s = s.replace(r"\mathcal{M}", "M").replace(r"\mathcal{S}", "S").replace(r"\mathcal{O}", "O")
    s = s.replace(r"\mathcal{A}", "A").replace(r"\mathcal{D}", "D").replace(r"\mathcal{L}", "L")
    s = s.replace(r"\widetilde{M}", "M̃")
    # Greek & operators
    rep = [
        (r"\lambda", "λ"), (r"\omega", "ω"), (r"\gamma", "γ"), (r"\theta", "θ"),
        (r"\phi", "φ"), (r"\psi", "ψ"), (r"\pi", "π"), (r"\mu", "μ"),
        (r"\epsilon", "ε"), (r"\tau", "τ"), (r"\Delta", "Δ"), (r"\nabla", "∇"),
        (r"\sum", "∑"), (r"\cdot", "·"), (r"\times", "×"), (r"\pm", "±"),
        (r"\equiv", "≡"), (r"\approx", "≈"), (r"\le", "≤"), (r"\ge", "≥"),
        (r"\in", "∈"), (r"\to", "→"), (r"\sim", "~"), (r"\top", "ᵀ"),
        (r"\dot{q}", "q̇"), (r"\sin", "sin"), (r"\max", "max"), (r"\min", "min"),
        (r"\mathrm{id}", "id"), (r"\|", "‖"), (r"^\circ", "°"), (r"^2", "²"),
        (r"\_", "_"),
    ]
    for k, v in rep:
        s = s.replace(k, v)
    # Clean remaining braces around simple subscripts/superscripts
    s = re.sub(r"_\{([^{}]+)\}", r"_\1", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)
    s = re.sub(r"\\tag\{(\d+)\}", r"   (\1)", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def add_formatted_runs(p, text, zh_font="宋体", en_font="Times New Roman", size_pt=10.5, default_bold=False, default_italic=False):
    """Parse **bold**, *italic*, `code`, and inline $math$ cleanly."""
    # First split by **bold**
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            inner = clean_latex_math(tok[2:-2])
            r = p.add_run(inner)
            set_run_font(r, zh_font=zh_font, en_font=en_font, size_pt=size_pt, bold=True, italic=default_italic)
        elif tok.startswith("`") and tok.endswith("`"):
            inner = clean_latex_math(tok[1:-1])
            r = p.add_run(inner)
            set_run_font(r, zh_font=zh_font, en_font=en_font, size_pt=size_pt, bold=default_bold, italic=default_italic)
        else:
            # Handle *italic* inside normal segments
            subtoks = re.split(r"(\*[^*]+\*)", tok)
            for st in subtoks:
                if not st:
                    continue
                if st.startswith("*") and st.endswith("*") and len(st) > 2:
                    inner = clean_latex_math(st[1:-1])
                    r = p.add_run(inner)
                    set_run_font(r, zh_font=zh_font, en_font=en_font, size_pt=size_pt, bold=default_bold, italic=True)
                else:
                    inner = clean_latex_math(st)
                    r = p.add_run(inner)
                    set_run_font(r, zh_font=zh_font, en_font=en_font, size_pt=size_pt, bold=default_bold, italic=default_italic)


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
    # Add mid-rule below header row + subtle shading
    for cell in table.rows[0].cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F1F5F9"/>'))
        tcPr.append(parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '</w:tcBorders>'
        ))


def add_algorithm_box(doc, code_lines):
    """Render Algorithm 1 in a clean top/bottom-bordered academic algorithm box."""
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
    p.paragraph_format.line_spacing = 1.15
    for idx, line in enumerate(code_lines):
        if idx > 0:
            p = cell.add_paragraph()
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
        r = p.add_run(line)
        set_run_font(r, zh_font="宋体", en_font="Consolas", size_pt=9.0, bold=(idx == 0))


def main():
    with open(MD_PATH, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\r\n") for ln in f.readlines()]

    doc = docx.Document()
    # A4 page setup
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

        # 2. English Subtitle (immediately after title, wrapped in **...**)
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
            r = p.add_run(title)
            set_run_font(r, zh_font="黑体", en_font="Times New Roman", size_pt=13, bold=True)
            i += 1
            continue

        if ln.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(ln[4:].strip())
            set_run_font(r, zh_font="黑体", en_font="Times New Roman", size_pt=11.5, bold=True)
            i += 1
            continue

        if ln.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_latex_math(ln[5:].strip()))
            set_run_font(r, zh_font="黑体", en_font="Times New Roman", size_pt=10.5, bold=True)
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

        # 5. Display Equations ($$...$$)
        if ln.startswith("$$") and ln.endswith("$$"):
            eq_clean = clean_latex_math(ln)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(5)
            r = p.add_run(eq_clean)
            set_run_font(r, zh_font="宋体", en_font="Cambria Math", size_pt=10.5, italic=False)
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
                # Skip separator row (--- / :---:)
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
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.15
            add_formatted_runs(p, ln, zh_font="宋体", en_font="Times New Roman", size_pt=9.0)
            i += 1
            continue

        # 11. Normal Academic Paragraph (or numbered/bulleted item)
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(3)
        if ln.startswith("- "):
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.first_line_indent = Cm(-0.35)
            add_formatted_runs(p, "• " + ln[2:], size_pt=10.5)
        elif re.match(r"^\d+\.\s", ln):
            p.paragraph_format.first_line_indent = Cm(0.74)
            add_formatted_runs(p, ln, size_pt=10.5)
        elif ln.startswith("**关键词**"):
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            add_formatted_runs(p, ln, size_pt=10.0)
        else:
            p.paragraph_format.first_line_indent = Cm(0.74)
            add_formatted_runs(p, ln, size_pt=10.5)
        i += 1

    doc.save(DOCX_PATH)
    print("Saved DOCX:", DOCX_PATH, f"({os.path.getsize(DOCX_PATH)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
