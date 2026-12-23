"""Build a 17-slide SJTU-style academic presentation for the Unitree G1 Adaptive Sym-VCAMP project.

Clones the official SJTU template (cover, TOC, crimson section dividers, content master, ending slide)
from the user's reference PPTX and populates it with custom architecture diagrams, audited experimental
tables, and real Isaac Sim + MuJoCo simulation figures.

Output:
  D:/Projects/isaac-g1-amp-locomotion/docs/G1人形机器人行走项目汇报_Adaptive_SymVCAMP.pptx
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

TEMPLATE_PPTX = Path(
    r"C:\Users\GPX\.gemini\antigravity\brain\3b055a12-a945-4825-9aae-94cc3afec9a7"
    r"\.user_uploaded\media_1797932743147_4942037d.pptx"
)
FIG_DIR = Path(r"D:\Projects\isaac-g1-amp-locomotion\docs\figures")
OUT_PPTX = Path(
    r"D:\Projects\isaac-g1-amp-locomotion\docs\G1人形机器人行走项目汇报_Adaptive_SymVCAMP.pptx"
)

# SJTU Palette
CRIMSON = RGBColor(0x9E, 0x1B, 0x22)
CRIMSON_DARK = RGBColor(0x7A, 0x13, 0x19)
CRIMSON_BG = RGBColor(0xFD, 0xF2, 0xF2)
CRIMSON_BORDER = RGBColor(0xD9, 0x82, 0x87)

NAVY = RGBColor(0x1E, 0x3A, 0x5F)
NAVY_BG = RGBColor(0xEE, 0xF4, 0xFA)
NAVY_BORDER = RGBColor(0x8C, 0xAE, 0xD2)

GREEN = RGBColor(0x1B, 0x7A, 0x4E)
GREEN_BG = RGBColor(0xED, 0xF8, 0xF2)
GREEN_BORDER = RGBColor(0x7D, 0xC4, 0x9E)

AMBER = RGBColor(0xB4, 0x53, 0x09)
AMBER_BG = RGBColor(0xFE, 0xF6, 0xEC)
AMBER_BORDER = RGBColor(0xE6, 0xB3, 0x7E)

TEXT_DARK = RGBColor(0x1F, 0x29, 0x37)
TEXT_MUTED = RGBColor(0x4B, 0x55, 0x63)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GRAY_BG = RGBColor(0xF8, 0xFA, 0xFC)
GRAY_BORDER = RGBColor(0xCB, 0xD5, 0xE1)

FONT_CN = "微软雅黑"


def prepare_cropped_assets():
    """Crop the 2-panel algorithm logic figure into clean Left (Sym-VCAMP) and Right (Gate) panels."""
    src = FIG_DIR / "ppt_fig_algorithm_logic.png"
    im = Image.open(src)
    w, h = im.size
    left_path = FIG_DIR / "ppt_fig_algo_left.png"
    right_path = FIG_DIR / "ppt_fig_algo_right.png"
    im.crop((0, 0, int(w * 0.485), h)).save(left_path)
    im.crop((int(w * 0.485), 0, w, h)).save(right_path)
    return left_path, right_path


def set_run_font(run, size_pt, bold=False, color=TEXT_DARK, font_name=FONT_CN):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color


def replace_text_preserve_format(shape, new_text):
    """Replace all text in a shape's text_frame while preserving the first run's formatting."""
    if not shape.has_text_frame:
        return
    tf = shape.text_frame
    if not tf.paragraphs:
        return
    p0 = tf.paragraphs[0]
    if p0.runs:
        p0.runs[0].text = new_text
        for r in p0.runs[1:]:
            r.text = ""
    else:
        p0.text = new_text
    # Clear any extra paragraphs
    for p in tf.paragraphs[1:]:
        for r in p.runs:
            r.text = ""


def replace_in_group_recursive(shapes, old_substr, new_text):
    for sh in shapes:
        if sh.shape_type == 6:  # GROUP
            replace_in_group_recursive(sh.shapes, old_substr, new_text)
        elif sh.has_text_frame and old_substr in sh.text_frame.text:
            replace_text_preserve_format(sh, new_text)


def add_picture_fit(slide, img_path, left, top, max_w, max_h, center_x=True, center_y=True):
    """Add picture preserving exact aspect ratio within (max_w, max_h) bounding box."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect >= box_aspect:
        w = max_w
        h = w / aspect
    else:
        h = max_h
        w = h * aspect
    x = left + (max_w - w) / 2 if center_x else left
    y = top + (max_h - h) / 2 if center_y else top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), Inches(w), Inches(h))


def set_slide_title(slide, title_text, tag_text=None):
    """Populate the Vertical Title and Text layout's title placeholder (idx=11) cleanly on one line."""
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 11:
            ph.left = Inches(0.73)
            ph.top = Inches(0.32)
            ph.width = Inches(9.20)
            ph.height = Inches(0.62)
            ph.text_frame.clear()
            p = ph.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = title_text
            set_run_font(r, 22, bold=True, color=CRIMSON_DARK)
            break


def add_card(slide, left, top, w, h, title, lines, bg=NAVY_BG, border=NAVY_BORDER,
             title_color=NAVY, title_pt=13.5, body_pt=11.0, bullet="• "):
    """Add a rounded pastel card matching the SJTU reference template."""
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h)
    )
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = border
    sh.line.width = Pt(1.4)

    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.11)
    tf.margin_bottom = Inches(0.08)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4)
    r0 = p0.add_run()
    r0.text = title
    set_run_font(r0, title_pt, bold=True, color=title_color)

    for ln in lines:
        p = tf.add_paragraph()
        p.space_after = Pt(2.5)
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = f"{bullet}{ln}" if bullet else ln
        set_run_font(r, body_pt, bold=False, color=TEXT_DARK)
    return sh


def add_banner(slide, left, top, w, h, text, bg=CRIMSON_BG, border=CRIMSON,
               color=CRIMSON_DARK, pt=11.5, bold=True):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h)
    )
    sh.adjustments[0] = 0.15
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = border
    sh.line.width = Pt(1.2)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.18)
    tf.margin_right = Inches(0.18)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = text
    set_run_font(r, pt, bold=bold, color=color)
    return sh


def add_arrow_right(slide, x, y, w=0.28, h=0.24, color=CRIMSON):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    return sh


def add_styled_table(slide, left, top, w, h, headers, rows, col_widths=None,
                     highlight_row=None, font_pt=10.0):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(w), Inches(h)
    )
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    # Header
    for c, h_text in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = CRIMSON
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        set_run_font(r, font_pt, bold=True, color=WHITE)

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        is_hl = (highlight_row is not None and r_idx == highlight_row)
        bg = CRIMSON_BG if is_hl else (WHITE if r_idx % 2 == 0 else GRAY_BG)
        for c, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            set_run_font(
                r, font_pt,
                bold=(is_hl or c == 0),
                color=(CRIMSON_DARK if is_hl else TEXT_DARK)
            )
    return tbl_shape


def add_divider_subtitle(slide, text):
    """Add or update subtitle text on a crimson SJTU section divider slide."""
    for sh in slide.shapes:
        if sh.has_text_frame and sh.name == "文本框 8":
            replace_text_preserve_format(sh, text)
            return
    tb = slide.shapes.add_textbox(Inches(4.30), Inches(5.32), Inches(7.80), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = text
    set_run_font(r, 17, bold=False, color=WHITE)


def delete_slide(prs, slide_index):
    """Cleanly remove a slide from a python-pptx Presentation."""
    xml_slides = prs.slides._sldIdLst
    sldId = xml_slides[slide_index]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    xml_slides.remove(sldId)


def reorder_slides(prs, new_order):
    """Reorder slides in prs according to 0-based index list new_order."""
    xml_slides = prs.slides._sldIdLst
    elements = [xml_slides[i] for i in new_order]
    for el in list(xml_slides):
        xml_slides.remove(el)
    for el in elements:
        xml_slides.append(el)


def build_presentation():
    algo_left, algo_right = prepare_cropped_assets()
    prs = Presentation(str(TEMPLATE_PPTX))
    content_layout = prs.slide_layouts[19]  # Official SJTU Vertical Title and Text layout

    # ------------------------------------------------------------------
    # 1. Update preserved template slides in place:
    #    idx 0 = Cover
    #    idx 1 = TOC
    #    idx 2 = Section 1 Divider
    #    idx 6 = Section 2 Divider
    #    idx 9 = Section 3 Divider
    #    idx 15 = Ending Slide
    # ------------------------------------------------------------------
    # Cover (Slide 1)
    s_cover = prs.slides[0]
    for sh in s_cover.shapes:
        if sh.has_text_frame:
            txt = sh.text_frame.text
            if "VLA-CoT" in txt:
                replace_text_preserve_format(sh, "面向自然步态与复杂盲地形抗扰的人形机器人行走控制")
            elif "汇报人" in txt:
                replace_text_preserve_format(sh, "汇报人：高培鑫")
            elif "日期" in txt:
                replace_text_preserve_format(sh, "日期：2026-12-22")

    # Add crisp English/project subtitle directly under main title on Cover
    tb_sub = s_cover.shapes.add_textbox(Inches(1.2), Inches(5.20), Inches(10.93), Inches(0.45))
    tf_sub = tb_sub.text_frame
    p_sub = tf_sub.paragraphs[0]
    p_sub.alignment = PP_ALIGN.CENTER
    r_sub = p_sub.add_run()
    r_sub.text = "Adaptive Sym-VCAMP · Unitree G1 (29-DOF) 强化学习与对抗运动先验项目汇报"
    set_run_font(r_sub, 15.5, bold=False, color=TEXT_MUTED)

    # TOC (Slide 2)
    s_toc = prs.slides[1]
    for sh in s_toc.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text
            if "研究任务" in t:
                replace_text_preserve_format(sh, "研究背景与问题诊断")
            elif "已完成工作" in t:
                replace_text_preserve_format(sh, "核心算法架构与关键技术")
            elif "近期进展" in t:
                replace_text_preserve_format(sh, "实验验证、可视化成果与后续规划")

    # Section 1 Divider (idx 2)
    s_div1 = prs.slides[2]
    replace_in_group_recursive(s_div1.shapes, "研究任务", "研究背景与问题诊断")
    add_divider_subtitle(s_div1, "Unitree G1 (29-DOF) 盲态人形行走：自然步态与复杂地形抗扰的协同突破")

    # Section 2 Divider (idx 6)
    s_div2 = prs.slides[6]
    replace_in_group_recursive(s_div2.shapes, "已完成工作", "核心算法架构与关键技术")
    add_divider_subtitle(s_div2, "防捷径联合镜像等变判别器 · 扰动感知死区门控 · 零手工惩罚训练闭环")

    # Section 3 Divider (idx 9)
    s_div3 = prs.slides[9]
    replace_in_group_recursive(s_div3.shapes, "近期进展", "实验验证、可视化成果与后续规划")
    add_divider_subtitle(s_div3, "平地 2×2 消融 · 6 场景盲地形帕累托占优 · Isaac Sim 与 MuJoCo 零样本迁移")

    # Ending Slide (idx 15)
    s_end = prs.slides[15]
    for sh in s_end.shapes:
        if sh.has_text_frame and "VLA-CoT" in sh.text_frame.text:
            replace_text_preserve_format(sh, "Unitree G1 人形机器人行走控制汇报 · Adaptive Sym-VCAMP")

    # Keep old slides intact while adding new slides so partnames (slide17..slide27) never collide!
    # We will delete the 10 old VLA content slides AFTER adding all new slides.

    # Helper to append a new SJTU content slide
    def new_content_slide(title, tag=None):
        s = prs.slides.add_slide(content_layout)
        set_slide_title(s, title, tag)
        return s

    # ==================================================================
    # SECTION 1 CONTENT SLIDES (Slides 4, 5, 6)
    # ==================================================================
    # Slide 4: 1.1 研究场景与核心目标
    s4 = new_content_slide("1.1  研究场景与核心目标", "PART 01 · 研究背景")
    add_card(
        s4, 0.55, 1.18, 3.85, 2.02,
        "工程平台与盲态设定",
        [
            "对象：Unitree G1 29 自由度人形机器人",
            "训练：Isaac Lab 4096 环境 GPU 并行",
            "盲态：仅用 5 帧本体观测 (IMU+关节)",
            "无相机 / 无雷达 / 无地形高程图"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=13.5, body_pt=11.0
    )
    add_card(
        s4, 4.74, 1.18, 3.85, 2.02,
        "现有 AMP 行走的核心矛盾",
        [
            "平地易出现“左右跛行”与单侧转向偏斜",
            "纯手工步态惩罚调参繁琐且姿态僵硬",
            "加入复杂地形/强推后，平地自然度严重退化",
            "跨物理引擎 (Sim2Sim) 易失稳或跟踪崩塌"
        ],
        bg=AMBER_BG, border=AMBER_BORDER, title_color=AMBER, title_pt=13.5, body_pt=11.0
    )
    add_card(
        s4, 8.93, 1.18, 3.85, 2.02,
        "本项目核心增量目标",
        [
            "零手工步态整形惩罚：纯靠对抗先验学自然步态",
            "对称性：消除判别器镜像偏见，360° 转向均衡",
            "抗扰性：盲地形 + 3D 强推高生存且不伤平地自然度",
            "迁移性：Isaac Lab → MuJoCo 零样本直接泛化"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=13.5, body_pt=11.0
    )
    # Visual preview strip at bottom
    add_picture_fit(s4, FIG_DIR / "fig0_visual_showcase.png", 0.55, 3.35, 12.23, 2.85)
    add_banner(
        s4, 0.55, 6.30, 12.23, 0.48,
        "核心目标：在完全盲态、零手工步态整形惩罚的前提下，打破“自然人类步态 vs. 复杂地形强抗扰”的跷跷板权衡。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=11.5
    )

    # Slide 5: 1.2 问题诊断：为什么现有 AMP 在人形盲地形上失效？
    s5 = new_content_slide("1.2  问题诊断：为什么现有 AMP 在人形盲地形上失效？", "PART 01 · 问题诊断")
    add_card(
        s5, 0.55, 1.22, 5.25, 1.55,
        "症结 1：判别器内生镜像偏见 (−14.5%) 导致“跛行”",
        [
            "离线诊断：AMP-Base 策略单步等变误差仅 5.97%",
            "但判别器对镜像状态打分存在 −14.5% 系统性偏见 (0.927→0.793)",
            "结论：真正把机器人“教瘸”的是判别器，而非策略网络"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=12.5, body_pt=10.5
    )
    add_card(
        s5, 0.55, 2.92, 5.25, 1.55,
        "症结 2：仅指令条件化引发小样本单侧坍缩 (88.7%)",
        [
            "VC-AMP 引入速度指令条件 c_t 后按运动方向分桶打分",
            "动捕库 (LAFAN1) 左右转向片段极度稀疏且分布不均",
            "1800 iter 时左右 360° 转向能力出现 88.7% 严重单侧偏斜"
        ],
        bg=AMBER_BG, border=AMBER_BORDER, title_color=AMBER, title_pt=12.5, body_pt=10.5
    )
    add_card(
        s5, 0.55, 4.62, 5.25, 1.55,
        "症结 3：固定权重地形训练反噬平地自然度 (+42.7%)",
        [
            "Fixed-λ 在混合地形与 3D 强推下，风格与任务奖励持续拔河",
            "地形生存升至 72.2%，但平地关节分布误差 KS 从 0.220 恶化至 0.314",
            "MuJoCo 零样本迁移时平地速度误差放大 3.7 倍 (0.267 m/s)"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.5, body_pt=10.5
    )
    # Right side: real fig1
    add_picture_fit(s5, FIG_DIR / "fig1_symmetry_breakthrough.png", 5.98, 1.22, 6.80, 4.95)
    add_banner(
        s5, 0.55, 6.30, 12.23, 0.46,
        "诊断结论：对称性问题出在“判别器偏见 + 方向样本稀疏”，而自然度退化出在“平地与受扰态共用固定奖励权重”。",
        bg=GRAY_BG, border=NAVY_BORDER, color=NAVY, pt=11.2
    )

    # Slide 6: 1.3 总体技术框架：Adaptive Sym-VCAMP
    s6 = new_content_slide("1.3  总体技术框架：Adaptive Sym-VCAMP", "PART 01 · 系统架构")
    add_picture_fit(s6, FIG_DIR / "ppt_fig_system_arch.png", 0.48, 1.10, 12.38, 5.12)
    add_banner(
        s6, 0.55, 6.28, 12.23, 0.50,
        "全链路协同：① 495D 盲态本体闭环 (50Hz PPO + 200Hz PD)  +  ② 82D 防捷径联合镜像判别器 (偏见 0.00%)  +  ③ 死区校准扰动门控 λ_t ∈ [0.50, 0.78]",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=11.0
    )

    # ==================================================================
    # SECTION 2 CONTENT SLIDES (Slides 8, 9, 10)
    # ==================================================================
    # Slide 8: 2.1 关键技术一：防捷径联合镜像等变判别器 (Sym-VCAMP)
    s8 = new_content_slide("2.1  关键技术一：防捷径联合镜像等变判别器 (Sym-VCAMP)", "PART 02 · 关键技术")
    # Top 3-step flowchart
    add_card(
        s8, 0.55, 1.15, 3.72, 1.28,
        "① 防捷径 82D 局部特征",
        ["状态 x_t∈R^79 + 指令 c_t∈R^3", "剔除绝对高度 z 与全局朝向，防止地形过拟合"],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.0, body_pt=10.2
    )
    add_arrow_right(s8, 4.35, 1.66, 0.28, 0.24, CRIMSON)
    add_card(
        s8, 4.72, 1.15, 3.85, 1.28,
        "② 联合 Z2 镜像增广 M(x,c)",
        ["严格按 PhysX BFS 6 对双腿镜像交换", "指令同步翻转 (vx, -vy, -ωz)，补齐转向数据"],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=12.0, body_pt=10.2
    )
    add_arrow_right(s8, 8.65, 1.66, 0.28, 0.24, CRIMSON)
    add_card(
        s8, 9.02, 1.15, 3.76, 1.28,
        "③ 推理精确群平均打分",
        ["r_style = ½ [r_D(x,c) + r_D(M(x,c))]", "数学上严格保证左右对称动作得分完全一致"],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=12.0, body_pt=10.2
    )
    # Bottom-left: cropped left panel of algorithm logic
    add_picture_fit(s8, algo_left, 0.55, 2.58, 6.45, 4.18)
    # Bottom-right: BFS joint pair audit & quantitative proof table
    add_styled_table(
        s8, 7.18, 2.65, 5.60, 2.35,
        headers=["判别器配置", "镜像偏见", "360° 转向差", "平地 MMD²"],
        rows=[
            ["AMP-Base (无镜像)", "−14.5%", "明显跛行", "0.049+"],
            ["Sym-AMP (仅镜像)", "−0.2%→0%", "4.6%", "0.0465"],
            ["VC-AMP (仅条件)", "未约束", "88.7%→6.8%", "0.0445"],
            ["Sym-VCAMP (本文)", "0.00%", "0.94%", "0.0263 (−43%)"],
        ],
        col_widths=[1.85, 1.05, 1.25, 1.45],
        highlight_row=3,
        font_pt=10.0
    )
    add_card(
        s8, 7.18, 5.15, 5.60, 1.58,
        "核心机理总结：为什么必须“联合”而非“拆开”？",
        [
            "仅镜像 (Sym-AMP)：解决对称性，但不同速度/转向混为一谈，动作发散",
            "仅条件 (VC-AMP)：按速度分桶，但动捕左右转向稀疏引发单侧坍缩",
            "联合等变 (Sym-VCAMP)：将单侧样本对称映射为双侧，同时消除偏见与稀疏性"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=11.5, body_pt=9.8
    )

    # Slide 9: 2.2 关键技术二：扰动感知死区门控机制 (Adaptive Perturbation Gate)
    s9 = new_content_slide("2.2  关键技术二：扰动感知死区门控机制 (λ_t)", "PART 02 · 关键技术")
    # Left: cropped right panel (exact lambda_t mathematical dynamics curve)
    add_picture_fit(s9, algo_right, 0.45, 1.18, 6.75, 5.45)
    # Right: 3 structured explanation cards
    add_card(
        s9, 7.35, 1.20, 5.42, 1.38,
        "动态奖励融合机制",
        [
            "总奖励：r_t = (1 − λ_t)·r_style + λ_t·r_task",
            "实时读取盲态 IMU 信号：横滚/俯仰角速度 ||ω_xy|| 与倾角 ||g_xy||",
            "无需任何地形标签或外力传感器，完全基于本体动力学响应"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.5, body_pt=10.5
    )
    add_card(
        s9, 7.35, 2.74, 5.42, 1.95,
        "关键工程洞见：死区校准 (v2) vs 过敏感门控 (v1)",
        [
            "v1 教训 (ω_th=0.45, θ_th=8°)：正常平地行走的躯干微摆即误触发门控，导致平地自然度崩塌 (KS=0.349) 且 360° 转向退化",
            "v2 校准 (ω_th=1.25 rad/s, θ_th=15°, γ_m=0.80, λ∈[0.50, 0.78])：",
            "平地正常步态 100% 落入死区 (λ_t ≡ 0.50)，彻底杜绝误触发",
            "路缘磕绊 / 冰面打滑 / 3D 强推瞬间提权至 0.78，稳态后指数回落"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=12.2, body_pt=10.2
    )
    add_card(
        s9, 7.35, 4.85, 5.42, 1.75,
        "双维度增益：打破“自然度 vs 鲁棒性”权衡",
        [
            "6 场景盲地形平均生存率：72.2% (Fixed-λ) → 83.0% ± 1.8% (+10.8 pp)",
            "冰面低摩擦 (μ=0.15) 生存率：8.3% → 39.6% (提升 4.8 倍)",
            "平地人类自然度 KS_leg12：0.314 → 0.220 ± 0.007 (无损持平平地基线)"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=12.2, body_pt=10.4
    )

    # Slide 10: 2.3 训练与评测工程闭环设计
    s10 = new_content_slide("2.3  训练与评测工程闭环设计", "PART 02 · 工程实现")
    # Top 4-step pipeline
    steps_s10 = [
        ("1  LAFAN1 重定向", "人类动捕 → G1 29-DOF\n速度/转向多样化片段", AMBER_BG, AMBER_BORDER, AMBER),
        ("2  4096 并行训练", "Isaac Lab GPU 仿真\nPPO + Adaptive Sym-VCAMP", CRIMSON_BG, CRIMSON_BORDER, CRIMSON),
        ("3  5 维自动化审计", "11 速 / 360° / 6 地形\nBFS 精确关节索引校验", NAVY_BG, NAVY_BORDER, NAVY),
        ("4  跨引擎零样本验证", "导出权重直跑 MuJoCo\n无微调检验物理泛化", GREEN_BG, GREEN_BORDER, GREEN),
    ]
    for i, (st, sb, bg, bd, tc) in enumerate(steps_s10):
        x = 0.55 + i * 3.12
        add_card(s10, x, 1.18, 2.86, 1.25, st, sb.split("\n"),
                 bg=bg, border=bd, title_color=tc, title_pt=12.0, body_pt=10.0, bullet="")
        if i < 3:
            add_arrow_right(s10, x + 2.88, 1.68, 0.22, 0.22, CRIMSON)

    # Bottom-left: RL & Simulation Spec Table
    add_styled_table(
        s10, 0.55, 2.65, 6.15, 3.85,
        headers=["模块", "关键参数与实现细节"],
        rows=[
            ["本体观测 (495D)", "5 帧历史 × 99D (ω, g_proj, cmd, q, dq, a_prev)，纯盲态"],
            ["动作与控制", "29-DOF 目标关节偏移，50 Hz 策略推理 + 200 Hz 底层 PD"],
            ["奖励设计", "零手工步态整形惩罚 (无抬脚高度/触地相位/步频硬约束)"],
            ["训练课程与 DR", "平地/斜坡/随机粗糙/4cm 路缘/冰面 + 质量/摩擦/3D 强推"],
            ["判别器结构", "82D 局部状态+指令，LSGAN + 梯度惩罚 (GP=5.0) + 群平均"],
            ["多随机种子", "核心方案均执行 seed=42, 43 独立复现与均值±标准差统计"],
        ],
        col_widths=[1.85, 4.30],
        font_pt=10.2
    )
    # Bottom-right: BFS Audit + 5-Dim Eval Card
    add_card(
        s10, 6.95, 2.65, 5.83, 1.85,
        "关键工程排雷：PhysX BFS 关节顺序审计修复",
        [
            "Isaac Lab PhysX 采用广度优先 (BFS) 而非 URDF 深度优先排列关节",
            "早期按顺序切片导致左右腿配对错位，掩盖真实对称性指标",
            "经逐关节审计锁定 6 对双腿索引：(0,1),(3,4),(6,7),(9,10),(13,14),(17,18)，全套训练镜像与评测脚本已统一修正"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=12.2, body_pt=10.3
    )
    add_card(
        s10, 6.95, 4.65, 5.83, 1.85,
        "五维统一评测基准 (全部自动化出表出图)",
        [
            "① 11 速度档位扫描 (0.4~1.4 m/s)：LegAI / WorkAI 步态对称度",
            "② 人类分布自然度：12 维下肢关节 KS 检验距离与核 MMD²",
            "③ 34s 360° 绕圈 + 8 字闭环 + 44 点全向速度可行域热力图",
            "④ 6 场景 144 环境盲地形基准  &  ⑤ MuJoCo 零样本 Sim2Sim 基准"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.2, body_pt=10.3
    )

    # ==================================================================
    # SECTION 3 CONTENT SLIDES (Slides 12, 13, 14, 15, 16)
    # ==================================================================
    # Slide 12: 3.1 平地 3000 iter 严格 2×2 消融与全向可行域
    s12 = new_content_slide("3.1  平地 3000 iter 严格 2×2 消融与全向可行域", "PART 03 · 平地消融")
    add_picture_fit(s12, FIG_DIR / "fig2_sweep_and_naturalness.png", 0.48, 1.15, 6.55, 4.95)
    add_picture_fit(s12, FIG_DIR / "fig3_omni_coverage_heatmap.png", 7.12, 1.15, 5.72, 4.95)
    add_banner(
        s12, 0.55, 6.22, 12.23, 0.56,
        "核心结论：Sym-VCAMP-3000 取得最优人类自然度 (KS_leg12=0.220, MMD²=0.0263 较单模块基线直降 41%–43%)；34s 360° 转向左右仅差 0.94% (+785.3° / −792.7°)，8 字闭环净偏航仅 +2.2°。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=10.8
    )

    # Slide 13: 3.2 6 场景盲地形与 3D 强推：双维度帕累托占优（含静态 λ 扫描）
    s13 = new_content_slide("3.2  6 场景盲地形与 3D 强推：双维度帕累托占优", "PART 03 · 盲地形抗扰")
    add_picture_fit(s13, FIG_DIR / "fig4_adaptive_terrain_ablation.png", 0.45, 1.15, 7.55, 5.05)
    add_styled_table(
        s13, 8.10, 1.20, 4.72, 2.75,
        headers=["模型 (144 envs)", "6场景生存", "路缘", "冰面", "平地KS↓"],
        rows=[
            ["Flat Sym-VCAMP", "58.3%", "54.2%", "0.0%", "0.220"],
            ["Fixed-λ=0.50 (2-seed)", "70.5%", "62.5%", "8.3%", "0.325"],
            ["Fixed-λ=0.78 (静态上界)", "83.3%", "95.8%", "50.0%", "0.288"],
            ["Adaptive v1 (过敏)", "88.9%", "95.8%", "70.8%", "0.349"],
            ["Adaptive v2 (s42)", "84.7%", "100%", "41.7%", "0.230"],
            ["Adaptive v2 (s43)", "81.2%", "91.7%", "37.5%", "0.210"],
            ["Adaptive v2 均值", "83.0%", "95.8%", "39.6%", "0.220"],
        ],
        col_widths=[1.72, 0.80, 0.72, 0.72, 0.76],
        highlight_row=6,
        font_pt=8.9
    )
    add_card(
        s13, 8.10, 4.08, 4.72, 2.12,
        "静态 λ 扫描证实帕累托支配",
        [
            "较 Fixed-λ=0.50 (2-seed)：生存 +12.5 pp，路缘 +33.3 pp，冰面 4.8×",
            "较静态上界 Fixed-λ=0.78：同等顶级生存 (83.0% vs 83.3%)，但平地 KS_leg12 降 23.6%、全身 KS_all29 降 19.4%、MMD² 降 28.1%"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=11.5, body_pt=9.6
    )
    add_banner(
        s13, 0.55, 6.28, 12.23, 0.48,
        "帕累托占优：无论静态 λ 取 0.50 还是上界 0.78，均无法同时兼顾高抗扰与自然度；Adaptive v2 严格支配静态权重。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=11.0
    )

    # Slide 14: 3.3 真实 Isaac Sim 仿真可视化成果
    s14 = new_content_slide("3.3  真实 Isaac Sim 仿真可视化成果", "PART 03 · 仿真可视化")
    add_picture_fit(s14, FIG_DIR / "fig0_visual_showcase.png", 0.50, 1.12, 12.33, 4.78)
    add_card(
        s14, 0.55, 5.98, 3.92, 0.85,
        "Row 1 · 平地 Sym-VCAMP 360° & 8 字",
        ["步态对称自然，双臂协调摆动，左右转向无偏斜"],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=11.0, body_pt=9.5, bullet=""
    )
    add_card(
        s14, 4.71, 5.98, 3.92, 0.85,
        "Row 2 · Adaptive v2 地形训练后平地保真",
        ["经历复杂地形训练后，平地依然保持低膝摆自然步态"],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=11.0, body_pt=9.5, bullet=""
    )
    add_card(
        s14, 8.87, 5.98, 3.92, 0.85,
        "Row 3 · 4cm 盲路缘与 ±1.3 m/s 3D 强推",
        ["无视觉感知下遇冲击瞬时迈步缓冲并迅速恢复直立行走"],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=11.0, body_pt=9.5, bullet=""
    )

    # Slide 15: 3.4 零样本跨物理引擎迁移验证：Isaac Lab → MuJoCo
    s15 = new_content_slide("3.4  零样本跨物理引擎迁移验证：Isaac Lab → MuJoCo", "PART 03 · Sim2Sim 验证")
    # Top: real 1x5 MuJoCo push recovery filmstrip
    add_picture_fit(s15, FIG_DIR / "fig5_mujoco_sim2sim_showcase.png", 0.50, 1.12, 12.33, 2.42)
    # Bottom-left: MuJoCo comparison table (updated with 2-seed Fixed-0.50 and Fixed-0.78!)
    add_styled_table(
        s15, 0.55, 3.68, 7.65, 2.48,
        headers=["零样本模型 (Isaac→MuJoCo)", "Push 1.2m/s", "Push 1.8m/s", "冰面 μ=0.15", "平地 VelMAE↓", "平地 KS↓"],
        rows=[
            ["Flat Sym-VCAMP-3000", "40%", "30%", "100%", "0.075 m/s", "0.279"],
            ["Fixed-λ=0.50 (2-Seed 均值)", "100%", "85% ± 5%", "100%", "0.293 m/s", "0.401"],
            ["Fixed-λ=0.78 (静态上界)", "100%", "70%", "100%", "0.053 m/s", "0.351"],
            ["Adaptive v2 (s42)", "100%", "90%", "100%", "0.076 m/s", "0.303"],
            ["Adaptive v2 (s43)", "100%", "80%", "100%", "0.068 m/s", "0.280"],
            ["Adaptive v2 (2-Seed 均值)", "100%", "85% ± 5%", "100%", "0.072 m/s", "0.292"],
        ],
        col_widths=[2.45, 1.05, 1.10, 1.05, 1.05, 0.95],
        highlight_row=5,
        font_pt=9.2
    )
    # Bottom-right: Key Sim2Sim insight card
    add_card(
        s15, 8.40, 3.68, 4.38, 2.48,
        "跨引擎泛化核心发现",
        [
            "零权重微调直迁 MuJoCo，1.2 m/s 侧推 100%、1.8 m/s 达 85% ± 5%（较 Fixed-λ=0.78 高 +15 pp）",
            "平地不崩塌：Fixed-λ=0.50 双种子 VelMAE 均崩塌至 0.293 m/s，Adaptive v2 压低至 0.072 m/s (−75.4%)",
            "自然度最优：KS_leg12=0.292（较 0.50 降 27.2%，较 0.78 降 16.8%）"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=12.0, body_pt=9.7
    )
    add_banner(
        s15, 0.55, 6.28, 12.23, 0.48,
        "Sim2Sim 证明：Adaptive Sym-VCAMP 的帕累托优势在跨物理引擎迁移后依然稳固成立。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=11.0
    )

    # Slide 15b (New Slide 16): 3.5 MuJoCo 极限推力曲线、8 方向雷达与全身自然度
    s15b = new_content_slide("3.5  极限抗推曲线、8 方向极坐标与全身 29-DOF 自然度", "PART 03 · 鲁棒性扩展")
    add_picture_fit(s15b, FIG_DIR / "fig6_mujoco_push_curves.png", 0.42, 1.25, 12.50, 4.65)
    add_banner(
        s15b, 0.55, 6.10, 12.23, 0.62,
        "核心发现：① 极限 2.1 m/s 侧推存活率 81.3%（较 Fixed-λ 高 +31.3 pp）；② 0°–315° 全向 8 方向抗推几乎饱满外包络；③ 全身 29-DOF 自然度 KS_all29=0.362（较 Fixed-λ 的 0.517 直降 30.0%，彻底保住上肢摆臂自然度）。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=10.6
    )

    # Slide 16 -> now Slide 17: 3.6 阶段总结与后续工作规划
    s16 = new_content_slide("3.6  阶段总结与后续工作规划", "PART 03 · 总结与规划")
    add_card(
        s16, 0.55, 1.22, 3.85, 2.25,
        "阶段成果 1 · 算法创新闭环",
        [
            "定位判别器 −14.5% 镜像偏见根因",
            "提出防捷径联合镜像等变 Sym-VCAMP",
            "设计死区校准扰动门控 Adaptive Gate v2",
            "零手工步态整形惩罚实现双维度帕累托占优"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=13.0, body_pt=10.8
    )
    add_card(
        s16, 4.74, 1.22, 3.85, 2.25,
        "阶段成果 2 · 双引擎实证完备",
        [
            "完成平地 3000 iter 严格 2×2 消融",
            "完成 6 场景 144 环境盲地形与 2-Seed 复现",
            "完成 Isaac Lab → MuJoCo 零样本迁移验证",
            "所有代码、权重、视频与论文初稿已同步 GitHub"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=13.0, body_pt=10.8
    )
    add_card(
        s16, 8.93, 1.22, 3.85, 2.25,
        "阶段成果 3 · 论文与可视化产出",
        [
            "完成正式中文学术论文初稿 (Word + Markdown)",
            "产出 6 组发表级高分辨率图表与 6 段演示视频",
            "形成可一键复现的自动化评测与画图管线",
            "具备投稿 RA-L / IROS / ICRA 的核心实验支撑"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=13.0, body_pt=10.8
    )

    # Bottom: 4-step roadmap
    tb_rm = s16.shapes.add_textbox(Inches(0.55), Inches(3.68), Inches(4.5), Inches(0.38))
    p_rm = tb_rm.text_frame.paragraphs[0]
    r_rm = p_rm.add_run()
    r_rm.text = "后续推进路线 (Next Steps)"
    set_run_font(r_rm, 14.5, bold=True, color=CRIMSON_DARK)

    roadmap = [
        ("Step 1 · 多峰与极限地形扩展", "补齐 3-Seed 统计与 8–10cm 台阶/连续斜坡，进一步拉大与基线差距", AMBER_BG, AMBER_BORDER, AMBER),
        ("Step 2 · 英文论文定稿与投稿", "依据 RA-L / IROS 模板完成英文润色、补充推理耗时分析并投稿", CRIMSON_BG, CRIMSON_BORDER, CRIMSON),
        ("Step 3 · 真机部署管线打通", "导出 ONNX / TensorRT 50 Hz 推理节点，接入 G1 真机 IMU 与底层 PD", NAVY_BG, NAVY_BORDER, NAVY),
        ("Step 4 · 高层视觉/语义导航融合", "将本文盲态底层行走策略作为稳健运动基座，对接上层路径规划与 VLA", GREEN_BG, GREEN_BORDER, GREEN),
    ]
    for i, (rt, rb, bg, bd, tc) in enumerate(roadmap):
        x = 0.55 + i * 3.12
        add_card(s16, x, 4.15, 2.86, 2.25, rt, [rb],
                 bg=bg, border=bd, title_color=tc, title_pt=11.5, body_pt=10.2, bullet="")
        if i < 3:
            add_arrow_right(s16, x + 2.88, 5.12, 0.22, 0.22, CRIMSON)

    # Delete the 10 old VLA content slides AFTER adding new slides (guarantees zero duplicate ZIP names!)
    for idx in sorted([3, 4, 5, 7, 8, 10, 11, 12, 13, 14], reverse=True):
        delete_slide(prs, idx)

    # ==================================================================
    # Reorder all 17 slides into the exact SJTU 3-part narrative flow:
    # Currently in prs.slides:
    #   0: Cover
    #   1: TOC
    #   2: Div1
    #   3: Div2
    #   4: Div3
    #   5: Ending
    #   6, 7, 8: Sec1 slides (s4, s5, s6)
    #   9, 10, 11: Sec2 slides (s8, s9, s10)
    #   12, 13, 14, 15, 16: Sec3 slides (s12, s13, s14, s15, s16)
    # ==================================================================
    desired_order = [
        0, 1,           # Slide 1 Cover, Slide 2 TOC
        2, 6, 7, 8,     # Slide 3 Div1, Slides 4-6 Sec1
        3, 9, 10, 11,   # Slide 7 Div2, Slides 8-10 Sec2
        4, 12, 13, 14, 15, 16, 17,  # Slide 11 Div3, Slides 12-17 Sec3 (incl. Fig 6!)
        5               # Slide 18 Ending
    ]
    reorder_slides(prs, desired_order)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Successfully built {len(prs.slides)}-slide PPTX -> {OUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
