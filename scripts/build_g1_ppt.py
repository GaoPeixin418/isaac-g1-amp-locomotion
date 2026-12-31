# -*- coding: utf-8 -*-
"""Build a concise, visual-first 17-slide SJTU-style academic presentation (v16)
for the Unitree G1 Adaptive Sym-VCAMP project.

Clones the official SJTU template skeleton (cover, TOC, 3 crimson section dividers,
content master layout[19], ending slide) from the existing repository PPTX without
overwriting it, and outputs a clean v16 deck aligned 100% with the audited v16
3-seed x 8-group datasets (25 Isaac / 24 MuJoCo + 50 Hz gate probe + Sim2Real gap).

Output:
  docs/G1人形机器人行走项目汇报_Adaptive_SymVCAMP_v16_r2.pptx
"""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

REPO = Path(r"D:\Projects\isaac-g1-amp-locomotion")
TEMPLATE_PPTX = REPO / "docs" / "G1人形机器人行走项目汇报_Adaptive_SymVCAMP.pptx"
FIG_DIR = REPO / "docs" / "figures"
OUT_PPTX = REPO / "docs" / "G1人形机器人行走项目汇报_Adaptive_SymVCAMP_v16_r2.pptx"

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

FONT_CN = "微软雅黑"


def ensure_algo_left():
    left_path = FIG_DIR / "ppt_fig_algo_left.png"
    if not left_path.exists():
        src = FIG_DIR / "ppt_fig_algorithm_logic.png"
        im = Image.open(src)
        w, h = im.size
        im.crop((0, 0, int(w * 0.485), h)).save(left_path)
    return left_path


def set_run_font(run, size_pt, bold=False, color=TEXT_DARK, font_name=FONT_CN):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = color


def replace_text_preserve_format(shape, new_text):
    if not shape.has_text_frame or not shape.text_frame.paragraphs:
        return
    p0 = shape.text_frame.paragraphs[0]
    if p0.runs:
        p0.runs[0].text = new_text
        for r in p0.runs[1:]:
            r.text = ""
    else:
        p0.text = new_text
    for p in shape.text_frame.paragraphs[1:]:
        for r in p.runs:
            r.text = ""


def replace_in_group_recursive(shapes, old_substr, new_text):
    for sh in shapes:
        if sh.shape_type == 6:  # GROUP
            replace_in_group_recursive(sh.shapes, old_substr, new_text)
        elif sh.has_text_frame and old_substr in sh.text_frame.text:
            replace_text_preserve_format(sh, new_text)


def add_picture_fit(slide, img_path, left, top, max_w, max_h, center_x=True, center_y=True):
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


def set_slide_title(slide, title_text):
    for ph in slide.placeholders:
        if ph.placeholder_format.idx == 11:
            ph.left = Inches(0.73)
            ph.top = Inches(0.32)
            ph.width = Inches(10.80)
            ph.height = Inches(0.60)
            ph.text_frame.clear()
            p = ph.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = title_text
            set_run_font(r, 21.5, bold=True, color=CRIMSON_DARK)
            break


def add_card(slide, left, top, w, h, title, lines, bg=NAVY_BG, border=NAVY_BORDER,
             title_color=NAVY, title_pt=12.5, body_pt=10.5, bullet="• "):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h)
    )
    sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = border
    sh.line.width = Pt(1.3)

    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE if len(lines) <= 2 else MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.15)
    tf.margin_right = Inches(0.13)
    tf.margin_top = Inches(0.09)
    tf.margin_bottom = Inches(0.07)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(4)
    r0 = p0.add_run()
    r0.text = title
    set_run_font(r0, title_pt, bold=True, color=title_color)

    for ln in lines:
        p = tf.add_paragraph()
        p.space_after = Pt(3)
        p.line_spacing = 1.18
        r = p.add_run()
        r.text = f"{bullet}{ln}" if bullet else ln
        set_run_font(r, body_pt, bold=False, color=TEXT_DARK)
    return sh


def add_banner(slide, left, top, w, h, text, bg=CRIMSON_BG, border=CRIMSON,
               color=CRIMSON_DARK, pt=11.0, bold=True, align=PP_ALIGN.CENTER):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h)
    )
    sh.adjustments[0] = 0.16
    sh.fill.solid()
    sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = border
    sh.line.width = Pt(1.2)
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    set_run_font(r, pt, bold=bold, color=color)
    return sh


def add_arrow_right(slide, x, y, w=0.24, h=0.22, color=CRIMSON):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    return sh


def add_styled_table(slide, left, top, w, h, headers, rows, col_widths=None,
                     highlight_row=None, font_pt=9.6):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(w), Inches(h)
    )
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c, h_text in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = CRIMSON
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        set_run_font(r, font_pt, bold=True, color=WHITE)

    for r_idx, row_vals in enumerate(rows):
        is_hl = (highlight_row is not None and r_idx == highlight_row)
        bg = CRIMSON_BG if is_hl else (WHITE if r_idx % 2 == 0 else GRAY_BG)
        for c, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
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


def set_divider_subtitle(slide, text):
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
    set_run_font(r, 16.5, bold=False, color=WHITE)


def delete_slide(prs, slide_index):
    xml_slides = prs.slides._sldIdLst
    sldId = xml_slides[slide_index]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    xml_slides.remove(sldId)


def reorder_slides(prs, new_order):
    xml_slides = prs.slides._sldIdLst
    elements = [xml_slides[i] for i in new_order]
    for el in list(xml_slides):
        xml_slides.remove(el)
    for el in elements:
        xml_slides.append(el)


def build_presentation():
    algo_left = ensure_algo_left()
    prs = Presentation(str(TEMPLATE_PPTX))
    content_layout = prs.slide_layouts[19]  # Official SJTU content layout

    # ------------------------------------------------------------------
    # Preserved template skeleton indices in existing 18-slide PPTX:
    #   0: Cover
    #   1: TOC
    #   2: Section 1 Divider
    #   6: Section 2 Divider
    #   10: Section 3 Divider
    #   17: Ending Slide
    # Old content slides to remove after adding new ones:
    #   [3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15, 16]
    # ------------------------------------------------------------------

    # Slide 1: Cover
    s_cover = prs.slides[0]
    for sh in s_cover.shapes:
        if sh.has_text_frame:
            txt = sh.text_frame.text
            if "面向自然步态" in txt:
                replace_text_preserve_format(sh, "面向自然步态与盲地形抗扰的人形机器人控制")
            elif "Adaptive Sym-VCAMP" in txt:
                replace_text_preserve_format(sh, "Adaptive Sym-VCAMP · Unitree G1 (29-DOF) 论文进展汇报 (v16)")
            elif "汇报人" in txt:
                replace_text_preserve_format(sh, "汇报人：高培鑫")
            elif "日期" in txt:
                replace_text_preserve_format(sh, "日期：2027-01-01")

    # Slide 2: TOC
    s_toc = prs.slides[1]
    for sh in s_toc.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text
            if "研究背景" in t:
                replace_text_preserve_format(sh, "选题调研与问题诊断")
            elif "核心算法" in t:
                replace_text_preserve_format(sh, "核心算法与工程迭代")
            elif "实验验证" in t:
                replace_text_preserve_format(sh, "全 3 种子实证与后续规划")

    # Section 1 Divider (idx 2)
    s_div1 = prs.slides[2]
    replace_in_group_recursive(s_div1.shapes, "研究背景", "选题调研与问题诊断")
    set_divider_subtitle(s_div1, "技术路线选型 · AMASS/ACCAD 动捕体检 · AMP 三大失效根因")

    # Section 2 Divider (idx 6)
    s_div2 = prs.slides[6]
    replace_in_group_recursive(s_div2.shapes, "核心算法", "核心算法与工程迭代")
    set_divider_subtitle(s_div2, "82D 防捷径联合镜像判别器 · 死区校准门控 · 50 Hz 机制直探")

    # Section 3 Divider (idx 10)
    s_div3 = prs.slides[10]
    replace_in_group_recursive(s_div3.shapes, "实验验证", "全 3 种子实证与后续规划")
    set_divider_subtitle(s_div3, "消融与多随机种子协议 · 25 Isaac / 24 MuJoCo · Sim2Real 鸿沟压测")

    # Ending Slide (idx 17)
    s_end = prs.slides[17]
    for sh in s_end.shapes:
        if sh.has_text_frame and "Unitree G1" in sh.text_frame.text:
            replace_text_preserve_format(
                sh, "Adaptive Sym-VCAMP · Unitree G1 (29-DOF) · 现场演示 Demo 见 demo_showcase/"
            )

    def new_slide(title):
        s = prs.slides.add_slide(content_layout)
        set_slide_title(s, title)
        return s

    # ==================================================================
    # PART 01: Slides 4, 5
    # ==================================================================
    # Slide 4: 1.1 前期调研与技术选型
    s4 = new_slide("1.1  前期调研与技术选型")
    add_styled_table(
        s4, 0.55, 1.28, 6.05, 3.05,
        headers=["技术路线", "核心特征", "实测局限 / 选型结论"],
        rows=[
            ["纯 PPO (λ=1.0)", "仅靠任务奖励", "屈膝小碎步，步频 2.2×、能耗 4.4×"],
            ["DeepMimic", "逐帧姿态跟踪", "姿准 (6.1°)，但无速度指令接口"],
            ["纯风格 AMP (λ=0)", "仅判别器奖励", "原地站立骗分 (风格 0.979)"],
            ["AMP-PPO (选定)", "任务+风格融合", "无相位约束，响应连续速度指令"],
        ],
        col_widths=[1.70, 1.65, 2.70],
        highlight_row=3,
        font_pt=10.3
    )
    add_card(
        s4, 0.55, 4.58, 6.05, 1.62,
        "最终基座设定（纯仿真 + 跨引擎验证）",
        [
            "平台：Isaac Sim 5.1 / Isaac Lab 2.3 (4096 并行)",
            "数据：AMASS/ACCAD 重定向 30 段 (157.2 s)",
            "约束：纯盲态 495D 本体 + 零手工步态奖励惩罚"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.5, body_pt=10.8
    )
    add_banner(
        s4, 6.80, 1.20, 5.98, 0.36,
        "AMASS / ACCAD 动捕数据集 3D 骨架与速度分布可视化 (30 段 · 157.2 s)",
        bg=NAVY_BG, border=NAVY_BORDER, color=NAVY, pt=10.2
    )
    add_picture_fit(s4, FIG_DIR / "fig_lafan1_dataset.png", 6.80, 1.62, 5.98, 4.58)
    add_banner(
        s4, 0.55, 6.38, 12.23, 0.44,
        "右图：AMASS/ACCAD 含 71.6% 前进/转向、19.7% 后退与仅 8.7% 慢速侧移 —— 偏斜样本直接诱发对称性与转向问题。",
        bg=GRAY_BG, border=NAVY_BORDER, color=NAVY, pt=10.5
    )

    # Slide 5: 1.2 问题排查：现有 AMP 三大失效症结
    s5 = new_slide("1.2  问题排查：现有 AMP 三大失效症结")
    add_card(
        s5, 0.55, 1.32, 5.05, 1.46,
        "① 判别器镜像偏置 (−14.5%)",
        [
            "策略 Actor 镜像误差仅 5.97%",
            "判别器给镜像动作打分低 14.5% (0.927→0.793)"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=12.8, body_pt=11.0
    )
    add_card(
        s5, 0.55, 2.98, 5.05, 1.46,
        "② 单侧转向坍缩 (88.7%)",
        [
            "仅加速度条件时，转向样本稀缺分桶失衡",
            "1800 步出现 88.7% 严重左右转向偏斜"
        ],
        bg=AMBER_BG, border=AMBER_BORDER, title_color=AMBER, title_pt=12.8, body_pt=11.0
    )
    add_card(
        s5, 0.55, 4.64, 5.05, 1.46,
        "③ 静态权重自然度墙 (KS ≥ 0.265)",
        [
            "盲地形下固定 λ∈{0.50, 0.65, 0.78} 顾此失彼",
            "9 组静态样本平地 KS 全部 ≥ 0.265"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.8, body_pt=11.0
    )
    add_picture_fit(s5, FIG_DIR / "fig1_symmetry_breakthrough.png", 5.82, 1.24, 6.96, 4.92)
    add_banner(
        s5, 0.55, 6.36, 12.23, 0.45,
        "排查关键：修正 PhysX BFS 真实 6 对双腿索引后，确认“把机器人教瘸”的主因是无约束判别器而非策略网络。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=10.8
    )

    # ==================================================================
    # PART 02: Slides 7, 8, 9
    # ==================================================================
    # Slide 7: 2.1 总体框架：Adaptive Sym-VCAMP
    s7 = new_slide("2.1  总体框架：Adaptive Sym-VCAMP")
    add_picture_fit(s7, FIG_DIR / "ppt_fig_system_arch.png", 0.46, 1.12, 12.40, 5.08)
    add_banner(
        s7, 0.55, 6.32, 12.23, 0.48,
        "495D 盲态本体闭环  +  82D 防捷径联合镜像判别器 (偏置 0%)  +  训练期死区门控 λ_t∈[0.50,0.78]（部署仅跑纯本体策略）",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=11.0
    )

    # Slide 8: 2.2 关键技术一：防捷径联合 Z2 判别器
    s8 = new_slide("2.2  关键技术一：防捷径联合 Z₂ 判别器 (Sym-VCAMP)")
    add_picture_fit(s8, algo_left, 0.48, 1.22, 6.22, 5.00)
    add_card(
        s8, 6.92, 1.28, 5.86, 1.82,
        "三项核心设计（零手工步态惩罚）",
        [
            "剔除实际线速度 v_xy，阻断指令–速度捷径泄漏",
            "按 PhysX BFS 6 对双腿执行状态–指令联合镜像",
            "标量奖励群平均 r_style = ½[r(x,c)+r(Mx,M_c c)]，偏置 0.00%"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.5, body_pt=10.6
    )
    add_styled_table(
        s8, 6.92, 3.30, 5.86, 2.75,
        headers=["平地 3-Seed 组", "LegAI ↓", "MMD² ↓", "360° 偏差 ↓", "|8 字| ↓"],
        rows=[
            ["AMP-Base", "11.22±0.65%", "0.0495±0.024", "23.1±23.6%", "25.9±31.6°"],
            ["Sym-AMP", "4.91±0.46%", "0.0414±0.005", "3.8±2.5%", "7.0±1.4°"],
            ["VC-AMP", "8.87±0.53%", "0.0458±0.004", "11.5±4.6%", "5.3±6.9°"],
            ["Sym-VCAMP", "5.49±0.52%", "0.0289±0.004", "1.8±1.3%", "2.8±2.1°"],
        ],
        col_widths=[1.30, 1.18, 1.22, 1.14, 1.02],
        highlight_row=3,
        font_pt=9.3
    )
    add_banner(
        s8, 0.55, 6.32, 12.23, 0.46,
        "全 3 种子验证：LegAI 显著低于无对称组 (p≤0.0030)；MMD² 显著低于两单模块消融 (−30.2% ~ −36.9%, p≤0.046)。",
        bg=GREEN_BG, border=GREEN, color=GREEN, pt=10.8
    )

    # Slide 9: 2.3 关键技术二：死区校准门控与 50 Hz 机制直探
    s9 = new_slide("2.3  关键技术二：死区校准门控与 50 Hz 机制直探")
    add_picture_fit(s9, FIG_DIR / "fig7_gate_dynamics.png", 0.46, 1.12, 12.40, 4.18)
    add_card(
        s9, 0.55, 5.42, 3.88, 1.38,
        "① 高度不变 + 校准死区",
        [
            "支撑足局部 z 消除坡/路缘误罚",
            "ω_th=1.25 rad/s, g_th=0.26 (15°)"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.0, body_pt=10.3
    )
    add_card(
        s9, 4.72, 5.42, 3.88, 1.38,
        "② 破除“等均值静态”质疑",
        [
            "训练分布实测均值 λ̄ = 0.5016±0.0003",
            "91.6% 休眠，仅靠 8.4% 瞬间提权"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=12.0, body_pt=10.3
    )
    add_card(
        s9, 8.89, 5.42, 3.88, 1.38,
        "③ 证伪转向误触猜想",
        [
            "360° 转向 99.9% 休眠 (v1 仅 0.0%)",
            "转向偏慢源于地形/低摩擦训练本身"
        ],
        bg=AMBER_BG, border=AMBER_BORDER, title_color=AMBER, title_pt=12.0, body_pt=10.3
    )

    # ==================================================================
    # PART 03: Slides 11, 12, 13, 14, 15, 16
    # ==================================================================
    # Slide 11: 3.1 实验设计：消融矩阵与多随机种子协议
    s_exp = new_slide("3.1  实验设计：消融矩阵与多随机种子协议")
    add_styled_table(
        s_exp, 0.55, 1.22, 12.23, 2.62,
        headers=["消融层级", "对比实验组别", "控制变量与核心验证目标", "模型数"],
        rows=[
            ["① 平地 2×2 因子消融", "AMP-Base / Sym-AMP / VC-AMP / Sym-VCAMP", "严格解耦“速度条件化”与“状态–指令联合 Z₂ 镜像”各自及协同贡献", "4×3 = 12"],
            ["② 盲地形静态权衡", "Fixed-λ ∈ {0.50, 0.65, 0.78}", "标定固定风格–任务权重下的自然度 vs 抗扰帕累托边界", "3×3 = 9"],
            ["③ 动态门控与死区", "Adaptive v1 (未校准) vs Adaptive v2 (本文)", "验证 IMU 死区校准必要性 + 50 Hz 门控直探与 12 模型鸿沟压测", "1 + 3 = 4"],
        ],
        col_widths=[2.25, 3.95, 4.78, 1.25],
        highlight_row=2,
        font_pt=9.8
    )
    add_card(
        s_exp, 0.55, 4.06, 5.98, 1.98,
        "多随机种子选取与公平训练协议",
        [
            "全 8 组主实验独立训练 3 个固定种子 (seed = 42, 43, 44)，不挑最好种子",
            "共 24 主模型 + 1 诊断 = 25 Isaac / 24 MuJoCo 完整闭环",
            "相同预算：4096 并行环境、3000 迭代、零手工步态塑形惩罚"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.2, body_pt=10.3
    )
    add_card(
        s_exp, 6.80, 4.06, 5.98, 1.98,
        "无偏指标与统计显著性规范",
        [
            "弃用自训判别器“开卷分”，统一用离线 LegAI / KS / 无偏 MMD² 评估",
            "跨引擎零微调、零改 PD 直迁 MuJoCo，阻断单一物理引擎过拟合",
            "统一报告总体标准差 (ddof=0) 与双侧 Welch t 检验（不假设方差齐性）"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=12.2, body_pt=10.3
    )
    add_banner(
        s_exp, 0.55, 6.26, 12.23, 0.48,
        "单变量严格消融 + 全 3 种子统计检验，杜绝单次训练偶然性，确保 Isaac 与 MuJoCo 结论一致可复现。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=10.8
    )

    # Slide 12: 3.2 Isaac Sim 仿真步态与盲路缘强推表现
    s11 = new_slide("3.2  Isaac Sim 仿真步态与盲路缘强推表现")
    add_picture_fit(s11, FIG_DIR / "fig0_visual_showcase.png", 0.48, 1.12, 12.36, 4.46)
    add_card(
        s11, 0.55, 5.70, 3.88, 1.08,
        "Row 1 · 平地 Sym-VCAMP",
        ["360° 偏差 1.8%±1.3% · 8 字 2.8°±2.1°"],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=11.8, body_pt=10.2, bullet=""
    )
    add_card(
        s11, 4.72, 5.70, 3.88, 1.08,
        "Row 2 · 地形训练后平地保真",
        ["自然直立低膝摆 · KS_leg12 = 0.228"],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=11.8, body_pt=10.2, bullet=""
    )
    add_card(
        s11, 8.89, 5.70, 3.88, 1.08,
        "Row 3 · 4 cm 盲路缘 + 强推",
        ["连续 4 次 ±1.3 m/s 侧推迅速恢复"],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=11.8, body_pt=10.2, bullet=""
    )

    # Slide 13: 3.3 6 场景盲地形抗扰：全 25 模型帕累托突破
    s12 = new_slide("3.3  6 场景盲地形抗扰：全 25 模型帕累托突破")
    add_picture_fit(s12, FIG_DIR / "fig4_adaptive_terrain_ablation.png", 0.44, 1.18, 7.62, 5.00)
    add_styled_table(
        s12, 8.16, 1.24, 4.66, 2.95,
        headers=["组别 (3-Seed)", "6场景均值", "路缘", "平地KS↓", "MMD²↓"],
        rows=[
            ["Flat Sym-VCAMP", "58.1±0.3%", "84.7%", "0.227", "0.0289"],
            ["Fixed-λ=0.50", "70.8±1.5%", "68.1%", "0.319", "0.1106"],
            ["Fixed-λ=0.65", "81.9±5.6%", "87.5%", "0.275", "0.0911"],
            ["Fixed-λ=0.78", "82.4±1.8%", "93.0%", "0.296", "0.1028"],
            ["Adaptive v2", "81.9±2.0%", "97.2%", "0.228", "0.0689"],
        ],
        col_widths=[1.48, 0.94, 0.68, 0.78, 0.78],
        highlight_row=4,
        font_pt=8.9
    )
    add_card(
        s12, 8.16, 4.38, 4.66, 1.80,
        "零重叠统计证据（Welch 检验）",
        [
            "较 λ=0.50 存活 +11.1 pp (p=0.0045)",
            "与 λ=0.65 同均值，方差缩小 2.8×",
            "平地自然度与 9 静态模型零重叠 (p=0.0010)"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=11.5, body_pt=9.8
    )
    add_banner(
        s12, 0.55, 6.32, 12.23, 0.46,
        "全 9 个静态 λ 样本均受限于 KS ≥ 0.265 / MMD² ≥ 0.0819；Adaptive v2 以 λ̄=0.5016 实现自然度–鲁棒性双赢。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=10.8
    )

    # Slide 14: 3.4 零样本跨物理引擎：Isaac Lab → MuJoCo 全 24 模型
    s13 = new_slide("3.4  零样本跨引擎迁移：Isaac Lab → MuJoCo (24 模型)")
    add_picture_fit(s13, FIG_DIR / "fig5_mujoco_sim2sim_showcase.png", 0.48, 1.12, 12.36, 2.38)
    add_styled_table(
        s13, 0.55, 3.66, 7.72, 2.48,
        headers=["零样本模型 (3-Seed)", "Push 1.2", "Push 1.8", "冰面 0.15", "VelMAE↓", "KS↓"],
        rows=[
            ["AMP-Base (Flat)", "70.0%", "56.7%", "76.7%", "0.090", "0.261"],
            ["Fixed-λ=0.50", "96.7%", "86.7%", "100%", "0.295", "0.388"],
            ["Fixed-λ=0.65", "100%", "90.0%", "100%", "0.153", "0.349"],
            ["Fixed-λ=0.78", "100%", "73.3%", "100%", "0.085", "0.370"],
            ["Adaptive v2 (本文)", "100%", "83.3%", "100%", "0.073", "0.297"],
        ],
        col_widths=[2.02, 1.10, 1.10, 1.10, 1.20, 1.20],
        highlight_row=4,
        font_pt=9.6
    )
    add_card(
        s13, 8.48, 3.66, 4.30, 2.48,
        "跨引擎核心亮点",
        [
            "零微调、零改 PD 直迁 MuJoCo",
            "盲地形最低最稳跟踪误差 (0.073±0.003 m/s)",
            "自然度 KS=0.297，与 9 静态模型零重叠 (p=0.00093)"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=12.2, body_pt=10.3
    )
    add_banner(
        s13, 0.55, 6.32, 12.23, 0.46,
        "16 s 扩展子集补充：2.1 m/s 极限侧推存活 81.3% (+31.3 pp vs λ=0.50)，全身 KS_all29 下降 30.0%。",
        bg=NAVY_BG, border=NAVY_BORDER, color=NAVY, pt=10.8
    )

    # Slide 15: 3.5 MuJoCo 物理鸿沟压力测试
    s14 = new_slide("3.5  MuJoCo 物理鸿沟压测：延迟 / 噪声 / 力矩衰减")
    add_picture_fit(s14, FIG_DIR / "fig8_mujoco_sim2real_gap.png", 0.44, 1.14, 12.44, 4.98)
    add_banner(
        s14, 0.55, 6.26, 12.23, 0.52,
        "12 盲地形模型：0–30 ms 延迟 / 0×–3× 噪声 / 100%–80% 力矩全 100% 存活；40 ms 极端延迟下速度误差四组最低 (0.516 vs 0.703 m/s)。",
        bg=CRIMSON_BG, border=CRIMSON, color=CRIMSON_DARK, pt=10.8
    )

    # Slide 16: 3.6 阶段成果、投稿评估与后续规划
    s15 = new_slide("3.6  阶段成果、投稿评估与后续规划")
    add_card(
        s15, 0.55, 1.32, 3.88, 2.22,
        "核心实验闭环 (v16)",
        [
            "全 8 组 × 3 种子 (25 Isaac / 24 MuJoCo)",
            "50 Hz 门控直探实锤 λ̄=0.5016",
            "12 模型延迟 / 噪声 / 力矩鸿沟压测"
        ],
        bg=CRIMSON_BG, border=CRIMSON_BORDER, title_color=CRIMSON, title_pt=12.8, body_pt=10.8
    )
    add_card(
        s15, 4.72, 1.32, 3.88, 2.22,
        "论文与仓库交付就绪",
        [
            "中英双语 v16 稿件 (460 原生 OMML 公式)",
            "Overleaf 压缩包与开源仓库已同步 GitHub",
            "9 条核心迭代 Demo 已汇集至 demo_showcase/"
        ],
        bg=NAVY_BG, border=NAVY_BORDER, title_color=NAVY, title_pt=12.8, body_pt=10.8
    )
    add_card(
        s15, 8.89, 1.32, 3.88, 2.22,
        "Reviewer #2 投稿定位",
        [
            "主投稳妥：IEEE-RAS Humanoids",
            "冲刺目标：IEEE RA-L / ICRA / IROS",
            "唯一主要短板：尚缺 G1 实体机验证视频"
        ],
        bg=GREEN_BG, border=GREEN_BORDER, title_color=GREEN, title_pt=12.8, body_pt=10.8
    )

    rm = [
        ("Step 1 · Overleaf 8 页定稿", "编译 v16.zip，紧凑排版至 RA-L 8 页硬限内", AMBER_BG, AMBER_BORDER, AMBER),
        ("Step 2 · 强化转向课程", "混合地形阶段提升 |ω_z| 采样，恢复高速转角", NAVY_BG, NAVY_BORDER, NAVY),
        ("Step 3 · 真机 60 s 验证", "借测 G1 实机走通直行/转向/小推，稳冲 RA-L", CRIMSON_BG, CRIMSON_BORDER, CRIMSON),
    ]
    for i, (rt, rb, bg, bd, tc) in enumerate(rm):
        x = 0.55 + i * 4.17
        add_card(s15, x, 4.05, 3.88, 1.85, rt, [rb],
                 bg=bg, border=bd, title_color=tc, title_pt=12.8, body_pt=11.0, bullet="")
        if i < 2:
            add_arrow_right(s15, x + 3.91, 4.86, 0.23, 0.22, CRIMSON)

    add_banner(
        s15, 0.55, 6.22, 12.23, 0.50,
        "现场演示提示：请结合 demo_showcase/ 中按 00–08 编号的 9 条精选视频展示完整迭代闭环。",
        bg=GRAY_BG, border=NAVY_BORDER, color=NAVY, pt=11.0
    )

    # Remove the 12 old content slides after adding all 11 new slides
    for idx in sorted([3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15, 16], reverse=True):
        delete_slide(prs, idx)

    # Remaining slide indices:
    #   0: Cover, 1: TOC, 2: Div1, 3: Div2, 4: Div3, 5: Ending
    #   6: s4, 7: s5
    #   8: s7, 9: s8, 10: s9
    #   11: s_exp, 12: s11, 13: s12, 14: s13, 15: s14, 16: s15
    desired_order = [
        0, 1,
        2, 6, 7,
        3, 8, 9, 10,
        4, 11, 12, 13, 14, 15, 16,
        5,
    ]
    reorder_slides(prs, desired_order)

    prs.save(str(OUT_PPTX))
    print(f"Successfully built {len(prs.slides)}-slide concise v16 PPTX -> {OUT_PPTX}")


if __name__ == "__main__":
    build_presentation()
