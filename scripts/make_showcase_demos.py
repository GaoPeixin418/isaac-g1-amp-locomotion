# -*- coding: utf-8 -*-
"""Generate two publication/presentation-ready local CPU demo videos (0 GPU required):

  1) backup/videos/demo_mujoco_3way_comparison.mp4 (1920x560, 30 fps, 16s)
     Synchronized 3-panel MuJoCo zero-shot comparison under vx=1.0 m/s + ±1.5 m/s lateral pushes:
       [Left]   AMP-Base-3000 (Flat, no symmetry/cond -> limping LegAI=16.7%)
       [Center] Fixed-lambda=0.50 Terrain v2 (stiff crouch, VelMAE=0.267 m/s, KS=0.410)
       [Right]  Adaptive Sym-VCAMP v2 (Ours -> upright natural gait KS=0.292, survives all pushes!)

  2) backup/videos/demo_supplementary_showcase_90s.mp4 (1280x720, 30 fps, ~68s)
     Complete supplementary video stitching Isaac Sim + MuJoCo highlights with crisp
     bilingual (CN/EN) academic title cards and live caption banners.
"""
import os
import sys
import numpy as np
import torch
import mujoco
import cv2
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from eval_mujoco_sim2sim import (
    XML_PATH, LAB_JOINT_NAMES, DEFAULT_POS_MAP, get_pd_params,
    load_policy, root_local_rot_tan_norm, quat_to_rotmat,
)

VID_DIR = os.path.join(REPO, "backup", "videos")
OUT_3WAY = os.path.join(VID_DIR, "demo_mujoco_3way_comparison.mp4")
OUT_REEL = os.path.join(VID_DIR, "demo_supplementary_showcase_90s.mp4")

FONT_PATH_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_PATH_REG = r"C:\Windows\Fonts\msyh.ttc"


def get_font(size, bold=True):
    path = FONT_PATH_BOLD if bold else FONT_PATH_REG
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def rollout_mujoco_frames(model, ckpt_rel, duration_s=16.0, push_mag=1.50, push_every_s=3.2):
    """Run one MuJoCo rollout at 50 Hz and return RGB frames (subsampled to ~25 fps -> 400 frames) + telemetry."""
    data = mujoco.MjData(model)
    policy = load_policy(os.path.join(REPO, ckpt_rel))

    act_name_to_id = {}
    for a_id in range(model.nu):
        j_id = model.actuator_trnid[a_id, 0]
        act_name_to_id[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id)] = a_id

    lab_qpos_idx, lab_qvel_idx, lab_act_idx = [], [], []
    kp_lab, kd_lab, lim_lab, def_lab = np.zeros(29), np.zeros(29), np.zeros(29), np.zeros(29)
    for i, jn in enumerate(LAB_JOINT_NAMES):
        j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        lab_qpos_idx.append(model.jnt_qposadr[j_id])
        lab_qvel_idx.append(model.jnt_dofadr[j_id])
        lab_act_idx.append(act_name_to_id[jn])
        kp_lab[i], kd_lab[i], lim_lab[i] = get_pd_params(jn)
        def_lab[i] = DEFAULT_POS_MAP.get(jn, 0.0)
    lab_qpos_idx, lab_qvel_idx, lab_act_idx = map(np.array, (lab_qpos_idx, lab_qvel_idx, lab_act_idx))

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.795]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[lab_qpos_idx] = def_lab
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    model.opt.timestep = 0.005
    decimation = 4
    ctrl_dt = 0.02
    n_steps = int(round(duration_s / ctrl_dt))

    H = 5
    h_ang = np.zeros((H, 3), dtype=np.float32)
    h_rot = np.tile(root_local_rot_tan_norm(data.qpos[3:7]), (H, 1))
    h_cmd = np.zeros((H, 3), dtype=np.float32)
    h_q = np.tile(def_lab.astype(np.float32), (H, 1))
    h_dq = np.zeros((H, 29), dtype=np.float32)
    h_act = np.zeros((H, 29), dtype=np.float32)
    last_act = np.zeros(29, dtype=np.float32)

    renderer = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    cam.distance = 2.65
    cam.elevation = -16.0
    cam.azimuth = 135.0

    push_steps = int(round(push_every_s / ctrl_dt))
    push_count = 0
    push_flash_until = -1
    push_dir_str = ""
    fell = False

    frames = []
    meta = []

    for step in range(n_steps):
        t = step * ctrl_dt
        cmd = np.array([min(1.0, t / 1.0), 0.0, 0.0], dtype=np.float32)

        if (not fell) and step >= 160 and (step - 160) % push_steps == 0:
            sgn = 1.0 if (push_count % 2 == 0) else -1.0
            data.qvel[1] += sgn * push_mag
            push_count += 1
            push_flash_until = step + 22
            push_dir_str = f"PUSH {sgn * push_mag:+.1f} m/s"

        quat = data.qpos[3:7]
        R_wb = quat_to_rotmat(quat)
        ang_vel_b = data.qvel[3:6].astype(np.float32)
        lin_vel_b = (R_wb.T @ data.qvel[0:3]).astype(np.float32)
        rot_tn = root_local_rot_tan_norm(quat)
        q_lab = data.qpos[lab_qpos_idx].astype(np.float32)
        dq_lab = data.qvel[lab_qvel_idx].astype(np.float32)

        h_ang = np.roll(h_ang, -1, axis=0); h_ang[-1] = ang_vel_b
        h_rot = np.roll(h_rot, -1, axis=0); h_rot[-1] = rot_tn
        h_cmd = np.roll(h_cmd, -1, axis=0); h_cmd[-1] = cmd
        h_q = np.roll(h_q, -1, axis=0); h_q[-1] = q_lab
        h_dq = np.roll(h_dq, -1, axis=0); h_dq[-1] = dq_lab
        h_act = np.roll(h_act, -1, axis=0); h_act[-1] = last_act

        obs = np.concatenate([h_ang.ravel(), h_rot.ravel(), h_cmd.ravel(), h_q.ravel(), h_dq.ravel(), h_act.ravel()])
        with torch.no_grad():
            act = policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        act = np.clip(act, -10.0, 10.0)
        last_act = act.astype(np.float32)

        q_target = def_lab + 0.25 * act
        for _ in range(decimation):
            q_cur = data.qpos[lab_qpos_idx]
            dq_cur = data.qvel[lab_qvel_idx]
            tau = np.clip(kp_lab * (q_target - q_cur) - kd_lab * dq_cur, -lim_lab, lim_lab)
            data.ctrl[lab_act_idx] = tau
            mujoco.mj_step(model, data)

        if float(data.qpos[2]) < 0.42 or float(quat_to_rotmat(data.qpos[3:7])[2, 2]) < 0.45:
            fell = True

        # Render every 2nd step (25 fps) for smooth 16s video
        if step % 2 == 0:
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            frames.append(rgb.copy())
            meta.append({
                "t": t,
                "vx": float(lin_vel_b[0]),
                "fell": fell,
                "push_msg": push_dir_str if step <= push_flash_until else "",
            })

    return frames, meta


def build_mujoco_3way():
    print("=== Building Demo 1: MuJoCo 3-Way Zero-Shot Comparison ===")
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    specs = [
        ("AMP-Base-3000 (无对称/无条件)", "LegAI=16.7% | 明显跛行", (180, 45, 45),
         "backup/checkpoints/amp_base_s42_3000/model_2999.pt"),
        ("Fixed-λ=0.50 Terrain v2", "VelMAE=0.267 m/s | KS=0.410 僵硬掉速", (195, 115, 20),
         "backup/checkpoints/fixedlam_v2_s42_3000/model_2999.pt"),
        ("Adaptive Sym-VCAMP v2 (Ours)", "VelMAE=0.072 m/s | KS=0.292 自然抗扰", (22, 130, 78),
         "backup/checkpoints/adaptive_v2_s42_3000/model_2999.pt"),
    ]

    all_frames, all_meta = [], []
    for title, sub, color, ckpt in specs:
        print(f"  Rendering {title} ...")
        fr, mt = rollout_mujoco_frames(model, ckpt, duration_s=16.0, push_mag=1.50, push_every_s=3.2)
        all_frames.append(fr)
        all_meta.append(mt)

    n_frames = min(len(f) for f in all_frames)
    W, H = 1920, 560
    header_h = 80
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_3WAY, fourcc, 25.0, (W, H))

    f_title = get_font(22, bold=True)
    f_sub = get_font(16, bold=False)
    f_badge = get_font(20, bold=True)
    f_small = get_font(16, bold=True)

    for i in range(n_frames):
        canvas = Image.new("RGB", (W, H), (22, 26, 34))
        draw = ImageDraw.Draw(canvas)

        for col in range(3):
            x0 = col * 640
            title, sub, color, _ = specs[col]
            m = all_meta[col][i]

            # Header bar
            draw.rectangle([x0 + 4, 4, x0 + 636, header_h - 4], fill=color)
            draw.text((x0 + 18, 12), title, font=f_title, fill=(255, 255, 255))
            draw.text((x0 + 18, 44), sub, font=f_sub, fill=(242, 245, 250))

            # Paste MuJoCo frame
            im_f = Image.fromarray(all_frames[col][i])
            canvas.paste(im_f, (x0, header_h))

            # Bottom telemetry strip
            draw.rectangle([x0, H - 36, x0 + 640, H], fill=(15, 23, 42))
            status = "FELL" if m["fell"] else "UPRIGHT"
            st_col = (248, 113, 113) if m["fell"] else (74, 222, 128)
            draw.text((x0 + 16, H - 29), f"t = {m['t']:4.1f}s  |  vx = {m['vx']:+.2f} m/s (cmd 1.00)",
                      font=f_small, fill=(226, 232, 240))
            draw.text((x0 + 520, H - 29), status, font=f_small, fill=st_col)

            # Push flash badge
            if m["push_msg"] and not m["fell"]:
                draw.rectangle([x0 + 195, header_h + 14, x0 + 445, header_h + 52], fill=(200, 28, 34))
                draw.text((x0 + 215, header_h + 20), m["push_msg"], font=f_badge, fill=(255, 255, 255))

            # Vertical divider
            if col > 0:
                draw.line([(x0, 0), (x0, H)], fill=(255, 255, 255), width=3)

        bgr = cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)
        writer.write(bgr)

    writer.release()
    print(f"Saved Demo 1 -> {OUT_3WAY} ({os.path.getsize(OUT_3WAY)/1e6:.2f} MB)")


def make_title_card(W, H, main_title, subtitle, bullets, bg=(158, 27, 34)):
    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)
    # Subtle accent bar
    draw.rectangle([70, 95, 86, 215], fill=(255, 255, 255))
    f_h1 = get_font(42, bold=True)
    f_h2 = get_font(24, bold=False)
    f_b = get_font(22, bold=False)

    draw.text((112, 100), main_title, font=f_h1, fill=(255, 255, 255))
    draw.text((112, 168), subtitle, font=f_h2, fill=(255, 230, 230))
    draw.line([(70, 255), (W - 70, 255)], fill=(255, 200, 200), width=2)

    y = 295
    for b in bullets:
        draw.text((100, y), f"•  {b}", font=f_b, fill=(255, 255, 255))
        y += 52
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def add_caption_bar(frame_bgr, W, H, top_title, bottom_text, tag_color=(158, 27, 34)):
    # Fit frame_bgr cleanly into (W, H - 104) with dark letterbox
    top_h, bot_h = 52, 52
    avail_h = H - top_h - bot_h
    fh, fw = frame_bgr.shape[:2]
    scale = min(W / fw, avail_h / fh)
    nw, nh = int(fw * scale), int(fh * scale)
    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = Image.new("RGB", (W, H), (18, 22, 30))
    rgb_r = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    canvas.paste(Image.fromarray(rgb_r), ((W - nw) // 2, top_h + (avail_h - nh) // 2))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, top_h], fill=tag_color)
    draw.text((24, 11), top_title, font=get_font(22, bold=True), fill=(255, 255, 255))
    draw.rectangle([0, H - bot_h, W, H], fill=(15, 23, 42))
    draw.text((24, H - bot_h + 13), bottom_text, font=get_font(19, bold=False), fill=(241, 245, 249))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def append_video_clip(writer, mp4_path, W, H, max_sec, top_title, bottom_text, tag_color=(158, 27, 34), out_fps=30.0):
    cap = cv2.VideoCapture(mp4_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_n = int(max_sec * out_fps)
    step_ratio = src_fps / out_fps
    for k in range(target_n):
        src_idx = min(total_src - 1, int(k * step_ratio))
        cap.set(cv2.CAP_PROP_POS_FRAMES, src_idx)
        ok, fr = cap.read()
        if not ok:
            break
        writer.write(add_caption_bar(fr, W, H, top_title, bottom_text, tag_color))
    cap.release()


def append_3way_isaac_clip(writer, W, H, max_sec=16.0, out_fps=30.0):
    """Stitch the 3 Isaac Sim terrain+push videos side-by-side in 1280x720."""
    paths = [
        os.path.join(VID_DIR, "flat_symvcamp_3000_terrain_push.mp4"),
        os.path.join(VID_DIR, "fixedlam_v2_3000_terrain_push.mp4"),
        os.path.join(VID_DIR, "adaptive_v2_3000_terrain_push.mp4"),
    ]
    labels = [
        ("Flat Sym-VCAMP (58.3%)", (100, 116, 139)),
        ("Fixed-λ=0.50 (70.5%)", (195, 115, 20)),
        ("Adaptive v2 Ours (81.9%)", (22, 130, 78)),
    ]
    caps = [cv2.VideoCapture(p) for p in paths]
    fps0 = caps[0].get(cv2.CAP_PROP_FPS) or 30.0
    target_n = int(max_sec * out_fps)
    step_ratio = fps0 / out_fps
    panel_w = W // 3
    panel_h = 480
    f_lbl = get_font(18, bold=True)

    for k in range(target_n):
        idx = int(k * step_ratio)
        frames = []
        for c in caps:
            c.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = c.read()
            if not ok:
                fr = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
            else:
                # Center-crop horizontally to fit 426x480 cleanly
                fh, fw = fr.shape[:2]
                scale = panel_h / fh
                rw = int(fw * scale)
                res = cv2.resize(fr, (rw, panel_h))
                cx = max(0, (rw - panel_w) // 2)
                fr = res[:, cx:cx + panel_w]
                if fr.shape[1] < panel_w:
                    fr = cv2.resize(fr, (panel_w, panel_h))
            frames.append(fr)

        strip = np.hstack(frames)
        # Add mini labels
        pil_s = Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(pil_s)
        for col, (txt, col_rgb) in enumerate(labels):
            x0 = col * panel_w
            dr.rectangle([x0 + 6, 8, x0 + panel_w - 6, 42], fill=col_rgb)
            dr.text((x0 + 18, 13), txt, font=f_lbl, fill=(255, 255, 255))
            if col > 0:
                dr.line([(x0, 0), (x0, panel_h)], fill=(255, 255, 255), width=2)
        strip_bgr = cv2.cvtColor(np.array(pil_s), cv2.COLOR_RGB2BGR)
        writer.write(add_caption_bar(
            strip_bgr, W, H,
            "3. Blind 4cm Curbs + ±1.3 m/s 3D Push Comparison (Isaac Sim 5.1)",
            "Adaptive v2 achieves 97.2% curb survival & 81.9%±2.0% 6-scen mean (3-seed) with ZERO flat naturalness loss!",
            tag_color=(158, 27, 34)
        ))

    for c in caps:
        c.release()


def build_supplementary_reel():
    print("=== Building Demo 2: Supplementary Highlight Reel (~68s, 1280x720) ===")
    W, H, FPS = 1280, 720, 30.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_REEL, fourcc, FPS, (W, H))

    # 1. Opening Title Card (3.5s)
    card1 = make_title_card(
        W, H,
        "Adaptive Sym-VCAMP",
        "Natural & Perturbation-Resilient Blind Humanoid Locomotion (Unitree G1 29-DOF)",
        [
            "Shortcut-Free Joint Z2 Mirror-Equivariant Discriminator (Mirror Bias: -14.5% -> 0.00%)",
            "Deadzone-Calibrated Proprioceptive Perturbation Gate (λ_t in [0.50, 0.78], Pure Blind IMU)",
            "Zero Handcrafted Gait-Shaping Penalties | 3-Seed Blind Terrain + Zero-Shot MuJoCo Sim2Sim",
            "Shanghai Jiao Tong University · Supplementary Video Showcase"
        ],
        bg=(135, 22, 28)
    )
    for _ in range(int(3.5 * FPS)):
        writer.write(card1)

    # 2. Isaac Sim Flat Sym-VCAMP 360° & Fig-8 (12s)
    append_video_clip(
        writer, os.path.join(VID_DIR, "symcamp_3000_turn360_fig8.mp4"), W, H, 12.0,
        "1. Flat-Ground Sym-VCAMP: Natural Gait & 360° / Figure-8 Turning (Isaac Sim 5.1)",
        "KS_leg12 = 0.220 | MMD² = 0.0263 (-71.3% vs AMP-Base) | 360° Symmetry Gap = 0.94% | Fig-8 Drift = +2.2°",
        tag_color=(30, 58, 95)
    )

    # 3. Isaac Sim Adaptive v2 Flat Preservation (11s)
    append_video_clip(
        writer, os.path.join(VID_DIR, "adaptive_v2_3000_turn360_fig8.mp4"), W, H, 11.0,
        "2. Adaptive Sym-VCAMP v2: Flat-Ground Naturalness Preserved After Terrain Training",
        "Deadzone Gate stays dormant (λ=0.50) on flat ground -> KS_leg12 = 0.228±0.014 (3-seed) vs Static-λ ≥ 0.288",
        tag_color=(22, 118, 72)
    )

    # 4. Isaac Sim 3-Way Blind Curbs + Push (15s)
    append_3way_isaac_clip(writer, W, H, max_sec=15.0, out_fps=FPS)

    # 5. MuJoCo 3-Way Zero-Shot Sim2Sim (16s)
    append_video_clip(
        writer, OUT_3WAY, W, H, 16.0,
        "4. Zero-Shot Cross-Engine Sim2Sim: Isaac Lab (PhysX) -> MuJoCo (±1.5 m/s Lateral Pushes)",
        "No fine-tuning! Adaptive v2: 100% Push 1.2 | 83.3% Push 1.8 | 81.3% Extreme 2.1 (+31.3 pp) | KS_all29 -30.0%",
        tag_color=(30, 58, 95)
    )

    # 6. Closing Scorecard (3.5s)
    card2 = make_title_card(
        W, H,
        "Summary of Audited Results",
        "Complete 2x2 Flat Ablation · 3-Point Static-λ Sweep · 3-Seed Blind Terrain · Zero-Shot MuJoCo",
        [
            "Flat 2x2 Ablation: Sym-VCAMP cuts MMD² by -71.3% vs AMP-Base & 360° gap to 0.94%",
            "6-Scen Blind Terrain (3-Seed): 81.9%±2.0% survival (Curbs 97.2%, Ice 4.3x vs λ=0.50)",
            "Breaks Static-λ Wall: KS_leg12=0.228 vs Static {0.50, 0.65, 0.78} all ≥ 0.288",
            "GitHub: github.com/GaoPeixin418/isaac-g1-amp-locomotion"
        ],
        bg=(20, 35, 60)
    )
    for _ in range(int(3.5 * FPS)):
        writer.write(card2)

    writer.release()
    print(f"Saved Demo 2 -> {OUT_REEL} ({os.path.getsize(OUT_REEL)/1e6:.2f} MB)")


if __name__ == "__main__":
    build_mujoco_3way()
    build_supplementary_reel()
