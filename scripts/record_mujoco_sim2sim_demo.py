# -*- coding: utf-8 -*-
"""Render a crisp 20-second MuJoCo zero-shot Sim2Sim showcase video (MP4) on local CPU:
  backup/videos/mujoco_sim2sim_adaptive_v2_push.mp4
Shows Unitree G1 (Adaptive Sym-VCAMP v2, zero-shot from Isaac Lab) walking at 1.0 m/s
in MuJoCo while surviving repeated ±1.4 m/s lateral push shocks every 3.5s!
"""
import os
import sys
import numpy as np
import torch
import mujoco
import subprocess
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from eval_mujoco_sim2sim import (
    XML_PATH, LAB_JOINT_NAMES, DEFAULT_POS_MAP, get_pd_params,
    load_policy, root_local_rot_tan_norm, quat_to_rotmat,
)


def record_mujoco_video(ckpt_rel, out_mp4, duration_s=20.0, push_mag=1.40, push_every_s=3.5):
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    policy = load_policy(os.path.join(REPO, ckpt_rel))

    # Build joint mapping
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
    cam.distance = 2.6
    cam.elevation = -16.0
    cam.azimuth = 135.0

    os.makedirs(os.path.dirname(out_mp4), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_mp4, fourcc, 50.0, (640, 480))

    push_steps = int(round(push_every_s / ctrl_dt))
    push_count = 0
    for step in range(n_steps):
        t = step * ctrl_dt
        cmd = np.array([min(1.0, t / 1.0), 0.0, 0.0], dtype=np.float32)

        if step >= 150 and (step - 150) % push_steps == 0:
            sgn = 1.0 if (push_count % 2 == 0) else -1.0
            data.qvel[1] += sgn * push_mag
            push_count += 1
            print(f"[MuJoCo] t={t:.1f}s lateral push {sgn * push_mag:+.2f} m/s", flush=True)

        quat = data.qpos[3:7]
        ang_vel_b = data.qvel[3:6].astype(np.float32)
        rot_tn = root_local_rot_tan_norm(quat)
        q_lab = data.qpos[lab_qpos_idx].astype(np.float32)
        dq_lab = data.qvel[lab_qvel_idx].astype(np.float32)

        h_ang = np.roll(h_ang, -1, axis=0); h_ang[-1] = ang_vel_b
        h_rot = np.roll(h_rot, -1, axis=0); h_rot[-1] = rot_tn
        h_cmd = np.roll(h_cmd, -1, axis=0); h_cmd[-1] = cmd
        h_q = np.roll(h_q, -1, axis=0); h_q[-1] = q_lab
        h_dq = np.roll(h_dq, -1, axis=0); h_dq[-1] = dq_lab
        h_act = np.roll(h_act, -1, axis=0); h_act[-1] = last_act

        obs = np.concatenate([
            h_ang.reshape(-1), h_rot.reshape(-1), h_cmd.reshape(-1),
            h_q.reshape(-1), h_dq.reshape(-1), h_act.reshape(-1),
        ])
        with torch.no_grad():
            act = np.clip(policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy(), -10.0, 10.0)
        last_act = act.astype(np.float32)

        q_target = def_lab + 0.25 * act
        for _ in range(decimation):
            tau = np.clip(kp_lab * (q_target - data.qpos[lab_qpos_idx]) - kd_lab * data.qvel[lab_qvel_idx], -lim_lab, lim_lab)
            data.ctrl[lab_act_idx] = tau
            mujoco.mj_step(model, data)

        renderer.update_scene(data, camera=cam)
        frame = renderer.render()
        # Overlay subtle timestamp & push banner
        cv_img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.putText(cv_img, f"MuJoCo Zero-Shot Sim2Sim | Adaptive Sym-VCAMP | t={t:4.1f}s",
                    (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        if step >= 150 and (step - 150) % push_steps < 30:
            cv2.putText(cv_img, f"LATERAL PUSH SHOCK ({push_mag:.1f} m/s)!",
                        (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (60, 80, 255), 2, cv2.LINE_AA)
        writer.write(cv_img)

    writer.release()
    renderer.close()
    print(f"Saved MuJoCo Demo -> {out_mp4} ({os.path.getsize(out_mp4)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    record_mujoco_video(
        "backup/checkpoints/adaptive_v2_s42_3000/model_2999.pt",
        os.path.join(REPO, "backup", "videos", "mujoco_sim2sim_adaptive_v2_push.mp4"),
        duration_s=20.0,
        push_mag=1.40,
        push_every_s=3.5,
    )
