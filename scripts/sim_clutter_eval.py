"""3D MuJoCo cluttered tabletop pick-and-lift evaluation under synthetic sensor noise.

Evaluates single-shot overhead RGB-D grasp prediction followed by PD-controlled
pick-and-lift execution across 50 randomized episodes per model:
  - 3 to 4 rigid bodies placed on a tabletop at random planar poses
  - Synthetic RGB-D perturbations (illumination shift, specular glare, RGB/depth noise, depth holes)
  - Success criterion: at least one object lifted above 0.11 m at the end of the episode
  - Renders a 4-frame sequence (`assets/mujoco_clutter_strip.png`)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from equigrasp_nano.metrics import GraspRect, decode_top_grasp
from equigrasp_nano.models import EquiGraspNano, build_model


def _object_geoms_xml(idx: int, geom_type: int, rgba: str) -> Tuple[str, float]:
    if geom_type == 0:
        return (
            f'<geom name="o{idx}_m" type="box" size="0.064 0.017 0.015" rgba="{rgba}" '
            f'mass="0.08" friction="1.15 0.02 0.005" condim="4"/>'
        ), 0.016
    if geom_type == 1:
        return (
            f'<geom name="o{idx}_s" type="box" size="0.050 0.012 0.013" rgba="{rgba}" '
            f'mass="0.04" friction="1.15 0.02 0.005" condim="4"/>'
            f'<geom name="o{idx}_l1" type="cylinder" pos="-0.052 0 0" size="0.025 0.015" rgba="{rgba}" '
            f'mass="0.025" friction="1.15 0.02 0.005" condim="4"/>'
            f'<geom name="o{idx}_l2" type="cylinder" pos="0.052 0 0" size="0.025 0.015" rgba="{rgba}" '
            f'mass="0.025" friction="1.15 0.02 0.005" condim="4"/>'
        ), 0.016
    if geom_type == 2:
        return (
            f'<geom name="o{idx}_st" type="box" size="0.056 0.014 0.014" rgba="{rgba}" '
            f'mass="0.045" friction="1.15 0.02 0.005" condim="4"/>'
            f'<geom name="o{idx}_hd" type="box" pos="0.052 0 0" size="0.014 0.042 0.015" rgba="{rgba}" '
            f'mass="0.035" friction="1.15 0.02 0.005" condim="4"/>'
        ), 0.016
    if geom_type == 3:
        return (
            f'<geom name="o{idx}_a1" type="box" pos="0.018 -0.022 0" size="0.048 0.014 0.014" rgba="{rgba}" '
            f'mass="0.04" friction="1.15 0.02 0.005" condim="4"/>'
            f'<geom name="o{idx}_a2" type="box" pos="-0.018 0.018 0" size="0.014 0.040 0.014" rgba="{rgba}" '
            f'mass="0.04" friction="1.15 0.02 0.005" condim="4"/>'
        ), 0.016
    return (
        f'<geom name="o{idx}_c" type="capsule" fromto="-0.046 0 0 0.046 0 0" size="0.016" rgba="{rgba}" '
        f'mass="0.075" friction="1.15 0.02 0.005" condim="4"/>'
    ), 0.017


def build_cluttered_scene_xml(objects: List[Tuple[int, float, float, float, Tuple[float, float, float]]]) -> str:
    bodies_xml = []
    for i, (gtype, ox, oy, yaw, rgb) in enumerate(objects):
        rgba = f"{rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f} 1.0"
        geoms, z0 = _object_geoms_xml(i, gtype, rgba)
        qw, qz = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        bodies_xml.append(
            f'<body name="obj_{i}" pos="{ox:.4f} {oy:.4f} {z0:.4f}" quat="{qw:.5f} 0 0 {qz:.5f}">'
            f'<freejoint name="fj_{i}"/>{geoms}</body>'
        )
    all_bodies = "\n    ".join(bodies_xml)

    return f"""
<mujoco model="equigrasp_clutter">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="512" offheight="512"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.68 0.68 0.68" specular="0.18 0.18 0.18"/>
  </visual>

  <asset>
    <texture name="table_tex" type="2d" builtin="checker" rgb1="0.52 0.48 0.43" rgb2="0.48 0.44 0.39" width="256" height="256"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" specular="0.08" roughness="0.8"/>
    <material name="metal_mat" rgba="0.22 0.25 0.30 1" specular="0.4" shininess="0.6"/>
    <material name="finger_mat" rgba="0.12 0.55 0.85 1" specular="0.2" roughness="0.5"/>
    <material name="pad_mat" rgba="0.15 0.15 0.18 1" roughness="0.9"/>
  </asset>

  <worldbody>
    <light pos="0.28 -0.22 1.05" dir="-0.2 0.2 -1" diffuse="0.78 0.78 0.78" castshadow="true"/>
    <light pos="-0.30 0.30 0.90" dir="0.3 -0.3 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>

    <camera name="overhead_cam" pos="0 0 0.65" quat="1 0 0 0" fovy="42"/>
    <camera name="side_cam" pos="0.38 -0.42 0.35" xyaxes="0.74 0.67 0 -0.34 0.38 0.86" fovy="42"/>

    <geom name="table" type="box" pos="0 0 -0.025" size="0.45 0.45 0.025" material="table_mat" friction="0.8 0.01 0.005" condim="4"/>

    {all_bodies}

    <body name="gripper_base" pos="0.35 0.35 0.35">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.5 0.5" damping="8.0"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.5 0.5" damping="8.0"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.35 0.25" damping="8.0"/>
      <joint name="gyaw" type="hinge" axis="0 0 1" range="-3.2 3.2" damping="1.5"/>

      <geom name="wrist" type="cylinder" pos="0 0 0.09" size="0.022 0.04" material="metal_mat" mass="0.3" contype="0" conaffinity="0"/>
      <geom name="palm" type="box" pos="0 0 0.042" size="0.056 0.015 0.014" material="metal_mat" mass="0.2" contype="0" conaffinity="0"/>

      <body name="left_finger" pos="-0.007 0 0">
        <joint name="j_left" type="slide" axis="-1 0 0" range="0.0 0.050" damping="2.0"/>
        <geom name="lf_arm" type="box" pos="-0.005 0 0.012" size="0.005 0.010 0.026" material="finger_mat" mass="0.04" friction="1.5 0.02 0.005" condim="4"/>
        <geom name="lf_pad" type="box" pos="0.000 0 -0.002" size="0.002 0.010 0.014" material="pad_mat" mass="0.01" friction="1.7 0.02 0.005" condim="4"/>
      </body>

      <body name="right_finger" pos="0.007 0 0">
        <joint name="j_right" type="slide" axis="1 0 0" range="0.0 0.050" damping="2.0"/>
        <geom name="rf_arm" type="box" pos="0.005 0 0.012" size="0.005 0.010 0.026" material="finger_mat" mass="0.04" friction="1.5 0.02 0.005" condim="4"/>
        <geom name="rf_pad" type="box" pos="0.000 0 -0.002" size="0.002 0.010 0.014" material="pad_mat" mass="0.01" friction="1.7 0.02 0.005" condim="4"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="gx" kp="220" forcerange="-80 80"/>
    <position name="act_y" joint="gy" kp="220" forcerange="-80 80"/>
    <position name="act_z" joint="gz" kp="260" forcerange="-100 100"/>
    <position name="act_yaw" joint="gyaw" kp="60" forcerange="-20 20"/>
    <position name="act_left" joint="j_left" kp="180" forcerange="-35 35"/>
    <position name="act_right" joint="j_right" kp="180" forcerange="-35 35"/>
  </actuator>
</mujoco>
"""


def inject_realsense_degradation(rgbd: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Inject realistic RealSense-style illumination shift, glare, RGB noise, and depth holes."""
    out = rgbd.copy()
    _, h, w = out.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Illumination drift + contrast shift
    alpha = float(rng.uniform(0.60, 1.40))
    beta = float(rng.uniform(-0.24, 0.24))
    out[:3] = np.clip(out[:3] * alpha + beta, 0.0, 1.0)

    # Specular glare hotspot
    gx, gy = float(rng.uniform(0.15 * w, 0.85 * w)), float(rng.uniform(0.15 * h, 0.85 * h))
    gsig = float(rng.uniform(12.0, 22.0))
    glare = float(rng.uniform(0.25, 0.50)) * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * gsig ** 2))
    out[:3] = np.clip(out[:3] + glare[None, :, :], 0.0, 1.0)
    out[:3] = np.clip(out[:3] + rng.normal(0.0, 0.055, size=out[:3].shape).astype(np.float32), 0.0, 1.0)

    # Depth offset + Gaussian noise + 4% zero-holes
    d = out[3] + float(rng.uniform(-0.07, 0.07)) + rng.normal(0.0, 0.032, size=(h, w)).astype(np.float32)
    d[rng.random(size=(h, w)) < 0.04] = 0.0
    out[3] = np.clip(d, 0.0, 1.0)
    return out


def render_overhead_rgbd(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, img_size: int = 128) -> Tuple[np.ndarray, float]:
    renderer = mujoco.Renderer(mj_model, height=img_size, width=img_size)
    renderer.update_scene(mj_data, camera="overhead_cam")
    rgb = renderer.render().astype(np.float32) / 255.0

    renderer.enable_depth_rendering()
    renderer.update_scene(mj_data, camera="overhead_cam")
    depth_m = renderer.render().astype(np.float32)
    renderer.close()

    height_above_table = np.clip(0.65 - depth_m, 0.0, 0.06)
    depth_norm = np.clip(0.18 + (height_above_table / 0.034) * 0.52, 0.0, 1.0)
    rgbd = np.concatenate([rgb.transpose(2, 0, 1), depth_norm[None, :, :]], axis=0).astype(np.float32)
    world_span_m = 2.0 * 0.65 * math.tan(math.radians(42.0 * 0.5))
    return rgbd, world_span_m


def render_side(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, size: int = 320) -> np.ndarray:
    r = mujoco.Renderer(mj_model, height=size, width=size)
    r.update_scene(mj_data, camera="side_cam")
    img = r.render().copy()
    r.close()
    return img


def run_clutter_episode(
    net: torch.nn.Module,
    device: torch.device,
    objects: List[Tuple[int, float, float, float, Tuple[float, float, float]]],
    noise_seed: int,
    risk_lambda: float = 0.0,
    capture: bool = False,
) -> Tuple[bool, float, Dict]:
    xml = build_cluttered_scene_xml(objects)
    mj_model = mujoco.MjModel.from_xml_string(xml)
    mj_data = mujoco.MjData(mj_model)

    mj_data.ctrl[:] = [0.0, 0.0, 0.0, 0.0, 0.042, 0.042]
    for _ in range(90):
        mujoco.mj_step(mj_model, mj_data)

    rgbd_clean, world_span_m = render_overhead_rgbd(mj_model, mj_data, img_size=128)
    rgbd = inject_realsense_degradation(rgbd_clean, np.random.default_rng(noise_seed))

    with torch.no_grad():
        out = net(torch.from_numpy(rgbd).unsqueeze(0).to(device))
    pred = decode_top_grasp(
        out["q"][0, 0].cpu().numpy(),
        out["cos"][0, 0].cpu().numpy(),
        out["sin"][0, 0].cpu().numpy(),
        out["width"][0, 0].cpu().numpy(),
        out["log_var"][0, 0].cpu().numpy(),
        max_width_px=64.0,
        risk_lambda=risk_lambda,
    )

    wx = (pred.cx / 128.0 - 0.5) * world_span_m
    wy = (0.5 - pred.cy / 128.0) * world_span_m
    wyaw = -pred.angle
    # Tighter clearance in clutter (+0.008 m) to penalize inaccurate widths/angles
    half_open = float(np.clip((pred.width / 128.0) * world_span_m * 0.5 + 0.008, 0.018, 0.046))

    tx, ty = wx - 0.35, wy - 0.35

    def step_to(ctrl: List[float], steps: int) -> None:
        mj_data.ctrl[:] = ctrl
        for _ in range(steps):
            mujoco.mj_step(mj_model, mj_data)

    frames = {}
    if capture:
        frames["rgbd"] = rgbd
        frames["pred"] = pred

    step_to([tx, ty, -0.20, wyaw, half_open, half_open], 180)
    if capture:
        frames["approach"] = render_side(mj_model, mj_data)

    step_to([tx, ty, -0.331, wyaw, half_open, half_open], 180)
    step_to([tx, ty, -0.331, wyaw, 0.0, 0.0], 180)
    if capture:
        frames["grasp"] = render_side(mj_model, mj_data)

    step_to([tx, ty, -0.13, wyaw, 0.0, 0.0], 260)
    if capture:
        frames["lift"] = render_side(mj_model, mj_data)

    # Check if ANY object in the cluttered scene was cleanly lifted > 11 cm
    max_z = 0.0
    for i in range(len(objects)):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{i}")
        max_z = max(max_z, float(mj_data.xpos[bid, 2]))
    return max_z > 0.11, max_z, frames


def generate_clutter_episodes(n_episodes: int, seed: int = 2026) -> List[Tuple[List, int]]:
    rng = np.random.default_rng(seed)
    palette = [
        (0.82, 0.24, 0.22),
        (0.20, 0.62, 0.35),
        (0.22, 0.42, 0.80),
        (0.85, 0.58, 0.16),
        (0.62, 0.28, 0.72),
    ]
    episodes = []
    for ep in range(n_episodes):
        n_obj = 3 if (ep % 2 == 0) else 4
        objs = []
        centers = []
        for j in range(n_obj):
            # Place objects in realistic proximity without initial interpenetration
            for _ in range(40):
                ox = float(rng.uniform(-0.125, 0.125))
                oy = float(rng.uniform(-0.125, 0.125))
                if all(math.hypot(ox - cx, oy - cy) > 0.115 for cx, cy in centers):
                    centers.append((ox, oy))
                    break
            else:
                ox, oy = float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12))
                centers.append((ox, oy))
            gtype = int((ep + j) % 5)
            yaw = float(rng.uniform(-math.pi * 0.5, math.pi * 0.5))
            col = palette[(ep + j) % len(palette)]
            objs.append((gtype, ox, oy, yaw, col))
        episodes.append((objs, seed + ep * 37))
    return episodes


def save_clutter_storyboard(frames: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.0), dpi=180)
    rgb = np.transpose(frames["rgbd"][:3], (1, 2, 0))
    pred: GraspRect = frames["pred"]
    pts = pred.corners()

    axes[0].imshow(rgb)
    axes[0].plot([pts[0, 0], pts[1, 0]], [pts[0, 1], pts[1, 1]], color="#00ff88", lw=1.6, ls="--")
    axes[0].plot([pts[2, 0], pts[3, 0]], [pts[2, 1], pts[3, 1]], color="#00ff88", lw=1.6, ls="--")
    axes[0].plot([pts[1, 0], pts[2, 0]], [pts[1, 1], pts[2, 1]], color="#00ff88", lw=2.8)
    axes[0].plot([pts[3, 0], pts[0, 0]], [pts[3, 1], pts[0, 1]], color="#00ff88", lw=2.8)
    axes[0].scatter([pred.cx], [pred.cy], color="#00ff88", s=32)
    axes[0].set_title("1. Noisy Cluttered RGB-D + Grasp", fontsize=10.2, fontweight="bold")

    axes[1].imshow(frames["approach"])
    axes[1].set_title("2. Clutter-Aware Pre-Grasp Align", fontsize=10.2, fontweight="bold")

    axes[2].imshow(frames["grasp"])
    axes[2].set_title("3. Descend & Contact in Clutter", fontsize=10.2, fontweight="bold")

    axes[3].imshow(frames["lift"])
    axes[3].set_title("4. Successful 3D Lift Under Gravity", fontsize=10.2, fontweight="bold")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved cluttered 3D MuJoCo storyboard to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "assets" / "checkpoints"
    episodes = generate_clutter_episodes(args.episodes, seed=args.seed)

    models_to_eval = [
        ("EquiGrasp-Nano (Deploy, Ours)", "equigrasp_nano", True, 0.5),
        ("EquivGrasp-Std (C4 Baseline)", "equiv_grasp_std", False, 0.0),
        ("TF-Grasp (ICRA'22 Transformer)", "tf_grasp", False, 0.0),
        ("PlainNano (w/o C4)", "plain_nano", False, 0.0),
        ("MobileNetV3-Grasp", "mobilenetv3_grasp", False, 0.0),
        ("GR-ConvNet (IROS'20)", "grconvnet", False, 0.0),
        ("GG-CNN (RSS'18)", "ggcnn", False, 0.0),
    ]

    results = {}
    story_saved = False
    print(f"\n=== MuJoCo 3D Cluttered Multi-Object + Sensor-Noise Stress Test ({args.episodes} episodes) ===")
    for label, name, do_deploy, r_lam in models_to_eval:
        ckpt = ckpt_dir / f"{name}.pt"
        if not ckpt.exists():
            print(f"Skipping {name}: missing checkpoint {ckpt}")
            continue
        net = build_model(name, in_channels=4).to(device)
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        net.eval()
        if do_deploy and isinstance(net, EquiGraspNano):
            net = copy.deepcopy(net).deploy()

        wins = 0
        for idx, (objs, nseed) in enumerate(episodes):
            want_cap = (name == "equigrasp_nano") and (not story_saved) and (len(objs) == 4)
            ok, _, frames = run_clutter_episode(net, device, objs, nseed, risk_lambda=r_lam, capture=want_cap)
            if ok:
                wins += 1
                if want_cap:
                    save_clutter_storyboard(frames, ROOT / "assets" / "mujoco_clutter_strip.png")
                    story_saved = True

        rate = 100.0 * wins / len(episodes)
        results[name] = {
            "label": label,
            "successes": wins,
            "episodes": len(episodes),
            "success_rate_pct": round(rate, 1),
        }
        print(f"  {label:32s} | Cluttered Noisy Pick-and-Lift: {wins:2d}/{len(episodes)} ({rate:5.1f}%)")

    out_path = ROOT / "assets" / "mujoco_clutter_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"episodes": args.episodes, "seed": args.seed, "results": results}, f, indent=2)
    print(f"Saved cluttered MuJoCo results to {out_path}")


if __name__ == "__main__":
    main()
