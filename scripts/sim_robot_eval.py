"""3D MuJoCo single-object pick-and-lift evaluation.

Runs single-shot overhead RGB-D grasp prediction followed by PD-controlled
pick-and-lift execution in MuJoCo 3.2.x:
  - Overhead RGB-D rendering and pixel-to-world back-projection
  - 4-DOF cartesian/yaw gantry + parallel-jaw gripper with contact friction
  - Waypoint sequence: pre-grasp -> descend -> close jaws -> lift -> hold
  - Success criterion: final object height > 0.11 m

Also renders a 4-frame side-view storyboard (`assets/mujoco_pick_lift_strip.png`).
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


def build_mujoco_scene_xml(
    geom_type: int,
    obj_x: float,
    obj_y: float,
    obj_yaw: float,
    obj_rgb: Tuple[float, float, float],
) -> str:
    """Dynamically construct a MuJoCo MJCF scene with a parallel-jaw gripper and 3D object."""
    r, g, b = obj_rgb
    rgba = f"{r:.3f} {g:.3f} {b:.3f} 1.0"
    quat_w = math.cos(obj_yaw * 0.5)
    quat_z = math.sin(obj_yaw * 0.5)

    # All objects have tabletop resting z around 0.018..0.022 m and realistic mass ~0.08 kg
    if geom_type == 0:
        # Bar / Tool Handle (length 0.14m, width 0.036m, height 0.032m)
        obj_geoms = (
            f'<geom name="obj_main" type="box" size="0.070 0.018 0.016" rgba="{rgba}" '
            f'mass="0.08" friction="1.2 0.02 0.005" condim="4"/>'
        )
        init_z = 0.017
    elif geom_type == 1:
        # Dumbbell (narrow shaft + two wide lobes)
        obj_geoms = (
            f'<geom name="obj_shaft" type="box" size="0.055 0.013 0.014" rgba="{rgba}" '
            f'mass="0.04" friction="1.2 0.02 0.005" condim="4"/>'
            f'<geom name="obj_l1" type="cylinder" pos="-0.058 0 0" size="0.028 0.016" rgba="{rgba}" '
            f'mass="0.025" friction="1.2 0.02 0.005" condim="4"/>'
            f'<geom name="obj_l2" type="cylinder" pos="0.058 0 0" size="0.028 0.016" rgba="{rgba}" '
            f'mass="0.025" friction="1.2 0.02 0.005" condim="4"/>'
        )
        init_z = 0.017
    elif geom_type == 2:
        # T-Wrench
        obj_geoms = (
            f'<geom name="obj_stem" type="box" size="0.062 0.015 0.015" rgba="{rgba}" '
            f'mass="0.05" friction="1.2 0.02 0.005" condim="4"/>'
            f'<geom name="obj_head" type="box" pos="0.058 0 0" size="0.016 0.048 0.016" rgba="{rgba}" '
            f'mass="0.04" friction="1.2 0.02 0.005" condim="4"/>'
        )
        init_z = 0.017
    elif geom_type == 3:
        # L-Bracket
        obj_geoms = (
            f'<geom name="obj_a1" type="box" pos="0.020 -0.025 0" size="0.055 0.015 0.015" rgba="{rgba}" '
            f'mass="0.045" friction="1.2 0.02 0.005" condim="4"/>'
            f'<geom name="obj_a2" type="box" pos="-0.020 0.020 0" size="0.015 0.045 0.015" rgba="{rgba}" '
            f'mass="0.045" friction="1.2 0.02 0.005" condim="4"/>'
        )
        init_z = 0.017
    else:
        # Capsule / Cylinder handle
        obj_geoms = (
            f'<geom name="obj_cap" type="capsule" fromto="-0.052 0 0 0.052 0 0" size="0.017" rgba="{rgba}" '
            f'mass="0.075" friction="1.2 0.02 0.005" condim="4"/>'
        )
        init_z = 0.018

    xml = f"""
<mujoco model="equigrasp_tabletop">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="512" offheight="512"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.65 0.65 0.65" specular="0.15 0.15 0.15"/>
  </visual>

  <asset>
    <texture name="table_tex" type="2d" builtin="checker" rgb1="0.54 0.50 0.44" rgb2="0.50 0.46 0.40" width="256" height="256"/>
    <material name="table_mat" texture="table_tex" texrepeat="6 6" specular="0.08" roughness="0.8"/>
    <material name="metal_mat" rgba="0.22 0.25 0.30 1" specular="0.4" shininess="0.6"/>
    <material name="finger_mat" rgba="0.12 0.55 0.85 1" specular="0.2" roughness="0.5"/>
    <material name="pad_mat" rgba="0.15 0.15 0.18 1" roughness="0.9"/>
  </asset>

  <worldbody>
    <light pos="0.25 -0.25 1.1" dir="-0.2 0.2 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>
    <light pos="-0.3 0.3 0.9" dir="0.3 -0.3 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>

    <!-- Overhead RGB-D Camera: z=0.65m, fovy=42 deg -> visible square width = 2*0.65*tan(21 deg) = 0.499m -->
    <camera name="overhead_cam" pos="0 0 0.65" quat="1 0 0 0" fovy="42"/>
    <!-- Perspective side camera for 3D visualization storyboard -->
    <camera name="side_cam" pos="0.36 -0.40 0.34" xyaxes="0.74 0.67 0 -0.34 0.38 0.86" fovy="42"/>

    <!-- Tabletop -->
    <geom name="table" type="box" pos="0 0 -0.025" size="0.45 0.45 0.025" material="table_mat" friction="0.8 0.01 0.005" condim="4"/>

    <!-- Target Graspable 3D Rigid Object -->
    <body name="target_obj" pos="{obj_x:.4f} {obj_y:.4f} {init_z:.4f}" quat="{quat_w:.5f} 0 0 {quat_z:.5f}">
      <freejoint name="obj_free"/>
      {obj_geoms}
    </body>

    <!-- 4-DOF + Parallel-Jaw Robotic Gripper -->
    <body name="gripper_base" pos="0.35 0.35 0.35">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.5 0.5" damping="8.0"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.5 0.5" damping="8.0"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.35 0.25" damping="8.0"/>
      <joint name="gyaw" type="hinge" axis="0 0 1" range="-3.2 3.2" damping="1.5"/>

      <!-- Wrist & Palm -->
      <geom name="wrist" type="cylinder" pos="0 0 0.09" size="0.022 0.04" material="metal_mat" mass="0.3" contype="0" conaffinity="0"/>
      <geom name="palm" type="box" pos="0 0 0.042" size="0.062 0.016 0.014" material="metal_mat" mass="0.2" contype="0" conaffinity="0"/>

      <!-- Left Finger (slides along -X from center) -->
      <body name="left_finger" pos="-0.008 0 0">
        <joint name="j_left" type="slide" axis="-1 0 0" range="0.0 0.055" damping="2.0"/>
        <geom name="lf_arm" type="box" pos="-0.005 0 0.012" size="0.005 0.011 0.026" material="finger_mat" mass="0.04" friction="1.6 0.02 0.005" condim="4"/>
        <geom name="lf_pad" type="box" pos="0.000 0 -0.002" size="0.002 0.011 0.014" material="pad_mat" mass="0.01" friction="1.8 0.02 0.005" condim="4"/>
      </body>

      <!-- Right Finger (slides along +X from center) -->
      <body name="right_finger" pos="0.008 0 0">
        <joint name="j_right" type="slide" axis="1 0 0" range="0.0 0.055" damping="2.0"/>
        <geom name="rf_arm" type="box" pos="0.005 0 0.012" size="0.005 0.011 0.026" material="finger_mat" mass="0.04" friction="1.6 0.02 0.005" condim="4"/>
        <geom name="rf_pad" type="box" pos="0.000 0 -0.002" size="0.002 0.011 0.014" material="pad_mat" mass="0.01" friction="1.8 0.02 0.005" condim="4"/>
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
    return xml


def render_overhead_rgbd(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    img_size: int = 128,
) -> Tuple[np.ndarray, float]:
    """Render overhead 128x128 RGB + height-normalized Depth from MuJoCo camera.
    Returns (rgbd (4, H, W) float32 in [0, 1], world_span_m).
    """
    renderer = mujoco.Renderer(mj_model, height=img_size, width=img_size)
    renderer.update_scene(mj_data, camera="overhead_cam")
    rgb = renderer.render().astype(np.float32) / 255.0  # (H, W, 3)

    renderer.enable_depth_rendering()
    renderer.update_scene(mj_data, camera="overhead_cam")
    depth_m = renderer.render().astype(np.float32)  # metric distance from camera (z=0.65)
    renderer.close()

    # Convert camera distance to normalized height above table matching RoboGraspSim:
    # Table is at distance 0.65m -> height 0.0m -> mapped to ~0.18
    # Object top is at height ~0.034m -> mapped to ~0.68
    height_above_table = np.clip(0.65 - depth_m, 0.0, 0.06)
    depth_norm = np.clip(0.18 + (height_above_table / 0.036) * 0.52, 0.0, 1.0)

    rgbd = np.concatenate([rgb.transpose(2, 0, 1), depth_norm[None, :, :]], axis=0).astype(np.float32)
    world_span_m = 2.0 * 0.65 * math.tan(math.radians(42.0 * 0.5))
    return rgbd, world_span_m


def render_side_view(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, size: int = 320) -> np.ndarray:
    renderer = mujoco.Renderer(mj_model, height=size, width=size)
    renderer.update_scene(mj_data, camera="side_cam")
    img = renderer.render().copy()
    renderer.close()
    return img


def run_single_pick_and_lift(
    net: torch.nn.Module,
    device: torch.device,
    geom_type: int,
    obj_x: float,
    obj_y: float,
    obj_yaw: float,
    obj_rgb: Tuple[float, float, float],
    risk_lambda: float = 0.0,
    capture_storyboard: bool = False,
) -> Tuple[bool, float, Dict]:
    """Execute one full closed-loop Vision -> 3D Physics Pick-and-Lift episode in MuJoCo."""
    xml = build_mujoco_scene_xml(geom_type, obj_x, obj_y, obj_yaw, obj_rgb)
    mj_model = mujoco.MjModel.from_xml_string(xml)
    mj_data = mujoco.MjData(mj_model)

    # Park gripper outside overhead camera view (gripper_base starts at (0.35, 0.35, 0.35))
    mj_data.ctrl[:] = [0.0, 0.0, 0.0, 0.0, 0.045, 0.045]
    for _ in range(80):
        mujoco.mj_step(mj_model, mj_data)

    # 1. Capture overhead RGB-D image
    rgbd, world_span_m = render_overhead_rgbd(mj_model, mj_data, img_size=128)

    # 2. Run neural grasp network
    x_t = torch.from_numpy(rgbd).unsqueeze(0).to(device)
    with torch.no_grad():
        out = net(x_t)
    pred = decode_top_grasp(
        out["q"][0, 0].cpu().numpy(),
        out["cos"][0, 0].cpu().numpy(),
        out["sin"][0, 0].cpu().numpy(),
        out["width"][0, 0].cpu().numpy(),
        out["log_var"][0, 0].cpu().numpy(),
        max_width_px=64.0,
        risk_lambda=risk_lambda,
    )

    # 3. Back-project pixel (cx, cy, angle, width) -> 3D MuJoCo world coordinates
    # Overhead camera has +X right (col), +Y up (-row)
    wx = (pred.cx / 128.0 - 0.5) * world_span_m
    wy = (0.5 - pred.cy / 128.0) * world_span_m
    # Image y-down angle -> world y-up yaw
    wyaw = -pred.angle
    # Gripper opening half-width (plus safety clearance)
    half_open = float(np.clip((pred.width / 128.0) * world_span_m * 0.5 + 0.012, 0.022, 0.052))

    # Gripper base origin is at (0.35, 0.35, 0.35), so slide targets are relative to it
    tx = wx - 0.35
    ty = wy - 0.35

    def step_to(target_ctrl: List[float], n_steps: int) -> None:
        mj_data.ctrl[:] = target_ctrl
        for _ in range(n_steps):
            mujoco.mj_step(mj_model, mj_data)

    frames = {}
    if capture_storyboard:
        frames["rgbd"] = rgbd
        frames["pred"] = pred
        frames["q_map"] = out["q"][0, 0].cpu().numpy()

    # Stage A: Move directly above target grasp with aligned yaw and open fingers
    step_to([tx, ty, -0.20, wyaw, half_open, half_open], 180)
    if capture_storyboard:
        frames["stage_approach"] = render_side_view(mj_model, mj_data)

    # Stage B: Descend vertically to grasp height (finger pads align with object center z=0.016)
    # Gripper base at z=0.35, pad center at local z=-0.002 -> gz = 0.018 - 0.35 = -0.332
    step_to([tx, ty, -0.330, wyaw, half_open, half_open], 180)

    # Stage C: Close parallel jaws firmly onto the object
    step_to([tx, ty, -0.330, wyaw, 0.0, 0.0], 180)
    if capture_storyboard:
        frames["stage_grasp"] = render_side_view(mj_model, mj_data)

    # Stage D: Lift vertically to z = 0.22 m and hold under gravity
    step_to([tx, ty, -0.13, wyaw, 0.0, 0.0], 260)
    if capture_storyboard:
        frames["stage_lift"] = render_side_view(mj_model, mj_data)

    # Check final object Z height
    obj_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    final_z = float(mj_data.xpos[obj_body_id, 2])
    success = final_z > 0.11

    return success, final_z, frames


def save_storyboard(frames: Dict, out_path: Path) -> None:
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
    axes[0].set_title("1. Overhead RGB-D & Grasp Prediction", fontsize=10.5, fontweight="bold")

    axes[1].imshow(frames["stage_approach"])
    axes[1].set_title("2. Pre-Grasp Align (3D MuJoCo)", fontsize=10.5, fontweight="bold")

    axes[2].imshow(frames["stage_grasp"])
    axes[2].set_title("3. Descend & Parallel-Jaw Grasp", fontsize=10.5, fontweight="bold")

    axes[3].imshow(frames["stage_lift"])
    axes[3].set_title("4. Closed-Loop Lift Success (>11 cm)", fontsize=10.5, fontweight="bold")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3D MuJoCo storyboard to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-Loop 3D MuJoCo Robot Pick-and-Lift Validation")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = ROOT / "assets" / "checkpoints"

    # Generate identical 3D test episodes across all models (full 180-deg unseen orientations!)
    rng = np.random.default_rng(args.seed)
    episodes = []
    palette = [
        (0.82, 0.24, 0.22),
        (0.20, 0.62, 0.35),
        (0.22, 0.42, 0.80),
        (0.85, 0.58, 0.16),
        (0.62, 0.28, 0.72),
    ]
    for i in range(args.episodes):
        geom_type = i % 5
        ox = float(rng.uniform(-0.085, 0.085))
        oy = float(rng.uniform(-0.085, 0.085))
        # Test arbitrary unseen orientations across the full [-pi/2, pi/2) range
        yaw = float(rng.uniform(-math.pi * 0.5, math.pi * 0.5))
        color = palette[i % len(palette)]
        episodes.append((geom_type, ox, oy, yaw, color))

    models_to_eval = [
        ("EquiGrasp-Nano (Deploy)", "equigrasp_nano", True, 0.4),
        ("PlainNano (w/o C4)", "plain_nano", False, 0.0),
        ("GG-CNN (RSS'18)", "ggcnn", False, 0.0),
        ("MobileNetV3-Grasp", "mobilenetv3_grasp", False, 0.0),
        ("GR-ConvNet (IROS'20)", "grconvnet", False, 0.0),
    ]

    summary = {}
    storyboard_saved = False

    print(f"\n=== Closed-Loop 3D MuJoCo Physics Pick-and-Lift Evaluation ({args.episodes} episodes, Full SO(2) Poses) ===")
    for label, name, do_deploy, r_lam in models_to_eval:
        net = build_model(name, in_channels=4).to(device)
        ckpt_path = ckpt_dir / f"{name}.pt"
        if not ckpt_path.exists():
            print(f"Skipping {name}: checkpoint not found at {ckpt_path}")
            continue
        net.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        net.eval()
        if do_deploy and isinstance(net, EquiGraspNano):
            net = copy.deepcopy(net).deploy()

        wins = 0
        lift_heights = []
        for idx, (gt_type, ox, oy, yaw, col) in enumerate(episodes):
            want_story = (name == "equigrasp_nano") and (not storyboard_saved) and (gt_type in (0, 1, 2))
            ok, fz, frames = run_single_pick_and_lift(
                net, device, gt_type, ox, oy, yaw, col, risk_lambda=r_lam, capture_storyboard=want_story
            )
            if ok:
                wins += 1
                if want_story:
                    save_storyboard(frames, ROOT / "assets" / "mujoco_pick_lift_strip.png")
                    storyboard_saved = True
            lift_heights.append(fz)

        rate = 100.0 * wins / len(episodes)
        summary[name] = {
            "label": label,
            "successes": wins,
            "episodes": len(episodes),
            "success_rate_pct": round(rate, 1),
            "mean_lift_height_m": round(float(np.mean(lift_heights)), 4),
        }
        print(f"  {label:26s} | Physical Pick-and-Lift Success: {wins:2d}/{len(episodes)} ({rate:5.1f}%)")

    out_path = ROOT / "assets" / "mujoco_sim_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"episodes": args.episodes, "seed": args.seed, "results": summary}, f, indent=2)
    print(f"Saved MuJoCo physics evaluation results to {out_path}")


if __name__ == "__main__":
    main()
