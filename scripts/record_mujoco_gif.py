"""Record a real-time 3D MuJoCo cluttered pick-and-lift demo GIF using deployed EquiGrasp-Nano."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import math
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from equigrasp_nano.metrics import GraspRect, decode_top_grasp
from equigrasp_nano.models import EquiGraspNano, build_model
from scripts.sim_clutter_eval import (
    build_cluttered_scene_xml,
    generate_clutter_episodes,
    inject_realsense_degradation,
    render_overhead_rgbd,
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_overhead_panel(rgbd: np.ndarray, pred: GraspRect, size: int = 300) -> Image.Image:
    rgb = np.clip(np.transpose(rgbd[:3], (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(im)

    scale = size / 128.0
    pts = pred.corners() * scale
    p = [(float(x), float(y)) for x, y in pts]

    # Parallel jaw plates (solid thick green) and opening edges (thin green)
    draw.line([p[0], p[1]], fill=(0, 255, 136), width=2)
    draw.line([p[2], p[3]], fill=(0, 255, 136), width=2)
    draw.line([p[1], p[2]], fill=(0, 255, 136), width=4)
    draw.line([p[3], p[0]], fill=(0, 255, 136), width=4)
    cx, cy = pred.cx * scale, pred.cy * scale
    draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill=(0, 255, 136))

    # Corner label
    f_tag = _load_font(12, bold=True)
    tag = f"RGB-D Input | Q={pred.score:.2f} | {math.degrees(pred.angle):+.0f} deg"
    tb = draw.textbbox((0, 0), tag, font=f_tag)
    tw = (tb[2] - tb[0]) + 14
    draw.rounded_rectangle((8, size - 28, 8 + tw, size - 6), radius=5, fill=(13, 17, 23))
    draw.text((15, size - 24), tag, font=f_tag, fill=(230, 237, 243))
    return im


def compose_frame(
    left_im: Image.Image,
    right_arr: np.ndarray,
    ep_idx: int,
    total_eps: int,
    stage_text: str,
    stage_color: tuple[int, int, int],
) -> Image.Image:
    size = left_im.size[0]
    pad = 12
    header_h = 38
    W = size * 2 + pad * 3
    H = header_h + size + pad

    canvas = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(14, bold=True)
    f_sub = _load_font(13, bold=False)

    # Header bar
    draw.ellipse((pad, 14, pad + 8, 22), fill=stage_color)
    draw.text((pad + 16, 11), f"EquiGrasp-Nano (Deploy)  |  Cluttered Ep {ep_idx}/{total_eps}", font=f_hdr, fill=(230, 237, 243))

    sb = draw.textbbox((0, 0), stage_text, font=f_hdr)
    sw = sb[2] - sb[0]
    draw.text((W - pad - sw, 11), stage_text, font=f_hdr, fill=stage_color)

    # Left & right panels
    right_im = Image.fromarray(right_arr, mode="RGB").resize((size, size), Image.Resampling.BILINEAR)
    rdraw = ImageDraw.Draw(right_im)
    rtag = "MuJoCo 3.2.7 Physics"
    rb = rdraw.textbbox((0, 0), rtag, font=f_sub)
    rw = (rb[2] - rb[0]) + 14
    rdraw.rounded_rectangle((8, size - 28, 8 + rw, size - 6), radius=5, fill=(13, 17, 23))
    rdraw.text((15, size - 24), rtag, font=f_sub, fill=(230, 237, 243))

    canvas.paste(left_im, (pad, header_h))
    canvas.paste(right_im, (pad * 2 + size, header_h))

    # Subtle 1px frames
    draw.rectangle((pad, header_h, pad + size - 1, header_h + size - 1), outline=(48, 54, 61), width=1)
    draw.rectangle((pad * 2 + size, header_h, pad * 2 + size * 2 - 1, header_h + size - 1), outline=(48, 54, 61), width=1)
    return canvas


def record_episode_frames(
    net: torch.nn.Module,
    device: torch.device,
    objects: list,
    noise_seed: int,
    ep_idx: int,
    total_eps: int,
    panel_size: int = 300,
    stride: int = 18,
) -> tuple[bool, List[Image.Image]]:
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
        risk_lambda=0.0,
    )

    wx = (pred.cx / 128.0 - 0.5) * world_span_m
    wy = (0.5 - pred.cy / 128.0) * world_span_m
    wyaw = -pred.angle
    half_open = float(np.clip((pred.width / 128.0) * world_span_m * 0.5 + 0.008, 0.018, 0.046))
    tx, ty = wx - 0.35, wy - 0.35

    left_panel = draw_overhead_panel(rgbd, pred, size=panel_size)
    renderer = mujoco.Renderer(mj_model, height=panel_size, width=panel_size)
    frames: List[Image.Image] = []

    def snap(stage_text: str, color: tuple[int, int, int], repeat: int = 1) -> None:
        renderer.update_scene(mj_data, camera="side_cam")
        side = renderer.render().copy()
        frame = compose_frame(left_panel, side, ep_idx, total_eps, stage_text, color)
        for _ in range(repeat):
            frames.append(frame)

    def run_phase(ctrl: List[float], steps: int, stage_text: str, color: tuple[int, int, int]) -> None:
        mj_data.ctrl[:] = ctrl
        for s in range(steps):
            mujoco.mj_step(mj_model, mj_data)
            if s % stride == 0 or s == steps - 1:
                snap(stage_text, color)

    # Brief pause on initial scene + prediction
    snap("1/4 RGB-D Predict", (56, 189, 248), repeat=5)

    run_phase([tx, ty, -0.20, wyaw, half_open, half_open], 180, "2/4 Pre-Grasp Align", (56, 189, 248))
    run_phase([tx, ty, -0.331, wyaw, half_open, half_open], 180, "3/4 Descend & Close", (250, 204, 21))
    run_phase([tx, ty, -0.331, wyaw, 0.0, 0.0], 144, "3/4 Descend & Close", (250, 204, 21))
    run_phase([tx, ty, -0.13, wyaw, 0.0, 0.0], 252, "4/4 Lift & Hold", (74, 222, 128))

    max_z = max(
        float(mj_data.xpos[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{i}"), 2])
        for i in range(len(objects))
    )
    ok = max_z > 0.11
    snap("4/4 Lift Success" if ok else "4/4 Lift Failed", (74, 222, 128) if ok else (248, 113, 113), repeat=8)
    renderer.close()
    return ok, frames


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = ROOT / "assets" / "checkpoints" / "equigrasp_nano.pt"
    net = build_model("equigrasp_nano", in_channels=4).to(device)
    net.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    net.eval()
    assert isinstance(net, EquiGraspNano)
    net.deploy()

    episodes = generate_clutter_episodes(12, seed=2026)
    all_frames: List[Image.Image] = []
    recorded = 0
    target_eps = 2

    for ep_i, (objs, nseed) in enumerate(episodes):
        ok, ep_frames = record_episode_frames(
            net, device, objs, nseed, ep_idx=recorded + 1, total_eps=target_eps, panel_size=260, stride=24
        )
        if ok:
            all_frames.extend(ep_frames)
            recorded += 1
            print(f"Recorded episode {ep_i} ({len(objs)} objects, {len(ep_frames)} frames)")
            if recorded >= target_eps:
                break

    out_path = ROOT / "assets" / "figures" / "mujoco_demo.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Build a shared 128-color palette from representative frames so GIF delta compression works cleanly
    sample_strip = Image.new("RGB", (all_frames[0].width * 2, all_frames[0].height))
    sample_strip.paste(all_frames[len(all_frames) // 4], (0, 0))
    sample_strip.paste(all_frames[(3 * len(all_frames)) // 4], (all_frames[0].width, 0))
    shared_pal = sample_strip.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    pal_frames = [f.quantize(palette=shared_pal, dither=Image.Dither.NONE) for f in all_frames]
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=85,
        loop=0,
        optimize=True,
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved {out_path} ({len(pal_frames)} frames, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
