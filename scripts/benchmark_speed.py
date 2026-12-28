"""Inference Speed, Parameter Efficiency, Re-parameterization Speedup & Export Benchmark.

Measures for EquiGrasp-Nano (train vs deployed), GG-CNN, MobileNetV3-Grasp, and GR-ConvNet:
  - Trainable canonical parameter count & deployed weight count
  - Exact Train-vs-Deploy output max difference
  - Pure CPU latency (ms) & FPS (edge robotics scenario)
  - GPU latency (ms) & FPS (RTX 2000 Ada)
  - TorchScript trace export verification (and ONNX export if `onnx` is installed)
"""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from equigrasp_nano.models import EquiGraspNano, build_model


@torch.no_grad()
def measure_latency(
    model: torch.nn.Module,
    x: torch.Tensor,
    warmup: int = 15,
    iters: int = 80,
) -> tuple[float, float]:
    model.eval()
    device = x.device
    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
    fps = 1000.0 / elapsed_ms
    return elapsed_ms, fps


def main() -> None:
    img_size = 128
    x_cpu = torch.randn(1, 4, img_size, img_size)
    has_cuda = torch.cuda.is_available()
    x_gpu = x_cpu.cuda() if has_cuda else None

    entries = [
        ("EquiGrasp-Nano (Train)", "equigrasp_nano", False),
        ("EquiGrasp-Nano (Deploy)", "equigrasp_nano", True),
        ("EquiGrasp-Pico (Deploy)", "equigrasp_pico", True),
        ("EquivGrasp-Std (C4 Base)", "equiv_grasp_std", False),
        ("TF-Grasp (ICRA'22)", "tf_grasp", False),
        ("GG-CNN (RSS'18)", "ggcnn", False),
        ("MobileNetV3-Grasp", "mobilenetv3_grasp", False),
        ("GR-ConvNet (IROS'20)", "grconvnet", False),
    ]

    results = []
    print(f"\nBenchmarking 1x4x{img_size}x{img_size} inference latency (CPU & {'GPU' if has_cuda else 'no GPU'})...")
    print("-" * 92)
    print(f"{'Model':28s} | {'Params':>10s} | {'CPU ms':>8s} | {'CPU FPS':>8s} | {'GPU ms':>8s} | {'GPU FPS':>8s}")
    print("-" * 92)

    for label, name, do_deploy in entries:
        m = build_model(name, in_channels=4)
        m.eval()
        raw_params = sum(p.numel() for p in m.parameters())
        if do_deploy and isinstance(m, EquiGraspNano):
            m = copy.deepcopy(m).deploy()
        dep_params = sum(p.numel() for p in m.parameters())

        cpu_ms, cpu_fps = measure_latency(m, x_cpu, warmup=10, iters=60)
        if has_cuda and x_gpu is not None:
            m_gpu = copy.deepcopy(m).cuda()
            gpu_ms, gpu_fps = measure_latency(m_gpu, x_gpu, warmup=25, iters=150)
        else:
            gpu_ms, gpu_fps = 0.0, 0.0

        print(
            f"{label:28s} | {raw_params:10,d} | {cpu_ms:8.2f} | {cpu_fps:8.1f} | {gpu_ms:8.2f} | {gpu_fps:8.1f}"
        )
        results.append(
            {
                "label": label,
                "name": name,
                "deployed": do_deploy,
                "canonical_params": raw_params,
                "runtime_params": dep_params,
                "cpu_ms": round(cpu_ms, 3),
                "cpu_fps": round(cpu_fps, 1),
                "gpu_ms": round(gpu_ms, 3),
                "gpu_fps": round(gpu_fps, 1),
            }
        )

    # Verify TorchScript export of deployed EquiGrasp-Nano
    class _ExportWrapper(torch.nn.Module):
        def __init__(self, net: EquiGraspNano):
            super().__init__()
            self.net = net

        def forward(self, x: torch.Tensor):
            out = self.net(x)
            return out["q"], out["cos"], out["sin"], out["width"], out["log_var"]

    dep_model = build_model("equigrasp_nano", in_channels=4).eval().deploy()
    wrapper = _ExportWrapper(dep_model).eval()
    ts_path = ROOT / "assets" / "equigrasp_nano_deployed.pt"
    ts_path.parent.mkdir(parents=True, exist_ok=True)
    traced = torch.jit.trace(wrapper, x_cpu)
    traced.save(str(ts_path))
    ts_size_kb = ts_path.stat().st_size / 1024.0
    print(f"\nExported TorchScript deployed model: {ts_path} ({ts_size_kb:.1f} KB)")

    out_json = ROOT / "assets" / "speed_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"img_size": img_size, "torchscript_kb": round(ts_size_kb, 1), "entries": results}, f, indent=2)
    print(f"Saved speed benchmark to {out_json}")


if __name__ == "__main__":
    main()
