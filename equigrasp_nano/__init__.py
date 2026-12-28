"""EquiGrasp-Nano: Exact C4-Equivariant, Geometry-Aware, Uncertainty-Calibrated
Ultra-Lightweight Robotic Grasp Detection Network.
"""

from equigrasp_nano.models.equigrasp_nano import EquiGraspNano, build_equigrasp_nano

__version__ = "0.1.0"
__all__ = ["EquiGraspNano", "build_equigrasp_nano", "__version__"]
