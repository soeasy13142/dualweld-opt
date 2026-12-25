"""DualWeld-Opt: Dual-arm 12-DOF closed-chain laser welding optimization."""

from dualweld_opt.config import DEFAULT_CONFIG_PATH, load_cell_config
from dualweld_opt.models import (
    BasePose,
    BenchmarkMetrics,
    CapsuleSpec,
    CellConfig,
    CollisionReport,
    DualArmState,
    DualTrajectory,
    ProcessSpec,
    RobotSpec,
    SeamCurve,
    SeamSample,
    ToolSpec,
    ToppResult,
)

__version__ = "0.1.0"

__all__ = [
    "BasePose",
    "BenchmarkMetrics",
    "CapsuleSpec",
    "CellConfig",
    "CollisionReport",
    "DEFAULT_CONFIG_PATH",
    "DualArmState",
    "DualTrajectory",
    "ProcessSpec",
    "RobotSpec",
    "SeamCurve",
    "SeamSample",
    "ToolSpec",
    "ToppResult",
    "__version__",
    "load_cell_config",
]
