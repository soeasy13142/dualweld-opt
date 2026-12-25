"""4-class 3D multi-body collision detection and continuous sweep clearance engine."""

from dualweld_opt.collision.primitives import (
    Capsule,
    TriangleMeshCache,
    capsule_capsule_distance_batch,
    capsule_mesh_distance,
)
from dualweld_opt.collision.scene import DualArmCollisionChecker

__all__ = [
    "Capsule",
    "DualArmCollisionChecker",
    "TriangleMeshCache",
    "capsule_capsule_distance_batch",
    "capsule_mesh_distance",
]
