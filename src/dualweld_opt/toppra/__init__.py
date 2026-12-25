"""12-DOF coupled time-optimal path parameterization (TOPP-RA) for DualWeld-Opt."""

from dualweld_opt.toppra.coupled_toppra import (
    solve_coupled_toppra,
    solve_full_cycle_toppra,
)

__all__ = [
    "solve_coupled_toppra",
    "solve_full_cycle_toppra",
]
