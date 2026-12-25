from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from dualweld_opt.config import load_cell_config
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


def test_default_cell_config_matches_abb_official_specs():
    cfg = load_cell_config()
    assert isinstance(cfg, CellConfig)
    assert cfg.rob1.name == "IRB_2600_20_165"
    assert cfg.rob1.dh_mm == {
        "d1": 445.0,
        "a1": 150.0,
        "a2": 700.0,
        "a3": 115.0,
        "d4": 795.0,
        "d6": 85.0,
    }
    assert cfg.rob1.joint_lower_deg == (-180.0, -95.0, -180.0, -400.0, -120.0, -400.0)
    assert cfg.rob1.joint_upper_deg == (180.0, 155.0, 75.0, 400.0, 120.0, 400.0)
    assert cfg.rob1.vel_limit_deg_s == (175.0, 175.0, 175.0, 360.0, 360.0, 500.0)
    assert cfg.rob1.acc_limit_deg_s2 == (180.0, 160.0, 180.0, 320.0, 320.0, 400.0)
    assert cfg.rob1.link_radii_mm == (165.0, 130.0, 115.0, 85.0, 70.0, 60.0)

    assert cfg.rob2.name == "IRB_1600_10_145"
    assert cfg.rob2.dh_mm == {
        "d1": 486.5,
        "a1": 150.0,
        "a2": 700.0,
        "a3": 0.0,
        "d4": 600.0,
        "d6": 65.0,
    }
    assert cfg.rob2.joint_lower_deg == (-180.0, -90.0, -245.0, -200.0, -115.0, -165.0)
    assert cfg.rob2.joint_upper_deg == (180.0, 150.0, 65.0, 200.0, 115.0, 165.0)
    assert cfg.rob2.vel_limit_deg_s == (180.0, 180.0, 185.0, 385.0, 400.0, 460.0)
    assert cfg.rob2.acc_limit_deg_s2 == (260.0, 240.0, 260.0, 450.0, 450.0, 520.0)
    assert cfg.rob2.link_radii_mm == (140.0, 110.0, 95.0, 75.0, 60.0, 50.0)

    assert cfg.base1 == BasePose(pos_mm=(0.0, -850.0, 0.0), rz_deg=90.0)
    assert cfg.base2 == BasePose(pos_mm=(0.0, 850.0, 0.0), rz_deg=-90.0)

    assert cfg.gripper.name == "tGripper"
    assert cfg.gripper.mass_kg == 12.0
    assert cfg.gripper.tcp_pos_mm == (0.0, 0.0, 140.0)
    assert cfg.gripper.tcp_quat_wxyz == (1.0, 0.0, 0.0, 0.0)
    assert len(cfg.gripper.collision_capsules) >= 1

    assert cfg.laser_head.name == "tLaserHead"
    assert cfg.laser_head.mass_kg == 4.5
    assert cfg.laser_head.standoff_mm == 140.0
    assert cfg.laser_head.tcp_pos_mm == (120.0, 0.0, 260.0)
    assert len(cfg.laser_head.collision_capsules) >= 2
    nozzle = cfg.laser_head.collision_capsules[-1]
    nozzle_to_tcp = np.linalg.norm(
        np.asarray(cfg.laser_head.tcp_pos_mm) - np.asarray(nozzle.p1_mm)
    )
    assert np.isclose(nozzle_to_tcp, cfg.laser_head.standoff_mm, atol=0.1)

    assert 100.0 <= cfg.process.weld_speed_mm_s <= 140.0
    assert 0.0 < cfg.process.zone_radius_mm <= 0.5
    assert cfg.acc_set_pct == (60, 60)


def test_load_cell_config_explicit_path():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "cell_default.yaml"
    cfg = load_cell_config(cfg_path)
    assert cfg.rob1.name == "IRB_2600_20_165"


def test_robot_spec_rejects_invalid_limits_and_dh_keys():
    valid_kwargs = {
        "name": "IRB_TEST",
        "dh_mm": {
            "d1": 400.0,
            "a1": 100.0,
            "a2": 500.0,
            "a3": 0.0,
            "d4": 500.0,
            "d6": 50.0,
        },
        "joint_lower_deg": (-180.0, -90.0, -180.0, -180.0, -120.0, -180.0),
        "joint_upper_deg": (180.0, 90.0, 90.0, 180.0, 120.0, 180.0),
        "vel_limit_deg_s": (100.0, 100.0, 100.0, 200.0, 200.0, 300.0),
        "acc_limit_deg_s2": (150.0, 150.0, 150.0, 250.0, 250.0, 350.0),
        "link_radii_mm": (100.0, 90.0, 80.0, 60.0, 50.0, 40.0),
    }

    with pytest.raises(ValidationError, match="joint_lower_deg"):
        RobotSpec(**{**valid_kwargs, "joint_lower_deg": (180.0, -90.0, -180.0, -180.0, -120.0, -180.0)})

    with pytest.raises(ValidationError, match="dh_mm"):
        RobotSpec(**{**valid_kwargs, "dh_mm": {"d1": 400.0, "a1": 100.0}})

    with pytest.raises(ValidationError, match="vel_limit_deg_s"):
        RobotSpec(**{**valid_kwargs, "vel_limit_deg_s": (0.0, 100.0, 100.0, 200.0, 200.0, 300.0)})

    with pytest.raises(ValidationError, match="acc_limit_deg_s2"):
        RobotSpec(**{**valid_kwargs, "acc_limit_deg_s2": (-10.0, 150.0, 150.0, 250.0, 250.0, 350.0)})

    with pytest.raises(ValidationError, match="link_radii_mm"):
        RobotSpec(**{**valid_kwargs, "link_radii_mm": (100.0, 90.0, 0.0, 60.0, 50.0, 40.0)})

    with pytest.raises(ValidationError, match="joint_sign_override"):
        RobotSpec(**{**valid_kwargs, "joint_sign_override": (1, 1, 2, 1, 1, 1)})


def test_tool_spec_validates_quaternion_and_mass():
    with pytest.raises(ValidationError, match="quaternion"):
        ToolSpec(
            name="bad_quat",
            tcp_pos_mm=(0.0, 0.0, 100.0),
            tcp_quat_wxyz=(1.0, 0.5, 0.0, 0.0),
            mass_kg=2.0,
            cog_mm=(0.0, 0.0, 50.0),
        )

    with pytest.raises(ValidationError, match="mass_kg"):
        ToolSpec(
            name="zero_mass",
            tcp_pos_mm=(0.0, 0.0, 100.0),
            tcp_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            mass_kg=0.0,
            cog_mm=(0.0, 0.0, 50.0),
        )

    with pytest.raises(ValidationError, match="radius_mm"):
        CapsuleSpec(p0_mm=(0.0, 0.0, 0.0), p1_mm=(0.0, 0.0, 50.0), radius_mm=0.0, name="bad")


def test_process_spec_and_acc_set_guards():
    with pytest.raises(ValidationError, match="zone_radius_mm"):
        ProcessSpec(zone_radius_mm=0.6)

    with pytest.raises(ValidationError, match="zone_radius_mm"):
        ProcessSpec(zone_radius_mm=0.0)

    cfg = load_cell_config()
    with pytest.raises(ValidationError, match="acc_set_pct"):
        CellConfig(**{**cfg.model_dump(), "acc_set_pct": (0, 60)})


def test_shared_numpy_contract_models_instantiate():
    sample = SeamSample(
        s_mm=0.0,
        s_norm=0.0,
        pos_mm=np.zeros(3),
        tangent=np.array([1.0, 0.0, 0.0]),
        binormal=np.array([0.0, 1.0, 0.0]),
        pool_normal=np.array([0.0, 0.0, 1.0]),
        dihedral_rad=np.pi / 2,
        curvature_inv_mm=0.01,
    )
    curve = SeamCurve(
        seam_id="seam_0",
        closed=False,
        total_length_mm=100.0,
        samples=[sample],
        points_mm=np.zeros((1, 3)),
        tangents=np.array([[1.0, 0.0, 0.0]]),
        binormals=np.array([[0.0, 1.0, 0.0]]),
        pool_normals=np.array([[0.0, 0.0, 1.0]]),
        dihedrals_rad=np.array([np.pi / 2]),
        curvatures_inv_mm=np.array([0.01]),
    )
    report = CollisionReport(
        is_collision=False,
        min_clearance_mm=25.0,
        pair_name="rob1_link3:rob2_link4",
        closest_pts_world=(np.zeros(3), np.array([25.0, 0.0, 0.0])),
        per_class_clearance_mm={"arm_arm": 25.0, "torch_part": 40.0, "arm2_part": 50.0, "env": 100.0},
    )
    state = DualArmState(q1_rad=np.zeros(6), q2_rad=np.zeros(6), conf1=(0, 0, 0, 0), conf2=(0, 0, 0, 0))
    traj = DualTrajectory(
        segment_type="weld",
        seam_id=curve.seam_id,
        s_grid=np.array([0.0, 1.0]),
        q_traj_rad=np.zeros((2, 12)),
    )
    topp = ToppResult(
        segment_type="weld",
        seam_id=curve.seam_id,
        s_grid=np.array([0.0, 1.0]),
        t_grid=np.array([0.0, 1.0]),
        s_dot=np.array([0.0, 0.0]),
        s_ddot=np.array([0.0, 0.0]),
        q_vel_rad_s=np.zeros((2, 12)),
        q_acc_rad_s2=np.zeros((2, 12)),
        rel_tcp_speed_mm_s=np.array([0.0, 0.0]),
        bottleneck_labels=["Laser_ConstSpeed", "Laser_ConstSpeed"],
        const_speed_retention_pct=95.0,
        total_time_s=1.0,
        target_weld_speed_mm_s=120.0,
    )
    metrics = BenchmarkMetrics(
        case_id="case2_oblique_saddle45",
        method="ours",
        feasible=True,
        collision_free=True,
        min_clearance_mm=20.0,
        max_gravity_dev_deg=2.0,
        rms_gravity_dev_deg=0.5,
        max_pos_err_mm=0.01,
        max_ori_err_deg=0.01,
        min_sigma=0.25,
        min_abs_q5_deg=15.0,
        rms_acc_rad_s2=1.0,
        rms_jerk_rad_s3=2.0,
        const_speed_retention_pct=88.0,
        total_time_s=4.2,
        solve_time_s=3.5,
    )
    assert curve.seam_id == "seam_0"
    assert not report.is_collision
    assert state.q1_rad.shape == (6,)
    assert traj.segment_type == "weld"
    assert topp.total_time_s == 1.0
    assert metrics.vc_time_s is None
