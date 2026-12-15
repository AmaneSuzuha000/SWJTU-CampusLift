"""Plant Simulation 13 离线静态校验、架构完备性与跨仿真器验证 8 用例单元测试（无 COM 依赖）。"""
from __future__ import annotations

from pathlib import Path

from elevator_sim.kinematics import ElevatorConfig
from elevator_sim.simulator import DormElevatorSimulator
from plant_simulation.build_campus_lift import DET_WAIT_TOL_S, deterministic_cases
from plant_simulation.simtalk_library import (
    ROOT_FRAME,
    SUBFRAMES,
    build_all_methods,
    build_architecture_simtalk,
    export_simtalk_files,
    validate_simtalk_syntax_offline,
)
from policies.baselines import ETAPolicy


def test_simtalk_library_offline_syntax_and_exports(tmp_path: Path):
    methods = build_all_methods(ROOT_FRAME)
    assert len(methods) == 9
    assert validate_simtalk_syntax_offline(methods) == []

    arch = build_architecture_simtalk(ROOT_FRAME, n_floors=12)
    for sf in SUBFRAMES:
        assert f'sf.Name := "{sf}"' in arch
    for car in ("CLCar0_Wing", "CLCar1_Mid", "CLCar2_Mid"):
        assert car in arch
    for fl in range(1, 13):
        assert f"FloorQ_{fl}" in arch
    assert "WaitChart" in arch
    assert "KPI_MeanWait" in arch
    assert "createCuboid(makeArray(" in arch

    exported = export_simtalk_files(tmp_path, ROOT_FRAME)
    assert len(exported) == 10
    for p in exported:
        txt = p.read_text(encoding="utf-8")
        assert len(txt) > 50
        assert "????" not in txt


def test_eight_deterministic_cases_in_python_des():
    cases = deterministic_cases()
    assert len(cases) == 8
    assert DET_WAIT_TOL_S == 1e-3
    sim = DormElevatorSimulator(cfg=ElevatorConfig(capacity=9))
    for c in cases:
        m = sim.run(
            c["trips"],
            ETAPolicy(use_load=False),
            tier="I0",
            horizon_s=float(c["horizon_s"]),
            cutoff_policy=str(c["cutoff_policy"]),
        )
        assert m["conservation_ok"] is True
        assert m["queue_integral_abs_err_s"] < 1e-6
        if c["cutoff_policy"] == "drain":
            assert m["completion_rate"] == 1.0
        else:
            # Case 8: 20s 截断必须有未完成乘客且守恒
            assert m["n_completed"] < m["n_arrived"]
            assert m["n_arrived"] == m["n_completed"] + m["n_onboard_at_end"] + m["n_waiting_at_end"]
