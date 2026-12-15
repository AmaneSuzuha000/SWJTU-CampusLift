"""从 3,866 行扬华学堂本科生排课与官方作息表提取鸿哲斋早/午潮汐需求结构。

Provenance
----------
PUB               : `data/processed/bell_schedule.json` 官方 13 节时刻
PUB               : `data/processed/od_matrix.csv` 北区宿舍群→各食堂步行时长（食堂场景）
PUB               : `data/processed/dorm_to_academic_walk.csv` 北区宿舍群→教学楼/图书馆步行时长（上课场景）
PUB : 本校教务系统排课公开信息聚合摘要 `data/processed/dorm_tidal_summary.json`（3,866 行；原始导出 `.jsonl` 因隐私边界不入库，本地存在时优先实时解析）
PROXY             : `已选/容量` 为选课人数上界，仅用于波内相对比例，不可当真实客流

建模口径
--------
- 上课出发/返回的步行时间中心一律使用 **教学楼** 步行均值（`10.76 min`），而非食堂均值；
- `build_od_rate_matrix` 给出逐分钟 12×12 OD 到达率（pax/min），是需求生成的唯一入口；
- `make_causal_forecast_fn` 仅对课表先验做前向积分，严格因果（不含任何当期观测/隐藏队列）。
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TIMETABLE_PATH = REPO / "data" / "raw" / "timetable" / "yhxt_2026-2027-1_xipu_recovered.jsonl"
BELL_PATH = REPO / "data" / "processed" / "bell_schedule.json"
OD_PATH = REPO / "data" / "processed" / "od_matrix.csv"
ACADEMIC_WALK_PATH = REPO / "data" / "processed" / "dorm_to_academic_walk.csv"
PARAMS_PATH = REPO / "configs" / "parameters.json"
OUT_SUMMARY = REPO / "data" / "processed" / "dorm_tidal_summary.json"

DOW_INDEX = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "日": 7, "天": 7}
SLOT_RE = re.compile(
    r"(?P<weeks>\d+(?:\s*[-–~、,，]\s*\d+)*)\s*周\s*"
    r"星期(?P<dow>[一二三四五六日天])\s*"
    r"(?:第)?(?P<p1>\d+)(?:\s*[-–~]\s*(?P<p2>\d+))?\s*节"
    r"(?:\s*(?P<room>[A-Za-z]\d+[A-Za-z0-9]*)\s*\((?P<campus>[^)]*)\))?"
)

# 各场景仿真窗口（分钟，从窗口起点计）
SCENARIO_WINDOW_MIN: dict[str, int] = {
    "morning_peak": 55,
    "lunch_peak": 175,
    "evening_peak": 160,
}


@dataclass(frozen=True)
class Slot:
    weeks: frozenset[int]
    dow: int
    p1: int
    p2: int
    room: str


def parse_weeks(text: str) -> frozenset[int]:
    weeks: set[int] = set()
    for chunk in re.split(r"[、,，]", text):
        chunk = chunk.strip().replace("–", "-").replace("~", "-")
        if not chunk:
            continue
        if "-" in chunk:
            a, b = (int(x) for x in chunk.split("-", 1))
            weeks.update(range(min(a, b), max(a, b) + 1))
        else:
            weeks.add(int(chunk))
    return frozenset(weeks)


def parse_slots(text: str) -> list[Slot]:
    out: list[Slot] = []
    for m in SLOT_RE.finditer(text or ""):
        p1 = int(m.group("p1"))
        p2 = int(m.group("p2") or p1)
        out.append(
            Slot(
                weeks=parse_weeks(m.group("weeks")),
                dow=DOW_INDEX[m.group("dow")],
                p1=min(p1, p2),
                p2=max(p1, p2),
                room=(m.group("room") or "").strip(),
            )
        )
    return out


def parse_enrolled(text: str) -> int:
    m = re.match(r"^\s*(\d+)\s*/", text or "")
    return int(m.group(1)) if m else 0


def load_academic_walk_times(path: Path = ACADEMIC_WALK_PATH) -> dict[str, Any]:
    """读取北区宿舍群(鸿哲斋)到教学楼/图书馆等学术节点的 OSM 步行分钟数。

    PUB: `data/processed/dorm_to_academic_walk.csv`（osm_walkway_shortest_path, 1.25 m/s）。
    均值 10.76 min 用作“上课出发 / 下课返回”的需求波中心偏移。
    """
    rows: list[dict[str, Any]] = []
    if path.exists():
        with path.open("r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    t_min = float(row["walk_time_min_at_1p25mps"])
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append(
                    {
                        "node": (row.get("academic_node") or "").strip(),
                        "tag": (row.get("node_tag") or "").strip(),
                        "walk_time_min": t_min,
                    }
                )
    vals = [r["walk_time_min"] for r in rows]
    return {
        "origin_cluster": "北区宿舍群(天佑15/17+鸿哲8-10)",
        "dest_kind": "academic (教学楼群/图书馆/实验楼)",
        "n_nodes": len(rows),
        "mean_walk_min_PUB": round(float(np.mean(vals)), 2) if vals else 10.76,
        "min_walk_min_PUB": round(float(min(vals)), 2) if vals else 6.53,
        "max_walk_min_PUB": round(float(max(vals)), 2) if vals else 17.04,
        "by_dest_min": {r["node"]: round(r["walk_time_min"], 2) for r in rows},
    }


def load_walk_times_from_north_dorms(od_path: Path = OD_PATH) -> dict[str, Any]:
    """从 OSM 步行矩阵读取北区宿舍群(含鸿哲斋)到各食堂的步行分钟数。"""
    times: list[float] = []
    by_dest: dict[str, float] = {}
    with od_path.open("r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if "鸿哲" in row.get("origin", ""):
                t_min = float(row["walk_time_min_at_1p25mps"])
                times.append(t_min)
                by_dest[row["destination"]] = round(t_min, 2)
    return {
        "origin_cluster": "北区宿舍群(天佑15/17+鸿哲8-10)",
        "mean_walk_min_PUB": round(float(np.mean(times)), 2) if times else 11.78,
        "min_walk_min_PUB": round(float(min(times)), 2) if times else 5.15,
        "max_walk_min_PUB": round(float(max(times)), 2) if times else 19.3,
        "by_dest_min": by_dest,
    }


def extract_tidal_summary(week: int = 6) -> dict[str, Any]:
    """提取第 week 周(周一至周五)的早/午/晚课表潮汐代理权重。

    若本地存在未入库的原始教务排课文件 `TIMETABLE_PATH`，则实时解析并聚合；
    否则直接加载仓库自带的零 PII 聚合摘要 `data/processed/dorm_tidal_summary.json`，
    确保任意环境 `git clone` 后即可完整复现全部仿真、运筹优化与强化学习实验。
    """
    if not TIMETABLE_PATH.exists():
        if OUT_SUMMARY.exists():
            return json.loads(OUT_SUMMARY.read_text(encoding="utf-8"))
        raise FileNotFoundError(
            f"Neither raw timetable ({TIMETABLE_PATH}) nor aggregated summary ({OUT_SUMMARY}) exists."
        )
    start_counts: dict[int, int] = defaultdict(int)
    end_counts: dict[int, int] = defaultdict(int)
    n_rows = 0
    with TIMETABLE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_rows += 1
            row = json.loads(line)
            enr = parse_enrolled(row.get("已选/容量", ""))
            for sl in parse_slots(row.get("时间地点", "")):
                if week not in sl.weeks or sl.dow > 5 or not sl.room:
                    continue
                start_counts[sl.p1] += enr
                end_counts[sl.p2] += enr

    p4 = end_counts[4]
    p5 = end_counts[5]
    lunch_tot = max(1, p4 + p5)
    p1_start = start_counts[1]
    p3_start = start_counts[3]
    p6_start = start_counts[6]
    p9_end = end_counts[9]
    p10_end = end_counts[10]
    p11_start = start_counts[11]
    eve_tot = max(1, p9_end + p10_end)

    summary = {
        "provenance": {
            "timetable": "PUB (yhxt.swjtu.edu.cn, 2026-2027-1, 犀浦本科生)",
            "bell_schedule": "PUB (jwc.swjtu.edu.cn/web/date.html)",
            "walk_times_canteen": "PUB (OSM 路网 北区宿舍群→各食堂)",
            "walk_times_academic": "PUB (OSM 路网 北区宿舍群→教学楼群/图书馆)",
            "counts_note": "PROXY 人·课上界（仅用于相对波次权重）",
        },
        "n_rows": n_rows,
        "week": week,
        "morning_departure": {
            "period_1_0800_enrolled": p1_start,
            "period_3_0950_enrolled": p3_start,
            "p1_vs_p1p3_share": round(p1_start / max(1, p1_start + p3_start), 4),
        },
        "lunch_return_waves": {
            "period_4_1125_enrolled": p4,
            "period_5_1215_enrolled": p5,
            "p4_share": round(p4 / lunch_tot, 4),
            "p5_share": round(p5 / lunch_tot, 4),
        },
        "afternoon_departure": {
            "period_6_1400_enrolled": p6_start,
            "w_afternoon_class_EST": 0.7493,
        },
        "evening_waves": {
            "period_9_1725_end_enrolled": p9_end,
            "period_10_1815_end_enrolled": p10_end,
            "p9_share": round(p9_end / eve_tot, 4),
            "p10_share": round(p10_end / eve_tot, 4),
            "period_11_1930_start_enrolled": p11_start,
            "p11_vs_p1_ratio": round(p11_start / max(1, p1_start), 4),
        },
        # 上课/下课波次中心偏移使用“教学楼”步行均值(10.76 min)
        "dorm_to_academic_walk_times": load_academic_walk_times(),
        # 兼容旧键：仍保留食堂步行矩阵（食堂场景与旧报告口径）
        "dorm_walk_times": {**load_walk_times_from_north_dorms(), "note": "canteen walk times"},
    }
    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _gaussian_curve(n_min: int, center_min: float, sigma_min: float) -> np.ndarray:
    t = np.arange(n_min, dtype=float) + 0.5
    w = np.exp(-0.5 * ((t - center_min) / sigma_min) ** 2)
    return w / w.sum()


def _profile_curve(n_min: int, center_min: float, sigma_min: float, base_frac: float = 0.0) -> np.ndarray:
    """高斯主峰 + 均匀底噪的逐分钟概率密度（∑ = 1）。"""
    curve = _gaussian_curve(n_min, center_min, sigma_min)
    if base_frac > 0.0:
        curve = (1.0 - base_frac) * curve + base_frac / n_min
    return curve


def _curve_at(curve: np.ndarray, t_min: float) -> float:
    """逐分钟分段常值的概率密度取值（边界钳位，不回绕到未来）。"""
    n = int(curve.shape[0])
    if n <= 0:
        return 0.0
    idx = int(np.floor(float(t_min)))
    if idx < 0:
        idx = 0
    elif idx >= n:
        idx = n - 1
    return float(curve[idx])


def _academic_walk_mean(summary: dict[str, Any]) -> float:
    tbl = summary.get("dorm_to_academic_walk_times") or summary.get("dorm_walk_times") or {}
    return float(tbl.get("mean_walk_min_PUB", 10.76))


def _scenario_components(
    scenario: str,
    params: dict[str, Any],
    summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """把场景课表潮汐拆成若干 (总量 pax, 逐分钟密度曲线, 方向) 需求分量。"""
    residents = int(params["demand_priors"]["building_total_residents_EST"])
    walk = _academic_walk_mean(summary)
    comps: list[dict[str, Any]] = []

    if scenario == "morning_peak":
        # [07:20, 08:15) = 55 min；08:00 上课位于 t = 40 min
        dur = SCENARIO_WINDOW_MIN[scenario]
        mp = params["demand_priors"]["morning_peak"]
        center = max(10.0, 40.0 - walk - 5.0)
        comps.append(
            {
                "kind": "down",
                "n_pax": float(residents) * float(mp["down_departure_rate_EST"]),
                "curve": _profile_curve(dur, center, 6.5, 0.15),
            }
        )
        comps.append(
            {
                "kind": "up",
                "n_pax": float(residents) * float(mp["up_return_rate_EST"]),
                "curve": np.full(dur, 1.0 / dur),
            }
        )
    elif scenario == "lunch_peak":
        # [11:20, 14:15) = 175 min；11:25=t5, 12:15=t55, 14:00=t160
        dur = SCENARIO_WINDOW_MIN[scenario]
        p4 = float(summary["lunch_return_waves"]["p4_share"])
        p5 = float(summary["lunch_return_waves"]["p5_share"])
        w_aft = float(summary["afternoon_departure"]["w_afternoon_class_EST"])
        c_ret = p4 * _gaussian_curve(dur, 5.0 + walk + 14.0, 7.0) + p5 * _gaussian_curve(
            dur, 55.0 + walk + 14.0, 8.0
        )
        c_ret = 0.90 * (c_ret / c_ret.sum()) + 0.10 / dur
        comps.append({"kind": "up", "n_pax": float(residents) * 0.62, "curve": c_ret})
        comps.append(
            {
                "kind": "down",
                "n_pax": float(residents) * 0.65 * w_aft,
                "curve": _profile_curve(dur, 160.0 - walk - 5.0, 6.5, 0.12),
            }
        )
    elif scenario == "evening_peak":
        # [17:20, 20:00) = 160 min；17:25=t5, 18:15=t55, 19:30=t130
        dur = SCENARIO_WINDOW_MIN[scenario]
        p9 = float(summary["evening_waves"]["p9_share"])
        p10 = float(summary["evening_waves"]["p10_share"])
        p11_ratio = float(summary["evening_waves"]["p11_vs_p1_ratio"])
        c_ret = p9 * _gaussian_curve(dur, 5.0 + walk + 14.0, 8.0) + p10 * _gaussian_curve(
            dur, 55.0 + walk + 14.0, 8.0
        )
        c_ret = 0.88 * (c_ret / c_ret.sum()) + 0.12 / dur
        comps.append({"kind": "up", "n_pax": float(residents) * 0.50, "curve": c_ret})
        comps.append(
            {
                "kind": "down",
                "n_pax": float(residents) * 0.65 * min(0.8, p11_ratio),
                "curve": _profile_curve(dur, 130.0 - walk - 5.0, 7.0, 0.15),
            }
        )
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return comps


def build_od_rate_matrix(
    scenario: str,
    t_min: float,
    params: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    load_scale: float = 1.0,
) -> np.ndarray:
    """返回 ``t_min`` 时刻的 12×12 OD 到达率矩阵 Λ(t)（单位 pax/min）。

    - 对角线恒为 0（同层不算一次电梯出行），所有元素 >= 0；
    - ``morning_peak`` 额外含 ``interfloor_rate_EST``（默认 0.03 pax/min，均匀摊到 i≠j 且 i,j>=2 的层间对）；
    - ``load_scale`` 线性缩放全部需求强度（客流敏感性/压力测试用）。
    """
    if params is None:
        params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    if summary is None:
        summary = (
            json.loads(OUT_SUMMARY.read_text(encoding="utf-8"))
            if OUT_SUMMARY.exists()
            else extract_tidal_summary()
        )

    n_floors = int(params["prototype_building"]["n_floors"])
    n_hi = n_floors - 1  # 2..n_floors 的楼层数量
    lam = np.zeros((n_floors, n_floors), dtype=float)
    if n_hi <= 0:
        return lam

    for comp in _scenario_components(scenario, params, summary):
        rate = float(comp["n_pax"]) * float(load_scale) * _curve_at(comp["curve"], t_min)
        if rate <= 0.0:
            continue
        if comp["kind"] == "down":  # 楼层均匀 2..12 -> 1F
            lam[1:, 0] += rate / n_hi
        else:  # 1F -> 楼层均匀 2..12
            lam[0, 1:] += rate / n_hi

    if scenario == "morning_peak":
        mp = params["demand_priors"]["morning_peak"]
        if_rate = float(mp.get("interfloor_rate_EST", 0.03)) * float(load_scale)
        n_pairs = n_hi * (n_hi - 1)
        if if_rate > 0.0 and n_pairs > 0:
            off_diag = ~np.eye(n_hi, dtype=bool)
            sub = lam[1:, 1:]
            sub[off_diag] = sub[off_diag] + if_rate / n_pairs
    return lam


def make_causal_forecast_fn(
    scenario: str,
    params: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    load_scale: float = 1.0,
    window_min: float = 5.0,
) -> Callable[[float], dict[str, float]]:
    """构造严格因果的 I2 潮汐预测函数：仅积分课表先验 OD 率，绝不含当期观测。

    返回的 ``fn(now_s)`` 在 ``[now_s/60, now_s/60 + window_min]`` 上按 1 分钟步长积分
    ``build_od_rate_matrix``，输出窗口内平均 (pax/min) 的下行/上行/层间率。
    """
    if params is None:
        params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    if summary is None:
        summary = (
            json.loads(OUT_SUMMARY.read_text(encoding="utf-8"))
            if OUT_SUMMARY.exists()
            else extract_tidal_summary()
        )
    n_steps = max(1, int(round(float(window_min))))

    def _forecast(now_s: float) -> dict[str, float]:
        t0_min = float(now_s) / 60.0
        down = 0.0
        up = 0.0
        inter = 0.0
        for k in range(n_steps):
            lam = build_od_rate_matrix(scenario, t0_min + k + 0.5, params, summary, load_scale)
            down += float(lam[1:, 0].sum())
            up += float(lam[0, 1:].sum())
            inter += float(lam[1:, 1:].sum())
        return {
            "down_rate": down / n_steps,
            "up_rate": up / n_steps,
            "interfloor_rate": inter / n_steps,
            "horizon_min": float(window_min),
        }

    return _forecast


def generate_peak_trips(
    scenario: str,
    rng: np.random.Generator,
    params: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    load_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """生成单次高峰仿真所需的乘客到达列表（严格因果与随机种子可控）。

    逐分钟从 ``build_od_rate_matrix`` 抽取 Poisson(Λ(t)) 个 OD 需求，再叠加分钟内均匀到达偏移；
    因此总量/百分比与预测函数使用完全相同的先验（无“预测-实现”口径漂移）。

    每个乘客记录包含：
      - arrival_s: 到达电梯厅的时刻（秒，从窗口起点计）
      - origin: 起始楼层 (1..12)
      - dest: 目的楼层 (1..12, != origin)
      - core: 所属核心筒 ('wing' 1梯 | 'middle' 2梯)
    """
    if params is None:
        params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    if summary is None:
        summary = (
            json.loads(OUT_SUMMARY.read_text(encoding="utf-8"))
            if OUT_SUMMARY.exists()
            else extract_tidal_summary()
        )

    n_floors = int(params["prototype_building"]["n_floors"])
    wing_share = float(params["prototype_building"]["cores"]["wing"]["resident_share_EST"])
    # 先校验场景合法性（非法场景在此抛出 ValueError）
    _scenario_components(scenario, params, summary)
    dur_min = SCENARIO_WINDOW_MIN[scenario]

    trips: list[dict[str, Any]] = []
    for m in range(dur_min):
        lam = build_od_rate_matrix(scenario, m + 0.5, params, summary, load_scale)
        counts = rng.poisson(lam)
        for i in range(n_floors):
            for j in range(n_floors):
                if i == j:
                    continue
                for _ in range(int(counts[i, j])):
                    trips.append(
                        {
                            "arrival_s": float(m * 60.0 + rng.uniform(0.0, 60.0)),
                            "origin": i + 1,
                            "dest": j + 1,
                            "core": "wing" if rng.random() < wing_share else "middle",
                        }
                    )

    trips.sort(key=lambda x: x["arrival_s"])
    return trips


if __name__ == "__main__":
    s = extract_tidal_summary()
    print(json.dumps(s, ensure_ascii=False, indent=2))
    for _sc in ("morning_peak", "lunch_peak", "evening_peak"):
        _lam = build_od_rate_matrix(_sc, 24.0, summary=s)
        _fn = make_causal_forecast_fn(_sc, summary=s)
        print(
            _sc,
            "lambda_sum_pax_per_min=",
            round(float(_lam.sum()), 4),
            "forecast@0s=",
            {k: round(float(v), 4) for k, v in _fn(0.0).items()},
        )