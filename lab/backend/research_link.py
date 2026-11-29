"""[확실] Read-only link between the Interactive Lab and the frozen research repository.

The lab never writes into the research repository. Before every run it checks that the
research checkout is at the frozen scientific baseline and that the files the closed loop
imports are unchanged. Everything here is standard-library only, so the HTTP server, the
Isaac engine and the tests can share it.
"""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = LAB_ROOT.parent
RESEARCH_ROOT = Path(os.environ.get("CONNECTOME_PILOT_ROOT", str(Path.home() / "connectome_pilot")))
FROZEN_HEAD = "53c833f23ec958aae718705f0c674b6f70a342a6"
ISAAC_PYTHON = Path(os.environ.get("LAB_ISAAC_PYTHON", str(Path.home() / "miniforge3/envs/isaac_env/bin/python")))
RESEARCH_PYTHON = RESEARCH_ROOT / ".venv/bin/python"
RUNS_DIR = Path(os.environ.get("LAB_RUNS_DIR", str(PROJECT_ROOT / "output" / "lab_runs")))

#: [확실] Code that the closed loop imports. Same list the D450 runner checked against HEAD,
#: plus the runner itself and the plan/profile modules the lab engine reuses.
CODE_FILES = (
    "scripts/f4_d450_confirm.py", "scripts/f4_d450_plan.py", "scripts/f4_d445_plan.py",
    "scripts/f4_d446_plan.py", "scripts/f4_d443_plan.py", "configs/F4_gf_r0clip.yaml",
    "scripts/f4_v3_plan.py", "scripts/f4_gf_control.py", "scripts/f3_env.py", "src/circuit/online.py",
    "src/baselines/ttc_integrator.py", "src/baselines/ttc_window.py", "src/baselines/ttc.py",
    "src/baselines/common.py", "src/encoder/input_mapping.py", "scripts/f3_closed_loop.py",
    "scripts/f3_detector_worker.py", "src/encoder/streaming.py", "src/encoder/features.py",
    "scripts/f4_r0clip_profile.py", "scripts/f3_smoke.py", "scripts/f1_logic.py", "scripts/f3_logic.py",
)

#: [확실] Arm definitions copied from the D450 record (`reports/d450/confirm_main.json` → "arms").
#: The engine re-reads them from `f4_d445_plan.ARMS` / `f4_d446_plan.TTC_ARM` and refuses to run
#: if they differ (`arm_problems`).
ARMS = {
    "G0": {"detector": "circuit_gf", "alarm_decoders": None,
           "timing": "reports/f3_alarm_timing_v5c_pooled_fa010.json", "readout_report": None, "kind": "worker",
           "label": "G0 · GF circuit, registered decoder"},
    "G1sym": {"detector": "circuit_gf", "alarm_decoders": "reports/d443/alarm_decoders_g1sym.json",
              "timing": "reports/d443/alarm_timing_g1sym.json", "readout_report": None, "kind": "worker",
              "label": "G1sym · GF circuit, symmetric decoder"},
    "TTC_d321": {"detector": "ttc_integrator", "alarm_decoders": None,
                 "timing": "reports/f3_alarm_timing_v5c_pooled_fa010_d321.json", "readout_report": None,
                 "kind": "worker", "label": "TTC ⑦-d321 · engineered, no connectome"},
    "NO_DODGE": {"detector": None, "kind": "no_dodge",
                 "label": "NO-DODGE · command 0 (contact reference)"},
}
#: When `alarm_decoders` is None the research WorkerSignal falls back to this file (f3_closed_loop.py).
DEFAULT_ALARM_DECODERS = "reports/f3_alarm_decoders.json"
DIRECTION_DECODERS = "reports/f3_decoders.json"
PILOT_CONFIG = "configs/F3_connectome.yaml"
FINAL_SEED = 20271119                 # [확실] f4_r0clip_profile.FINAL_SEED - reserved, never used here

#: [확실] D450 registered envelope (f4_d450_plan: strata 0.25–26°, aim 0.15 m coupled to the
#: approach side, launch 1.0 + U(0, 0.5) s; f4_v3_plan: 10 m/s from 6 m).
D450 = {"bearing_abs_max_deg": 26.0, "bearing_abs_min_deg": 0.25, "aim_m": 0.15, "frontal_deg": 5.0,
        "distance_m": 6.0, "speed_m_s": 10.0, "launch_s": (1.0, 1.5)}
#: [확실] Hard limits of this demo (not research limits). Camera half field of view is
#: atan(80/120) = 33.7°, so wider bearings are allowed but will usually never be seen.
LIMITS = {"bearing_deg": (-80.0, 80.0), "distance_m": (2.0, 12.0), "speed_m_s": (4.0, 16.0),
          "aim_dy_m": (-0.6, 0.6), "launch_s": (0.6, 1.5), "seed": (0, 2 ** 31 - 1)}
POLICY_DT_S = 0.02


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=RESEARCH_ROOT, text=True,
                                   stderr=subprocess.DEVNULL).strip()


def sha256(rel: str) -> str:
    return hashlib.sha256((RESEARCH_ROOT / rel).read_bytes()).hexdigest()


def research_status() -> dict:
    """[확실] Where the research repository is and whether it is the frozen baseline."""
    out: dict = {"root": str(RESEARCH_ROOT), "expected_head": FROZEN_HEAD, "problems": []}
    if not (RESEARCH_ROOT / ".git").exists():
        out["problems"].append(f"research repository not found at {RESEARCH_ROOT}")
        return out
    out["head"] = git("rev-parse", "HEAD")
    if out["head"] != FROZEN_HEAD:
        out["problems"].append(f"research HEAD {out['head']} != frozen {FROZEN_HEAD}")
    missing = [f for f in CODE_FILES if not (RESEARCH_ROOT / f).is_file()]
    if missing:
        out["problems"].append("missing code files: " + ", ".join(missing))
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *CODE_FILES], cwd=RESEARCH_ROOT).returncode
    out["code_unchanged_vs_head"] = dirty == 0
    if dirty:
        out["problems"].append("closed-loop code differs from HEAD")
    out["isaac_python"] = str(ISAAC_PYTHON) if ISAAC_PYTHON.is_file() else None
    out["research_python"] = str(RESEARCH_PYTHON) if RESEARCH_PYTHON.is_file() else None
    if not out["isaac_python"]:
        out["problems"].append(f"Isaac python not found: {ISAAC_PYTHON}")
    if not out["research_python"]:
        out["problems"].append(f"research venv python not found: {RESEARCH_PYTHON}")
    return out


def arm_files(arm: str) -> dict:
    spec = ARMS[arm]
    if spec["kind"] != "worker":
        return {}
    files = {"timing": spec["timing"], "alarm_decoders": spec["alarm_decoders"] or DEFAULT_ALARM_DECODERS,
             "direction_decoders": DIRECTION_DECODERS, "pilot_config": PILOT_CONFIG}
    return {k: {"path": v, "sha256": sha256(v)} for k, v in files.items()}


# ------------------------------------------------------------------ geometry -------- #
def launch_from_points(launch_xy: tuple[float, float], aim_y: float) -> dict:
    """[확실] UI geometry → the research launch parameters (robot frame: x forward, y left).

    The research environment (`f3_env._launch`) places the ball at
    ``aim + launch_xy(bearing, distance)`` and fires it along ``-(cos b, sin b)`` toward the
    aim point ``(0, aim_dy)``. So a launch point P and an aim point A = (0, a) are represented
    exactly by bearing = atan2(Py − a, Px), distance = |P − A|, aim_dy = a.
    """
    px, py = float(launch_xy[0]), float(launch_xy[1])
    a = float(aim_y)
    dx, dy = px, py - a
    return {"bearing_deg": math.degrees(math.atan2(dy, dx)), "distance_m": math.hypot(dx, dy), "aim_dy_m": a}


def points_from_launch(bearing_deg: float, distance_m: float, aim_dy_m: float) -> dict:
    b = math.radians(float(bearing_deg))
    return {"launch_xy": [distance_m * math.cos(b), aim_dy_m + distance_m * math.sin(b)], "aim_xy": [0.0, aim_dy_m]}


def validate_request(req: dict) -> tuple[dict, list[str]]:
    """[확실] Clean a launch request. Returns (config, problems). Nothing outside LIMITS runs."""
    problems: list[str] = []
    cfg: dict = {}
    for key, kind in (("bearing_deg", float), ("distance_m", float), ("speed_m_s", float),
                      ("aim_dy_m", float), ("launch_s", float), ("seed", int)):
        if key not in req:
            problems.append(f"missing {key}")
            continue
        try:
            value = kind(req[key])
        except (TypeError, ValueError):
            problems.append(f"{key} is not a number")
            continue
        if isinstance(value, float) and not math.isfinite(value):
            problems.append(f"{key} is not finite")
            continue
        lo, hi = LIMITS[key]
        if not lo <= value <= hi:
            problems.append(f"{key}={value} outside demo limits [{lo}, {hi}]")
        cfg[key] = value
    if cfg.get("seed") == FINAL_SEED:
        problems.append(f"seed {FINAL_SEED} is the reserved final evaluation seed")
    arms = req.get("arms", ["G0"])            # absent → G0; an explicit empty list is refused
    if not isinstance(arms, list) or not arms or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms):
        problems.append(f"arms must be a non-empty list drawn from {sorted(ARMS)}")
    cfg["arms"] = list(arms) if isinstance(arms, list) else []
    if "launch_s" in cfg:
        # the engine works in whole policy steps; report the value that actually runs
        cfg["launch_step"] = int(round(cfg["launch_s"] / POLICY_DT_S))
        cfg["launch_s"] = cfg["launch_step"] * POLICY_DT_S
    return cfg, problems


def envelope(cfg: dict) -> dict:
    """[확실] Is this launch inside the D450 registered envelope? Outside = exploratory only."""
    why = []
    b = abs(cfg["bearing_deg"])
    if not D450["bearing_abs_min_deg"] <= b <= D450["bearing_abs_max_deg"]:
        why.append(f"|bearing| {b:.2f}° outside D450 strata [0.25, 26]°")
    if abs(cfg["distance_m"] - D450["distance_m"]) > 1e-6:
        why.append(f"distance {cfg['distance_m']:.2f} m ≠ 6 m")
    if abs(cfg["speed_m_s"] - D450["speed_m_s"]) > 1e-6:
        why.append(f"speed {cfg['speed_m_s']:.2f} m/s ≠ 10 m/s")
    if abs(abs(cfg["aim_dy_m"]) - D450["aim_m"]) > 1e-6:
        why.append(f"|aim| {abs(cfg['aim_dy_m']):.3f} m ≠ 0.15 m")
    elif b >= D450["frontal_deg"] and (cfg["aim_dy_m"] > 0) != (cfg["bearing_deg"] > 0):
        why.append("aim side is not coupled to the approach side (D403 coupling)")
    lo, hi = D450["launch_s"]
    if not lo - 1e-9 <= cfg["launch_s"] <= hi + 1e-9:
        why.append(f"launch {cfg['launch_s']:.2f} s outside [1.0, 1.5] s")
    return {"inside_d450_envelope": not why, "reasons": why}


def episode_seconds(cfg: dict) -> float:
    """[확실] Same 6 s episode as D450 when the ball arrives early enough; longer flights get
    launch + flight + 3 s so the dodge and the stop are still observed."""
    flight = cfg["distance_m"] / cfg["speed_m_s"]
    return max(6.0, round(cfg["launch_s"] + flight + 3.0, 2))
