"""D321 재측정 표: ④·⑦ 폐루프(주 8칸 · 보조 4칸 · 1차)와 D318/D319 퍼짐 판정."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_audit import cell_audit  # noqa: E402
from scripts.f3_expC_table import CELLS, FLOOR, wilson  # noqa: E402

FRONTAL = 5.0
REP = PROJECT_ROOT / "reports"


def summarize(records, detector):
    balls = [r for r in records if r["detector"] == detector and r["has_ball"]]
    nulls = [r for r in records if r["detector"] == detector and not r["has_ball"]]
    judged = [r for r in balls if r["alarmed"] and abs(r["bearing_deg"]) >= FRONTAL
              and r.get("remaining_s") is not None]
    first = [r for r in judged if r["episode_index"] < 2]
    rest = [r for r in judged if r["episode_index"] >= 2]
    acc = lambda rs: round(sum(1 for r in rs if r["direction_correct"]) / len(rs), 4) if rs else None
    k = sum(1 for r in balls if not r["hit"])
    return {"n_ball": len(balls), "avoid": round(k / len(balls), 4) if balls else None,
            "avoid_ci95": wilson(k, len(balls)),
            "null_alarm": round(sum(1 for r in nulls if r["alarmed"]) / len(nulls), 4) if nulls else None,
            "dir_acc": acc(judged), "dir_acc_first2": acc(first), "dir_acc_rest": acc(rest),
            "plan_index_present": all(r.get("plan_index", -1) >= 0 for r in balls + nulls)}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["rows"]


def spread():
    """D318 측정 + D319 판정. 원 실행 줄의 계획 번호는 D315 계획 대조로 되살린다."""
    tag = "d6p4_off0p15"
    audit = cell_audit(REP / f"f3_expC_records_{tag}.json", 6.4)
    orig = {}
    for det in ("circuit_pattern", "circuit_shuffled"):
        for c in audit["cov"][det]:
            r = c["record"]
            plan = audit["offsets"][det][r["env_id"]] + r["episode_index"]
            orig[(det, r["env_id"], plan)] = r
    rerun = load(REP / f"f3_expC_d321_records_d318_spread_{tag}.json")
    re_map = {(r["detector"], r["env_id"], r["plan_index"]): r for r in rerun}
    out = {}
    for det in ("circuit_pattern", "circuit_shuffled"):
        o_balls = {k: v for k, v in orig.items() if k[0] == det and v["has_ball"]}
        r_balls = {k: v for k, v in re_map.items() if k[0] == det and v["has_ball"]}
        both = sorted(set(o_balls) & set(r_balls))
        mism = sum(1 for k in both if abs(o_balls[k]["bearing_deg"] - r_balls[k]["bearing_deg"]) > 0.02)
        flips = sum(1 for k in both if bool(o_balls[k]["hit"]) != bool(r_balls[k]["hit"]))
        p1 = sum(1 for v in o_balls.values() if not v["hit"]) / len(o_balls)
        p2 = sum(1 for v in r_balls.values() if not v["hit"]) / len(r_balls)
        n1, n2 = len(o_balls), len(r_balls)
        sd = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        d = p1 - p2
        pm = sum(1 for k in both if not o_balls[k]["hit"]) / len(both) if both else None
        out[det] = {"avoid_orig": round(p1, 4), "n_orig": n1, "avoid_rerun": round(p2, 4),
                    "n_rerun": n2, "d": round(d, 4), "sd_binom": round(sd, 4),
                    "within_2sd": abs(d) <= 2 * sd,
                    "matched": len(both), "unmatched_orig": n1 - len(both),
                    "unmatched_rerun": n2 - len(both), "bearing_mismatch_in_matched": mism,
                    "flip_rate": round(flips / len(both), 4) if both else None, "n_flips": flips,
                    "flip_reference_2p1mp": round(2 * pm * (1 - pm), 4) if pm is not None else None,
                    "s_abs": round(abs(d), 4),
                    "var_run": max(0.0, d * d - sd * sd) / 2.0}
    h2, h2_lo, h2_hi = -0.0327, -0.0470, -0.0183
    se_boot = (h2_hi - h2_lo) / 2 / 1.96
    extra = sum(v["var_run"] for v in out.values() if not v["within_2sd"]) / 7.0
    corrected = None
    if extra > 0:
        half = 1.96 * math.sqrt(se_boot ** 2 + extra)
        corrected = [round(h2 - half, 4), round(h2 + half, 4)]
    return {"cell": tag, "per_detector": out,
            "verdict": ("추가 비결정성 미검출 → D316 구간을 그대로 쓴다" if extra == 0
                        else "추가 비결정성 있음 → 보정 구간을 보탠다"),
            "added_variance_h2": round(extra, 8), "h2_corrected_ci95": corrected,
            "original_definition": {"max_s": round(max(v["s_abs"] for v in out.values()), 4),
                                    "h2_abs": 0.0327, "h2_nonfrontal_abs": 0.0219,
                                    "note": "D319: 값만 남기고 판정에 쓰지 않는다"}}


def main() -> int:
    out = {"stage": "f3_d321_tables", "main": {}, "secondary": {}, "first": {}}
    for d, a in CELLS:
        tag = f"d{d}_off{a}"
        for det, pre in (("engineered", "main_eng"), ("ttc_integrator", "main_ttc")):
            rows = load(REP / f"f3_expC_d321_records_{pre}_{tag}.json")
            out["main"].setdefault(tag, {})[det] = {**summarize(rows, det), "floor": (d, a) in FLOOR}
        if (d, a) in {("6p4", "0p15"), ("7p4", "0p15"), ("6p4", "0p00"), ("7p4", "0p00")}:
            rows = load(REP / f"f3_expC_d321_records_sec_{tag}.json")
            out["secondary"][tag] = {det: summarize(rows, det)
                                     for det in ("engineered", "ttc_integrator")}
    rows = load(REP / "f3_rule_gate_d321_first_records.json")
    out["first"] = {det: summarize(rows, det) for det in ("engineered", "ttc_integrator")}
    out["spread"] = spread()
    (REP / "f3_d321_tables.json").write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
