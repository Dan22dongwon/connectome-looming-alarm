r"""네 조건 ①②③④ 비교와 Q1~Q4 (D419 §4·§5). 측정을 읽기만 한다.

| 셀 | 가중치 | 자르기 | 출처 |
|---|---|---|---|
| ① | R0 | OFF | D417 |
| ② | R0 | **ON** | D419 |
| ③ | R1 | **ON** | D419 |
| ④ | R1 | OFF | D417 (= D417이 실제로 본 칸) |

**A효과 = ② − ①** (가중치 고정 → 자르기 자체) ·
**B효과 = ③ − ②** (자르기 고정 → 재학습된 가중치) ·
**Q3 = ③ 대 ④** (가중치 고정 → 평가 조건 불일치의 몫).

자르기 ON 판정은 **측정**으로 한다 `[확실]`: ① 자르기 뒤 손 목표 초과량이 정확히 0
② 자르기 발생 비율 > 0.5. 등록된 토크 상한 73.6 N·m은 **쓰지 않는다** - 가동폭이
관절마다 다르고(41.89~88.00) 감쇠항이 빠져 있다 (D419 실행 전 검증).

쓰는 법:

    env -u PYTHONPATH .venv/bin/python scripts/f4_pilot3b_compare.py --write
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import f4_gates3 as g3                   # noqa: E402
from scripts import f4_runaway_audit as ra            # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT = REPORTS / "f4" / "f4_pilot3b_comparison.json"
SEED = 20261119
STAND_PHYSICS_STEPS = 24000

#: `[확실]` 셀마다 (가중치, 자르기, 구간 평가, 사슬 감사). 사슬 감사가 없는 칸은
#: `None`으로 남긴다 - 0으로 바꾸지 않는다 (규칙 5).
CELLS: dict[str, dict[str, Any]] = {
    "①": {"weights": "R0", "clip": False,
           "segment": f"f4_stand_dodge_R0_val{SEED}.json",
           "chain": f"f4_clip_audit_R0_s{SEED}.json", "source": "D417"},
    "②": {"weights": "R0", "clip": True,
           "segment": f"f4_stand_dodge_R0clip_val{SEED}.json",
           "chain": f"f4_clip_audit_R0clip_s{SEED}.json", "source": "D419"},
    "③": {"weights": "R1", "clip": True,
           "segment": f"f4_stand_dodge_R1clip_val{SEED}.json",
           "chain": f"f4_clip_audit_R1_s{SEED}.json", "source": "D419(구간)·D417(사슬)"},
    "④": {"weights": "R1", "clip": False,
           "segment": f"f4_stand_dodge_R1_val{SEED}.json",
           "chain": None, "source": "D417"},
}


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_cell(cell: str) -> dict:
    spec = CELLS[cell]
    seg_path = REPORTS / spec["segment"]
    if not seg_path.is_file():
        return {"cell": cell, **spec, "available": False}
    seg = load(seg_path)
    m = seg["metrics"]
    stand = seg["rows"]["stand30"]
    travel = stand["foot_travel_m"]
    idx = ra.runaway_indices(travel)
    n = len(travel)
    out: dict[str, Any] = {
        "cell": cell, "weights": spec["weights"], "clip": spec["clip"],
        "source": spec["source"], "available": True,
        "segment_file": spec["segment"], "n_envs": seg["setup"]["num_envs"],
        "seed": seg["setup"]["seed"],
        "checkpoint_sha256": seg["setup"]["checkpoint_sha256"],
        "hand_clip_setting": seg["setup"].get("hand_clip", "off"),
        "action_term_clip_joints": seg["setup"].get("action_term_clip_joints"),
        "action_term_clip_infinite_count":
            seg["setup"].get("action_term_clip_infinite_count"),
        "train_eval_clip_check": seg["setup"].get("train_eval_clip_check"),
        # --- 정지 ---------------------------------------------------------- #
        "foot_travel_median_m": m["정지"]["foot_travel_m"]["median"],
        "foot_travel_p95_m": m["정지"]["foot_travel_m"]["p95"],
        "foot_travel_mean_m": m["정지"]["foot_travel_m"]["mean"],
        "runaway_k": len(idx), "runaway_n": n,
        "runaway_share": len(idx) / n if n else None,
        "runaway_interval": g3.share_interval(len(idx), n),
        "runaway_envs": idx,
        "standstill_reached_fail_rate":
            m["정지"]["standstill_reached_s"]["fail_rate"],
        "airborne_both_count": stand["airborne_both_count"],
        "airborne_share_of_samples": round(
            stand["airborne_both_count"] / (n * STAND_PHYSICS_STEPS), 9),
        "head_rate_rms_median": round(st.median(stand["head_rate_rms"]), 7),
        "base_speed_median": round(st.median(stand["base_speed_mean"]), 7),
        # --- 회피·복귀 ----------------------------------------------------- #
        "first_command_to_2cm_s_median":
            m["초기 이동"]["first_command_to_2cm_s"]["median"],
        "clear_0p22_s_median": m["회피"]["clear_0p22_s"]["median"],
        "clear_0p37_s_median": m["회피"]["clear_0p37_s"]["median"],
        "reversal_clear_0p22_s_median": m["균형"]["reversal_clear_0p22_s"]["median"],
        "recovery_to_standstill_s_median":
            m["복귀"]["recovery_to_standstill_s"]["median"],
        "recovery_fail_rate": m["복귀"]["recovery_to_standstill_s"]["fail_rate"],
        "fall_rate": m["균형"]["fall_rate"]["mean"],
        "command_step_gap_legs_rad": m["안전"]["command_step_gap_legs_rad"]["median"],
        # --- 손 (구간 평가가 D419에서 보탠 측정) ----------------------------- #
        "seg_hand_torque_max_nm": (
            max(stand["safety"]["hand_torque_abs_max_nm"])
            if "hand_torque_abs_max_nm" in stand["safety"] else None),
        "seg_hand_post_clip_excess_max_rad": (
            max(stand["safety"]["hand_post_clip_excess_max_rad"])
            if "hand_post_clip_excess_max_rad" in stand["safety"] else None),
        "seg_hand_clip_step_share": (
            max(stand["safety"]["hand_clip_step_share"])
            if "hand_clip_step_share" in stand["safety"] else None),
        "global_torque_max_nm": m["안전"]["torque_abs_max_nm"]["max"],
    }
    # --- 사슬 감사 (있는 칸만) --------------------------------------------- #
    chain_rel = spec["chain"]
    out["chain_file"] = chain_rel
    if chain_rel and (REPORTS / chain_rel).is_file():
        chain = load(REPORTS / chain_rel)
        det = chain["modes"]["det"]
        hand = det["by_group"].get("hand", {})
        ankle = det["by_group"].get("ankle", {})
        out.update({
            "chain_clip_applied": chain["setup"]["clip_applied"],
            "chain_clip_source": chain["setup"].get("clip_source"),
            "hand_pre_clip_excess_max_rad": hand.get("pre_clip_excess_max_rad"),
            "hand_post_clip_excess_max_rad": hand.get("post_clip_excess_max_rad"),
            "hand_clip_step_share": hand.get("clip_step_share_max"),
            "hand_clip_longest_run_ms": hand.get("clip_longest_run_ms"),
            "hand_torque_abs_max_nm": hand.get("torque_abs_max_nm"),
            "hand_saturated_step_share": hand.get("saturated_step_share_max"),
            "hand_raw_action_abs_max": hand.get("raw_action_abs_max"),
            "hand_actual_abs_deviation_max_rad":
                hand.get("actual_abs_deviation_max_rad"),
            "hand_non_finite_action_share":
                hand.get("non_finite_action_share_max"),
            "ankle_saturated_step_share": ankle.get("saturated_step_share_max"),
            "ankle_pre_clip_excess_max_rad": ankle.get("pre_clip_excess_max_rad"),
            "delivery_ok": det.get("delivery_ok"),
        })
    else:
        out["chain_clip_applied"] = None
        out["chain_note"] = ("[모름] 이 칸의 제어 사슬 감사는 없다 - 손 관절 수준의 "
                             "값은 구간 평가가 재는 것만 있다")
    return out


#: `[확실]` 측정으로 자르기 ON을 판정하는 규칙. 등록된 토크 상한은 쓰지 않는다.
def clip_evidence(cell: dict) -> dict:
    # **그 칸의 등록된 실행**(구간 평가)이 잰 값을 먼저 쓴다 `[확실]`. 사슬 감사는
    # 칸마다 출처가 다르다 - 셀 ③의 사슬 감사는 D417의 것이고 D416의 **둥근**
    # 경계를 썼으므로 2.03e-06이 남는다. 그 칸의 D419 구간 평가는 고친 경계를 썼다.
    excess = cell.get("seg_hand_post_clip_excess_max_rad")
    if excess is None:
        excess = cell.get("hand_post_clip_excess_max_rad")
    share = cell.get("seg_hand_clip_step_share")
    if share is None:
        share = cell.get("hand_clip_step_share")
    verdict = None
    if excess is not None and share is not None:
        verdict = "ON" if (excess == 0.0 and share > 0.5) else (
            "OFF" if share == 0.0 else "불명")
    return {
        "post_clip_excess_max_rad": excess,
        "clip_step_share": share,
        "setting": cell.get("hand_clip_setting"),
        "clip_joints": cell.get("action_term_clip_joints"),
        "untouched_joints": cell.get("action_term_clip_infinite_count"),
        "measured_verdict": verdict,
        "evidence_source": ("구간 평가 (그 칸의 등록된 실행)"
                            if cell.get("seg_hand_clip_step_share") is not None
                            else "사슬 감사"),
        "chain_post_clip_excess_max_rad":
            cell.get("hand_post_clip_excess_max_rad"),
        "chain_clip_source": cell.get("chain_clip_source"),
        "agrees_with_setting": (None if verdict is None else
                                (verdict == "ON") == bool(cell["clip"])),
        "rule": ("자르기 뒤 초과량 == 0 **그리고** 발생 비율 > 0.5 이면 ON. "
                 "등록된 토크 상한 73.6 N·m은 쓰지 않는다 - 가동폭이 관절마다 "
                 "41.89~88.00 N·m이고 감쇠항이 빠져 있다 (D419 실행 전 검증)"),
    }


#: `[확실]` 비교표에 넣을 양과 방향 (작을수록 좋은가).
TABLE: tuple[tuple[str, str, bool], ...] = (
    ("정지 발 이동 중앙값 (m)", "foot_travel_median_m", True),
    ("정지 발 이동 p95 (m)", "foot_travel_p95_m", True),
    ("정지 발 이동 평균 (m)", "foot_travel_mean_m", True),
    ("폭주 환경 수", "runaway_k", True),
    ("폭주 비율", "runaway_share", True),
    ("정지 도달 실패율", "standstill_reached_fail_rate", True),
    ("동시 공중 비율", "airborne_share_of_samples", True),
    ("머리 흔들림 중앙값 (rad/s)", "head_rate_rms_median", True),
    ("몸통 속도 중앙값 (m/s)", "base_speed_median", True),
    ("첫 2 cm (s)", "first_command_to_2cm_s_median", True),
    ("0.22 m 회피 (s)", "clear_0p22_s_median", True),
    ("0.37 m 회피 (s)", "clear_0p37_s_median", True),
    ("방향 반전 0.22 m (s)", "reversal_clear_0p22_s_median", True),
    ("정지 복귀 (s)", "recovery_to_standstill_s_median", True),
    ("복귀 실패율", "recovery_fail_rate", True),
    ("낙상률", "fall_rate", True),
    ("다리 목표 급변 (rad)", "command_step_gap_legs_rad", True),
    ("손 토크 최대 (N·m)", "hand_torque_abs_max_nm", True),
    ("손 토크 포화율", "hand_saturated_step_share", True),
    ("손 자르기 발생 비율", "hand_clip_step_share", True),
    ("손 자르기 연속 최장 (ms)", "hand_clip_longest_run_ms", False),
    ("손 자르기 뒤 초과량 (rad)", "hand_post_clip_excess_max_rad", True),
    ("손 자르기 전 초과량 (rad)", "hand_pre_clip_excess_max_rad", True),
    ("손 |raw action| 최대", "hand_raw_action_abs_max", True),
    ("발목 포화율", "ankle_saturated_step_share", True),
)


def delta(cells: dict, left: str, right: str) -> dict:
    """`left − right`. 한쪽이 없으면 `None`으로 남긴다 (규칙 5)."""
    out = {}
    for label, key, lower_better in TABLE:
        a = cells.get(left, {}).get(key)
        b = cells.get(right, {}).get(key)
        if a is None or b is None:
            out[key] = {"what": label, "left": a, "right": b, "delta": None,
                        "ratio": None, "better": None}
            continue
        d = float(a) - float(b)
        ratio = (float(a) / float(b)) if float(b) else None
        better = None
        if d != 0:
            better = (d < 0) if lower_better else (d > 0)
        out[key] = {"what": label, "left": a, "right": b,
                    "delta": round(d, 8),
                    "ratio": None if ratio is None else round(ratio, 5),
                    "better": better}
    return out


def build() -> dict:
    cells = {name: read_cell(name) for name in CELLS}
    available = [n for n, c in cells.items() if c.get("available")]
    evidence = {n: clip_evidence(cells[n]) for n in available}
    table = []
    for label, key, lower_better in TABLE:
        table.append({"what": label, "metric": key,
                      "lower_is_better": lower_better,
                      "by_cell": {n: cells[n].get(key) for n in available}})
    return {
        "stage": "f4_pilot3b_comparison",
        "registered": "D419 §4·§5",
        "seed": SEED,
        "cells": cells,
        "available_cells": available,
        "clip_evidence": evidence,
        "clip_evidence_note": (
            "[확실] 설정이 ON이라는 이유만으로 판정하지 않는다. 등록된 토크 상한 "
            "73.6 N·m은 **쓰지 않는다** - 실행 전 검증에서 가동폭이 관절마다 "
            "41.89~88.00 N·m이고 감쇠항(최대 530 N·m)이 빠져 있음을 확인했다"),
        "table": table,
        "contrasts": {
            "A_clip_only": {"contrast": "② − ①", "holds_fixed": "가중치 (R0)",
                            "isolates": "자르기 자체 (물리)",
                            "delta": delta(cells, "②", "①")},
            "B_retrained": {"contrast": "③ − ②", "holds_fixed": "자르기 (ON)",
                            "isolates": "재학습된 정책 가중치",
                            "delta": delta(cells, "③", "②")},
            "Q3_mismatch": {"contrast": "③ − ④", "holds_fixed": "가중치 (R1)",
                            "isolates": "평가 조건 불일치의 몫",
                            "delta": delta(cells, "③", "④")},
            "D417_saw": {"contrast": "④ − ①", "holds_fixed": "자르기 (OFF)",
                         "isolates": "D417이 실제로 본 차이",
                         "delta": delta(cells, "④", "①")},
        },
        "d417_preserved": (
            "[확실] D417의 수치와 판정은 소급 변경하지 않았다. ①·④가 그 파일이고 "
            "②·③이 D419의 새 측정이다. **기존 R1 평가(④)에 자르기가 적용되지 "
            "않았다**는 사실은 D418 ㄷ에 적었고 여기서도 `hand_clip_setting`과 "
            "`clip_evidence`로 드러난다"),
        "single_seed_note": (
            "[확실] 학습 시드는 하나(20271101)다. 네 칸의 차이를 **일반적 성능 "
            "우월성으로 단정하지 않는다** - 원인 분리가 목적이다"),
        "note": "[확실] 측정을 읽기만 했다 - 새 평가도 학습도 돌리지 않았다",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    payload = build()
    cols = payload["available_cells"]

    print(f"쓸 수 있는 칸: {cols}")
    print(f"\n{'셀':3} {'가중치':>5} {'자르기설정':>8} {'자르기관절':>8} "
          f"{'무한관절':>7} {'측정판정':>8} {'설정과 일치':>9}")
    for name in cols:
        e = payload["clip_evidence"][name]
        print(f"{name:3} {payload['cells'][name]['weights']:>5} "
              f"{str(e['setting']):>8} {str(e['clip_joints']):>8} "
              f"{str(e['untouched_joints']):>7} {str(e['measured_verdict']):>8} "
              f"{str(e['agrees_with_setting']):>9}")

    print(f"\n{'양':26} " + " ".join(f"{n:>12}" for n in cols))
    for row in payload["table"]:
        cells = []
        for n in cols:
            v = row["by_cell"][n]
            cells.append("        없음" if v is None else f"{float(v):12.6g}")
        print(f"{row['what']:26} " + " ".join(cells))

    for key, block in payload["contrasts"].items():
        print(f"\n{key}  {block['contrast']} (고정: {block['holds_fixed']}) → "
              f"{block['isolates']}")
        for metric, row in block["delta"].items():
            if row["delta"] is None or row["delta"] == 0:
                continue
            mark = "좋아짐" if row["better"] else "나빠짐"
            ratio = "" if row["ratio"] is None else f"×{row['ratio']:.3f} "
            print(f"   {row['what']:26} {row['right']!s:>12} → "
                  f"{row['left']!s:>12}  차 {row['delta']:+.6g} ({ratio}{mark})")
    if args.write:
        OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"\n[f4] -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
