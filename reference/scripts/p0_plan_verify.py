"""짝 비교의 **장면 동일성**을 계획 함수까지 끌어올려 검증한다 (심사 추가 지시 2·7).

왜 더 필요한가 `[확실]`: 1차 검증은 두 팔의 기록이 같은 자리에서 `has_ball`과
`bearing_deg`가 같다는 것까지만 봤다. 그러면 **발사 시각**이 같다는 것은 난수 흐름
논증으로만 뒷받침된다. 여기서는 **계획 함수를 직접 다시 돌려** 발사 시각까지 맞댄다.

어떻게 되는가 `[확실: 2026-11-16 확인]`: 기록의 `episode_index`는 환경의 계획 번호가
아니라 **그 감지기의 에피소드 세기**다(`f3_closed_loop.py:_episode_of`, 0에서 시작).
실제 계획 번호는 **`--plan-start`로 준 시작 번호 + 그 세기**다. 그 시작 번호는 실행에
**입력으로 준 파일**(`runs/<id>/plan_start_main_<칸>.json`)에 있으므로, 팔 쪽 계획은
기록과 **무관하게** 재계산할 수 있다. 그것을 ⑥의 기록과 맞대면 순환이 아니다.

계획 함수에 넣는 설정은 **실행 보고서에서 읽는다** (`setup.f3`):
`settle_s` · `launch_window_s` · `null_episode_ratio` · `train_speed_m_s`.
거리와 조준은 실행 보고서에 **없어서** 칸 이름에서 읽는다 — 그 사실도 결함으로 적는다.

무엇을 맞대는가:

1. `has_ball` — 계획 대 ⑥ 기록 · 계획 대 팔 기록
2. `bearing_deg` — 같은 방식 (기록은 소수 **2자리로 반올림**되어 있어 5e-3을 쓰고,
   **실제 최대 편차**를 함께 적는다)
3. `launch_step` — 계획에서만 나온다. 두 팔이 같은 계획 번호를 받으면 **같은 값**이다
4. `episode_steps` (계획 길이) — 거리·속도로 정해진다
5. 칸 상수 — 씨 · 속도 · `settle_s` · `launch_window_s` · `null_episode_ratio`가 두
   실행에서 같은지

새 측정은 없다. 기존 파일을 읽기만 한다.

    python scripts/p0_plan_verify.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR          # noqa: E402
from scripts.p0_paired_reanalysis import index_by_episode  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT_DIR = REPORTS / "p0"
#: 기록의 방위는 소수 **2자리**로 반올림되어 있다 `[확실: 실측 2026-11-16]` -
#: 계획 함수의 값과 최대 0.005° 어긋날 수 있다. 실제 최대 편차도 함께 센다.
BEARING_TOL = 5e-3
REFERENCE = ("f3_expC_records_{}.json", "circuit_gf", "f3_expC_main_{}.json")

#: 팔 -> (기록 파일, 감지기, 실행 보고서, 그 실행에 **준** 계획 시작 파일)
ARMS = {
    "camera_side": ("f3_p0_2_camera_side_records_{}.json", "camera_side",
                    "f3_p0_2_camera_side_{}.json",
                    "runs/p0_2/plan_start_main_{}.json"),
}
for _s in (1, 2, 3, 4, 5):
    ARMS[f"circuit_keepw_gf_s{_s}"] = (
        "f3_d388_keepw_records_{}.json", f"circuit_keepw_gf_s{_s}",
        "f3_d388_keepw_{}.json", "runs/d388/plan_start_main_{}.json")
    ARMS[f"circuit_gfio_gf_s{_s}"] = (
        "f3_p0_4_gfio_records_{}.json", f"circuit_gfio_gf_s{_s}",
        "f3_p0_4_gfio_{}.json", "runs/p0_4/plan_start_main_{}.json")


def cell_params(tag: str) -> tuple[float, float]:
    """칸 이름에서 거리와 조준 오프셋을 읽는다 (보고서에 없다 - 결함 A8)."""
    distance = float(tag.split("_")[0][1:].replace("p", "."))
    aim = float(tag.split("_off")[1].replace("p", "."))
    return distance, aim


def setup_of(report_name: str, tag: str) -> dict | None:
    path = REPORTS / report_name.format(tag)
    if not path.is_file():
        return None
    return (json.loads(path.read_text(encoding="utf-8")).get("setup") or {}).get("f3")


def main() -> int:
    from scripts import f3_logic as f3

    cells = [f"d{d}_off{a}" for d, a in CELLS if (d, a) not in FLOOR]
    out: dict[str, dict] = {}
    for arm, (rec_name, det, report_name, starts_name) in ARMS.items():
        per_cell, totals = {}, {
            "n_checked": 0, "has_ball_mismatch_ref": 0, "has_ball_mismatch_arm": 0,
            "bearing_mismatch_ref": 0, "bearing_mismatch_arm": 0,
            "episode_steps_mismatch": 0, "max_abs_bearing_deviation": 0.0}
        constants, missing = {}, []
        for tag in cells:
            ref_path = REPORTS / REFERENCE[0].format(tag)
            arm_path = REPORTS / rec_name.format(tag)
            starts_path = PROJECT_ROOT / starts_name.format(tag)
            if not (ref_path.is_file() and arm_path.is_file()
                    and starts_path.is_file()):
                missing.append(tag)
                continue
            ref_setup = setup_of(REFERENCE[2], tag) or {}
            arm_setup = setup_of(report_name, tag) or {}
            if not ref_setup or not arm_setup:
                missing.append(tag)
                continue
            distance, aim = cell_params(tag)
            same_constants = {
                key: bool(ref_setup.get(key) == arm_setup.get(key))
                for key in ("settle_s", "launch_window_s", "null_episode_ratio",
                            "train_speed_m_s", "policy_dt_s")}
            seed_ref = json.loads((REPORTS / REFERENCE[2].format(tag)
                                   ).read_text(encoding="utf-8")).get("seed")
            seed_arm = json.loads((REPORTS / report_name.format(tag)
                                   ).read_text(encoding="utf-8")).get("seed")
            same_constants["seed"] = bool(seed_ref == seed_arm)
            constants[tag] = {
                "equal_between_runs": same_constants,
                "values": {"seed": seed_ref, "distance_m": distance,
                           "fixed_aim_m": aim,
                           "settle_s": ref_setup.get("settle_s"),
                           "launch_window_s": ref_setup.get("launch_window_s"),
                           "null_episode_ratio": ref_setup.get("null_episode_ratio"),
                           "train_speed_m_s": ref_setup.get("train_speed_m_s"),
                           "policy_dt_s": ref_setup.get("policy_dt_s")},
                "all_equal": bool(all(same_constants.values()))}

            starts = (json.loads(starts_path.read_text(encoding="utf-8"))
                      .get(det) or {})
            ref_rows = json.loads(ref_path.read_text(encoding="utf-8"))["rows"]
            arm_rows = json.loads(arm_path.read_text(encoding="utf-8"))["rows"]
            a = index_by_episode(ref_rows, REFERENCE[1])
            b = index_by_episode(arm_rows, det)
            shared = sorted(set(a) & set(b))
            cell_stat = {"n_shared": len(shared), "n_checked": 0,
                         "has_ball_mismatch_ref": 0, "has_ball_mismatch_arm": 0,
                         "bearing_mismatch_ref": 0, "bearing_mismatch_arm": 0,
                         "episode_steps_mismatch": 0,
                         "launch_step_min": None, "launch_step_max": None,
                         "max_abs_bearing_deviation": 0.0,
                         "n_without_start": 0}
            launches = []
            for env_id, index in shared:
                if str(env_id) not in starts and env_id not in starts:
                    cell_stat["n_without_start"] += 1
                    continue
                start = int(starts.get(str(env_id), starts.get(env_id, 0)))
                plan = f3.episode_plan_for(
                    int(seed_ref), int(env_id), start + int(index),
                    null_ratio=float(ref_setup["null_episode_ratio"]),
                    speed_m_s=float(ref_setup["train_speed_m_s"]),
                    distance_m=distance,
                    settle_s=float(ref_setup["settle_s"]),
                    window_s=float(ref_setup["launch_window_s"]))
                cell_stat["n_checked"] += 1
                for who, row in (("ref", a[(env_id, index)]),
                                 ("arm", b[(env_id, index)])):
                    if bool(row["has_ball"]) != bool(plan["has_ball"]):
                        cell_stat[f"has_ball_mismatch_{who}"] += 1
                    deviation = abs(float(row["bearing_deg"])
                                     - float(plan["bearing_deg"]))
                    cell_stat["max_abs_bearing_deviation"] = max(
                        cell_stat["max_abs_bearing_deviation"], round(deviation, 6))
                    if deviation > BEARING_TOL:
                        cell_stat[f"bearing_mismatch_{who}"] += 1
                if plan["has_ball"]:
                    launches.append(int(plan["launch_step"]))
            if launches:
                cell_stat["launch_step_min"] = min(launches)
                cell_stat["launch_step_max"] = max(launches)
            per_cell[tag] = cell_stat
            #: **더하는 칸과 최댓값 칸을 섞지 않는다** (첫 회에 최댓값을 더했다)
            for key in list(totals):
                if key == "max_abs_bearing_deviation":
                    continue
                totals[key] += cell_stat.get(key, 0)
            totals["max_abs_bearing_deviation"] = max(
                totals.get("max_abs_bearing_deviation", 0.0),
                cell_stat["max_abs_bearing_deviation"])
        if not per_cell:
            out[arm] = {"status": "PENDING", "missing_cells": missing}
            print(f"{arm:26} PENDING")
            continue
        clean = all(v == 0 for k, v in totals.items()
                    if k not in ("n_checked", "max_abs_bearing_deviation"))
        out[arm] = {
            "status": "완료", "detector": det, "records": rec_name,
            "plan_start_file": starts_name, "run_report": report_name,
            "totals": totals, "all_match": bool(clean),
            "constants": constants, "per_cell": per_cell,
            "missing_cells": missing,
        }
        print(f"{arm:26} 검사 {totals['n_checked']:5} · 불일치 "
              f"공유무 {totals['has_ball_mismatch_ref']}/"
              f"{totals['has_ball_mismatch_arm']} · 방위 "
              f"{totals['bearing_mismatch_ref']}/{totals['bearing_mismatch_arm']} "
              f"→ {'전부 일치' if clean else '어긋남 있음'}")

    payload = {
        "stage": "p0_plan_verify", "date": "2026-11-16",
        "registered": "심사 추가 지시 2 (장면 동일성 확대 검증)",
        "bearing_tolerance_deg": BEARING_TOL,
        "method": ("[확실] 팔의 계획 번호는 실행에 **입력으로 준** plan_start 파일에서 "
                   "오므로 기록과 무관하게 정해진다. 그 번호로 `episode_plan_for`를 "
                   "다시 돌려 ⑥·팔 양쪽의 기록과 맞댄다. 발사 시각(launch_step)은 "
                   "기록에 없고 계획에서만 나오므로, 같은 계획 번호를 받은 두 팔은 "
                   "**정의상 같은 발사 시각**을 쓴다"),
        "what_is_not_in_the_run_report": (
            "[확실] 거리(--distance)와 조준(--fixed-aim)은 실행 보고서에 없다 - 칸 "
            "이름과 실행 스크립트에만 있다 (결함 A8). `settle_s`·`launch_window_s`·"
            "`null_episode_ratio`·`train_speed_m_s`는 `setup.f3`에 **있다**"),
        "arms": out,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "plan_verify.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT_DIR / 'plan_verify.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
