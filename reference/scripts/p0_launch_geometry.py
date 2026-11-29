"""**계획 동일성**과 **실제 궤적 동일성**을 가른다 (심사 추가 지시 1, 2026-11-17).

무엇이 다른가 `[확실]`:

- **계획**(scene plan)은 `episode_plan_for(씨, 환경, 계획번호)`가 정하는
  `has_ball` · `launch_step` · `bearing_deg` · 계획 길이다. 두 팔이 같은 계획
  번호를 받으면 이 네 값은 **정의상 같다**(`p0_plan_verify.py`가 확인했다).
- **실제 발사 기하**(realised launch)는 그 계획을 **로봇의 그 순간 자세**에
  얹어 만든다. 이 모듈은 계획에서 **머리 기준 좌표**로 나오는 부분을 다시 계산해
  두 팔이 같음을 보이고, **같을 수 없는 부분**을 이름과 크기로 적는다.

머리 기준으로 **계획이 정하는 것** (두 팔이 같다):

- 발사 위치 오프셋 `launch_xy(bearing, distance)` — 머리 정면을 +x로 둔 좌표
- 발사 속도 `launch_velocity(bearing, speed)` — 같은 틀
- 조준 오프셋의 **설계값** `couple_offset_to_bearing(fixed_aim, bearing)`

**계획이 정하지 않는 것** (두 팔이 다를 수 있다) `[확실: 코드 확인]`:

1. **투수 오차** `aim_noise_dy` — `f3.aim_noise(self.rng, σ)`로 **환경의 전역 난수**
   에서 뽑는다(`scripts/f3_env.py`). 에피소드 난수가 아니므로 **짝의 일부가 아니다**.
   σ는 실행 보고서의 `aim_noise_sigma_m`에 있다.
2. **선행 조준** `aim_lead_x/y` — 최근 `lead_window_s` 동안의 **로봇 속도**로 정한다.
   감지기가 다르면 로봇이 다르게 움직이므로 **처치의 결과**다.
3. **세계 좌표** — 발사 위치·속도는 로봇의 그 순간 **요(yaw)와 위치**에 얹힌다.
   머리 기준 기하는 같아도 세계 좌표는 다를 수 있다. 감지기가 보는 것은 **머리
   기준** 기하이므로, 이 차이는 감지기 입력을 바꾸지 않는다 `[추정]`.

그래서 **"같은 공"은 "같은 계획과 같은 머리 기준 발사 기하"를 뜻하고, "같은 세계
궤적"을 뜻하지 않는다** — 원고에 그렇게 적는다.

새 측정은 없다. 기록과 실행 보고서를 읽고 계획 함수를 다시 돌릴 뿐이다.

    python scripts/p0_launch_geometry.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR              # noqa: E402
from scripts.p0_paired_reanalysis import index_by_episode   # noqa: E402
from scripts.p0_plan_verify import ARMS, REFERENCE, cell_params, setup_of  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT_DIR = REPORTS / "p0"
#: 머리 기준 기하는 계획과 칸 상수만으로 정해지므로 **비트까지** 같아야 한다
GEOMETRY_TOL = 1e-12


def main() -> int:
    from scripts import f1_logic as f1
    from scripts import f3_logic as f3

    cells = [f"d{d}_off{a}" for d, a in CELLS if (d, a) not in FLOOR]
    out: dict[str, dict] = {}
    for arm, (rec_name, det, report_name, starts_name) in ARMS.items():
        per_cell, totals = {}, {"n_balls": 0, "offset_mismatch": 0,
                                "velocity_mismatch": 0, "aim_mismatch": 0}
        ranges = {"launch_x_m": [], "launch_y_m": [], "speed_m_s": [],
                  "aim_dy_m": []}
        noise_sigma, missing = set(), []
        for tag in cells:
            ref_path = REPORTS / REFERENCE[0].format(tag)
            arm_path = REPORTS / rec_name.format(tag)
            starts_path = PROJECT_ROOT / starts_name.format(tag)
            setup = setup_of(REFERENCE[2], tag)
            arm_setup = setup_of(report_name, tag)
            if not (ref_path.is_file() and arm_path.is_file()
                    and starts_path.is_file() and setup and arm_setup):
                missing.append(tag)
                continue
            noise_sigma.add(float(setup.get("aim_noise_sigma_m", -1)))
            noise_sigma.add(float(arm_setup.get("aim_noise_sigma_m", -1)))
            distance, aim = cell_params(tag)
            speed = float(setup["train_speed_m_s"])
            starts = (json.loads(starts_path.read_text(encoding="utf-8"))
                      .get(det) or {})
            a = index_by_episode(json.loads(ref_path.read_text(encoding="utf-8"))["rows"],
                                 REFERENCE[1])
            b = index_by_episode(json.loads(arm_path.read_text(encoding="utf-8"))["rows"],
                                 det)
            stat = {"n_balls": 0, "offset_mismatch": 0, "velocity_mismatch": 0,
                    "aim_mismatch": 0}
            for env_id, index in sorted(set(a) & set(b)):
                if str(env_id) not in starts and env_id not in starts:
                    continue
                row_ref, row_arm = a[(env_id, index)], b[(env_id, index)]
                if not row_ref["has_ball"]:
                    continue
                stat["n_balls"] += 1
                #: 머리 기준 기하는 **기록된 방위**로 계산한다 - 두 팔의 방위가
                #: 같다는 것은 이미 확인했으므로, 여기서는 **같은 값이 나오는지**를
                #: 양쪽에서 따로 계산해 맞댄다 (계산 경로까지 같은지 보는 검사다).
                geo = {}
                for who, row in (("ref", row_ref), ("arm", row_arm)):
                    bearing = float(row["bearing_deg"])
                    lx, ly = f1.launch_xy(bearing, distance)
                    vx, vy = f1.launch_velocity(bearing, speed)
                    dy = f3.couple_offset_to_bearing(aim, bearing,
                                                     str(setup.get("coupling",
                                                                   "coincide")))
                    geo[who] = (lx, ly, vx, vy, dy)
                if abs(geo["ref"][0] - geo["arm"][0]) > GEOMETRY_TOL \
                        or abs(geo["ref"][1] - geo["arm"][1]) > GEOMETRY_TOL:
                    stat["offset_mismatch"] += 1
                if abs(geo["ref"][2] - geo["arm"][2]) > GEOMETRY_TOL \
                        or abs(geo["ref"][3] - geo["arm"][3]) > GEOMETRY_TOL:
                    stat["velocity_mismatch"] += 1
                if abs(geo["ref"][4] - geo["arm"][4]) > GEOMETRY_TOL:
                    stat["aim_mismatch"] += 1
                lx, ly, vx, vy, dy = geo["ref"]
                ranges["launch_x_m"].append(lx)
                ranges["launch_y_m"].append(ly)
                ranges["speed_m_s"].append((vx ** 2 + vy ** 2) ** 0.5)
                ranges["aim_dy_m"].append(dy)
            per_cell[tag] = stat
            for key in totals:
                totals[key] += stat[key]
        if not per_cell:
            out[arm] = {"status": "PENDING", "missing_cells": missing}
            print(f"{arm:26} PENDING")
            continue

        def span(values):
            return (None if not values else
                    {"min": round(min(values), 6), "max": round(max(values), 6),
                     "n": len(values)})

        out[arm] = {
            "status": "완료",
            "plan_determined_geometry_identical": bool(
                totals["offset_mismatch"] == 0 and totals["velocity_mismatch"] == 0
                and totals["aim_mismatch"] == 0),
            "totals": totals,
            "head_frame_ranges": {k: span(v) for k, v in ranges.items()},
            "aim_noise_sigma_m": sorted(noise_sigma),
            "per_cell": per_cell, "missing_cells": missing,
        }
        print(f"{arm:26} 공 {totals['n_balls']:5} · 머리 기준 기하 불일치 "
              f"{totals['offset_mismatch']}/{totals['velocity_mismatch']}/"
              f"{totals['aim_mismatch']} (위치/속도/조준)")

    payload = {
        "stage": "p0_launch_geometry", "date": "2026-11-17",
        "registered": "D397 (사후 분석) · 심사 추가 지시 1",
        "analysis_status": "사후(탐색적) — 자료를 본 뒤 정한 분석이다",
        "what_is_identical": (
            "[확실] 계획이 정하는 것: has_ball · launch_step · bearing_deg · 계획 길이, "
            "그리고 그것으로 정해지는 **머리 기준** 발사 위치·속도·조준 설계값"),
        "what_is_not_identical": {
            "aim_noise": "[확실: 코드] f3_env가 `self.rng`(환경 전역 난수)에서 뽑는다 - "
                         "에피소드 난수가 아니므로 짝의 일부가 아니다. σ는 "
                         "`aim_noise_sigma_m`",
            "lead_aim": "[확실: 코드] 최근 로봇 속도로 정한다 - 감지기가 다르면 다르다. "
                        "**처치의 결과**이므로 통제 대상이 아니다",
            "world_frame": "[확실: 코드] 발사 위치·속도는 로봇의 그 순간 요·위치에 "
                           "얹힌다. 감지기가 보는 것은 머리 기준 기하이므로 이 차이는 "
                           "감지기 입력을 바꾸지 않는다 [추정]",
            "not_recorded": "[확실] 실제 발사 위치·속도·조준점은 에피소드 기록에 "
                            "**없다**. 그래서 실제 궤적 동일성은 기존 자료로 "
                            "**검증할 수 없다** - 새 실행에서 기록해야 한다",
        },
        "consequence": (
            "[추정] 투수 오차(σ)는 팔과 무관한 잡음이므로 짝 차이를 **치우치게 하지 "
            "않고 분산을 키운다**. 짝 구간이 독립 구간보다 거의 좁아지지 않은 관찰과 "
            "방향이 맞는다"),
        "arms": out,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "launch_geometry.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT_DIR / 'launch_geometry.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
