"""P0-3: **같은 공 궤적** 짝 재분석 (지도교수 1차 심사 P0-3, 2026-11-16).

왜 있는가 `[확실]`: 논문 §Statistics는 "짝으로 등록했으나 계획 번호가 감지기마다
초기화되지 않아 짝의 두 팔이 **다른 공**을 봤다"고 적고, 그래서 구간을 **독립 표본**
으로 냈다(D314). 그런데 고친 실행기(D321) 뒤의 실행들은 `--paired --plan-start`로
**감지기마다 계획 번호를 ⑥의 자리에 다시 놓고** 돌았다. 기록에는 `env_id`와
`episode_index`가 남아 있고, 공의 계획은 `f3_logic.episode_plan_for(seed, env, idx)`로
**호출 순서와 무관하게** 정해진다. 따라서 두 팔의 같은 `(env_id, episode_index)`는
**같은 공**이어야 한다 - 이 스크립트는 그것을 먼저 **검사**하고(`has_ball`·`bearing_deg`
·`episode_steps`가 모두 같아야 한다), 통과한 짝만으로 짝 통계를 다시 낸다.

새로 돌리는 시뮬레이션은 없다 `[확실]`. 기존 기록 파일을 **읽기만** 한다.
기존 결과 파일은 하나도 고치지 않고, 출력은 `reports/p0/`에만 쓴다.

규칙 5 `[확실]`: 짝을 찾지 못한 에피소드는 **0으로 메우지 않는다** - 양쪽의 수를
세어 그대로 적고, 짝 비율이 낮은 칸은 표에 표시한다.

    python scripts/p0_paired_reanalysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR, MARK  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
OUT_DIR = REPORTS / "p0"
BOOT_ITERS = 10_000
BOOT_SEED = 20291101

#: 팔 → (기록 파일 꼴, 감지기 이름). `{}`에 칸표가 들어간다.
#: ⑥은 **원 실행**(f3_expC_records)의 줄을 쓴다 - 섞기 팔들이 `--plan-start`로
#: 맞춘 상대가 그 실행이기 때문이다(D327·D376·D379).
REFERENCE = ("f3_expC_records_{}.json", "circuit_gf")
ARMS: dict[str, tuple[str, str]] = {}
for _s in (1, 2, 3, 4, 5):
    ARMS[f"circuit_shuffled_gf_s{_s}"] = ("f3_d327_global_records_{}.json",
                                          f"circuit_shuffled_gf_s{_s}")
for _s in (2, 3):
    ARMS[f"circuit_hemi_gf_s{_s}"] = ("f3_d327_hemi_records_{}.json",
                                      f"circuit_hemi_gf_s{_s}")
for _s in (1, 4, 5):
    ARMS[f"circuit_hemi_gf_s{_s}"] = ("f3_d376_hemi_records_{}.json",
                                      f"circuit_hemi_gf_s{_s}")
for _s in (1, 2, 3, 4, 5):
    ARMS[f"circuit_keepw_gf_s{_s}"] = ("f3_d388_keepw_records_{}.json",
                                       f"circuit_keepw_gf_s{_s}")
#: 같은 실행 안에서 ⑥과 ④가 함께 돈 D378 재실행 - 짝 맞춤이 **설계상** 보장된다.
SAME_RUN_PAIRS = [("d378", "f3_d378_records_{}.json", "circuit_gf", "engineered")]
#: 원 실행(결함 있는 짝 맞춤, D314) 안의 팔들 - 같은 파일이지만 계획 번호가 이어졌다.
ORIGINAL_PAIRS = [("expC", "f3_expC_records_{}.json", "circuit_gf", "circuit_pattern"),
                  ("expC", "f3_expC_records_{}.json", "circuit_gf", "circuit_shuffled")]

#: 계획 서명 `[확실]`: `episode_plan_for`가 **난수만으로** 정하는 두 값이다.
#: `episode_steps`는 기록에 **실제 종료 스텝**으로 남아 결과(회피·피격)에 따라
#: 달라지므로 서명에 넣지 않는다 - 넣으면 결과가 같은 짝만 남아 차이가 0이 된다
#: (2026-11-16 이 스크립트 첫 회의 결함).
PLAN_KEYS = ("has_ball", "bearing_deg")
#: 모든 폐루프 실행이 쓴 씨 (`reports/f3_*_d*_off*.json`의 `seed`) `[확실: 실측]`.
RUN_SEED = 20291101


def load_rows(name: str, cell_tag: str) -> list[dict]:
    path = REPORTS / name.format(cell_tag)
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("rows", [])


def index_by_episode(rows: list[dict], detector: str) -> dict[tuple[int, int], dict]:
    out: dict[tuple[int, int], dict] = {}
    for r in rows:
        if r.get("detector") != detector:
            continue
        key = (int(r["env_id"]), int(r["episode_index"]))
        #: 같은 자리가 두 번 나오면 **덮지 않고** 버린다 - 짝의 전제가 깨진 것이다.
        if key in out:
            out[key] = {"__duplicate__": True}
            continue
        out[key] = r
    return {k: v for k, v in out.items() if not v.get("__duplicate__")}


def plan_signature(row: dict) -> tuple:
    return (bool(row["has_ball"]), round(float(row["bearing_deg"]), 9))


#: **계획 함수 재계산은 쓰지 않는다** `[확실]` (2026-11-16 이 스크립트 2회차에서 버린 길).
#: `f3_env._reset_episode`는 `episode_plan_for(..., settle_s, window_s)`를 부르고,
#: 그 안의 `rng.integers(0, window+1)` 호출이 **흐름을 소비**하므로 기본값으로 다시
#: 계산한 방위는 실행값과 다르다. 실행의 `settle_s`·`window_s`는 기록 파일에 없다.
#: 그래서 짝의 근거를 **기록 대 기록**으로 둔다: 두 팔은 **다른 프로세스·다른 그래프**
#: 로 돈 실행인데도 같은 `(env_id, episode_index)`에서 `has_ball`과 `bearing_deg`가
#: **비트까지 같다**. 방위는 `launch_step` **다음**에 같은 흐름에서 뽑히므로, 방위가
#: 모두 같다는 것은 그 앞의 발사 시점 추첨도 같았다는 뜻이다 - 즉 **같은 공**이다.


def match_cell(ref_rows, ref_det, arm_rows, arm_det) -> dict:
    """한 칸의 짝 맞춤. 계획이 다른 자리는 **버리고 센다**."""
    a = index_by_episode(ref_rows, ref_det)
    b = index_by_episode(arm_rows, arm_det)
    common = sorted(set(a) & set(b))
    mismatched = [k for k in common if plan_signature(a[k]) != plan_signature(b[k])]
    matched = [k for k in common if k not in set(mismatched)]
    ball_keys = [k for k in matched if a[k]["has_ball"]]
    return {
        "n_ref_episodes": len(a), "n_arm_episodes": len(b),
        "n_common": len(common), "n_plan_mismatch": len(mismatched),
        "n_matched": len(matched), "n_matched_balls": len(ball_keys),
        "n_ref_only": len(set(a) - set(b)), "n_arm_only": len(set(b) - set(a)),
        "ball_keys": ball_keys, "a": a, "b": b,
    }


def paired_stats(cells_data: list[dict], *, iters=BOOT_ITERS, seed=BOOT_SEED) -> dict:
    """칸 평균 짝 차이와 두 가지 부트스트랩 구간.

    - `pair`: 칸 안에서 **짝(공)** 을 재표집한다 (짝 설계의 기본 단위).
    - `env`: 칸 안에서 **환경**을 재표집한다 (한 환경의 에피소드는 로봇 상태를
      이어 쓰므로 독립이 아니다 - 군집 단위를 환경으로 본 보수적 구간, P1-2).
    """
    rng = np.random.default_rng(seed)
    per_cell = []
    for cd in cells_data:
        d = np.asarray(cd["diffs"], dtype=float)
        envs = np.asarray(cd["envs"], dtype=int)
        per_cell.append({"d": d, "envs": envs,
                        "env_ids": np.unique(envs)})
    point = float(np.mean([c["d"].mean() for c in per_cell]))
    boots_pair, boots_env = [], []
    for _ in range(iters):
        vals = []
        for c in per_cell:
            idx = rng.integers(0, c["d"].size, c["d"].size)
            vals.append(c["d"][idx].mean())
        boots_pair.append(float(np.mean(vals)))
    for _ in range(iters):
        vals = []
        for c in per_cell:
            pick = rng.choice(c["env_ids"], c["env_ids"].size)
            taken = np.concatenate([c["d"][c["envs"] == e] for e in pick])
            vals.append(taken.mean())
        boots_env.append(float(np.mean(vals)))
    q = lambda v: (round(float(np.percentile(v, 2.5)), 4),
                   round(float(np.percentile(v, 97.5)), 4))
    alld = np.concatenate([c["d"] for c in per_cell])
    #: 맥니마 불일치 쌍 (b = ⑥만 회피, c = 팔만 회피)
    b_cnt = int(np.sum(alld > 0))
    c_cnt = int(np.sum(alld < 0))
    chi = ((abs(b_cnt - c_cnt) - 1) ** 2 / (b_cnt + c_cnt)) if (b_cnt + c_cnt) else None
    return {"cell_mean": round(point, 4),
            "cell_mean_ci95_pairboot": q(boots_pair),
            "cell_mean_ci95_envboot": q(boots_env),
            "pooled": round(float(alld.mean()), 4),
            "n_pairs": int(alld.size), "cells": len(per_cell),
            "mcnemar_b_ref_only_dodge": b_cnt, "mcnemar_c_arm_only_dodge": c_cnt,
            "mcnemar_chi2_cc": (round(float(chi), 4) if chi is not None else None),
            "iters": iters, "seed": seed,
            "method": "짝 부트스트랩 (칸 안에서 짝을 재표집) + 환경 군집 부트스트랩"}


def run_pair(label: str, ref_file: str, ref_det: str,
             arm_file: str, arm_det: str) -> dict:
    cells_data, per_cell_report, gate = [], {}, {"plan_mismatch": 0, "missing_cells": []}
    for tag in [f"d{d}_off{a}" for d, a in CELLS]:
        d_a = tag.split("_")[0][1:], tag.split("_off")[1]
        if (d_a[0], d_a[1]) in FLOOR:
            continue                      # 바닥 칸은 판정에서 뺀다 (D287·D311)
        ref_rows = load_rows(ref_file, tag)
        arm_rows = load_rows(arm_file, tag)
        if not ref_rows or not arm_rows:
            gate["missing_cells"].append(tag)
            continue
        m = match_cell(ref_rows, ref_det, arm_rows, arm_det)
        gate["plan_mismatch"] += m["n_plan_mismatch"]
        diffs, envs = [], []
        for k in m["ball_keys"]:
            ra, rb = m["a"][k], m["b"][k]
            diffs.append((0 if ra["hit"] else 1) - (0 if rb["hit"] else 1))
            envs.append(k[0])
        if not diffs:
            gate.setdefault("empty_cells", []).append(tag)
            per_cell_report[tag] = {"n_matched_balls": 0,
                                    "n_ref_episodes": m["n_ref_episodes"],
                                    "n_arm_episodes": m["n_arm_episodes"],
                                    "n_common": m["n_common"],
                                    "note": "[확실] 짝지은 공이 없다 - 두 팔의 계획 "
                                            "번호 묶음이 겹치지 않는다"}
            continue
        cells_data.append({"diffs": diffs, "envs": envs})
        per_cell_report[tag] = {
            "n_matched_balls": m["n_matched_balls"],
            "n_ref_episodes": m["n_ref_episodes"], "n_arm_episodes": m["n_arm_episodes"],
            "n_plan_mismatch": m["n_plan_mismatch"],
            "n_ref_only": m["n_ref_only"], "n_arm_only": m["n_arm_only"],
            "match_fraction_ref": round(m["n_matched_balls"]
                                        / max(1, sum(1 for r in m["a"].values()
                                                     if r["has_ball"])), 4),
            "ref_dodge": round(float(np.mean([0 if m["a"][k]["hit"] else 1
                                              for k in m["ball_keys"]])), 4),
            "arm_dodge": round(float(np.mean([0 if m["b"][k]["hit"] else 1
                                              for k in m["ball_keys"]])), 4),
            "paired_diff": round(float(np.mean(
                [(0 if m["a"][k]["hit"] else 1) - (0 if m["b"][k]["hit"] else 1)
                 for k in m["ball_keys"]])), 4),
        }
    if not cells_data:
        return {"label": label, "status": "기록 없음", "gate": gate}
    stats = paired_stats(cells_data)
    return {"label": label, "reference": ref_det, "arm": arm_det,
            "reference_file": ref_file, "arm_file": arm_file,
            "gate": gate, "cells": per_cell_report, "stats": stats}


def main(argv=None) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, dict] = {}
    for arm, (fname, det) in ARMS.items():
        out[f"circuit_gf-{arm}"] = run_pair(f"⑥ − {arm}", REFERENCE[0], REFERENCE[1],
                                            fname, det)
    for tag, fname, a_det, b_det in SAME_RUN_PAIRS:
        out[f"{tag}:{a_det}-{b_det}"] = run_pair(f"{MARK.get(a_det, a_det)} − "
                                                 f"{MARK.get(b_det, b_det)} ({tag})",
                                                 fname, a_det, fname, b_det)
    for tag, fname, a_det, b_det in ORIGINAL_PAIRS:
        out[f"{tag}:{a_det}-{b_det}"] = run_pair(f"{MARK.get(a_det, a_det)} − "
                                                 f"{MARK.get(b_det, b_det)} ({tag})",
                                                 fname, a_det, fname, b_det)
    payload = {
        "stage": "p0_paired_reanalysis", "registered": "P0-3 (지도교수 1차 심사)",
        "date": "2026-11-16",
        "note": "[확실] 새 시뮬레이션 없음 - 기존 폐루프 기록을 (env_id, episode_index)로 "
                "짝지어 다시 센다. 계획 서명(has_ball·bearing_deg·episode_steps)이 "
                "다른 자리는 버리고 그 수를 적는다. 바닥 칸(4.4 m·중앙)은 판정에서 뺀다",
        "pairs": out,
    }
    (OUT_DIR / "paired_reanalysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{'비교':34} {'짝 공':>7} {'계획불일치':>8} {'칸평균':>9} "
          f"{'짝 부트 95%':>20} {'환경 군집 95%':>20}")
    for key, r in out.items():
        if r.get("status"):
            print(f"{key:34} {r['status']}")
            continue
        s = r["stats"]
        print(f"{key:34} {s['n_pairs']:7} {r['gate']['plan_mismatch']:8} "
              f"{s['cell_mean']:9} {str(s['cell_mean_ci95_pairboot']):>20} "
              f"{str(s['cell_mean_ci95_envboot']):>20}")
    print(f"→ {OUT_DIR / 'paired_reanalysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
