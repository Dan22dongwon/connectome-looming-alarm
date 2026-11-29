"""P0-2 · P0-4 결과 표: ⑥ · ⑧ · (g)를 **같은 공**에서 네 축으로 맞댄다.

지시 1·2·8 `[확실]`: 회피율만 보지 않는다. 폐루프 기록에서 **방향 정확도 · 경보
선행시간 · 헛경보**를 같은 에피소드 묶음에서 함께 센다.

- 회피율 = 공이 있던 에피소드 가운데 맞지 않은 것 (`f3_expC_table.cell_flags`와 같다)
- 방향 정확도 = **경보가 켜진 공** 가운데 `direction_correct`인 것
- 선행시간 = 경보 순간의 `remaining_s` (경보가 켜진 공만, 중앙값)
- 헛경보 = **공 없는** 에피소드 가운데 경보가 켜진 것

짝은 `(env_id, episode_index)`로 맞추고, 계획 서명(`has_ball`·`bearing_deg`)이
다른 자리는 버리고 그 수를 적는다. 짝을 못 찾은 에피소드는 **0으로 메우지 않는다**
(규칙 5).

새 측정은 없다 - 기록 파일을 읽기만 한다. 아직 돌지 않은 팔은 **PENDING**으로 적는다.

    python scripts/p0_new_arms_table.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.f3_expC_table import CELLS, FLOOR          # noqa: E402
from scripts.p0_paired_reanalysis import (              # noqa: E402
    BOOT_ITERS, BOOT_SEED, index_by_episode, plan_signature)

REPORTS = PROJECT_ROOT / "reports"
OUT_DIR = REPORTS / "p0"
REFERENCE = ("f3_expC_records_{}.json", "circuit_gf")

#: 이번 회차에 새로 돈 팔. 기록이 없으면 PENDING으로 적는다.
NEW_ARMS = {
    "camera_side": ("f3_p0_2_camera_side_records_{}.json", "camera_side",
                    "⑧ 좌우 전용 기준선 (각크기 경보 + 덩어리 방위)"),
}
for _s in (1, 2, 3, 4, 5):
    NEW_ARMS[f"circuit_gfio_gf_s{_s}"] = (
        "f3_p0_4_gfio_records_{}.json", f"circuit_gfio_gf_s{_s}",
        f"(g) 입력량 보존 좌우 교차 섞기 시드 {_s}")
#: 팔마다 ⑥의 기록을 어디서 읽는가. ④는 **같은 실행(D378)** 안의 ⑥과 짝지어야 한다 -
#: D378은 ⑥과 ④를 **각자의 원 실행 장면**에 맞춰 다시 돌린 회이므로, 원 실행의 ⑥
#: 기록과는 계획 번호가 겹치지 않는다 `[확실]`.
REFERENCE_OVERRIDE = {"engineered": ("f3_d378_records_{}.json", "circuit_gf")}
#: 비교의 맥락으로 함께 싣는 기존 팔 (같은 공 짝이 이미 확인된 것)
CONTEXT_ARMS = {
    "circuit_shuffled_gf_s3": ("f3_d327_global_records_{}.json",
                               "circuit_shuffled_gf_s3", "전역 섞기 s3 (최대 차)"),
    "circuit_keepw_gf_s2": ("f3_d388_keepw_records_{}.json", "circuit_keepw_gf_s2",
                            "가중치 보존 전역 섞기 s2 (최대 차)"),
    "circuit_hemi_gf_s4": ("f3_d376_hemi_records_{}.json", "circuit_hemi_gf_s4",
                           "반구 보존 섞기 s4"),
    "engineered": ("f3_d378_records_{}.json", "engineered", "④ η 함수 감지기"),
}


def verdict_cells() -> list[str]:
    return [f"d{d}_off{a}" for d, a in CELLS if (d, a) not in FLOOR]


def load_rows(name: str, tag: str) -> list[dict]:
    path = REPORTS / name.format(tag)
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("rows", [])


def axes_from(rows: list[dict]) -> dict:
    """한 묶음의 네 축. 분모를 **그대로** 적는다 (규칙 5)."""
    balls = [r for r in rows if r["has_ball"]]
    nulls = [r for r in rows if not r["has_ball"]]
    alarmed = [r for r in balls if r["alarmed"]]
    leads = [float(r["remaining_s"]) for r in alarmed
             if r.get("remaining_s") is not None]
    return {
        "n_ball": len(balls), "n_null": len(nulls),
        "dodge": (round(float(np.mean([0 if r["hit"] else 1 for r in balls])), 4)
                  if balls else None),
        "alarm_rate": (round(len(alarmed) / len(balls), 4) if balls else None),
        "direction_accuracy": (
            round(float(np.mean([1 if r["direction_correct"] else 0
                                 for r in alarmed])), 4) if alarmed else None),
        "n_direction_judged": len(alarmed),
        "lead_median_s": (round(float(np.median(leads)), 4) if leads else None),
        "n_lead": len(leads),
        "false_alarm_rate": (round(float(np.mean([1 if r["alarmed"] else 0
                                                  for r in nulls])), 4)
                             if nulls else None),
    }


def paired_dodge(ref_rows, ref_det, arm_rows, arm_det, rng) -> tuple:
    """짝지은 공의 회피 차이와 양쪽 묶음."""
    a = index_by_episode(ref_rows, ref_det)
    b = index_by_episode(arm_rows, arm_det)
    common = sorted(set(a) & set(b))
    mismatch = [k for k in common if plan_signature(a[k]) != plan_signature(b[k])]
    matched = [k for k in common if k not in set(mismatch)]
    balls = [k for k in matched if a[k]["has_ball"]]
    diffs = [(0 if a[k]["hit"] else 1) - (0 if b[k]["hit"] else 1) for k in balls]
    return (diffs, [k[0] for k in balls], len(mismatch),
            [a[k] for k in matched], [b[k] for k in matched])


def main() -> int:
    cells = verdict_cells()
    out = {"stage": "p0_new_arms_table", "date": "2026-11-16",
           "registered": "D395 (P0-2) · D396 (P0-4)", "cells": cells, "arms": {}}
    rng = np.random.default_rng(BOOT_SEED)

    #: ⑥ 자신의 네 축 (짝 묶음이 팔마다 조금 다르므로 팔별로 다시 센다)
    for arm, (fname, det, label) in {**NEW_ARMS, **CONTEXT_ARMS}.items():
        per_cell, cells_data, ref_pool, arm_pool, mismatch_total = {}, [], [], [], 0
        missing = []
        ref_file, ref_det = REFERENCE_OVERRIDE.get(arm, REFERENCE)
        for tag in cells:
            ref_rows = load_rows(ref_file, tag)
            arm_rows = load_rows(fname, tag)
            if not ref_rows or not arm_rows:
                missing.append(tag)
                continue
            diffs, envs, mism, ref_matched, arm_matched = paired_dodge(
                ref_rows, ref_det, arm_rows, det, rng)
            mismatch_total += mism
            if not diffs:
                missing.append(tag)
                continue
            cells_data.append({"diffs": np.asarray(diffs, dtype=float),
                               "envs": np.asarray(envs, dtype=int)})
            ref_pool.extend(ref_matched)
            arm_pool.extend(arm_matched)
            per_cell[tag] = {
                "n_paired_balls": len(diffs),
                "reference": axes_from(ref_matched),
                "arm": axes_from(arm_matched),
                "paired_dodge_diff": round(float(np.mean(diffs)), 4),
            }
        if not cells_data:
            out["arms"][arm] = {"label": label, "status": "PENDING",
                                "note": "[확실] 폐루프 기록이 아직 없다 - 결과를 "
                                        "적지 않는다", "missing_cells": missing}
            print(f"{arm:26} PENDING")
            continue
        point = float(np.mean([c["diffs"].mean() for c in cells_data]))
        boots = []
        for _ in range(BOOT_ITERS):
            boots.append(float(np.mean([
                c["diffs"][rng.integers(0, c["diffs"].size, c["diffs"].size)].mean()
                for c in cells_data])))
        ci = (round(float(np.percentile(boots, 2.5)), 4),
              round(float(np.percentile(boots, 97.5)), 4))
        #: **칸 평균과 공 합산은 다른 값이다** `[확실]`. 칸 평균은 칸마다 같은 무게를
        #: 주는 등록된 가중(D311)이고, 공 합산은 칸의 공 수로 가중한다. 두 값의 차는
        #: 칸의 **공 수와 칸 차이의 상관**에서 온다 - 둘 다 적고 차이를 설명한다.
        counts = np.asarray([c["diffs"].size for c in cells_data], dtype=float)
        cell_diffs = np.asarray([c["diffs"].mean() for c in cells_data], dtype=float)
        pooled_diff = float((cell_diffs * counts).sum() / counts.sum())
        correlation = (float(np.corrcoef(counts, cell_diffs)[0, 1])
                       if counts.size > 2 and counts.std() > 0 else None)
        out["arms"][arm] = {
            "label": label, "status": "완료",
            "pooled_dodge_diff": round(pooled_diff, 4),
            "cell_minus_pooled": round(point - pooled_diff, 4),
            "cell_ball_counts": [int(x) for x in counts],
            "weight_vs_difference_correlation": (round(correlation, 4)
                                                 if correlation is not None else None),
            "weighting_note": ("[확실] 칸 평균(등록된 가중, D311)은 칸마다 같은 무게를 "
                               "주고 공 합산은 칸의 공 수로 가중한다. 공이 많은 칸의 "
                               "차이가 작으면 공 합산이 칸 평균보다 작아진다"),
            "records": fname, "detector": det,
            "reference_records": ref_file, "reference_detector": ref_det,
            "n_cells": len(cells_data), "missing_cells": missing,
            "plan_mismatch": mismatch_total,
            "paired_cell_mean": round(point, 4), "paired_ci95": ci,
            "excludes_zero": bool(not (ci[0] <= 0 <= ci[1])),
            "pooled_reference": axes_from(ref_pool),
            "pooled_arm": axes_from(arm_pool),
            "per_cell": per_cell,
        }
        print(f"{arm:26} 칸 {len(cells_data)} · 짝 차 {point:+.4f} {ci} · "
              f"계획 불일치 {mismatch_total}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "new_arms_table.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    lines = ["# P0-2 · P0-4 결과 — ⑥ 대 ⑧ 대 (g), 같은 공에서 네 축", "",
             "부호: 양수 = ⑥(원래 배선)이 더 많이 피한다. 판정 7칸 칸 평균.",
             "방향 정확도·선행시간은 **경보가 켜진 공**만, 헛경보는 **공 없는 "
             "에피소드**가 분모다.", "",
             "| 팔 | 상태 | 짝 공 | ⑥ 회피 | 팔 회피 | 짝 차 | 95 % | "
             "⑥ 방향 | 팔 방향 | ⑥ 선행 | 팔 선행 | ⑥ 헛경보 | 팔 헛경보 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, rec in out["arms"].items():
        if rec["status"] == "PENDING":
            lines.append(f"| {rec['label']} | **PENDING** | - | - | - | - | - | - | "
                         f"- | - | - | - | - |")
            continue
        r, a = rec["pooled_reference"], rec["pooled_arm"]
        lines.append(
            f"| {rec['label']} | 완료 | {r['n_ball']} | {r['dodge']} | {a['dodge']} | "
            f"{rec['paired_cell_mean']:+.4f} | "
            f"[{rec['paired_ci95'][0]:+.4f}, {rec['paired_ci95'][1]:+.4f}] | "
            f"{r['direction_accuracy']} | {a['direction_accuracy']} | "
            f"{r['lead_median_s']} | {a['lead_median_s']} | "
            f"{r['false_alarm_rate']} | {a['false_alarm_rate']} |")
    (OUT_DIR / "new_arms_table.md").write_text("\n".join(lines) + "\n",
                                               encoding="utf-8")
    print(f"→ {OUT_DIR / 'new_arms_table.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
