"""D465: 정적 다중집합 서명 검사 결과를 등록 파일로 옮긴다 (계산 없음 · 덮어쓰기 없음).

`results/p0/d463_joint_test.json`은 **그대로 둔다**. 그 파일의 관측값(좌우 상관 ·
버린 사건 수)은 유효하고, 잘못된 것은 **판정**(`marginals_preserved: true`)과 그 판정의
근거(간선 단위 합·제곱합 + 평균 오차)였다. 이 파일은 그 판정을 정정하고, 정정의 근거를
`scripts/d465_multiset_check.py`의 정적 서명 비교로 남긴다.

쓰기: .venv/bin/python -I scripts/d465_register_multiset.py
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "reports/d465/multiset_check.json"
D463 = ROOT / "results/p0/d463_joint_test.json"
DST = ROOT / "results/p0/d465_multiset_signature.json"


def main() -> int:
    chk = json.loads(SRC.read_text(encoding="utf-8"))
    old = json.loads(D463.read_text(encoding="utf-8"))
    arms, neg = chk["arms"], chk["negative_controls"]
    r49, r0 = arms["share_49"], arms["share_0"]
    payload = {
        "stage": "d465_multiset_signature",
        "registered": "D465 (4차 재심사 C2 정정)",
        "note": ("[확실] 정적 그래프 검사만 — 새 신경 시뮬레이션 · GPU · 학습 0. "
                 "D463의 관측값은 그대로 두고 **판정**만 정정한다"),
        "static_signature_check": {
            "script": "scripts/d465_multiset_check.py",
            "reference_arm": "share_0",
            "arms": {k: {
                "shared_presyn_cells": v["shared_presyn_cells"],
                "marginal_group_multiset_preserved": v["marginal_group_multiset_preserved"],
                "joint_vector_multiset_preserved": v["joint_vector_multiset_preserved"],
                "edges_whose_presyn_changed_hemisphere":
                    v["edges_whose_presyn_changed_hemisphere"],
                "GF_right_input_cells": v["per_gf"]["GF_right"]["n_input_cells"],
                "GF_right_duplicate_edges": v["per_gf"]["GF_right"]["n_duplicate_edges"],
                "GF_right_per_cell_sumsq": v["per_gf"]["GF_right"]["per_cell_sumsq"],
                "GF_right_per_edge_sumsq": v["per_gf"]["GF_right"]["per_edge_sumsq"],
            } for k, v in arms.items()},
            "negative_controls_detected": {
                n: (not v["marginal_group_multiset_preserved"]) for n, v in neg.items()},
        },
        "correction_of_d463": {
            "file_left_unchanged": "results/p0/d463_joint_test.json",
            "original_verdict": old["verdict"],
            "why_the_original_verdict_was_wrong": [
                ("[확실] 보존 판정을 **간선 단위** 합·제곱합으로 했다. 정리의 충분통계는 "
                 "**세포별로 합한** 가중치의 다중집합이고, 두 간선이 한 세포로 몰려도 "
                 "간선 단위 통계는 변하지 않는다"),
                ("[확실] `share_49`에서 공여 세포가 모자라 9개 간선이 이미 오른쪽 GF로 "
                 f"가던 세포에 겹쳤다 — 오른쪽 GF 입력 세포 "
                 f"{r0['per_gf']['GF_right']['n_input_cells']} → "
                 f"{r49['per_gf']['GF_right']['n_input_cells']}, 세포별 제곱합 "
                 f"{r0['per_gf']['GF_right']['per_cell_sumsq']} → "
                 f"{r49['per_gf']['GF_right']['per_cell_sumsq']}. 따라서 그 팔은 "
                 "**가중치 분포까지 바뀐 사례**이고 주변분포 보존 대조가 아니다"),
                ("[확실] `share_10` · `share_25`에는 세포 겹침이 없지만 간선 10 · 25개의 "
                 "전시냅스 세포가 **반구를 넘는다**. (세포형, 반구)별 다중집합은 "
                 "보존되지 않고, **방위 0°에서 좌우 이득이 같다**는 특수 조건 때문에 "
                 "입력률과 각 GF의 주변 입력 법칙만 보존된다"),
                ("[확실] 평균 차가 3 표준오차 안이라는 검사는 **분포 보존 검사가 아니다**. "
                 "보존은 그래프의 성질이므로 정적으로 정확히 판정해야 한다"),
            ],
            "what_still_holds_from_d463": [
                ("[확실] 관측된 좌우 상관 상승 — 공유 세포 0 → 10 → 25 → 40에서 "
                 f"r(L,R) {old['arms']['share_0']['left_right_pearson_r']} → "
                 f"{old['arms']['share_10']['left_right_pearson_r']} → "
                 f"{old['arms']['share_25']['left_right_pearson_r']} → "
                 f"{old['arms']['share_49']['left_right_pearson_r']}. 이 값들은 "
                 "그대로 두고 해석만 좁힌다"),
                ("[확실] `share_10` · `share_25`는 **방위 0°라는 특수 조건에서** 각 GF의 "
                 "주변 입력 법칙을 보존한 채 공유만 늘린 제한된 예시다 — 결합분포가 "
                 "주변분포만으로 정해지지 않음을 보이기에는 충분하다"),
                ("[확실] 버린 중복 사건 수는 네 팔에서 694로 같다. 다만 **같은 개수가 "
                 "출력에 같은 영향을 준다는 뜻은 아니다** — 어느 세포의 어느 칸이 "
                 "버려지는지는 팔마다 다를 수 있고 이 글은 그것을 재지 않았다"),
            ],
            "scope_of_each_kind_of_evidence": {
                "mathematical_proof": ("교환가능성 · 동역학의 순열 대칭성 · 공동 가중치 "
                                       "벡터 다중집합 보존이라는 가정 아래의 **분포 등식**. "
                                       "구현·수치 격자는 다루지 않는다"),
                "static_signature_check": ("그래프 수준의 **보존 여부**를 정확히 판정한다. "
                                           "출력 분포가 실제로 같은지는 말하지 않는다"),
                "cpu_unit_test_d458_d463": ("특정 입력 수준 · 특정 씨에서 관측된 평균 · "
                                            "표준편차 · 상관. **분포 동일성 증명이 아니다**"),
            },
        },
        "_provenance": {
            "source": "reports/d465/multiset_check.json (scripts/d465_multiset_check.py)",
            "script": "scripts/d465_register_multiset.py",
            "run_id": "d465_multiset_signature",
            "inputs": ["data/derived/v0.3.0/edges.parquet",
                       "data/derived/v0.3.0/neurons.parquet",
                       "results/p0/d463_joint_test.json (읽기만)"],
            "generating_commit_inferred": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT,
                capture_output=True, text=True).stdout.strip()[:12],
            "collected_at_commit": subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                capture_output=True, text=True).stdout.strip(),
            "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": "[확실] 새 시뮬레이션 0 · GPU 0 · 기존 결과 파일 덮어쓰기 0",
        },
    }
    DST.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print("wrote", DST.relative_to(ROOT))
    print("share_49 주변보존:", r49["marginal_group_multiset_preserved"],
          "| 음성대조 검출:", payload["static_signature_check"]
          ["negative_controls_detected"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
