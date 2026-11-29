"""D467: 옛 검증 결과와 정정 결과를 **명시적으로 잇는** 추적 기록 (읽기만 · 새 측정 없음).

왜 있는가 `[확실]`: D465는 `results/p0/d463_joint_test.json`의 판정을 정정했지만, 정정은
**새 파일 안에만** 있었다. 그래서 옛 파일 · 옛 생성기 · 옛 회귀시험 · MANIFEST의 옛 설명은
여전히 "주변분포가 보존됐다"를 **현재 유효한 결론처럼** 가리켰다(4차 검증 항목 4).

이 글은 그 연결을 한 파일에 적는다 — 어떤 판정이 왜 틀렸는지, 무엇이 그것을 대체하는지,
옛 생성기가 역사적 재현용인지, 옛 회귀시험이 실제로 무엇을 검증하는지.

**기존 결과 파일은 읽기만 한다.** 산출물은 `results/p0/d467_evidence_tracking.json` 뿐이다.

쓰기: .venv/bin/python -I scripts/d467_register_tracking.py
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD = ROOT / "results/p0/d463_joint_test.json"
NEW = ROOT / "results/p0/d465_multiset_signature.json"
OUT = ROOT / "results/p0/d467_evidence_tracking.json"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                              capture_output=True, check=True).stdout.strip()[:12]
    except Exception:                                            # pragma: no cover
        return "unknown"


def main() -> int:
    old = json.loads(OLD.read_text(encoding="utf-8"))
    new = json.loads(NEW.read_text(encoding="utf-8"))
    payload = {
     "stage": "d467_evidence_tracking",
     "note": "[확실] 새 측정이 없다. 기존 결과 파일을 읽어 **옛 판정과 정정 판정의 연결**만 적는다",
     "superseded_verdicts": [{
       "file": "results/p0/d463_joint_test.json",
       "status": "historical_record_only",
       "left_unchanged": True,
       "historical_verdict": old["verdict"],
       "historical_setup_note": old["setup"]["note"],
       "why_it_is_not_a_scientific_verdict": [
         "[확실] `marginals_preserved: true`의 근거가 **간선 단위** 합·제곱합과 **평균차 3 표준오차**였다. "
         "정리의 충분통계는 **세포별로 합한** 가중치의 다중집합이고, 평균 비교는 분포 동일성 검사가 아니다",
         "[확실] `share_49` 팔은 공여 세포가 모자라 간선 9개가 이미 오른쪽 GF로 가던 세포에 겹쳤다 — "
         "입력 세포 111 → 102, 세포별 제곱합 9291 → 10447. 가중치 분포까지 바뀐 혼합 개입이다",
         "[확실] `share_10` · `share_25`는 겹침이 없지만 간선이 **중앙선을 넘는다**. (세포형, 반구)별 "
         "다중집합은 보존되지 않고, **방위 0°에서 좌우 이득이 같다**는 조건 때문에 입력률만 보존된다",
         "[확실] `setup.note`가 '공유를 늘려도 (세포형, 반구)별 가중치 다중집합과 입력률이 그대로다'라고 "
         "적었다. 뒷부분(입력률)은 방위 0°에서 맞고 **앞부분(다중집합)은 틀리다**",
       ],
       "superseded_by": "results/p0/d465_multiset_signature.json",
       "what_replaces_it": new["correction_of_d463"]["why_the_original_verdict_was_wrong"],
       "what_still_holds": new["correction_of_d463"]["what_still_holds_from_d463"],
       "manifest_note_was_also_wrong": (
         "[확실] MANIFEST의 옛 설명은 '각 GF의 다중집합을 보존한 채 공유 전시냅스 세포만 늘렸을 때 주변 보존'"
         "이라고 적었다 — 보존되지 않았다. D467에서 그 행의 설명에 정정 포인터를 붙였다"),
     }],
     "generators": [
       {"script": "scripts/d463_joint_test.py",
        "status": "historical_reproduction_only",
        "reproduces": "results/p0/d463_joint_test.json 의 네 팔을 그대로 (공여 세포 되쓰기 포함)",
        "why_not_current": "[확실] `share_graph(k)`가 `donors[j % len(donors)]`로 공여 세포를 되쓰므로 "
                           "k=49에서 다중집합을 깨뜨린다. 다중집합 보존 대조의 생성기로는 **쓰면 안 된다**",
        "do_not_use_for": "다중집합 보존 여부 판정 · 새 보존 대조 생성"},
       {"script": "scripts/d465_multiset_check.py",
        "status": "current",
        "verifies": "세포별 합산 다중집합(주변)과 가중치 벡터 다중집합(결합)의 **정확한** 보존 여부, "
                    "공여 중복 · 세포형 이동 · 반구 이동",
        "scope": "결합분포 시험의 그래프 여섯 개(share_0 · 10 · 25 · 49 · sumonly · concentrate)만. "
                 "등록된 섞기 계열에는 돌리지 않았다"},
       {"script": "scripts/d463_run_conditions.py",
        "status": "documentation_only",
        "why": "[확실] 실행 가능한 생성기가 아니다 — 모듈 수준 docstring 하나뿐이고 코드가 없다. "
               "`results/p0/d463_run_conditions.json`은 이 글이 아니라 D463 작업 중 직접 쓴 것이다",
        "do_not_use_for": "결과 파일 재생성"},
     ],
     "old_regression_tests": [
       {"test": "tests/test_d463_claims.py::test_registered_numbers_for_the_joint_test_exist",
        "what_it_actually_verifies": "[확실] 옛 파일이 **그 값들을 그대로 담고 있다**는 것(불변성)과 "
                                    "N1019~N1021 번호표가 두 언어에 다 있다는 것",
        "what_it_does_not_verify": "[확실] `marginals_preserved: true`가 **옳다**는 것. 그 열은 역사적 "
                                   "기록이다. D467에서 시험 이름과 주석을 그렇게 고쳐 적었다"},
       {"test": "tests/test_d465_claims.py::test_signature_file_corrects_d463_without_overwriting_it",
        "what_it_actually_verifies": "[확실] 정정 파일이 옛 파일을 가리키고 옛 파일이 수정되지 않았다는 것"},
     ],
     "_provenance": {
       "source": "results/p0/d463_joint_test.json + results/p0/d465_multiset_signature.json (읽기만)",
       "script": "scripts/d467_register_tracking.py",
       "run_id": "d467_evidence_tracking",
       "generating_commit_inferred": _commit(),
       "note": "[확실] GPU · 시뮬레이션 · 신규 측정 없음",
     },
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[d467] 추적 기록 → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
