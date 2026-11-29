"""D461 - Astra 재심사 패키지 (1단계: 개정 원고만).

D454 · D456 생성기를 **그대로 쓰되** D458~D460에서 늘어난 결과 · 코드 · 문서를 더한다.
D456 패키지(폐기 전 판)를 다시 쓰지 않는다 - 원고 · PDF · 결과가 모두 D460 상태다.

**1단계 패키지에는 앞선 심사 보고서와 저자 대응표를 넣지 않는다** (결론을 끌고 가지
않기 위해서다, `docs/d461_review_readme.md` 0절). 그 자료는 2단계 묶음
(`scripts/d461_phase2_bundle.py`)으로 따로 만든다.

쓰기: python3 -I scripts/d461_review_package.py [출력 디렉터리]
공개 · 발송은 하지 않는다.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import d454_review_package as base  # noqa: E402

base.README_DOC = "docs/d461_review_readme.md"
#: 1단계 발췌는 **D456까지**다 - D457~D461 행은 앞선 심사 지적과 그 대응을 요약하고
#: 있어 1단계 평가를 끌고 갈 수 있다. 그 행들은 2단계 묶음에 넣는다.
base.DECISIONS_NAME = "decisions_D403_D456"
base.DECISIONS_TITLE = "D403~D456 (D457~D461 행은 2단계 자료에 있다)"
base.DECISIONS_UNTIL = "D457"
base.PREREG_COMMITS = {
    **base.PREREG_COMMITS,
    "c3114fb9": "D456 독립 감사 정정 재동결",
    "3f47e436": "D458 기술 검증 (C1 · C2 · v1)",
    "619e1cf9": "D459 원고 재설계 (A안)",
    "19402ad0": "D460 최종 품질 검증 · 편집 동결",
    "cd754c65": "D460 보완 (검사 표지)",
}

#: D458 · D460 검증 결과와 재계산에 필요한 결과 파일을 더한다.
EXTRA_RESULTS = (
    sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results/p0").glob("*.json"))
    + ["results/f1/f1_settle_length_v1.json", "results/f1/f1_settle_length_v5.json",
       "results/f3_spec/f3_gf_readouts.json", "results/f3_detect/f3_alarm_timing_coincide.json"]
)
#: D458 · D459 · D460에서 새로 쓴 분석 · 검증 코드 (import 닫힘은 생성기가 따로 더한다).
EXTRA_CODE = ["scripts/d458_struct.py", "scripts/d458_gf_stats.py", "scripts/d458_gfio_multiset.py",
              "scripts/d458_equiv_test.py", "scripts/d458_summary.py",
              "scripts/d459_register_d458_numbers.py", "scripts/d459_ko_en_sync.py",
              "scripts/d460_cluster_stats.py", "scripts/d460_figure_overlap.py",
              "scripts/d460_register.py", "scripts/check_references.py",
              "scripts/make_number_macros.py", "scripts/make_bibtex.py", "scripts/check_paper_en.py"]
#: 1단계에 넣는 저자 문서 - **심사 보고서 · 대응표는 넣지 않는다**(0절).
EXTRA_REPORTS = ["docs/d460_run_conditions_note.md"]


def main(out: str) -> int:
    base.FILES["data_results"] = sorted(set(base.FILES["data_results"]) | set(EXTRA_RESULTS))
    base.FILES["code_stats"] = sorted(set(base.FILES["code_stats"]) | set(EXTRA_CODE))
    base.FILES["reports"] = sorted(set(base.FILES["reports"])
                                   | {p for p in EXTRA_REPORTS if (ROOT / p).is_file()})
    return base.main(out)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "dist/d461_review_package")))
