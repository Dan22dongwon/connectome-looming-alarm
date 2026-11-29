"""D459: 한국어 원고와 영문 원고가 같은 주장을 담고 있는지 본다 (읽기만).

왜 있는가 `[확실]`: D459는 **주장의 범위**를 고쳤다. 한쪽 언어만 고치면 심사자가 보는
영문과 숫자의 출처인 한국어가 어긋난다. 이 검사는 개정에서 넣은 **주장 단위**가 양쪽에
있는지, 그리고 새로 인용한 숫자가 양쪽에 있는지 본다 (문장 대 문장 번역 검사가 아니다).

쓰기: python3 -I scripts/d459_ko_en_sync.py   (어긋나면 종료 코드 1)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KO = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "paper").glob("*.md")}
EN = {p.name: p.read_text(encoding="utf-8")
      for p in [ROOT / "paper_en/main.tex", ROOT / "paper_en/supplement.tex",
                *(ROOT / "paper_en/sections").glob("*.tex")]}
KO_ALL = "\n".join(KO.values())
EN_ALL = "\n".join(EN.values())

#: (이름, 한국어 쪽 표지, 영문 쪽 표지) — 둘 다 있어야 한다.
CLAIMS = [
    ("제목: 식별 한계", "반구 수준 입력 모델의 식별 한계", "limits of a hemisphere-level input model"),
    ("초록: 배선 질문 철회", "묻지 않는다", "We do \\emph{not} ask which part"),
    ("주장 A: 경보 축", "경보 축", "the \\emph{alarm} source moves the dodge rate"),
    ("주장 B: 해독기가 이긴다", "배선이 아니라\n해독기", "the decoder, not\nthe wiring"),
    ("주장 C: 분리되지 않음", "방향 · 환경 · 자세 효과는 분리되지 않는다", "approach side, environment index and posture"),
    ("식별 한계 절", "입력 모델의 표현 범위", "What this input model can identify"),
    ("다중집합 충분통계", "가중치 다중집합", "multiset of synaptic weights"),
    ("합은 충분통계가 아니다", "시냅스 합만으로 설명된다", "The sum alone is not sufficient"),
    ("세포별 수용야 미구현", "세포별 수용야 · 위치 정보는 구현되지 않았다", "receptive fields are \\emph{not implemented}"),
    ("2층 피드포워드", "엄격한 2층 피드포워드", "strictly two layers"),
    ("배선↔해독기 미식별", "해독기 효과는 이 자료로 식별되지 않는다", "decoder effects are not identified"),
    ("정지 실패 ≠ 낙상", "정지 검사 실패는 낙상이 아니다", "standstill failure is not falling"),
    ("조건 표", "실험별 실행 조건", "Per-experiment run conditions"),
    ("TTC 일반화 금지", "TTC 일반", "not generalised to\ntime-to-collision methods"),
    ("실물 안전 미주장", "실물 G1의 안전 성능은 주장하지 않는다", "No claim is made about a physical G1"),
    ("특징 배정은 구현 선택", "특징 배정은 구현 선택", "feature assignment is an implementation choice"),
    ("결함 비교 보존", "확증 근거로 쓰지 않는다", "not\nused as confirmatory evidence"),
    ("보충 S11", "## S11", "\\section{S11"),
    ("보충 S12", "## S12", "\\section{S12"),
    ("S9 측×환경 중첩", "접근 방향과 환경 번호가 겹친다", "Approach side coincides with the environment index"),
    # D460
    ("제목: 경보 출처", "경보 **출처**", "alarm source, decoder symmetry"),
    ("초록: 시각 미조작", "경보 발생 시각을 따로 조작한 팔은 없다", "arm varied the alarm \\emph{onset time} alone"),
    ("적분 조건 정정", "D459의 정정을 다시 정정한다", "wrong.} The \\texttt{physics\\_dt\\_s}"),
    ("발사 성분", "0.5 × 9.81 × 비행시간", "\\tfrac{1}{2} g t_{\\mathrm{flight}}"),
    ("피격 규칙", "공을 거른 접촉력이\n    어느 링크에서든 1 N을 넘으면", "ball-filtered contact force above 1"),
    ("보충 S13 추론 단위", "## S13", "\\section{S13"),
    ("보충 S14 방향 지표", "## S14", "\\section{S14"),
    ("보충 S15 사전등록·재현", "## S15", "\\section{S15"),
    ("외부 타임스탬프 없음", "제3자 타임스탬프가 없다", "there is no third-party"),
    ("최신 휴머노이드 회피 비교", "최신 휴머노이드 회피 연구와의 비교 조건", "Recent work learns the evasion itself"),
    ("방향 지표 셋", "정의 · 분모 · 평가 시점이 다른 세 지표", "three metrics, not one"),
    # D463
    ("배선 단독 효과 미식별", "고유 배선의 독립적 인과 효과를 식별하지 못한다",
     "does not identify an independent causal effect of the"),
    ("재적합 방향 미상", "재적합의 방향은 모른다", "direction of that bias is unknown"),
    ("고정 해독기 분석 구분", "진짜 고정 해독기 분석은 따로 있다", "S6 (A1a) applies the symmetric decoder"),
    ("다중집합: 주변만", "주변** 입력 법칙은 세포별 가중치 다중집합에만 의존한다",
     "marginal} law of one giant fibre depends only"),
    ("다중집합: 결합", "결합** 법칙은 공유 입력에 달려 있다", "joint} law of the two giant fibres depends on shared"),
    ("합만으로는 불충분", "일반적으로 충분하다고 주장하지 않는다", "is sufficient in\ngeneral"),
    ("피격은 전신", "어느 링크에서든 1 N을 넘으면", "on \\emph{any body link}"),
    ("D450 세 구간", "조건부 CP 변환 구간", "unconditional exact interval for the population risk"),
    ("D452-H1 상호작용", "회피율 차이가 공의 좌우 접근 방향에 따라 다르다", "an interaction, not G0's own asymmetry"),
    ("블록 수 구분", "D450은 **8블록**, D452는 **6블록**이다", "D450 has 8 blocks, D452 has 6"),
    ("실시간 미주장", "성능을 주장하지 않는다", "no real-time claim"),
    ("soma ≠ 수용야", "시각 수용야\n중심이 아니다", "not visual receptive-field centres"),
    ("재현 4단계", "재현 범위를 네 단계로 가른다", "Four levels of reproduction"),
]

#: D459에서 새로 인용한 번호 — 양쪽 원고에 모두 있어야 한다.
SHARED_NUMBERS = ["N975", "N976", "N977", "N978", "N979", "N980", "N981",
                  "N982", "N983", "N984", "N985", "N986", "N987", "N988",
                  "N989", "N990", "N991", "N992", "N993", "N994", "N995",
                  "N996", "N997", "N998", "N999", "N1000", "N1001", "N1002",
                  "N1003", "N1004", "N1005", "N1006", "N1007", "N1008",
                  "N1009", "N1010", "N1011", "N1012", "N1013", "N1014",
                  "N1015", "N1016", "N1017", "N1018", "N1019", "N1020",
                  "N1021", "N1022", "N1023", "N1024", "N1025", "N1026",
                  "N1027", "N1028", "N1029"]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def main() -> int:
    problems: list[str] = []
    ko, en = _norm(KO_ALL), _norm(EN_ALL)
    for name, ko_mark, en_mark in CLAIMS:
        if _norm(ko_mark) not in ko:
            problems.append(f"{name}: 한국어 원고에 없다 ({ko_mark[:30]!r})")
        if _norm(en_mark) not in en:
            problems.append(f"{name}: 영문 원고에 없다 ({en_mark[:30]!r})")
    for number in SHARED_NUMBERS:
        if f"[{number}]" not in KO_ALL:
            problems.append(f"{number}: 한국어 원고에 번호표가 없다")
        if f"\\num{{{number}}}" not in EN_ALL:
            problems.append(f"{number}: 영문 원고에 \\num 인용이 없다")
    report = {"claims_checked": len(CLAIMS), "numbers_checked": len(SHARED_NUMBERS),
              "problems": problems}
    out = ROOT / "reports" / "d459"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ko_en_sync.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    if problems:
        print(f"[d459] 어긋남 {len(problems)}건:")
        for item in problems:
            print("  -", item)
        return 1
    print(f"[d459] 주장 {len(CLAIMS)}개 · 숫자 {len(SHARED_NUMBERS)}개 양쪽 일치")
    return 0


if __name__ == "__main__":
    sys.exit(main())
