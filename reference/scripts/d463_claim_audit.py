"""D463: 주장 전수 감사 — 원고 · 보충 · 그림 설명에서 **근거를 넘는 문구**를 찾는다.

왜 있는가 `[확실]`: D463은 "답변서에 적는 것"이 아니라 **원고에서 실제로 지우는 것**이
목표다. 이 검사기는 재심사가 지적한 아홉 갈래 주장을 **문자열 규칙**으로 훑고, 허용된
맥락(역사 기록 · 인용 · 명시적 비주장 문장)은 **예외 목록**으로 가린다.

쓰기: python3 -I scripts/d463_claim_audit.py   (걸리면 종료 코드 1)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ([ROOT / "paper" / f for f in ("01_introduction.md", "02_methods.md",
                                         "03_results.md", "04_limitations.md",
                                         "05_supplement.md")]
           + [ROOT / "paper_en/main.tex", ROOT / "paper_en/supplement.tex"]
           + sorted((ROOT / "paper_en/sections").glob("*.tex")))

#: (이름, 금지 꼴, 왜 금지인가)
RULES = [
    ("wiring_only", r"배선만 바꾸고 나머지를 고정|vary exactly that part while holding|"
                    r"change the wiring and nothing else|readout fixed, wiring changed",
     "배선만 바뀌지 않는다 — 입력 통계 · 재적합 판독 · 공유 세포가 함께 바뀐다"),
    ("separation_only", r"breaks only the separation|breaking \\emph\{only\} the separation|"
                        r"좌우 분리만\*\* 깨|좌우 분리만 깨는",
     "그 대조는 입력 합 · 공유 세포 · 재적합 판독도 함께 바꾼다"),
    ("refit_favours", r"favours the shuffles|섞기 쪽에 \*\*유리하다\*\*",
     "재적합의 방향은 검증되지 않았다 (S6에 반대 방향 실측이 있다)"),
    ("direction_useless", r"방향 정보는 쓸모없|direction information is useless|"
                          r"direction does not matter",
     "방향 축이 0을 포함한다는 것은 '효과 없음'이 아니다"),
    ("timing_causal", r"경보 시점이 원인|alarm timing is the cause|because the alarm is late",
     "시각만 바꾼 팔이 없다 — 시점의 인과 몫은 재지 않았다"),
    ("same_fa_superiority", r"같은 헛경보율에서.{0,12}(앞선다|우위|이긴다)|"
                            r"wins at (the )?same false[- ]alarm",
     "작동점을 맞추면 순위가 뒤집힌다"),
    ("realtime", r"real-time closed loop|실시간 폐루프에서 돌렸다",
     "벽시계 처리 지연을 재지 않았다"),
    ("hardware_safety", r"실물 G1에서 안전|safe on (the )?real G1|hardware safety",
     "전부 시뮬레이터 값이다"),
    ("all_preregistered", r"모든 분석을 사전등록|every analysis was pre-?registered",
     "사후 · 탐색 분석이 함께 있다"),
    ("fully_reproducible", r"완전히 재현 가능|fully reproducible|reproducible end to end",
     "4단계 폐루프 재실행은 자료가 없어 불가능하다"),
    ("hit_torso_head", r"몸통 · 머리 충돌체.{0,20}피격|torso or head collider",
     "피격은 전신 링크 접촉이다"),
    ("confirmed_absolute", r"\\textbf\{Confirmed\}|\*\*확인 실험 통과\*\*",
     "짝 수준 기각과 블록 수준 미달을 갈라 적어야 한다"),
]
#: 허용 맥락 — 이 꼴이 같은 줄에 있으면 **정정 · 철회 · 비주장 서술**로 본다.
ALLOW = re.compile(r"않는다|않았다|아니다|틀렸다|철회|정정|wrong|withdraw|corrected|"
                   r"not ``only|do \\emph\{not\}|no real-time claim|cannot be reproduced|"
                   r"earlier version|앞선 판|D463|주장하지")


def main() -> int:
    hits = []
    for path in TARGETS:
        text = path.read_text(encoding="utf-8")
        lines = text.split("\n")
        for number, line in enumerate(lines, 1):
            if line.lstrip().startswith("%"):
                continue
            #: 허용 맥락은 **다음 줄까지** 본다 - 한국어 원고는 한 주장이 두 줄에 걸친다
            window = line + " " + (lines[number] if number < len(lines) else "")
            for name, pattern, why in RULES:
                if re.search(pattern, line) and not ALLOW.search(window):
                    hits.append({"rule": name, "file": str(path.relative_to(ROOT)),
                                 "line": number, "why": why, "text": line.strip()[:160]})
    out = ROOT / "reports" / "d463"
    out.mkdir(parents=True, exist_ok=True)
    (out / "claim_audit.json").write_text(
        json.dumps({"rules": len(RULES), "files": len(TARGETS), "hits": hits},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    if hits:
        print(f"[d463] 근거를 넘는 문구 후보 {len(hits)}건:")
        for h in hits:
            print(f"  - {h['rule']}: {h['file']}:{h['line']} — {h['text'][:90]}")
        return 1
    print(f"[d463] 주장 감사 통과 — 규칙 {len(RULES)}개 · 파일 {len(TARGETS)}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
