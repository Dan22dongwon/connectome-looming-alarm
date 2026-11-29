"""D461 2단계 묶음 — 앞선 심사 지적과 저자 대응표 (1단계 판정을 받은 **뒤**에 연다).

왜 따로 두는가 `[확실]`: 1단계 패키지에 심사 보고서와 대응표를 넣으면 심사자가 앞선
결론을 따라가게 된다(사용자 지시 D461 4절). 그래서 1단계는 **개정 원고와 자료만**,
2단계는 **지적 목록과 대응표 + 기술 보고서**로 나눈다.

민감 정보 검사와 해시는 1단계와 같은 규칙으로 돌린다. 공개 · 발송은 하지 않는다.
쓰기: python3 -I scripts/d461_phase2_bundle.py [출력 디렉터리]
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import d454_review_package as base  # noqa: E402  (scrub · SENSITIVE · INTENTIONAL을 그대로 쓴다)

FIXED_ZIP_TIME = (2026, 11, 25, 0, 0, 0)
FILES = {
    "response": ["docs/d461_review_response_table.md"],
    "author_reports": ["docs/d458_report.md", "docs/d459_manuscript_revision.md",
                       "docs/d460_quality_report.md"],
    "reviewer_reports": ["dist/reviewer_reports/D457_reviewer3_report.md",
                         "docs/d456_audit_response.md"],
}
README = """# D461 2단계 — 앞선 심사 지적과 저자 대응표

> **1단계(개정 원고만 읽은 판정)를 보내 주신 뒤에 여세요.**

## 여는 순서

1. `response/d461_review_response_table.md` — 심사자별 원 판단 · 수정 위치 · 수정 전후
   주장 · 해결 상태 · 남는 영향 · 추가 실험 필요 여부.
2. `reviewer_reports/` — 앞선 심사 자료. **Fable(Reviewer #3)의 보고서 전문**과
   **Sol 감사에 대한 저자 대응 문서**입니다. **Astra의 원 보고서는 저장소에 없어
   넣지 못했습니다**(대응표 0절에 그대로 적었습니다).
3. `author_reports/` — 저자 측 기술 보고서(D458 기술 판정 · D459 개정 내역 ·
   D460 품질 검증).

## 2단계에서 판정해 주실 것

1. 1단계 판정과 비교해, **앞선 Major Revision 지적이 실제로 해결됐는지** 항목별로.
2. 대응표의 "해결 / 부분 해결 / 미해결" 표시가 **원고 상태와 맞는지**.
3. "추가 실험 없이 투고 가능한가"에 대한 최종 의견과 **Reject / Major / Minor /
   Accept** 판정(1단계 판정을 바꾸게 됐다면 그 이유).

`[확실]` 대응표의 "해결"은 저자 측 주장입니다. 근거는 1단계 패키지의 원고 · 자료로
직접 확인해 주세요.
"""


def decisions_excerpt() -> str:
    """결정 기록의 D457~D461 행 (1단계 패키지에서 뺀 부분). 사설망 주소는 가린다."""
    dec = (ROOT / "docs/decisions.md").read_text(encoding="utf-8")
    head = [l for l in dec.split("\n| D", 1)[0].splitlines() if l.startswith("|")][-2:]
    part = dec[dec.index("\n| D457 |") + 1:]
    return ("# 결정 기록 발췌 D457~D461 (docs/decisions.md, 사설망 주소 가림)\n\n"
            "> 1단계 패키지의 발췌는 D456에서 끊었습니다. 이 부분이 앞선 심사 대응을 담고 있어서입니다.\n\n"
            + "\n".join(head) + "\n" + part)


def main(out: str) -> int:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "response").mkdir(parents=True, exist_ok=True)
    (out / "response/decisions_D457_D461.md").write_text(
        base.scrub(decisions_excerpt()), encoding="utf-8")
    for sec, rels in FILES.items():
        for rel in rels:
            src = ROOT / rel
            assert src.is_file(), f"없음: {rel}"
            dst = out / sec / Path(rel).name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(base.scrub(src.read_text(encoding="utf-8")), encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")
    texts = {str(p.relative_to(out)): p.read_text(encoding="utf-8", errors="replace")
             for p in out.rglob("*") if p.is_file()}
    found = {k: sorted({f for f, t in texts.items() if re.search(pat, t)})
             for k, pat in base.SENSITIVE.items()}
    scan = {"checks": sorted(base.SENSITIVE), "hits": {k: v for k, v in found.items() if v},
            "all_clear": not any(found.values()), "files_scanned": len(texts)}
    (out / "sensitive_scan.json").write_text(json.dumps(scan, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    if not scan["all_clear"]:
        print("민감 정보가 남았다 - 묶음을 만들지 않는다:",
              json.dumps(scan["hits"], ensure_ascii=False)[:800])
        return 1
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}"
            for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zi = zipfile.ZipInfo(str(Path(out.name) / p.relative_to(out)), date_time=FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, p.read_bytes())
    print(json.dumps({"files": len(sums), "zip": base.scrub(str(zpath)),
                      "zip_bytes": zpath.stat().st_size,
                      "zip_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest()},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "dist/d461_phase2_response")))
