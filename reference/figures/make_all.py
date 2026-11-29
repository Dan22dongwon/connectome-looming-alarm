"""`make figures`: figures/ 의 그림 스크립트를 전부 돌린다 (입력은 results/ 만).

각 스크립트는 PDF + PNG + `*.meta.json`(쓴 파일·run_id·커밋)을 남긴다. 결과가 없는
그림은 "결과 대기"로 비워 둔다 - 가짜 데이터로 채우지 않는다(규칙 6).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / ("out_en" if os.environ.get("FIG_LANG") == "en" else "out")   # D454: 영어판은 out_en


def main() -> int:
    scripts = sorted(p for p in HERE.glob("fig*.py") if p.name != "make_all.py")
    failures, pending = [], []
    for script in scripts:
        result = subprocess.run([sys.executable, str(script)], capture_output=True,
                                text=True)
        line = [l for l in result.stdout.splitlines() if l.startswith("[figure]")]
        if result.returncode != 0:
            failures.append(script.name)
            print(f"[실패] {script.name}\n{result.stderr.strip()[-600:]}")
            continue
        print(line[-1] if line else f"[figure] {script.name}: 출력 없음")
    for meta_path in sorted(OUT.glob("*.meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("missing_inputs"):
            pending.append((meta["figure"], meta["missing_inputs"]))
    print(f"\n그림 {len(scripts)}개 · 실패 {len(failures)}개 · 결과 대기 {len(pending)}개")
    for name, missing in pending:
        print(f"  (결과 대기) {name}: " + ", ".join(missing))
    index = {
        "figures": [json.loads(p.read_text(encoding="utf-8"))
                    for p in sorted(OUT.glob("*.meta.json"))],
        "note": "입력은 results/ 파일만, 재계산 없음. 빈 칸은 '결과 대기'",
    }
    (OUT / "INDEX.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    print(f"목록 -> figures/{OUT.name}/INDEX.json")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
