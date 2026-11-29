#!/usr/bin/env python3
"""`paper/numbers.csv` -> `paper_en/generated/numbers.tex` (D358).

왜 있는가 `[확실]`: 영어 원고에 숫자를 **손으로 적지 않는다**. 본문은 `\\num{N244}`로
쓰고 값은 색인표에서만 온다 - 한국어 본문이 `numbers.csv`를 거치는 것과 같은 규칙이고,
`make paper-check`가 그 표의 값이 `results/`와 같은지 이미 본다.

꼴: 숫자가 든 LaTeX 명령 이름은 만들 수 없어서(`\\N244`는 불가) `\\csname`으로 담는다.
본문이 **정의되지 않은 번호**를 쓰면 LaTeX이 오류를 내고, `check_paper_en.py`도 잡는다.

쓰기: `python scripts/make_number_macros.py` (또는 `make paper-en-generate`).
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NUMBERS = PROJECT_ROOT / "paper" / "numbers.csv"
OUT = PROJECT_ROOT / "paper_en" / "generated" / "numbers.tex"

HEADER = r"""% 자동 생성 - 손으로 고치지 않는다 (scripts/make_number_macros.py · D358)
% 값의 출처는 paper/numbers.csv이고, make paper-check가 results/와 대조한다.
\makeatletter
\newcommand{\paperNdef}[2]{\expandafter\gdef\csname paperN@#1\endcsname{#2}}
\newcommand{\num}[1]{%
  \ifcsname paperN@#1\endcsname\csname paperN@#1\endcsname
  \else\PackageError{paperen}{undefined number macro #1}{numbers.csv에 없는 번호다}\fi}
\makeatother
"""


def escape(value: str) -> str:
    """LaTeX에서 뜻이 있는 글자를 막는다 (값에 `%`·`_`가 들어와도 깨지지 않게)."""
    for raw, safe in (("\\", r"\textbackslash{}"), ("%", r"\%"), ("_", r"\_"),
                      ("&", r"\&"), ("#", r"\#"), ("$", r"\$"), ("~", r"\textasciitilde{}")):
        value = value.replace(raw, safe)
    return value


def macros() -> dict[str, str]:
    with NUMBERS.open(encoding="utf-8") as handle:
        return {row["번호"]: row["값"].strip() for row in csv.DictReader(handle)}


def main() -> int:
    values = macros()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for number, value in values.items():
        lines.append(f"\\paperNdef{{{number}}}{{{escape(value)}}}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[macros] {len(values)}개 번호 -> {OUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
