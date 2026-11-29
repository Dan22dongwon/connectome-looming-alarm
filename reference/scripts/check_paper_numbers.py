#!/usr/bin/env python3
"""논문 숫자 색인표 검사 - 논문 문장의 숫자가 `results/`의 값과 같은지 확인한다.

왜 있는가: 논문 문장의 숫자를 손으로 베끼면 결과가 갱신될 때 조용히 틀린다.
`paper/numbers.csv`가 **문장 → 결과 파일 → 값**을 잇고, 이 스크립트가 세 가지를 본다.

1. 색인표의 `값`이 `결과_파일`의 `경로`에 있는 값과 같다 (`[확실]`, 자리수까지 비교).
2. 논문 파일에 그 번호표(`[N07]`)가 실제로 있다.
3. 그 번호표가 붙은 문장에 색인표와 **같은 숫자 문자열**이 적혀 있다.

쓰기: `python scripts/check_paper_numbers.py` (또는 `make paper-check`).
`results/`를 읽기만 하고 아무것도 다시 계산하지 않는다.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX = PROJECT_ROOT / "paper" / "numbers.csv"
RESULTS = PROJECT_ROOT / "results"
PAPER = PROJECT_ROOT / "paper"

#: 출처 규칙 (D214 · D206 · D211): 1차 **폐루프 주 결과**의 번호는 **등록 보정** 표에서
#: 만 온다. 재촬영 전 보정의 같은 값은 지우지 않고 "보정 민감도" 절에 두며, 그 줄은
#: 비고에 `보정 민감도`를 적어 **주 결과와 섞이지 않게** 한다.
MAIN_LOOP_NUMBERS = frozenset([f"N{n}" for n in range(120, 131)] + ["N132"])
MAIN_LOOP_SOURCE = "f3_main/f3_loopc_table.json"
PRE_RESHOOT_SOURCE = "f3_loop/f3_loop_table.json"
SENSITIVITY_MARK = "보정 민감도"

#: 값은 확정됐지만 **본문 인용은 보류**한 줄 (D289): 2차 실험 C 결과까지 논문을 고치지
#: 않기로 했으므로 번호와 숫자만 먼저 등록한다. 숫자 검사는 **그대로** 하고 본문
#: 번호표 검사만 건너뛴다. 왜 보류인지 추적되게 **D번호를 같이 적어야** 한다.
BODY_PENDING_MARK = "본문 인용 보류"

#: 색인표가 가져야 하는 열 (순서는 자유)
COLUMNS = ("번호", "문장_파일", "값", "결과_파일", "경로", "run_id", "D번호", "비고")
_PENDING = {"", "결과 대기", "TBD"}


class CheckError(Exception):
    """색인표 한 줄이 결과 파일과 맞지 않는다."""


def _load(relative: str):
    """결과 파일 하나를 읽는다. CSV는 행 목록(dict)으로 읽는다. `[확실]`"""
    path = RESULTS / relative
    if not path.is_file():
        raise CheckError(f"결과 파일이 없다: results/{relative}")
    if path.suffix == ".csv":
        with path.open(encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    return json.loads(path.read_text(encoding="utf-8"))


def _split_path(path: str) -> list[str]:
    """`/rows[detector=circuit_gf,speed_m_s=10]/alarm_rate` → 토큰 목록."""
    return [token for token in re.split(r"/(?![^\[]*\])", path) if token]


def _match(row, filters: str) -> bool:
    for condition in filters.split(","):
        key, _, wanted = condition.partition("=")
        key, wanted = key.strip(), wanted.strip()
        if key not in row:
            return False
        value = row[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                if not math.isclose(float(value), float(wanted), rel_tol=1e-9, abs_tol=1e-9):
                    return False
                continue
            except ValueError:
                return False
        if str(value) != wanted:
            return False
    return True


def resolve(payload, path: str):
    """경로를 따라 값을 꺼낸다. 목록은 색인(`/0`)이나 조건(`[키=값]`)으로 고른다."""
    current = payload
    for token in _split_path(path):
        name, _, filters = token.partition("[")
        filters = filters.rstrip("]")
        if name:
            if not isinstance(current, dict) or name not in current:
                if isinstance(current, list) and name.isdigit():
                    current = current[int(name)]
                else:
                    raise CheckError(f"경로가 없다: {path} (막힌 곳 '{name}')")
            else:
                current = current[name]
        if filters:
            if not isinstance(current, list):
                raise CheckError(f"조건은 목록에만 쓴다: {path}")
            picked = [row for row in current if isinstance(row, dict) and _match(row, filters)]
            if len(picked) != 1:
                raise CheckError(f"조건이 {len(picked)}개 행과 맞는다(1개여야 한다): {path}")
            current = picked[0]
    return current


def _wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """이항 비율의 윌슨 95 % 구간 `[확실]` (`scripts/f1_logic._wilson`과 같은 식)."""
    if n <= 0:
        raise CheckError("윌슨 구간: 표본 수가 0이다")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return centre - half, centre + half


_DERIVED = re.compile(r"^(wilson95_lo|wilson95_hi)\((?P<rate>[^,]+),(?P<n>[^)]+)\)$")


def value_for(relative: str, path: str) -> float | str:
    """색인표 한 줄의 `경로`를 값으로 바꾼다 (파생값도 여기서 계산한다)."""
    payload = _load(relative)
    derived = _DERIVED.match(path.strip())
    if derived:
        rate = float(resolve(payload, derived.group("rate").strip()))
        n = int(resolve(payload, derived.group("n").strip()))
        low, high = _wilson(round(rate * n), n)
        return low if derived.group(1) == "wilson95_lo" else high
    return resolve(payload, path)


def _as_number(text: str) -> float | None:
    cleaned = text.strip().replace(",", "").replace("+", "").replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def same_number(written: str, actual) -> bool:
    """문장에 적힌 숫자와 결과 값이 **적힌 자리수에서** 같은지 본다."""
    wanted = _as_number(written)
    if wanted is None:
        return str(actual).strip() == written.strip()
    if isinstance(actual, str):
        measured = _as_number(actual)
        if measured is None:
            return False
    elif isinstance(actual, bool):
        return False
    else:
        measured = float(actual)
    digits = len(written.partition(".")[2].strip()) if "." in written else 0
    return math.isclose(round(measured, digits), round(wanted, digits), abs_tol=10 ** -(digits + 6))


def source_problems(row: dict) -> list[str]:
    """출처 규칙 위반을 문장으로 돌려준다 (`[확실]` 값 비교와는 다른 검사다)."""
    number = row["번호"].strip()
    source = row["결과_파일"].strip()
    if source in _PENDING:
        return []
    problems: list[str] = []
    if number in MAIN_LOOP_NUMBERS and source != MAIN_LOOP_SOURCE:
        problems.append(
            f"{number}: 출처 규칙 - 1차 폐루프 주 결과는 results/{MAIN_LOOP_SOURCE}"
            f"(등록 보정)에서만 온다. 지금은 results/{source}다"
            " (D214·D206: 등록 보정이 주 결과, 재촬영 전 값은 '보정 민감도' 절로)")
    if source == PRE_RESHOOT_SOURCE and SENSITIVITY_MARK not in row["비고"]:
        problems.append(
            f"{number}: 재촬영 전 보정(results/{PRE_RESHOOT_SOURCE})을 쓰는 줄은"
            f" 비고에 '{SENSITIVITY_MARK}'를 적어야 한다 - 주 결과와 섞이지 않게")
    return problems


def check_row(row: dict) -> list[str]:
    """한 줄을 검사하고 문제를 문장으로 돌려준다 (빈 목록이면 통과)."""
    problems: list[str] = source_problems(row)
    number, written = row["번호"].strip(), row["값"].strip()
    if written in _PENDING or row["결과_파일"].strip() in _PENDING:
        return []  # 아직 결과가 없는 칸: 규칙 6에 따라 비워 둔 것이므로 검사 대상이 아니다
    try:
        actual = value_for(row["결과_파일"].strip(), row["경로"].strip())
        if not same_number(written, actual):
            problems.append(f"{number}: 색인표 {written} ≠ 결과 {actual}"
                            f" ({row['결과_파일'].strip()} {row['경로'].strip()})")
    except CheckError as error:
        problems.append(f"{number}: {error}")

    note = row.get("비고") or ""
    if BODY_PENDING_MARK in note:
        # 숫자는 위에서 이미 검사했다 - 본문 번호표만 보류한다 (D289)
        if not re.search(r"D\d{2,}", note):
            problems.append(f"{number}: '{BODY_PENDING_MARK}' 줄은 비고에 보류를 정한"
                            " D번호를 같이 적어야 한다")
        return problems

    paper_file = PAPER / row["문장_파일"].strip()
    if not paper_file.is_file():
        problems.append(f"{number}: 논문 파일이 없다: paper/{row['문장_파일'].strip()}")
        return problems
    tag = f"[{number}]"
    lines = [line for line in paper_file.read_text(encoding="utf-8").splitlines() if tag in line]
    if not lines:
        problems.append(f"{number}: 번호표 {tag}가 paper/{row['문장_파일'].strip()}에 없다")
    elif not any(written in line for line in lines):
        problems.append(f"{number}: {tag} 문장에 숫자 '{written}'가 없다")
    return problems


def load_index(path: Path = INDEX) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if rows:
        missing = [column for column in COLUMNS if column not in rows[0]]
        if missing:
            raise CheckError(f"색인표에 열이 없다: {missing}")
    seen: dict[str, int] = {}
    for index, row in enumerate(rows, start=2):
        number = row["번호"].strip()
        if not re.fullmatch(r"N\d{2,}", number):
            raise CheckError(f"{path.name}:{index} 번호가 N07 꼴이 아니다: {number!r}")
        if number in seen:
            raise CheckError(f"{path.name}:{index} 번호가 겹친다: {number}")
        seen[number] = index
    return rows


def unindexed_tags(rows: list[dict]) -> list[str]:
    """논문 본문에 있지만 색인표에 없는 번호표 (거꾸로 빠진 것)."""
    known = {row["번호"].strip() for row in rows}
    found: set[str] = set()
    for markdown in sorted(PAPER.glob("*.md")):
        found |= set(re.findall(r"\[(N\d{2,})\]", markdown.read_text(encoding="utf-8")))
    return sorted(found - known)


def main() -> int:
    rows = load_index()
    problems: list[str] = []
    for row in rows:
        problems.extend(check_row(row))
    for tag in unindexed_tags(rows):
        problems.append(f"{tag}: 본문에 있으나 색인표에 없다")
    checked = sum(1 for row in rows if row["값"].strip() not in _PENDING)
    pending = len(rows) - checked
    print(f"[paper] 색인표 {len(rows)}줄 중 {checked}줄 검사"
          + (f", {pending}줄은 결과 대기" if pending else ""))
    if problems:
        print(f"[paper] 문제 {len(problems)}건:")
        for problem in problems:
            print("  -", problem)
        return 1
    print("[paper] 모든 숫자가 results/의 값과 같다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
