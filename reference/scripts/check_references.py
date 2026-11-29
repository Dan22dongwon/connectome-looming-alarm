#!/usr/bin/env python3
"""참고문헌 표 검사 - `paper/06_references.md`가 제 규칙을 지키는지 본다.

왜 있는가 `[확실]`: 서지를 손으로 적으면 **빈 칸이 조용히 생기고** 확인하지 않은
항목이 확인된 것처럼 섞인다. `numbers.csv`가 숫자를 묶듯 이 표가 서지를 묶고,
이 스크립트가 일곱 가지를 본다.

1. 번호가 `R01`부터 **1씩 연속**이고 겹치지 않는다. 칸 수는 13이다.
2. **빈 칸이 없다.** 모르는 칸은 `[확인 필요]`로 적는다 (CLAUDE.md 규칙 2·6).
3. **유형**이 아는 값이다 (`journal` · `conference-PMLR` · `conference-proceedings` ·
   `arXiv` · `software` · `docs` · `product` · `dataset` · `[확인 필요]`).
4. **`해당 없음`은 유형이 허용한 칸에만** 있다 (D355). `해당 없음`은 "그 칸이
   구조적으로 없다"는 뜻이고 `[확인 필요]`("아직 확인하지 않았다")와 **다르다** -
   섞이면 "`[확인 필요]`가 남으면 빌드 실패" 규칙이 뜻을 잃는다.
   DOI가 구조적으로 없는 유형(PMLR · software · docs · product · dataset)은
   **URL이 필수**라 URL에 `해당 없음`을 쓸 수 없다.
5. **확인 상태는 칸에서 기계적으로 나온다** - 손으로 올려 적을 수 없다.
   `해당 없음`은 **채워진 값**으로 센다.
6. `DOI / arXiv` 칸이 아는 꼴이다 (`10.`·`arXiv:`·`PMID`·`PMC`·`해당 없음`·
   `[확인 필요]`). `URL` 칸은 `http`·`해당 없음`·`[확인 필요]`다.
7. `저장소 출처`가 가리키는 저장소 파일이 **실제로 있다**. 그리고 본문의 `[Rnn]`
   태그는 전부 이 표에 있다 (거꾸로 빠진 것도 본다).
8. 비고에 **"... 조회 <날짜>"**를 적은 줄은 `docs/refs_lookup/`에 그 번호의 **원문
   기록 파일이 있다** (D356). 조회했다고 적고 원문을 남기지 않으면 확인할 길이 없다.
9. 연도를 `해당 없음`으로 둔 줄(저장소·문서·제품·데이터셋)은 비고에
   **`accessed <YYYY-MM-DD>`**가 있다 (D357).

**빌드 관문** `--build-gate`: **본문이 인용하는 줄**에 `[확인 필요]`가 하나라도 있으면
실패한다 (D357 3번). 본문이 인용하지 않는 줄의 `[확인 필요]`는 **경고만** 하고
BibTeX에서도 빠진다 - 영어 원고에 안 들어가는 서지가 빌드를 영원히 막지 않게 한다.

쓰기: `python scripts/check_references.py` (또는 `make paper-check`).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER = PROJECT_ROOT / "paper"
TABLE = PAPER / "06_references.md"

UNKNOWN = "[확인 필요]"
NOT_APPLICABLE = "해당 없음"
STATUSES = ("[확실]", "[일부 확인]", UNKNOWN)
COLUMNS = ("번호", "유형", "저자", "연도", "제목", "저널·출처", "권", "쪽",
           "DOI / arXiv", "URL", "확인 상태", "저장소 출처", "비고")
#: 확인 상태를 계산할 때 보는 칸. 핵심 셋(저자·연도·제목)과 나머지.
CORE = (2, 3, 4)
REST = (1, 5, 6, 7, 8, 9)
DOI_COLUMN, URL_COLUMN, TYPE_COLUMN, STATUS_COLUMN, SOURCE_COLUMN = 8, 9, 1, 10, 11

#: 유형마다 `해당 없음`을 쓸 수 있는 칸 (D355 - 사용자 결정).
NA_ALLOWED: dict[str, set[str]] = {
    "journal": {"URL"},
    "conference-PMLR": {"DOI / arXiv"},
    "conference-proceedings": {"권", "쪽", "DOI / arXiv", "URL"},
    "arXiv": {"권", "쪽", "URL"},
    # 저장소·문서·제품·데이터셋은 **출판 연도가 없다** - 연도에도 `해당 없음`을 받고
    # 그 대신 비고에 `accessed <날짜>`를 **반드시** 적게 한다 (D357 - 사용자 결정 ㉯).
    "software": {"연도", "권", "쪽", "DOI / arXiv"},
    "docs": {"연도", "권", "쪽", "DOI / arXiv"},
    "product": {"연도", "권", "쪽", "DOI / arXiv"},
    "dataset": {"연도", "권", "쪽", "DOI / arXiv"},
    UNKNOWN: set(),
}
#: DOI 대신 링크로 가리키는 유형 - URL이 비면 식별자가 하나도 없다.
URL_REQUIRED = {"conference-PMLR", "software", "docs", "product", "dataset"}

ROW = re.compile(r"^\| (R\d{2}) \|")
DOI_OK = re.compile(r"^(10\.\d{4,}/|arXiv:\d{4}\.\d{4,5}|PMID \d+|PMC\d+)")
BACKTICK_PATH = re.compile(r"`([^\s`]+\.(?:md|ya?ml|py|csv))`")
#: 조회 기록 (D356). 비고에 "Crossref 조회 2026-11-09"처럼 적으면 원문 파일이 있어야 한다.
LOOKUP_NOTE = re.compile(r"(Crossref|NCBI\(PubMed\)|arXiv API|Zenodo API|GitHub API)[^·.]*조회")
LOOKUPS = PROJECT_ROOT / "docs" / "refs_lookup"
#: 연도를 `해당 없음`으로 둔 줄이 비고에 적어야 하는 조회일 (D357).
ACCESSED = re.compile(r"accessed (\d{4})-(\d{2})-(\d{2})")
YEAR_COLUMN = 3
#: 본문의 태그는 하나(`[R04]`)이거나 **묶음**(`[R11 · R28]`)이다. 좁게 읽으면
#: 묶음 안의 번호가 검사를 빠져나간다 `[확실: 실측]` - 처음 판이 그래서 9개만 셌다.
BODY_TAG = re.compile(r"\[(R\d{2}(?:\s*·\s*R\d{2})*)\]")


def rows(path: Path = TABLE) -> list[dict]:
    """표의 줄을 칸 사전으로 읽는다."""
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not ROW.match(line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        out.append({"cells": cells, "line": line})
    return out


def status_of(cells: list[str]) -> str:
    """확인 상태를 칸에서 계산한다 - 표의 설명과 같은 규칙이다 `[확실]`.

    `해당 없음`은 **채워진 값**이다: 권·쪽이 없는 arXiv 사전공개를 영원히
    `[확인 필요]`로 두면 "`[확인 필요]`가 남으면 빌드 실패" 규칙을 통과할 수 없다.
    """
    if any(cells[i] == UNKNOWN for i in CORE):
        return UNKNOWN
    if any(UNKNOWN in cells[i] for i in REST):
        return "[일부 확인]"
    return "[확실]"


def body_tags() -> set[str]:
    """본문에 적힌 `[Rnn]` 태그 (묶음도 쪼갠다. 참고문헌 표 자신은 뺀다)."""
    found: set[str] = set()
    for markdown in sorted(PAPER.glob("*.md")):
        if markdown.name == TABLE.name:
            continue
        for group in BODY_TAG.findall(markdown.read_text(encoding="utf-8")):
            found |= {part.strip() for part in group.split("·")}
    return found


def check(path: Path = TABLE) -> list[str]:
    problems: list[str] = []
    if not path.is_file():
        return [f"참고문헌 표가 없다: {path.relative_to(PROJECT_ROOT)}"]
    table = rows(path)
    if not table:
        return ["표에서 `| Rnn |` 줄을 하나도 읽지 못했다"]
    seen: set[str] = set()
    links: dict[str, str] = {}
    for index, row in enumerate(table, start=1):
        cells = row["cells"]
        number = cells[0]
        if len(cells) != len(COLUMNS):
            problems.append(f"{number}: 칸이 {len(cells)}개다 ({len(COLUMNS)}개여야 한다)")
            continue
        if number in seen:
            problems.append(f"{number}: 번호가 겹친다")
        seen.add(number)
        if number != f"R{index:02d}":
            problems.append(f"{number}: 번호가 연속이 아니다 (R{index:02d}이어야 한다)")
        for name, value in zip(COLUMNS, cells):
            if not value:
                problems.append(f"{number}: '{name}' 칸이 비어 있다 - 모르면 {UNKNOWN}로 적는다")
        kind = cells[TYPE_COLUMN]
        if kind not in NA_ALLOWED:
            problems.append(f"{number}: 유형 {kind!r}을 모르겠다 (쓸 수 있는 값: "
                            + " · ".join(NA_ALLOWED) + ")")
        else:
            allowed = NA_ALLOWED[kind]
            for name, value in zip(COLUMNS, cells):
                if value == NOT_APPLICABLE and name not in allowed:
                    problems.append(
                        f"{number}: '{name}' 칸에 '{NOT_APPLICABLE}'을 쓸 수 없다 "
                        f"(유형 {kind}가 허용하는 칸: "
                        + (" · ".join(sorted(allowed)) if allowed else "없음") + ")")
            if kind in URL_REQUIRED and cells[URL_COLUMN] == NOT_APPLICABLE:
                problems.append(f"{number}: 유형 {kind}는 DOI 대신 링크로 가리키므로 "
                                "URL이 필수다")
        if cells[YEAR_COLUMN] == NOT_APPLICABLE and not ACCESSED.search(cells[-1]):
            problems.append(f"{number}: 연도를 '{NOT_APPLICABLE}'으로 두었으면 비고에 "
                            "'accessed <YYYY-MM-DD>'를 적어야 한다 (D357)")
        wanted = status_of(cells)
        if cells[STATUS_COLUMN] != wanted:
            problems.append(f"{number}: 확인 상태 {cells[STATUS_COLUMN]!r}인데 "
                            f"칸에서 나오는 값은 {wanted!r}다")
        if cells[STATUS_COLUMN] not in STATUSES:
            problems.append(f"{number}: 확인 상태가 {list(STATUSES)} 밖이다")
        doi = cells[DOI_COLUMN]
        if doi not in (UNKNOWN, NOT_APPLICABLE):
            if not DOI_OK.match(doi):
                problems.append(f"{number}: 식별자 꼴을 모르겠다: {doi[:40]!r}")
            elif doi.startswith("10.") or doi.startswith("arXiv:"):
                if doi in links:
                    problems.append(f"{number}: 식별자가 {links[doi]}와 겹친다: {doi}")
                links[doi] = number
        url = cells[URL_COLUMN]
        if url not in (UNKNOWN, NOT_APPLICABLE) and not url.startswith("http"):
            problems.append(f"{number}: URL 꼴이 아니다: {url[:40]!r}")
        if LOOKUP_NOTE.search(cells[-1]):
            kept = sorted(LOOKUPS.glob(f"{number}_*")) if LOOKUPS.is_dir() else []
            if not kept:
                problems.append(f"{number}: 비고가 조회를 적었는데 "
                                f"docs/refs_lookup/{number}_*에 원문 기록이 없다")
        for relative in BACKTICK_PATH.findall(cells[SOURCE_COLUMN]):
            if not (PROJECT_ROOT / relative).is_file():
                problems.append(f"{number}: 저장소 출처의 파일이 없다: {relative}")
    unknown_tags = sorted(body_tags() - seen)
    if unknown_tags:
        problems.append(f"본문에 있으나 표에 없는 태그: {unknown_tags}")
    return problems


def unknown_rows(path: Path | None = None) -> tuple[list[str], list[str]]:
    """`[확인 필요]`가 남은 줄을 (본문 인용, 미인용)으로 가른다 `[확실]` (D357).

    `path`는 **부를 때** 정해진다 - 기본값으로 묶어 두면 시험이 표를 갈아도
    옛 경로를 읽는다(처음 판이 그래서 빈 결과를 냈다) `[확실: 실측]`.
    """
    cited = body_tags()
    blocking, warning = [], []
    for row in rows(path or TABLE):
        cells = row["cells"]
        if cells[STATUS_COLUMN] != UNKNOWN and not any(
                c == UNKNOWN for c in (cells[i] for i in REST)):
            continue
        (blocking if cells[0] in cited else warning).append(cells[0])
    return blocking, warning


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    gate = "--build-gate" in argv
    problems = check()
    table = rows() if TABLE.is_file() else []
    counts = {s: sum(1 for r in table if r["cells"][STATUS_COLUMN:STATUS_COLUMN + 1] == [s])
              for s in STATUSES}
    print(f"[refs] 참고문헌 {len(table)}줄 검사 · "
          + " · ".join(f"{s} {n}" for s, n in counts.items())
          + f" · 본문 태그 {len(body_tags())}개")
    if problems:
        print(f"[refs] 문제 {len(problems)}건:")
        for problem in problems:
            print("  -", problem)
        return 1
    print("[refs] 표가 규칙을 지킨다")
    blocking, warning = unknown_rows()
    if warning:
        print(f"[refs] 경고: 본문이 인용하지 않는 {len(warning)}줄에 {UNKNOWN}가 남아 있다 "
              f"({' · '.join(warning)}) - BibTeX에서 빠지므로 빌드를 막지 않는다")
    if not gate:
        return 0
    if blocking:
        print(f"[refs] 빌드 관문 실패: 본문이 인용하는 {len(blocking)}줄에 {UNKNOWN}가 있다 "
              f"({' · '.join(blocking)})")
        return 1
    print("[refs] 빌드 관문 통과: 본문이 인용하는 줄에 " + UNKNOWN + "가 없다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
