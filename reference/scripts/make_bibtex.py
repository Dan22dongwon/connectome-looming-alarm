#!/usr/bin/env python3
r"""`paper/06_references.md` -> `paper_en/generated/references.bib` (D358).

왜 있는가 `[확실]`: 서지를 두 곳에 손으로 적으면 어긋난다. 표가 하나뿐인 원본이고
BibTeX은 **거기서 만든다**. 규칙 넷:

1. **인용하는 줄만** 담는다 (D357 3번) - 한국어 본문의 `[Rnn]` 태그와 영어 원고의
   `\cite{Rnn}`를 **합친 것**이 기준이다(주석 줄은 세지 않는다). 미인용 줄의
   `[확인 필요]`가 빌드를 막지 않게 하는 결정과 같은 기준이다.
2. 인용하는 줄에 `[확인 필요]`가 있으면 **만들지 않고 실패한다** (빌드 관문).
3. 유형이 항목 종류를 정한다: `journal` -> `@article` · `conference-*` ->
   `@inproceedings` · `arXiv`·`software`·`docs`·`product`·`dataset` -> `@misc`.
4. **한글이 남은 칸은 그대로 내보내지 않는다** - 영어 원고에 한글이 새면 투고 전
   검사가 잡기 전에 BibTeX이 먼저 막는다. 사람 이름이 아닌 저자·제목·출처는
   `paper_en/references_en.csv`에 영어 표기를 적어 두고 거기서 가져온다.

쓰기: `python scripts/make_bibtex.py` (또는 `make paper-en-generate`).
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import check_references as refs  # noqa: E402

OVERRIDES = PROJECT_ROOT / "paper_en" / "references_en.csv"
OUT = PROJECT_ROOT / "paper_en" / "generated" / "references.bib"
HANGUL = re.compile(r"[가-힣]")
PAPER_EN = PROJECT_ROOT / "paper_en"
CITE_USE = re.compile(r"\\cite\{([^}]*)\}")
COMMENT = re.compile(r"(?<!\\)%.*$", re.M)
VOLUME = re.compile(r"^([^()]+?)(?:\((.+)\))?$")
#: LaTeX에서 뜻이 있는 글자. `flywire_annotations`의 밑줄이 수식으로 읽혀 **빌드가
#: 깨졌다** `[확실: 실측]` - 내보내는 모든 칸을 여기서 막는다.
TEX_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
              "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
              "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
ENTRY = {"journal": "article", "conference-PMLR": "inproceedings",
         "conference-proceedings": "inproceedings", "arXiv": "misc",
         "software": "misc", "docs": "misc", "product": "misc", "dataset": "misc"}


def overrides() -> dict[str, dict[str, str]]:
    if not OVERRIDES.is_file():
        return {}
    with OVERRIDES.open(encoding="utf-8") as handle:
        return {row["번호"]: row for row in csv.DictReader(handle)}


def english_cites() -> set[str]:
    r"""영어 원고가 `\cite{}`로 쓴 키 (주석은 뺀다 - 주석의 보기가 서지를 끌어오면 안 된다)."""
    found: set[str] = set()
    for path in sorted(PAPER_EN.rglob("*.tex")):
        if "generated" in path.parts:
            continue
        text = COMMENT.sub("", path.read_text(encoding="utf-8"))
        for group in CITE_USE.findall(text):
            found |= {key.strip() for key in group.split(",") if key.strip()}
    return found


def authors(value: str) -> str:
    """표의 저자 칸을 BibTeX 꼴로. `외`는 `and others`, 쉼표 구분은 `and`."""
    value = value.replace(" 외", " and others")
    if value.startswith("{"):
        return value
    parts = [p.strip() for p in value.split(",") if p.strip()]
    out = []
    for part in parts:
        if part == "and others":
            out.append("others")
        elif part.endswith(" and others"):
            out.extend([part[: -len(" and others")].strip(), "others"])
        else:
            out.append(part)
    return " and ".join(out)


def escape_tex(value: str) -> str:
    """BibTeX 칸을 LaTeX가 그대로 읽을 수 있게 막는다 (URL·DOI는 손대지 않는다)."""
    for raw, safe in TEX_ESCAPE.items():
        value = value.replace(raw, safe)
    return value


def fields(cells: list[str], english: dict[str, str]) -> tuple[str, dict[str, str]]:
    number, kind = cells[0], cells[1]
    author = english.get("저자_en") or authors(cells[2])
    title = english.get("제목_en") or cells[4]
    venue = english.get("출처_en") or cells[5]
    volume, issue = VOLUME.match(cells[6]).groups() if cells[6] != refs.NOT_APPLICABLE else (None, None)
    out: dict[str, str] = {"author": author, "title": title}
    year = cells[3]
    accessed = refs.ACCESSED.search(cells[-1])
    # 연도가 `해당 없음`이면 **연도 칸을 내지 않는다** - 조회 연도를 출판 연도처럼
    # 보이게 하면 안 된다 `[확실]`. 대신 note의 `accessed`가 그 자리를 맡는다.
    if year != refs.NOT_APPLICABLE:
        out["year"] = year
    entry = ENTRY[kind]
    if entry == "article":
        out["journal"] = venue
    elif entry == "inproceedings":
        out["booktitle"] = venue
    else:
        out["howpublished"] = venue
    if volume and volume != refs.NOT_APPLICABLE:
        out["volume"] = volume.strip()
    if issue:
        out["number"] = issue.strip()
    if cells[7] not in (refs.NOT_APPLICABLE, refs.UNKNOWN):
        out["pages"] = cells[7].replace("–", "--")
    identifier = cells[8]
    if identifier.startswith("10."):
        out["doi"] = identifier
    elif identifier.startswith("arXiv:"):
        out["eprint"] = identifier.split(":", 1)[1]
        out["archivePrefix"] = "arXiv"
    elif identifier.startswith(("PMID", "PMC")):
        out["note"] = identifier
    if cells[9] not in (refs.NOT_APPLICABLE, refs.UNKNOWN):
        out["url"] = cells[9]
    extra = (english.get("note_en") or "").strip()
    if accessed:
        extra = f"{extra}, " if extra else ""
        extra += f"accessed {accessed.group(1)}-{accessed.group(2)}-{accessed.group(3)}"
    if extra:
        out["note"] = f"{out['note']}, {extra}" if "note" in out else extra
    return entry, out


def build() -> tuple[str, list[str]]:
    cited = refs.body_tags() | english_cites()
    english = overrides()
    table = {row["cells"][0]: row["cells"] for row in refs.rows()}
    missing = sorted(cited - set(table))
    if missing:
        problems = [f"인용 키가 표에 없다: {' · '.join(missing)}"]
        return "", problems
    blocking = sorted(n for n in cited
                      if any(table[n][i] == refs.UNKNOWN for i in (*refs.CORE, *refs.REST)))
    problems = []
    if blocking:
        problems.append(f"인용하는 {len(blocking)}줄에 {refs.UNKNOWN}가 있다: "
                        + " · ".join(blocking))
    chunks = []
    for row in refs.rows():
        cells = row["cells"]
        if cells[0] not in cited:
            continue
        entry, values = fields(cells, english.get(cells[0], {}))
        for name, value in values.items():
            if HANGUL.search(value):
                problems.append(f"{cells[0]}: '{name}'에 한글이 남았다 ({value[:30]!r}) - "
                                "paper_en/references_en.csv에 영어 표기를 적어라")
        body = ",\n".join(
            f"  {name} = {{{value if name in ('url', 'doi', 'eprint') else escape_tex(value)}}}"
            for name, value in values.items() if value)
        chunks.append(f"@{entry}{{{cells[0]},\n{body}\n}}")
    return "\n\n".join(chunks), problems


def main() -> int:
    text, problems = build()
    if problems:
        print(f"[bib] 만들지 않았다 - 문제 {len(problems)}건:")
        for problem in problems:
            print("  -", problem)
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = ("% 자동 생성 - 손으로 고치지 않는다 (scripts/make_bibtex.py · D358)\n"
              "% 원본은 paper/06_references.md이고, 본문이 인용하는 줄만 담는다.\n\n")
    OUT.write_text(header + text + "\n", encoding="utf-8")
    print(f"[bib] {text.count('@')}개 항목 -> {OUT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
