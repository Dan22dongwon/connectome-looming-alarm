#!/usr/bin/env python3
r"""영어 원고 검사 - `paper_en/`이 규칙을 지키는지 본다 (D358).

두 갈래다 `[확실]`:

**빌드 검사**(지금부터 통과해야 한다)
1. `\\num{Nxx}`로 쓴 번호가 `generated/numbers.tex`에 **정의돼 있다**(미정의 매크로).
2. `\\cite{Rnn}` 키가 `generated/references.bib`에 **있다**.
3. 생성물이 **원본과 어긋나지 않았다** - 지금 다시 만든 것과 글자까지 같다.

**투고 전 검사** `--submit`(끝날 때 통과한다)
4. **자리표시 잔존**: `AUTHOR_NAME` · `AFFILIATION` · `EMAIL` · `TODO` · `TBD` ·
   `[확인 필요]` · `[모름]` · `[RW-n]`.
5. **한글 잔존**: 손으로 쓴 `.tex`의 **주석 아닌 줄**에 한글이 있으면 실패한다
   (`generated/`는 자동 생성 주석이라 뺀다).
6. **번호 검사**(D372): 그림 번호가 **본문 첫 언급 순서**와 같다(캡션 안의 참조는
   세지 않는다 - 캡션이 뒤 그림을 가리키는 것은 정상이다).
7. **덮임 검사**(D372): 한국어 원고가 **그림·표로 결과를 싣는 비교 대상**은 영어 원고
   **본문 또는 보충자료**에도 그림·표로 있어야 한다. 한국어가 가리키는 그림 파일
   (`figures/out/figNN_*.png`)이 영어 쪽 `\includegraphics`에 하나도 없으면 **실패**다.
   왜 두는가: 영어 원고가 2차만 싣게 된 것은 **명시적 결정이 아니라 개요의 누락**이었고
   (D353 개요의 Results 열에 1차 절이 없었다), 그 누락을 사람이 눈으로 잡지 못했다.
9. **저장소 주소 자리표시**(D384): `<ORG>` · `<REPO>`가 남아 있으면 **한 건으로 묶어**
   실패한다 — 조직 이름이 정해지면 채운다. DOI 자리는 원고에 **두지 않는다**(사전공개
   뒤에 공개본 README의 "How to cite"에서 채운다).
8. **FlyWire 라이선스 검사**(D380): 원고(`paper/*.md` · `paper_en/**.tex`) · 저장소
   `README.md` · 공개용 `NOTICE`·`README`를 만드는 `scripts/export_release.py`에서
   **"FlyWire"와 "CC BY 4.0"이 같은 문장에** 나오면 **실패**한다. 기준은 더 엄격한
   **CC BY-NC 4.0**이다(FlyWire 인용 지침) — Zenodo 기록의 `cc-by-4.0`과 다르고, 그
   차이를 적을 때도 두 표기를 **다른 문장**에 두어야 섞이지 않는다.

쓰기: `python scripts/check_paper_en.py [--submit]` (또는 `make paper-en-check`).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import make_bibtex  # noqa: E402
import make_number_macros as macros  # noqa: E402

PAPER_EN = PROJECT_ROOT / "paper_en"
NUMBERS_TEX = PAPER_EN / "generated" / "numbers.tex"
BIB = PAPER_EN / "generated" / "references.bib"

NUM_USE = re.compile(r"\\num\{([^}]*)\}")
#: 번호 꼴. `\num{#1}`처럼 매크로 인수가 들어온 자리는 쓰임이 아니라 정의다.
NUMBER_KEY = re.compile(r"N\d+")
CITE_USE = re.compile(r"\\cite\{([^}]*)\}")
BIB_KEY = re.compile(r"^@\w+\{([^,]+),", re.M)
DEFINED = re.compile(r"\\paperNdef\{([^}]+)\}")
HANGUL = re.compile(r"[가-힣]")
PLACEHOLDERS = ("AUTHOR_NAME", "AUTHOR\\_NAME", "AFFILIATION", "EMAIL", "TODO", "TBD",
                "[확인 필요]", "[모름]")
RW = re.compile(r"\[RW-\d+\]")
#: `\num{}` 밖에 손으로 적힌 숫자. **경고만** 한다 (D359): 설정값(50 Hz · 0.00125 s ·
#: 600 it · 0.10/0.20/0.30)은 손으로 적는 것이 맞고, **측정값**은 색인표를 거쳐야 한다.
#: 어느 쪽인지는 사람이 가려야 하므로 기계는 **목록만** 낸다.
LITERAL = re.compile(r"(?<![\w\\{])\d+(?:\.\d+)?(?![\w}])")
STRIP_FOR_LITERALS = (re.compile(r"\\num\{[^}]*\}"), re.compile(r"\\cite\{[^}]*\}"),
                      re.compile(r"\\(?:label|ref|input|usepackage|documentclass|newcommand)\{[^}]*\}"))


def hand_written() -> list[Path]:
    """손으로 쓴 `.tex` (생성물은 뺀다)."""
    return sorted(p for p in PAPER_EN.rglob("*.tex") if "generated" not in p.parts)


def strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def check_build() -> list[str]:
    problems: list[str] = []
    if not NUMBERS_TEX.is_file() or not BIB.is_file():
        return ["생성물이 없다 - `make paper-en-generate`를 먼저 돌려라"]
    defined = set(DEFINED.findall(NUMBERS_TEX.read_text(encoding="utf-8")))
    keys = set(BIB_KEY.findall(BIB.read_text(encoding="utf-8")))
    for path in hand_written():
        # 주석 줄은 보지 않는다 - 주석의 보기(`\num{Nxx}`)가 검사를 깨뜨렸다 `[확실: 실측]`.
        text = strip_comments(path.read_text(encoding="utf-8"))
        for group in NUM_USE.findall(text):
            for number in (n.strip() for n in group.split(",")):
                if not number or number.startswith("#"):
                    continue          # 매크로 정의의 인수(`\num{#1}`)는 쓰임이 아니다
                if not NUMBER_KEY.fullmatch(number):
                    problems.append(f"{path.name}: 번호 꼴이 아니다: \\num{{{number}}}")
                elif number not in defined:
                    problems.append(f"{path.name}: 정의되지 않은 숫자 매크로 \\num{{{number}}}")
        for group in CITE_USE.findall(text):
            for key in (k.strip() for k in group.split(",")):
                if key and key not in keys:
                    problems.append(f"{path.name}: BibTeX에 없는 인용 키 {key}")
    fresh_bib, bib_problems = make_bibtex.build()
    problems += [f"BibTeX을 다시 만들 수 없다: {p}" for p in bib_problems]
    if not bib_problems and fresh_bib.strip() not in BIB.read_text(encoding="utf-8"):
        problems.append("generated/references.bib가 표와 어긋났다 - 다시 만들어야 한다")
    fresh_numbers = set(macros.macros())
    if fresh_numbers != defined:
        missing = sorted(fresh_numbers ^ defined)
        problems.append(f"generated/numbers.tex가 numbers.csv와 어긋났다 ({missing[:5]} …)")
    return problems


LABEL_ANY = r"(fig:[A-Za-z]+|tab:[A-Za-z]+)"
NEWLABEL = re.compile(r"\\newlabel\{" + LABEL_ANY + r"\}\{\{([^}]*)\}\{(\d+)\}")
FLOAT_BLOCK = re.compile(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", re.S)
INPUT_ORDER = re.compile(r"\\input\{(sections/[a-z_]+)\}")
REF_USE = re.compile(r"\\ref\{" + LABEL_ANY + r"\}")


def numbering() -> list[str]:
    """그림 번호가 **본문 첫 언급 순서**와 맞는지 (D372). 캡션 안의 참조는 세지 않는다."""
    aux = PAPER_EN / "main.aux"
    main = PAPER_EN / "main.tex"
    if not aux.is_file() or not main.is_file():
        return []
    numbers = {m.group(1): m.group(2) for m in NEWLABEL.finditer(aux.read_text(encoding="utf-8"))}
    first: dict[str, int] = {}
    position = 0
    for part in INPUT_ORDER.findall(main.read_text(encoding="utf-8")):
        path = PAPER_EN / f"{part}.tex"
        if not path.is_file():
            continue
        body = FLOAT_BLOCK.sub(" ", path.read_text(encoding="utf-8"))
        for match in REF_USE.finditer(body):
            first.setdefault(match.group(1), position + match.start())
        position += path.stat().st_size
    figures = [(float(numbers[k]), k) for k in numbers
               if k.startswith("fig:") and k in first and numbers[k].replace(".", "", 1).isdigit()]
    by_number = [k for _, k in sorted(figures)]
    by_mention = [k for _, k in sorted(figures, key=lambda f: first[f[1]])]
    if by_number != by_mention:
        return [f"그림 번호가 첫 언급 순서와 다르다: 번호 순 {by_number} · 언급 순 {by_mention}"]
    return []


KOREAN_FIGURE = re.compile(r"figures/out/(fig[0-9A-Za-z_]+)\.png")
INCLUDED = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def coverage() -> list[str]:
    """한국어 원고가 그림으로 싣는 대상이 영어(본문+보충)에도 있는지 (D372)."""
    korean = PROJECT_ROOT / "paper"
    if not korean.is_dir():
        return []
    wanted: set[str] = set()
    for markdown in sorted(korean.glob("*.md")):
        wanted |= set(KOREAN_FIGURE.findall(markdown.read_text(encoding="utf-8")))
    have: set[str] = set()
    for path in hand_written():
        for name in INCLUDED.findall(strip_comments(path.read_text(encoding="utf-8"))):
            have.add(Path(name).stem)
    missing = sorted(wanted - have)
    return [f"한국어 원고의 그림 {name}이 영어 원고(본문·보충)에 없다" for name in missing]


#: D380: "FlyWire"와 "CC BY 4.0"이 **같은 문장**에 있으면 실패. `CC BY-NC 4.0`은
#: 걸리지 않는다(문자열이 다르다). 문장은 `.`·`!`·`?`·줄바꿈·`|`(표 칸)으로 자르는데,
#: **숫자 사이의 점은 자르지 않는다** - 안 그러면 "CC BY 4.0"이 둘로 쪼개져 규칙이
#: 조용히 통과한다(처음 구현에서 실제로 그랬다).
DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
SENTENCE = re.compile(r"[^.!?\n|]+")
LICENCE_SCOPE = ("paper/*.md", "README.md")
LICENCE_FILES = ("scripts/export_release.py",)


def licence_sentences() -> list[str]:
    """FlyWire와 CC BY 4.0이 같은 문장에 적혔는가 (D380)."""
    paths = [p for pattern in LICENCE_SCOPE for p in sorted(PROJECT_ROOT.glob(pattern))]
    paths += [PROJECT_ROOT / name for name in LICENCE_FILES]
    paths += list(hand_written())
    problems: list[str] = []
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            for piece in SENTENCE.findall(DECIMAL.sub("\u0001", line)):
                sentence = piece.replace("\u0001", ".")
                if "FlyWire" in sentence and "CC BY 4.0" in sentence:
                    problems.append(
                        f"{path.relative_to(PROJECT_ROOT)}:{number}: FlyWire와 "
                        f"'CC BY 4.0'이 같은 문장에 있다 - 기준은 CC BY-NC 4.0이다 "
                        f"(D380): {sentence.strip()[:70]!r}")
    return problems


#: D384: 저장소 주소 자리표시. 파일마다 한 줄씩 내지 않고 **한 건으로 묶는다** —
#: 남은 자리표시가 "조직 이름 하나"임이 보고에서 바로 드러나게 한다.
REPO_PLACEHOLDER = re.compile(r"<(?:ORG|REPO)>")


def repo_placeholder() -> list[str]:
    """`<ORG>`·`<REPO>`가 남은 파일을 한 건으로 묶어 돌려준다 (D384)."""
    hit = []
    for path in hand_written():
        if REPO_PLACEHOLDER.search(path.read_text(encoding="utf-8")):
            hit.append(path.name)
    if not hit:
        return []
    return [f"저장소 주소가 아직 자리표시다 (<ORG>/<REPO>): {' · '.join(sorted(hit))}"
            " - 조직 이름이 정해지면 채운다"]


def check_submit() -> list[str]:
    problems: list[str] = []
    for path in hand_written():
        text = path.read_text(encoding="utf-8")
        for mark in PLACEHOLDERS:
            if mark in text:
                problems.append(f"{path.name}: 자리표시가 남았다 ({mark})")
        if RW.search(text):
            problems.append(f"{path.name}: Related Work 자리표시가 남았다 ([RW-n])")
        for number, line in enumerate(strip_comments(text).splitlines(), start=1):
            if HANGUL.search(line):
                problems.append(f"{path.name}:{number}: 한글이 남았다 ({line.strip()[:30]!r})")
    problems += coverage()
    problems += numbering()
    problems += licence_sentences()
    problems += repo_placeholder()
    return problems


def literal_numbers() -> dict[str, list[str]]:
    """`\num{}` 밖에 손으로 적힌 숫자를 파일별로 모은다 (경고용 · D359)."""
    found: dict[str, list[str]] = {}
    for path in hand_written():
        text = strip_comments(path.read_text(encoding="utf-8"))
        for pattern in STRIP_FOR_LITERALS:
            text = pattern.sub(" ", text)
        hits = LITERAL.findall(text)
        if hits:
            found[path.name] = hits
    return found


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    problems = check_build()
    print(f"[paper_en] 빌드 검사: 손으로 쓴 .tex {len(hand_written())}개 · "
          f"숫자 매크로 {len(DEFINED.findall(NUMBERS_TEX.read_text(encoding='utf-8'))) if NUMBERS_TEX.is_file() else 0}개 · "
          f"BibTeX 항목 {len(BIB_KEY.findall(BIB.read_text(encoding='utf-8'))) if BIB.is_file() else 0}개")
    if problems:
        print(f"[paper_en] 빌드 검사 문제 {len(problems)}건:")
        for problem in problems:
            print("  -", problem)
        return 1
    print("[paper_en] 빌드 검사 통과")
    literals = literal_numbers()
    if literals:
        total = sum(len(v) for v in literals.values())
        print(f"[paper_en] 경고: \\num{{}} 밖의 숫자 {total}개 - 설정값은 괜찮지만 "
              "측정값이면 색인표(numbers.csv)를 거쳐야 한다:")
        for name, hits in literals.items():
            print(f"  - {name}: {' · '.join(sorted(set(hits), key=len))}")
    if "--submit" not in argv:
        return 0
    left = check_submit()
    if left:
        print(f"[paper_en] 투고 전 검사: 아직 {len(left)}건 남았다 (원고를 쓰는 동안은 정상이다):")
        for item in left:
            print("  -", item)
        return 1
    print("[paper_en] 투고 전 검사 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
