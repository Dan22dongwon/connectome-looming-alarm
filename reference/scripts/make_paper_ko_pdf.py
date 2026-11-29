"""D454 - 한국어 원고 PDF: paper/01~07 마크다운 → HTML → PDF (이미 설치된 도구만 쓴다).

- 마크다운 변환: 시스템 python3의 markdown-it-py (CommonMark + 표). 새 패키지를 설치하지 않는다.
- PDF: 설치된 google-chrome의 headless 인쇄. 글꼴은 시스템의 Noto Sans CJK KR.
- 그림: 본문이 처음 `figures/out/figNN_*.png`를 가리키는 문단 바로 뒤에 그 그림(한국어판)을 넣고,
  캡션은 그림 메타(`*.meta.json`)의 caption을 쓴다. 원고 글자 · 숫자는 바꾸지 않는다.
- 쓰기: python3 -I scripts/make_paper_ko_pdf.py  → paper/paper_ko.pdf (+ paper/build/paper_ko.html)
- 한계: Chrome PDF에는 생성 시각이 들어가 바이트 재현은 되지 않는다(본문 텍스트는 같다).
"""
import base64
import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
PARTS = ["01_introduction.md", "02_methods.md", "03_results.md", "04_limitations.md", "05_supplement.md",
         "06_references.md", "07_statements.md"]
FIG = re.compile(r"figures/out/(fig\d+[A-Za-z0-9_]*)\.png")
SAFE_LINK = re.compile(r'<a href="([^"]*)"[^>]*>')
CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
@page wide { size: A4 landscape; margin: 12mm 12mm 12mm 12mm; }
.wide { page: wide; }
body { font-family: "Noto Sans CJK KR", "Noto Sans KR", sans-serif; font-size: 9.6pt; line-height: 1.55; color: #111; }
h1 { font-size: 15pt; border-bottom: 1px solid #999; padding-bottom: 3px; margin-top: 1.6em; page-break-after: avoid; }
h2 { font-size: 12.5pt; margin-top: 1.3em; page-break-after: avoid; }
h3, h4 { font-size: 10.5pt; page-break-after: avoid; }
table { border-collapse: collapse; font-size: 7.2pt; margin: 0.6em 0; width: 100%; }
th, td { border: 1px solid #bbb; padding: 2px 3px; vertical-align: top; overflow-wrap: anywhere; }
th { background: #f0f0f0; }
code { font-family: "Noto Sans Mono CJK KR", monospace; font-size: 8.4pt; background: #f4f4f4; padding: 0 2px; word-break: break-all; }
pre { white-space: pre-wrap; font-size: 8pt; background: #f6f6f6; padding: 4px; }
blockquote { border-left: 3px solid #ccc; margin: 0.6em 0; padding: 0 0.8em; color: #333; }
figure { margin: 0.8em 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 120mm; }
figcaption { font-size: 8pt; color: #333; text-align: left; margin-top: 3px; }
.cover { font-size: 8.5pt; color: #444; border: 1px solid #ccc; padding: 6px 8px; margin-bottom: 1em; }
"""


def with_figures(text: str, seen: set) -> str:
    out, paragraph, pending = [], [], []
    for line in text.splitlines():
        if line.strip() == "" and pending:
            out.extend(paragraph)
            paragraph = []
            for name in pending:
                meta = json.loads((ROOT / f"figures/out/{name}.meta.json").read_text(encoding="utf-8"))
                cap = html.escape(meta.get("caption", ""))
                data = base64.b64encode((ROOT / "figures/out" / (name + ".png")).read_bytes()).decode()
                out += ["", f'<figure><img src="data:image/png;base64,{data}">'
                            f"<figcaption><b>{name}</b> — {cap}</figcaption></figure>", ""]
            pending = []
            out.append(line)
            continue
        paragraph.append(line)
        for m in FIG.finditer(line):
            if m.group(1) not in seen:
                seen.add(m.group(1))
                pending.append(m.group(1))
        if line.strip() == "":
            out.extend(paragraph)
            paragraph = []
    out.extend(paragraph)
    return "\n".join(out)


def main() -> int:
    # D456: 원고의 "[구간](설명)" 글자가 링크로 해석돼 괄호 글자가 사라지고 로컬 file: 링크가 생겼다 →
    # 인라인 링크 · 이미지 규칙을 끄고(자동 링크 <https://…>는 둔다), http(s) · mailto가 아닌 href는 지운다.
    md = MarkdownIt("commonmark", {"html": True}).enable("table").disable(["link", "image"])
    seen: set = set()
    head = subprocess.check_output(["git", "rev-parse", "--short=8", "HEAD"], cwd=ROOT, text=True).strip()
    body = [f'<div class="cover">한국어 원고 (작업 원본 paper/*.md에서 생성) · '
            "번호표 [Nxxx]는 paper/numbers.csv의 결과 파일 경로로 이어진다 · 그림은 figures/out(한국어판)</div>"]
    for part in PARTS:
        rendered = md.render(with_figures((ROOT / "paper" / part).read_text(encoding="utf-8"), seen))
        # 참고문헌 표(13칸)는 가로 쪽에 둔다
        body.append(f'<div class="wide">{rendered}</div>' if part == "06_references.md" else rendered)
    body = [SAFE_LINK.sub(lambda m: m.group(0) if m.group(1).startswith(("https://", "http://", "mailto:")) else "<a>", b) for b in body]
    doc = f'<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>한국어 원고</title><style>{CSS}</style></head><body>{"".join(body)}</body></html>'
    build = ROOT / "paper/build"
    build.mkdir(exist_ok=True)
    page = build / "paper_ko.html"
    page.write_text(doc, encoding="utf-8")
    pdf = ROOT / "paper/paper_ko.pdf"
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}",
                        "--no-pdf-header-footer", "--allow-file-access-from-files", f"--print-to-pdf={pdf}", page.as_uri()],
                       check=True, capture_output=True, timeout=300)
    print(json.dumps({"pdf": str(pdf.relative_to(ROOT)), "bytes": pdf.stat().st_size, "figures": sorted(seen)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
