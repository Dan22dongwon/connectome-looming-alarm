"""D456 - PDF 숨은 정보 검사 (링크 주석 · 첨부 파일 · 문서 정보 · XMP · 압축 스트림 안 글자).

왜: D455 패키지의 한국어 PDF에 로컬 홈 경로를 가리키는 file: 링크 주석이 있었다(독립 감사 지적). 글자 검사(pdftotext)로는
링크 주석 · 메타데이터 · 압축 스트림 안 문자열이 보이지 않는다.

규칙:
- 링크 URL은 https · http · mailto만 허용한다. file: 등 다른 스킴, 로컬 경로가 든 URL은 결함이다.
- 첨부 파일(EmbeddedFile)은 0개여야 한다.
- 문서 정보 · XMP · 원시 바이트 · Flate로 압축된 스트림의 풀린 내용에 로컬 경로 패턴이 없어야 한다.
- 보고에는 **종류 · 쪽 · 스킴 · 개수만** 적는다. 찾은 문자열 자체는 출력하지 않는다(민감 정보를 로그에 남기지 않는다).

쓰기: python3 -I scripts/pdf_security.py <pdf> [...]   (결함이 있으면 종료 코드 1)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import zlib
from pathlib import Path

ALLOWED_SCHEMES = ("https", "http", "mailto")
#: 로컬 경로 · 사용자 계정 흔적 (바이트 정규식). 일치한 내용은 보고하지 않는다.
LOCAL_PATH = [re.compile(rb"/home/[A-Za-z0-9._-]+"), re.compile(rb"/Users/[A-Za-z0-9._-]+"),
              re.compile(rb"[A-Za-z]:\\\\?Users\\\\?[A-Za-z0-9._-]+"), re.compile(rb"file:/+"), re.compile(rb"/tmp/claude-\d+"),
              re.compile(rb"/root/")]
STREAM = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)


def _local_path_hits(data: bytes) -> int:
    return sum(len(p.findall(data)) for p in LOCAL_PATH)


def _inflated_streams(raw: bytes):
    for m in STREAM.finditer(raw):
        body = m.group(1)
        try:
            yield zlib.decompress(body)
        except zlib.error:
            try:
                yield zlib.decompressobj().decompress(body)
            except zlib.error:
                continue


def scan_pdf(path: Path) -> dict:
    """결함 목록(문자열 없이)과 요약을 돌려준다."""
    path = Path(path)
    findings: list[dict] = []
    urls = subprocess.run(["pdfinfo", "-url", str(path)], capture_output=True, text=True)
    n_urls = 0
    for line in urls.stdout.splitlines()[1:]:
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        n_urls += 1
        page, url = parts[0], parts[2]
        scheme = url.split(":", 1)[0].lower() if ":" in url else "(relative)"
        if scheme not in ALLOWED_SCHEMES:
            findings.append({"kind": "link_scheme_not_allowed", "page": page, "scheme": scheme})
        if _local_path_hits(url.encode()):
            findings.append({"kind": "link_contains_local_path", "page": page, "scheme": scheme})
    att = subprocess.run(["pdfdetach", "-list", str(path)], capture_output=True, text=True)
    m = re.search(r"(\d+)\s+embedded files", att.stdout)
    n_att = int(m.group(1)) if m else 0
    if n_att:
        findings.append({"kind": "embedded_files", "count": n_att})
    info = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    if _local_path_hits(info.encode()):
        findings.append({"kind": "document_info_local_path", "count": _local_path_hits(info.encode())})
    xmp = subprocess.run(["pdfinfo", "-meta", str(path)], capture_output=True, text=True).stdout
    if _local_path_hits(xmp.encode()):
        findings.append({"kind": "xmp_local_path", "count": _local_path_hits(xmp.encode())})
    raw = path.read_bytes()
    if _local_path_hits(raw):
        findings.append({"kind": "raw_bytes_local_path", "count": _local_path_hits(raw)})
    inflated = sum(_local_path_hits(s) for s in _inflated_streams(raw))
    if inflated:
        findings.append({"kind": "compressed_stream_local_path", "count": inflated})
    if b"/EmbeddedFile" in raw and not n_att:
        findings.append({"kind": "embedded_file_object"})
    return {"file": path.name, "urls": n_urls, "embedded_files": n_att, "findings": findings, "clean": not findings}


def main(argv: list[str]) -> int:
    reports = [scan_pdf(Path(a)) for a in argv]
    print(json.dumps(reports, ensure_ascii=False, indent=1))
    return 0 if all(r["clean"] for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
