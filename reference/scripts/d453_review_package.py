"""D453 - 독립 AI 심사용 패키지를 만든다 (저장소 밖 공개 · 발송은 하지 않는다).

내용: 최종 PDF · 한국어 원고 · 영문 원천 · 원자료 목록(해시) · 핵심 데이터(에피소드 표 · 결과 파일) · 통계 코드 · 사전등록 기록 ·
미해결 문제 목록 · 재현 명령. 민감 정보 검사(개인 경로 · 계정 · 사설망 주소 · 비밀 파일)를 통과해야만 zip을 만든다.
저자 표기(이름 · 소속 · 연락처)는 원고의 일부라 그대로 둔다.
쓰기: python scripts/d453_review_package.py [출력 디렉터리 (기본 dist/d453_review_package)]
"""
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "pdf": ["paper_en/main.pdf", "paper_en/supplement.pdf"],
    "manuscript_ko": [f"paper/{n}" for n in ("README.md", "01_introduction.md", "02_methods.md", "03_results.md", "04_limitations.md",
                                              "05_supplement.md", "06_references.md", "07_statements.md", "99_appendix_history.md", "numbers.csv")],
    "manuscript_en_src": ["paper_en/main.tex", "paper_en/supplement.tex", "paper_en/generated/numbers.tex", "paper_en/generated/references.bib"]
                         + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "paper_en/sections").glob("*.tex")),
    "data_results": ["results/MANIFEST.csv"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results/f4").glob("f4_d45*.json")),
    "code_stats": ["scripts/d450_analysis.py", "scripts/f4_d450_plan.py", "scripts/f4_d450_confirm.py", "scripts/d451_recount.py",
                   "scripts/d451_clusters.py", "scripts/d451_mechanism.py", "scripts/d451_lead_mediation.py", "scripts/d451_h1h2_power.py",
                   "scripts/d452_analysis.py", "scripts/f4_d452_plan.py", "scripts/f4_d452_confirm.py", "scripts/d452_design_audit.py",
                   "scripts/f4_v3_plan.py", "scripts/d453_recount.py", "scripts/d453_s10_numbers.py", "scripts/d453_write_s10.py",
                   "scripts/d453_key_data.py", "scripts/check_paper_numbers.py", "tests/test_d452_confirm.py", "tests/test_f4_d452_plan.py",
                   "tests/test_d451_analysis.py", "tests/test_d453_freeze.py"],
    "preregistration": ["docs/d450_prereg.md", "docs/d452_prereg.md", "docs/d451_h1h2_prereg_draft.md", "docs/research_design.md"],
    "reports": ["docs/d452_report.md", "docs/d453_open_issues.md", "docs/d453_freeze.md", "docs/d452_generalisation_plan.md",
                "docs/manuscript_freeze_checklist.md", "results/f4/f4_d453_recount.json"],
}
PREREG_COMMITS = {"cb110d41": "D450 사전등록 (256쌍 확인 실험)", "bb4a4afa": "D450 결과",
                  "633e258c": "D452 사전등록 (좌우 상호작용)", "938fdb01": "D452 결과"}
SENSITIVE = [r"/home/[a-z]+", r"<PRIVATE_ACCOUNT>", r"<ACCOUNT>", r"dan-MS-\w+", r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b",
             r"\.ts\.net", r"(?i)tailscale", r"(?i)api[_-]?key\s*[:=]", r"(?i)secret\s*[:=]", r"(?i)password\s*[:=]", r"BEGIN [A-Z ]*PRIVATE KEY"]


def scrub(text: str) -> str:
    return text.replace(str(ROOT), "<REPO_ROOT>")


def main(out: str) -> int:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copied = []
    for sec, paths in FILES.items():
        for rel in paths:
            src = ROOT / rel
            assert src.is_file(), f"없음: {rel}"
            dst = out / sec / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".pdf":
                shutil.copyfile(src, dst)
            else:
                dst.write_text(scrub(src.read_text(encoding="utf-8")), encoding="utf-8")
            copied.append(dst)
    # 핵심 데이터: 에피소드 단위 표 + 원자료(npz) 목록 · 해시
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/d453_key_data.py"), str(out / "data_key")], check=True, cwd=ROOT)
    # 사전등록 커밋 기록 (날짜 · 제목 · 바뀐 파일)
    lines = ["# 사전등록 · 결과 커밋 기록 (git log에서 그대로)\n"]
    for c, what in PREREG_COMMITS.items():
        show = subprocess.check_output(["git", "show", "--stat", "--format=commit %H%nDate: %cI%nSubject: %s", c], cwd=ROOT, text=True)
        lines += [f"## {c} — {what}\n", "```", show.strip(), "```\n"]
    order = subprocess.check_output(["git", "log", "--format=%h %cI %s", "--ancestry-path", "cb110d41^..HEAD"], cwd=ROOT, text=True)
    lines += ["## cb110d41 이후 커밋 순서 (사전등록이 결과보다 먼저임을 보이는 기록)\n", "```", order.strip(), "```"]
    (out / "preregistration" / "commit_record.md").write_text(scrub("\n".join(lines)), encoding="utf-8")
    # 민감 정보 검사
    hits = []
    for p in out.rglob("*"):
        if p.is_file() and p.suffix != ".pdf":
            t = p.read_text(encoding="utf-8", errors="replace")
            for pat in SENSITIVE:
                for m in re.finditer(pat, t):
                    hits.append((str(p.relative_to(out)), m.group()))
    for pdf in out.rglob("*.pdf"):
        t = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True).stdout
        for pat in SENSITIVE:
            hits += [(str(pdf.relative_to(out)), m.group()) for m in re.finditer(pat, t)]
    if hits:
        print(json.dumps(hits[:30], ensure_ascii=False))
        print(f"민감 정보 {len(hits)}건 - 패키지를 만들지 않는다")
        return 1
    readme = (ROOT / "docs/d453_review_readme.md").read_text(encoding="utf-8")
    (out / "README.md").write_text(readme, encoding="utf-8")
    sums = []
    for p in sorted(out.rglob("*")):
        if p.is_file():
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zi = zipfile.ZipInfo(str(Path(out.name) / p.relative_to(out)), date_time=(2026, 11, 24, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, p.read_bytes())
    print(json.dumps({"files": len(sums), "zip": scrub(str(zpath)), "zip_bytes": zpath.stat().st_size,
                      "zip_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "dist/d453_review_package")))
