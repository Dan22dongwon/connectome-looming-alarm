"""D454 · D456 - 독립 심사 패키지.
D456 보강(독립 감사): 모든 PDF의 숨은 정보 검사(링크 · 첨부 · 메타데이터 · XMP · 압축 스트림, scripts/pdf_security.py),
통계 코드의 로컬 의존성 자동 포함(import 닫힘), 패키지 안 분석 모듈 import 확인, D456 정정 문서.
D454 원래 설명: D453 패키지를 바탕으로 원자료 · 한국어 PDF · 결과↔원자료 연결표 · 민감 정보 검사 보고를 더한다.

공개 · 발송은 하지 않는다. 쓰기: python3 -I scripts/d454_review_package.py [출력 디렉터리 (기본 dist/d454_review_package)]

포함 범위 (정직하게):
- 원자료 **전체**: D450 · D452 확인 실험의 원시 npz 전부(data/derived/d450_main · d452_main)와 실행 기록(계획 · 에피소드 기록).
- 원자료 **목록만**: 그 밖의 실험(D403 본문 2차 실험 등)은 결과 파일과 MANIFEST의 출처 해시만 있다 - 원시 기록은 넣지 않았다.
민감 정보: 개인 경로 · 계정 · 사설망 주소 · 인증정보 패턴을 가린 뒤 다시 검사하고, 하나라도 남으면 zip을 만들지 않는다.
저자 이름 · 소속 · 이메일은 원고 저자 블록의 **공개 의도 정보**로 따로 표시한다(가리지 않음).
"""
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXED_ZIP_TIME = (2026, 11, 24, 0, 0, 0)

FILES = {
    "pdf": ["paper_en/main.pdf", "paper_en/supplement.pdf", "paper/paper_ko.pdf"],
    "manuscript_ko": [f"paper/{n}" for n in ("README.md", "01_introduction.md", "02_methods.md", "03_results.md", "04_limitations.md",
                                              "05_supplement.md", "06_references.md", "07_statements.md", "99_appendix_history.md", "numbers.csv")],
    "manuscript_en_src": ["paper_en/main.tex", "paper_en/supplement.tex", "paper_en/generated/numbers.tex", "paper_en/generated/references.bib"]
                         + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "paper_en/sections").glob("*.tex"))
                         + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "figures/out_en").glob("fig*.pdf")),
    "data_results": ["results/MANIFEST.csv"] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results/f4").glob("f4_d45*.json")),
    "code_stats": ["scripts/d450_analysis.py", "scripts/f4_d450_plan.py", "scripts/f4_d450_confirm.py", "scripts/d451_recount.py",
                   "scripts/d451_clusters.py", "scripts/d451_mechanism.py", "scripts/d451_lead_mediation.py", "scripts/d451_h1h2_power.py",
                   "scripts/d452_analysis.py", "scripts/f4_d452_plan.py", "scripts/f4_d452_confirm.py", "scripts/d452_design_audit.py",
                   "scripts/f4_v3_plan.py", "scripts/d453_recount.py", "scripts/d453_s10_numbers.py", "scripts/d453_write_s10.py",
                   "scripts/d453_key_data.py", "scripts/d454_verify_from_raw.py", "scripts/check_paper_numbers.py",
                   "scripts/f4_paired_stats.py", "scripts/d456_stats.py", "scripts/d456_write_paper.py",
                   "scripts/d456_d403_repro_audit.py", "scripts/pdf_security.py", "scripts/make_paper_ko_pdf.py",
                   "tests/test_pdf_security.py",
                   "figures/common.py", "figures/i18n_en.py",
                   "tests/test_d452_confirm.py", "tests/test_f4_d452_plan.py", "tests/test_d451_analysis.py", "tests/test_d453_freeze.py",
                   "tests/test_figures_en.py"],
    "preregistration": ["docs/research_design.md", "docs/d448_confirm_prereg_draft.md", "docs/d449_confirm_prereg_draft.md",
                        "docs/d450_prereg.md", "docs/d451_h1h2_prereg_draft.md", "docs/d452_prereg.md"],
    "reports": ["docs/d452_report.md", "docs/d453_open_issues.md", "docs/d453_freeze.md", "docs/d454_freeze.md",
                "docs/d454_availability_options.md", "docs/d452_generalisation_plan.md", "docs/manuscript_freeze_checklist.md",
                "docs/d456_audit_response.md", "docs/d456_freeze.md", "docs/d456_review_request.md",
                "docs/d456_diff_paper.patch"],
}
RUN_RECORDS = {"d450": "reports/d450/confirm_main.json", "d452": "reports/d452/confirm_main.json"}
RAW_DIRS = {"d450": "data/derived/d450_main", "d452": "data/derived/d452_main"}
PREREG_COMMITS = {"cb110d41": "D450 사전등록 (256쌍 확인 실험)", "bb4a4afa": "D450 결과",
                  "633e258c": "D452 사전등록 (좌우 상호작용)", "938fdb01": "D452 결과", "c6068c80": "D453 원고 동결",
                  "1fb7c878": "D454 편집 동결", "b127f3f0": "D455 보안 수정"}
#: 가리는 규칙 (가린 뒤 SENSITIVE로 다시 검사한다)
REDACT = [(re.compile(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"), "<PRIVATE-NET-ADDR>"),
          (re.compile(r"\b(10|192\.168|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(\.\d{1,3})?\b"), "<PRIVATE-NET-ADDR>"),
          (re.compile(r"[a-z0-9-]+\.[a-z0-9-]+\.ts\.net"), "<PRIVATE-HOST>"),
          (re.compile(r":8765(?!\d)"), ":<PORT>"),
          (re.compile(r"(?i)tailscale"), "<PRIVATE-NETWORK-SERVICE>")]     # D455: 사설망 서비스 이름도 가린다
SENSITIVE = {"home_path": r"/home/[a-z]+", "account_email_local": r"<PRIVATE_ACCOUNT>", "github_account": r"<ACCOUNT>",
             "machine_name": r"dan-MS-\w+", "tailnet_ip": r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b",
             "private_ip": r"\b(10|192\.168)\.\d+\.\d+\.\d+\b", "tailnet_host": r"\.ts\.net", "private_service_port": r":8765(?!\d)",
             "api_key": r"(?i)api[_-]?key\s*[:=]", "secret": r"(?i)secret\s*[:=]", "password": r"(?i)password\s*[:=]",
             "bearer_token": r"(?i)bearer\s+[a-z0-9._-]{16,}", "github_token": r"gh[pousr]_[A-Za-z0-9]{20,}",
             "anthropic_key": r"sk-ant-[A-Za-z0-9-]{10,}", "private_key": r"BEGIN [A-Z ]*PRIVATE KEY", "env_file": r"(^|/)\.env\b",
             "private_network_service": r"(?i)tailscale"}
INTENTIONAL = {"author_name": r"Dongwon Park", "affiliation": r"EMSYS Robotics", "author_email": r"pdw@emsys\.kr"}
#: 패키지 README로 쓸 문서 (후속 회차가 덮어쓴다 - D461)
README_DOC = "docs/d456_review_readme.md"
DECISIONS_NAME = "decisions_D403_D456"
DECISIONS_TITLE = "D403~D456"
#: 발췌를 여기서 끊는다 (None이면 끝까지). 1단계 패키지가 앞선 심사 요약을 담지 않게 한다 - D461
DECISIONS_UNTIL = None


def scrub(text: str) -> str:
    text = text.replace(str(ROOT), "<REPO_ROOT>").replace(str(Path.home()), "<HOME>")
    for pat, rep in REDACT:
        text = pat.sub(rep, text)
    return text


def put_text(dst: Path, text: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(scrub(text), encoding="utf-8")


def results_to_raw(out: Path):
    """논문 번호 → 결과 파일 → 원래 보고서 · 스크립트 → (D450 · D452라면) 패키지 안의 원자료."""
    manifest = {r["path"]: r for r in csv.DictReader((ROOT / "results/MANIFEST.csv").open(encoding="utf-8"))}
    raw_for = {"results/f4/f4_d450_confirm.json": "raw_data/d450_main/*.npz + run_records/d450_confirm_main.json",
               "results/f4/f4_d452_confirm.json": "raw_data/d452_main/*.npz + run_records/d452_confirm_main.json",
               "results/f4/f4_d452_paper_numbers.json": "via f4_d452_confirm.json → raw_data/d452_main",
               "results/f4/f4_d451_paper_numbers.json": "via f4_d450_confirm.json → raw_data/d450_main",
               "results/f4/f4_d453_recount.json": "raw_data/d452_main/*.npz",
               "results/f4/f4_d452_design.json": "plan only (no simulation)",
               "results/f4/f4_d456_stats.json": "raw_data/d450_main + raw_data/d452_main (npz) + run_records"}
    audit_path = ROOT / "results/f4/f4_d456_d403_repro_audit.json"
    audit = {x["number"]: x for x in json.loads(audit_path.read_text())["per_number"]} if audit_path.exists() else {}
    rows = []
    for r in csv.DictReader((ROOT / "paper/numbers.csv").open(encoding="utf-8")):
        res = f"results/{r['결과_파일']}"
        m = manifest.get(res, {})
        raw = raw_for.get(res, "")
        if not raw and r["번호"] in audit:                     # D456: D403 등 - 재현 감사 분류
            cat = audit[r["번호"]]["category"]
            raw = {"recomputed_from_records": "extension package d456_d403_extension.zip (episode records; recomputed)",
                   "recomputed_MISMATCH": "extension package (time-dependent count, N654)"}.get(cat, "")
        rows.append({"number": r["번호"], "value": r["값"], "sentence_file": r["문장_파일"], "decision": r["D번호"],
                     "result_file": res, "json_path": r["경로"], "upstream_source": m.get("source", ""), "script": m.get("script", ""),
                     "source_sha256_12": m.get("source_sha256_12", ""), "raw_in_package": raw or "no (results file + source hash only)"})
    with (out / "LINKS_results_to_raw.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return sum(1 for r in rows if not r["raw_in_package"].startswith("no")), len(rows)


def code_closure(paths):
    """패키지에 넣는 코드가 import하는 저장소 안 모듈을 모두 더한다 (D456: f4_paired_stats.py 등 누락 보완)."""
    seen, todo = set(), [p for p in paths if p.endswith(".py")]
    while todo:
        f = todo.pop()
        if f in seen or not (ROOT / f).is_file():
            continue
        seen.add(f)
        for m in re.finditer(r"^\s*(?:from|import)\s+([A-Za-z0-9_\.]+)", (ROOT / f).read_text(encoding="utf-8"), re.M):
            mod = m.group(1)
            for cand in (f"scripts/{mod.split('.')[-1]}.py" if mod.startswith("scripts.") else f"scripts/{mod.split('.')[0]}.py",
                         mod.replace(".", "/") + ".py", "figures/" + mod.split(".")[0] + ".py"):
                if (ROOT / cand).is_file():
                    todo.append(cand)
                    break
    return sorted(seen)


def main(out: str) -> int:
    out = Path(out)
    FILES["code_stats"] = sorted(set(FILES["code_stats"]) | set(code_closure(FILES["code_stats"])))
    added = [f for f in FILES["code_stats"] if f.endswith(".py")]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for sec, rels in FILES.items():
        for rel in rels:
            src = ROOT / rel
            assert src.is_file(), f"없음: {rel}"
            dst = out / sec / rel
            if src.suffix == ".pdf":
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            else:
                put_text(dst, src.read_text(encoding="utf-8"))
    # 결정 기록 D403~ (사전등록 · 결과 · 사후 결정 행) - 사설망 주소를 가린다
    dec = (ROOT / "docs/decisions.md").read_text(encoding="utf-8")
    head = dec.split("\n| D", 1)[0].splitlines()
    table_head = [l for l in head if l.startswith("|")][-2:]
    part = dec[dec.index("\n| D403 |") + 1:]
    if DECISIONS_UNTIL:                       # D461: 지정한 행 앞에서 끊는다
        part = part[:part.index(f"| {DECISIONS_UNTIL} |")]
    put_text(out / f"preregistration/{DECISIONS_NAME}.md",
             f"# 결정 기록 발췌 {DECISIONS_TITLE} (docs/decisions.md, 사설망 주소 가림)\n\n"
             + "\n".join(table_head) + "\n" + part)
    # 원자료 전체 (D450 · D452)와 실행 기록
    raw_index = []
    for run, d in RAW_DIRS.items():
        for p in sorted((ROOT / d).glob("*.npz")):
            dst = out / "raw_data" / f"{run}_main" / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
            raw_index.append({"repo_path": str(p.relative_to(ROOT)), "package_path": str(dst.relative_to(out)), "bytes": p.stat().st_size,
                              "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "included": "yes"})
    for run, rel in RUN_RECORDS.items():
        put_text(out / "run_records" / f"{run}_confirm_main.json", (ROOT / rel).read_text(encoding="utf-8"))
    with (out / "raw_data/RAW_INDEX.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_index[0]))
        w.writeheader()
        w.writerows(raw_index)
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/d453_key_data.py"), str(out / "data_key")], check=True, cwd=ROOT,
                   capture_output=True)
    (out / "data_key/raw_data_index.csv").unlink()            # RAW_INDEX.csv가 대신한다 (포함 여부 열 있음)
    for p in (out / "data_key").glob("*.csv"):
        put_text(p, p.read_text(encoding="utf-8"))
    linked, total = results_to_raw(out)
    # 사전등록 커밋 기록
    lines = ["# 사전등록 · 결과 · 동결 커밋 기록 (git log에서 그대로)\n"]
    for c, what in PREREG_COMMITS.items():
        show = subprocess.check_output(["git", "show", "--stat", "--format=commit %H%nDate: %cI%nSubject: %s", c], cwd=ROOT, text=True)
        lines += [f"## {c} — {what}\n", "```", show.strip(), "```\n"]
    order = subprocess.check_output(["git", "log", "--format=%h %cI %s", "--ancestry-path", "cb110d41^..HEAD"], cwd=ROOT, text=True)
    lines += ["## cb110d41 이후 커밋 순서\n", "```", order.strip(), "```"]
    put_text(out / "preregistration/commit_record.md", "\n".join(lines))
    put_text(out / "README.md", (ROOT / README_DOC).read_text(encoding="utf-8"))
    # 패키지 안에서 원자료 재계산이 실제로 도는지 확인
    ver = subprocess.run([sys.executable, "-I", str(out / "code_stats/scripts/d454_verify_from_raw.py"), str(out)],
                         capture_output=True, text=True)
    (out / "reports/verify_from_raw_report.json").write_text(ver.stdout, encoding="utf-8")
    if ver.returncode != 0:
        print(ver.stdout[-2000:], ver.stderr[-2000:])
        print("패키지 안 원자료 재계산이 결과 파일과 다르다 - 멈춘다")
        return 1
    # D456: 패키지 안 분석 모듈 import 확인 (의존성 누락 탐지)
    imp = subprocess.run([sys.executable, "-I", "-B", "-c",
                          "import sys; sys.path[:0]=['code_stats/scripts','code_stats']; "
                          "import d450_analysis, d452_analysis, f4_d450_plan, f4_d452_plan, f4_paired_stats, d451_recount, "
                          "d451_clusters, d453_recount, d454_verify_from_raw, pdf_security; print('ok')"],
                         cwd=out, capture_output=True, text=True)
    if imp.returncode != 0:
        print("패키지 안 분석 모듈 import 실패 - 멈춘다:", imp.stderr.strip().splitlines()[-1:])
        return 1
    for c in list(out.rglob("__pycache__")):          # 실행이 남긴 캐시(로컬 경로가 든다)는 패키지에 두지 않는다
        shutil.rmtree(c)
    # D456: 모든 PDF의 숨은 정보 검사 (링크 · 첨부 · 메타데이터 · XMP · 압축 스트림)
    sys.path.insert(0, str(ROOT / "scripts"))
    import pdf_security
    pdf_reports = [{**pdf_security.scan_pdf(p), "file": str(p.relative_to(out))} for p in sorted(out.rglob("*.pdf"))]
    (out / "reports/pdf_security.json").write_text(json.dumps(pdf_reports, ensure_ascii=False, indent=1), encoding="utf-8")
    if not all(r["clean"] for r in pdf_reports):
        print("PDF 숨은 정보 결함 - 패키지를 만들지 않는다:", [(r["file"], [f["kind"] for f in r["findings"]]) for r in pdf_reports if not r["clean"]])
        return 1
    # 민감 정보 검사 (가린 뒤 · PDF 글자 포함)
    texts = {}
    for p in out.rglob("*"):
        if p.is_file() and p.suffix not in (".pdf", ".npz"):
            texts[str(p.relative_to(out))] = p.read_text(encoding="utf-8", errors="replace")
        elif p.suffix == ".pdf":
            texts[str(p.relative_to(out))] = subprocess.run(["pdftotext", str(p), "-"], capture_output=True, text=True).stdout
    for p in out.rglob("*.npz"):                         # npz 안의 배열 이름 · 바이트에 문자열이 섞였는지
        texts[str(p.relative_to(out))] = p.read_bytes().decode("latin-1")
    found = {k: sorted({f for f, t in texts.items() if re.search(pat, t)}) for k, pat in SENSITIVE.items()}
    intentional = {k: sorted({f for f, t in texts.items() if re.search(pat, t)}) for k, pat in INTENTIONAL.items()}
    # D455: 보고서에는 검사 **이름만** 적는다 - 패턴 원문(계정 이름 등)을 패키지에 남기지 않는다
    scan = {"checks": sorted(SENSITIVE), "hits": {k: v for k, v in found.items() if v}, "all_clear": not any(found.values()),
            "redactions_applied": sorted({r for _, r in REDACT}),
            "intentional_public_information": {"note": "원고 저자 블록(제목 아래 저자 · 소속 · 연락처)에 의도적으로 넣은 정보다. 가리지 않았다. "
                                                       "블라인드 심사에 보내려면 저자가 직접 지워야 한다.",
                                               "items": sorted(INTENTIONAL), "locations": intentional},
            "files_scanned": len(texts)}
    (out / "reports/sensitive_scan.json").write_text(json.dumps(scan, ensure_ascii=False, indent=1), encoding="utf-8")
    if not scan["all_clear"]:
        print(json.dumps(scan["hits"], ensure_ascii=False)[:3000])
        print("민감 정보가 남았다 - 패키지를 만들지 않는다")
        return 1
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}" for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zi = zipfile.ZipInfo(str(Path(out.name) / p.relative_to(out)), date_time=FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, p.read_bytes())
    print(json.dumps({"files": len(sums), "raw_npz": len(raw_index), "numbers_linked_to_raw": f"{linked}/{total}",
                      "zip": scrub(str(zpath)), "zip_bytes": zpath.stat().st_size,
                      "zip_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "dist/d456_review_package")))
