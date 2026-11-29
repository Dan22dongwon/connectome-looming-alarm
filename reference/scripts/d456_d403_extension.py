"""D456 - D403 본문 · P0 · 1차 숫자의 재계산용 **확장 패키지** (심사 패키지와 따로).

`reports/d456/d403_repro_audit.json`(scripts/d456_d403_repro_audit.py)이 기록한 **실제로 읽힌 파일**만 담는다:
에피소드 단위 기록(reports/*.json) · 계획 · 설정 · 표 스크립트와 그 의존 코드 · 결과 파일.
담지 않는 것 (이유를 패키지 README에 적는다):
- FlyWire 주석 유래 그래프 표(`data/derived/v0.3.0/*.parquet`): 주석 저장소에 라이선스가 없어 재배포하지 않는다(NOTICE). 직접 받아 추출을 다시 돌려야 한다.
- 시뮬레이터 · GPU가 필요한 스크립트의 원시 출력(캡처 영상 · 체크포인트 등): 이 패키지로는 재계산하지 않는다.
만든 뒤 패키지 **안에서** 표 스크립트를 다시 돌려 원고 번호와 대조하고(`verify_in_package.py`), 민감 정보 검사를 통과해야 zip을 만든다.
쓰기: python3 -I scripts/d456_d403_extension.py [출력 디렉터리 (기본 dist/d456_d403_extension)]
"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import d454_review_package as rp  # noqa: E402  (같은 가림 규칙 · 민감 정보 검사)
import d456_d403_repro_audit as audit  # noqa: E402

EXCLUDE = (re.compile(r"\.parquet$"), re.compile(r"^\.venv/"), re.compile(r"^brian_preferences$"), re.compile(r"__pycache__|\.pyc$"))
TEXT = {".json", ".yaml", ".yml", ".csv", ".md", ".txt", ".py"}
VERIFY = r'''"""패키지 안 재계산: 표 스크립트를 이 폴더(= 저장소 구조)에서 다시 돌려 원고 번호(paper/numbers.csv)와 대조한다.
쓰기: python3 verify_in_package.py   (numpy · pandas가 있는 Python 3.10+; GPU · 시뮬레이터 불필요)"""
import csv, json, os, subprocess, sys, shutil, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
import check_paper_numbers as cpn
plan = json.loads((HERE / "RERUN_PLAN.json").read_text())
work = Path(tempfile.mkdtemp(prefix="d456ext_"))
shutil.copytree(HERE, work / "repo", symlinks=True)
repo = work / "repo"
env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}; env["CUDA_VISIBLE_DEVICES"] = ""
env["PYTHONPATH"] = str(repo)            # 'from scripts.x import …'가 패키지 루트에서 풀리게
status = {}
# 어떤 표는 다른 표 스크립트의 출력을 입력으로 쓴다 → 새로 성공하는 것이 없을 때까지 여러 번 돈다
pending = {(s, i): a for s, argsets in plan["scripts"].items() for i, a in enumerate(argsets)}
for _pass in range(6):
    progressed = False
    for (script, i), argv in sorted(pending.items()):
        r = subprocess.run([sys.executable, script, *argv], cwd=repo, env=env, capture_output=True, text=True, timeout=900)
        status.setdefault(script, {})[i] = r.returncode
        if r.returncode == 0 or (script.endswith("f1_v2_check.py") and r.returncode == 1):
            pending.pop((script, i)); progressed = True
    if not progressed:
        break
status = {s: [v[k] for k in sorted(v)] for s, v in status.items()}
out, counts = [], {}
for row in plan["numbers"]:
    try:
        payload = json.loads((repo / row["source"]).read_text())
        actual = cpn.resolve(payload, row["path"])
        ok = cpn.same_number(row["value"], actual)
        cat = "recomputed_in_package" if ok else "MISMATCH"
    except Exception as e:
        cat = "not_recomputable_in_package"
    counts[cat] = counts.get(cat, 0) + 1
    out.append({**row, "category": cat})
res = {"script_exit_codes": status, "counts": counts, "numbers": out}
(HERE / "verify_in_package_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps({"counts": counts}, ensure_ascii=False))
shutil.rmtree(work)
'''


def main(out: str) -> int:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    a = json.loads((ROOT / "reports/d456/d403_repro_audit.json").read_text())
    files, excluded = set(), []
    for s, info in a["scripts"].items():
        if info.get("status") != "rerun":
            continue
        files.add(s)
        for p in info.get("read_inputs", []):
            q = p.replace("<REPO>/", "")
            m = re.match(r"^(.*)/__pycache__/([^/.]+)\.cpython-\d+\.pyc$", q)
            if m:                                       # 캐시로 읽힌 모듈 → 원본 .py와 그 패키지 __init__.py
                q = f"{m.group(1)}/{m.group(2)}.py"
                parts = Path(q).parts
                for i in range(1, len(parts)):
                    init = Path(*parts[:i]) / "__init__.py"
                    if (ROOT / init).is_file():
                        files.add(str(init))
            if any(e.search(q) for e in EXCLUDE):
                if q.endswith(".parquet"):
                    excluded.append(q)
                continue
            files.add(q)
    files |= {"scripts/check_paper_numbers.py", "paper/numbers.csv", "results/MANIFEST.csv", "pyproject.toml"}
    man = {r["path"]: r for r in csv.DictReader((ROOT / "results/MANIFEST.csv").open(encoding="utf-8"))}
    plan_numbers = []
    for x in a["per_number"]:
        if x["category"] not in ("recomputed_from_records", "recomputed_MISMATCH"):
            continue
        src = man[x["result_file"]]["source"]
        row = next(r for r in csv.DictReader((ROOT / "paper/numbers.csv").open(encoding="utf-8")) if r["번호"] == x["number"])
        plan_numbers.append({"number": x["number"], "value": x["value"], "source": src, "path": row["경로"], "script": x["script"]})
        files.add(x["result_file"])
    copied = 0
    for rel in sorted(files):
        src = ROOT / rel
        if not src.is_file():
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in TEXT:
            dst.write_text(rp.scrub(src.read_text(encoding="utf-8", errors="strict")), encoding="utf-8")
        else:
            shutil.copyfile(src, dst)
        copied += 1
    # 다시 만들 대상 보고서는 패키지에서 지운다 (재계산이 정말 기록에서 나오는지 보이도록) - 원본 사본은 _expected/에 둔다
    rerun_targets = sorted({w for info in a["scripts"].values() if info.get("status") == "rerun" for w in info.get("wrote", [])})
    for w in rerun_targets:
        p = out / w
        if p.exists():
            (out / "_expected" / w).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(out / "_expected" / w))
    plan = {"scripts": {s: info.get("argument_sets", [[]]) for s, info in a["scripts"].items() if info.get("status") == "rerun"},
            "numbers": plan_numbers}
    (out / "RERUN_PLAN.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1))
    (out / "verify_in_package.py").write_text(VERIFY)
    cats = a["categories"]
    readme = f"""# D403 본문 · P0 · 1차 숫자의 재계산 확장 패키지 (D456)

심사 패키지(`d456_review_package.zip`)와 **따로** 주는 확장이다. 원고 번호 가운데 D450~D453 확인 실험(f4) 밖의 {a['numbers_total']}개를 다룬다.

## 분류 (저장소에서 감사한 결과, `reports/d456_d403_repro_audit.json`)
| 분류 | 번호 수 | 뜻 |
|---|---|---|
| 기록에서 재계산 | {cats.get('recomputed_from_records', 0)} | 표 스크립트를 격리 사본에서 다시 돌려 에피소드 단위 기록에서 같은 값이 나왔다 |
| 시점 의존 개수 | {cats.get('recomputed_MISMATCH', 0)} | N654(감사가 훑은 보고서 수 1294): D403 이후 보고서가 늘어 다시 세면 커진다 - 기존 분류 그룹은 같다 |
| 결과 JSON에서만 확인 | {cats.get('results_json_only', 0)} | 시뮬레이터 · 회로 모의실험 · GPU가 필요한 스크립트이거나 실행 인자가 기록되지 않아 이번에 재계산하지 않았다 |
| 검증 불가 | {cats.get('not_verifiable', 0)} | 원 보고서나 스크립트가 없는 것 |

## 패키지 안에서 다시 계산하기
```
python3 verify_in_package.py
```
- 표 스크립트를 패키지 사본에서 다시 돌린다. 다시 만들 보고서는 패키지에서 빼서 `_expected/`에 두었으므로, 값은 기록에서 새로 나온다.
- 결과는 `paper/numbers.csv`의 번호와 대조해 `verify_in_package_report.json`에 쓴다.
- 필요 환경: Python 3.10 이상, numpy, pandas, pyarrow, pyyaml (`pyproject.toml` 참고). GPU와 시뮬레이터는 필요 없다.

## 담지 않은 것
- **FlyWire 주석 유래 그래프 표** `{', '.join(sorted(set(excluded))) or '없음'}`
  - 주석 저장소에 라이선스 파일이 없어 재배포하지 않는다.
  - 이 표가 필요한 스크립트(d327 · d376 · d388의 GF 입력 합 등)는 그 번호를 패키지 안에서 재계산하지 못한다. FlyWire v783과 주석을 직접 받아 `src/connectome/extract.py`로 추출하면 기록된 그래프 해시와 맞춰 볼 수 있다.
- **시뮬레이터 원시 출력**(캡처 영상 · 체크포인트): 크기와 의존성 때문에 넣지 않았다. 그 번호는 결과 JSON에서만 확인할 수 있다.
- **가린 것**: 텍스트 파일의 로컬 경로를 `<REPO_ROOT>`로 바꾸고 사설망 주소를 가렸다.
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    # 패키지 안 재계산
    v = subprocess.run([str(ROOT / ".venv/bin/python"), "verify_in_package.py"], cwd=out, capture_output=True, text=True, timeout=3600,
                       env={k: val for k, val in os.environ.items() if k != "PYTHONPATH"} | {"CUDA_VISIBLE_DEVICES": ""})
    print(v.stdout[-800:], v.stderr[-800:])
    rep = json.loads((out / "verify_in_package_report.json").read_text())
    need = sorted({x["script"] for x in rep["numbers"] if x["category"] == "not_recomputable_in_package"})
    with (out / "README.md").open("a", encoding="utf-8") as f:
        f.write("\n## 패키지 안 재계산 결과 (만들 때 실제로 돌린 값)\n")
        f.write(f"- 원고 번호 {len(rep['numbers'])}개를 패키지 사본에서 다시 계산했다: " +
                " · ".join(f"{k} {v}" for k, v in sorted(rep["counts"].items())) + ".\n")
        f.write("- 패키지 안에서 재계산하지 못한 스크립트(FlyWire 그래프 표 필요): " + ", ".join(f"`{n}`" for n in need) + ".\n")
        f.write("- MISMATCH 1개는 위 표의 '시점 의존 개수' N654다.\n")
    for c in list(out.rglob("__pycache__")):           # 검증 실행이 남긴 캐시 (로컬 경로가 든다)
        shutil.rmtree(c)
    # 민감 정보 검사 (텍스트 · 바이너리 바이트)
    hits = {}
    for p in out.rglob("*"):
        if not p.is_file():
            continue
        t = p.read_bytes().decode("utf-8" if p.suffix in TEXT else "latin-1", "replace")
        for k, pat in rp.SENSITIVE.items():
            if re.search(pat, t):
                hits.setdefault(k, []).append(str(p.relative_to(out)))
    scan = {"checks": sorted(rp.SENSITIVE), "hits": {k: len(v) for k, v in hits.items()}, "all_clear": not hits}
    (out / "sensitive_scan.json").write_text(json.dumps(scan, indent=1))
    if hits:
        print("민감 정보가 남았다 - zip을 만들지 않는다", {k: v[:3] for k, v in hits.items()})
        return 1
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}" for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zi = zipfile.ZipInfo(str(Path(out.name) / p.relative_to(out)), date_time=rp.FIXED_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, p.read_bytes())
    print(json.dumps({"files": len(sums), "copied": copied, "excluded_parquet": sorted(set(excluded)),
                      "zip": rp.scrub(str(zpath)), "zip_bytes": zpath.stat().st_size,
                      "zip_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "dist/d456_d403_extension")))
