"""D456 - 원고 숫자의 재현 가능성 감사 (D403 본문 · P0 · 1차 등, D450~D453 확인 실험 제외).

각 번호를 셋으로 나눈다:
- **기록에서 재계산**: 그 번호의 결과 파일을 만든 표 스크립트를 격리 사본(샌드박스)에서 다시 돌려,
  에피소드 단위 기록(`reports/*records*.json` 등)에서 같은 값이 다시 나온 것.
- **결과 JSON에서만 확인**: 원 보고서와 결과 파일은 있으나 이번에 재계산하지 않은 것
  (시뮬레이터 · 회로 모의실험 · GPU가 필요한 스크립트, 실행 인자가 기록되지 않은 스크립트).
- **검증 불가**: 결과를 만든 원 보고서나 스크립트가 없는 것.

안전장치: 저장소를 샌드박스로 복사한 뒤 그 안에서만 돈다. 샌드박스 밖 쓰기는 감사 훅이 막고, CUDA는 숨긴다.
시뮬레이터(Isaac · torch · brian2 · rsl_rl · warp · mujoco · newton)를 의존 사슬에 가진 스크립트는 돌리지 않는다.
쓰기: python3 -I scripts/d456_d403_repro_audit.py <샌드박스 디렉터리>  → reports/d456/d403_repro_audit.json
"""
import collections
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_paper_numbers as cpn  # noqa: E402

SIM = re.compile(r"^\s*(import|from)\s+(isaaclab|omni|isaacsim|torch|brian2|rsl_rl|warp|mujoco|newton|src\.circuit|src\.sim)", re.M)
#: 인자 없이 기본 출력이 원 보고서와 같은 표 스크립트 (인자가 필요한 d378_threshold · f3_bearing_sides는 실행 인자가 기록되지 않아 제외)
NEEDS_ARGS = {"d378_threshold", "f3_bearing_sides", "d372_video_coverage"}
#: 시뮬레이터 모듈을 import 사슬에 갖지만 **그래프 읽기 · 간선 섞기만** 하는 표 스크립트 (모의실험 · GPU 없음, 코드 확인 D456)
GRAPH_ONLY = {"scripts/d327_tables.py", "scripts/d376_tables.py", "scripts/d388_tables.py"}
#: 출력 변형 - 인자는 **원 보고서에 기록된 입력**(source · records · prefix)이나 collect_results.py의 명령 문자열에서 가져왔다
VARIANTS = {
    "scripts/d327_tables.py": [[], ["--reading", "sec"]],
    "scripts/f3_loop_table.py": [[], ["--prefix", "f3_loopc_", "--out", "reports/f3_loopc_table.json"]],
    "scripts/f3_rule_pairs.py": [[], ["--source", "reports/f3_rule_gate_v1c.json", "--out", "reports/f3_rule_pairs_v1c.json"],
                                 ["--source", "results/f3_main/f3_rule_gate.json", "--out", "reports/f3_rule_pairs_stock.json"],
                                 ["--source", "reports/f3_rule_gate_v1c_fa010.json", "--out", "reports/f3_rule_pairs_v1c_fa010.json"]],
    "scripts/f3_lead_table.py": [[], ["--records", "reports/f3_loop_records_all.json", "--out", "reports/f3_lead_table_policy.json"]],
}
RUNNER = r'''
import json, os, runpy, sys
sb = os.path.realpath(sys.argv[1]); log = sys.argv[2]; script = sys.argv[3]
reads, writes, blocked = set(), set(), []
def hook(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(args[0]))
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        write = any(c in mode for c in "wax+") or (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if write and not path.startswith((sb, "/tmp", "/dev/null")):
            blocked.append(path); raise PermissionError("sandbox: write outside blocked")
        (writes if write else reads).add(path)
sys.addaudithook(hook)
sys.argv = [script] + sys.argv[4:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script))); sys.path.insert(0, sb)
rc = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
except Exception as e:
    rc = 99; print("ERR", type(e).__name__, file=sys.stderr)
finally:
    json.dump({"rc": rc, "reads": sorted(p for p in reads), "writes": sorted(p for p in writes if p.startswith(sb)),
               "blocked_writes": len(blocked)}, open(log, "w"))
'''


def dep_chain(p: Path, seen: set):
    if p in seen or not p.exists():
        return
    seen.add(p)
    for m in re.finditer(r"^\s*(?:from|import)\s+([A-Za-z0-9_\.]+)", p.read_text(), re.M):
        mod = m.group(1)
        for cand in (ROOT / "scripts" / (mod.split(".")[0] + ".py"), (ROOT / Path(*mod.split("."))).with_suffix(".py")):
            dep_chain(cand, seen)


def main(sandbox: str) -> int:
    sb = Path(sandbox).resolve()
    repo = sb / "repo"
    if sb.exists():
        shutil.rmtree(sb)
    repo.mkdir(parents=True)
    for d in ("scripts", "src", "configs", "revision", "results", "reports", "paper"):
        shutil.copytree(ROOT / d, repo / d, symlinks=True)
    for d in ("data", "runs", "docs", "figures", "stimuli", "stimuli_50fps", "oracle", "oracle_50fps", "third_party", "backups"):
        if (ROOT / d).exists():
            (repo / d).symlink_to(ROOT / d)
    for d in ("reports", "results"):
        for p in (repo / d).rglob("*"):
            if p.is_file() and not p.is_symlink():
                p.chmod(0o644)
    (sb / "runner.py").write_text(RUNNER)
    man = {r["path"]: r for r in csv.DictReader((ROOT / "results/MANIFEST.csv").open(encoding="utf-8"))}
    rows = [r for r in csv.DictReader((ROOT / "paper/numbers.csv").open(encoding="utf-8")) if "/f4/" not in "results/" + r["결과_파일"]]
    scripts = {}
    for r in rows:
        res = "results/" + r["결과_파일"]
        s = man.get(res, {}).get("script", "").split()[0] if man.get(res) else ""
        scripts.setdefault(s, set()).add(res)
    runs = {}
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["CUDA_VISIBLE_DEVICES"] = ""
    for s in sorted(scripts):
        path = ROOT / s
        seen: set = set()
        dep_chain(path, seen)
        sim = sorted(str(x.relative_to(ROOT)) for x in seen if SIM.search(x.read_text()))
        if not path.exists():
            runs[s] = {"status": "script_missing"}
            continue
        if sim and s not in GRAPH_ONLY:
            runs[s] = {"status": "not_rerun_simulator_dependency", "dependency_with_simulator": sim[:3]}
            continue
        if Path(s).stem in NEEDS_ARGS or s.startswith("src/connectome"):
            runs[s] = {"status": "not_rerun_arguments_not_recorded_or_writes_data"}
            continue
        agg = {"status": "rerun", "rc": [], "blocked_writes": 0, "wrote": [], "read_inputs": set(), "argument_sets": VARIANTS.get(s, [[]])}
        for i, argv in enumerate(VARIANTS.get(s, [[]])):
            log = sb / f"log_{Path(s).stem}_{i}.json"
            subprocess.run([str(ROOT / ".venv/bin/python"), str(sb / "runner.py"), str(repo), str(log), s, *argv], cwd=repo, env=env,
                           capture_output=True, timeout=900)
            d = json.loads(log.read_text())
            agg["rc"].append(d["rc"])
            agg["blocked_writes"] += d["blocked_writes"]
            agg["wrote"] += [str(Path(w).relative_to(repo)) for w in d["writes"] if w.endswith(".json")]
            agg["read_inputs"] |= ({str(Path(p).relative_to(repo)) if p.startswith(str(repo)) else
                                    ("<REPO>/" + str(Path(p).relative_to(ROOT)) if p.startswith(str(ROOT)) else None)
                                    for p in d["reads"] if p.startswith((str(repo), str(ROOT)))} - {None})
        agg["read_inputs"] = sorted(agg["read_inputs"])
        if s in GRAPH_ONLY:
            agg["note"] = "그래프 읽기 · 간선 섞기만 (모의실험 없음)"
        runs[s] = agg
    # 번호별 분류
    per_number, by_cat = [], collections.Counter()
    for r in rows:
        res = "results/" + r["결과_파일"]
        m = man.get(res, {})
        s = m.get("script", "").split()[0] if m else ""
        src = m.get("source", "")
        info = runs.get(s, {"status": "no_manifest"})
        cat, detail = None, ""
        if not m or not (ROOT / src).exists() or not (ROOT / s).exists():
            cat = "not_verifiable"
            detail = "결과 파일의 원 보고서나 스크립트가 없다"
        elif info["status"] == "rerun" and src in info.get("wrote", []):
            try:
                payload = json.loads((repo / src).read_text())
                actual = cpn.resolve(payload, r["경로"]) if not cpn._DERIVED.match(r["경로"].strip()) else None
                if actual is None:
                    cat, detail = "results_json_only", "파생 경로(윌슨 구간) - 결과 파일에서만 확인"
                elif cpn.same_number(r["값"], actual):
                    cat = "recomputed_from_records"
                else:
                    cat, detail = "recomputed_MISMATCH", f"재계산 {actual!r}"
            except Exception as e:                      # 결과 파일이 보고서를 줄여 담은 경우 등
                cat, detail = "results_json_only", f"재생성 보고서에서 경로를 못 찾음 ({type(e).__name__})"
        else:
            cat = "results_json_only"
            detail = info["status"]
        by_cat[cat] += 1
        per_number.append({"number": r["번호"], "value": r["값"], "result_file": res, "script": s, "category": cat, "detail": detail})
    # 재계산에 쓰인 기록 파일 (확장 패키지 후보)
    inputs = sorted({p for v in runs.values() for p in v.get("read_inputs", []) if not p.startswith(("scripts/", "src/"))})
    out = {"categories": dict(by_cat), "numbers_total": len(rows), "scripts": runs, "per_number": per_number,
           "record_inputs_read": inputs,
           "note": "D450~D453 확인 실험 번호(f4)는 이 감사 밖이다 - 그 원시 npz는 심사 패키지에 있고 d454_verify_from_raw.py로 재계산한다"}
    dst = ROOT / "reports/d456/d403_repro_audit.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"categories": dict(by_cat), "total": len(rows),
                      "mismatches": [x for x in per_number if x["category"] == "recomputed_MISMATCH"][:10],
                      "record_inputs": len(inputs)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
