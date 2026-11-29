"""D459: D458 기술 검증 수치를 `results/`에 등록 가능한 꼴로 모은다 (읽기만).

왜 있는가 `[확실]`: D458은 새 측정을 하지 않았지만, 그 결론을 원고에 적으려면 숫자가
`paper/numbers.csv` → `results/…`로 되짚여야 한다(`paper/README.md`). 이 스크립트는
**이미 있는 파일만** 읽어 한 파일로 모은다 — 시뮬레이션·GPU·학습이 없다.

입력: `reports/d458/*.json`(D458 CPU 단위시험·재집계) · `reports/d458/gf_stats.json` ·
`reports/f3_gf_readouts.json` · `reports/f3_*records_*.json`(낙상 셈, 바이트 셈) ·
`dist/d456_review_package/data_key/d45{0,2}_episodes.csv`.
출력: `results/p0/d458_verification.json` (`_provenance` 포함).
"""
from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D458 = ROOT / "reports" / "d458"
OUT = ROOT / "results" / "p0" / "d458_verification.json"
GROUPS = ("LC4_left", "LC4_right", "LPLC2_left", "LPLC2_right")


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout.strip()


def equivalence() -> dict:
    """등가성 시험: 팔마다 두 GF 세포의 |z| 최대와 핵심 z. `[확실]`"""
    summary = json.loads((D458 / "d458_summary.json").read_text(encoding="utf-8"))
    tabs = summary["c1_equivalence_tests"]
    out: dict = {"conditions": {}}
    worst = defaultdict(lambda: 0.0)
    for cond, table in tabs.items():
        rows = {}
        for arm, cells in table.items():
            zs = [abs(cells[c]["z"]) for c in cells]
            rows[arm] = {"max_abs_z": round(max(zs), 2),
                         "z_GF_left": cells["GF_left"]["z"],
                         "z_GF_right": cells["GF_right"]["z"],
                         "n_envs": cells["GF_left"]["n"]}
            family = arm.split("_")[0] if arm.startswith("relabel") else arm
            worst[family] = max(worst[family], max(zs))
        out["conditions"][cond] = rows
    out["max_abs_z_over_conditions"] = {k: round(v, 2) for k, v in sorted(worst.items())}
    return out


def gf_input_statistics() -> dict:
    """GF별 입력 합·제곱합 (무손상과 등록 대조 계열). `[확실]`"""
    gfs = json.loads((D458 / "gf_stats.json").read_text(encoding="utf-8"))
    struct = json.loads((D458 / "d458_struct.json").read_text(encoding="utf-8"))

    def agg(stats: dict, gf: str) -> dict:
        total = sum(stats[gf][k]["sum"] for k in GROUPS)
        sq = sum(stats[gf][k]["sumsq"] for k in GROUPS)
        return {"sum": total, "sumsq": sq}

    hemi = [agg(gfs[f"hemi_s{s}"], "GF_left")["sum"] for s in range(1, 6)]
    hemi_r = [agg(gfs[f"hemi_s{s}"], "GF_right")["sum"] for s in range(1, 6)]
    shared = {k: v["presyn_to_both_GF"] for k, v in gfs.items()}
    cross = [v for k, v in shared.items() if k.startswith(("global", "keepw"))]
    # 가중치 몰아주기 반례가 Σw²를 몇 배로 올리는가 (군별, 합은 보존)
    ratios = []
    for key, grp in struct["groups_intact"].items():
        conc = struct["groups_concentrate"][key]
        assert conc["sum"] == grp["sum"], key
        ratios.append(conc["sumsq"] / grp["sumsq"])
    return {
        "intact": {"GF_left": agg(gfs["intact"], "GF_left"),
                   "GF_right": agg(gfs["intact"], "GF_right")},
        "hemisphere_preserving_sum_GF_left": {"min": min(hemi), "max": max(hemi)},
        "hemisphere_preserving_sum_GF_right": {"min": min(hemi_r), "max": max(hemi_r)},
        "gfio_sum_preserved_exactly": all(
            agg(gfs[f"gfio_s{s}"], g) == agg(gfs["intact"], g)
            for s in range(1, 6) for g in ("GF_left", "GF_right")),
        "presyn_cells_shared_by_both_GF": {
            "intact": shared["intact"], "min_crossing_family": min(cross),
            "max_crossing_family": max(cross)},
        "concentrate_sumsq_ratio": {"min": round(min(ratios), 1),
                                    "max": round(max(ratios), 1)},
        "gf_input_edges": struct["gf_input_edges"],
        "gf_input_synapses": struct["gf_input_synapses"],
        "pre_cells_to_gf": struct["pre_cells_to_gf"],
        "edges_pre_is_output": struct["edges_pre_is_output"],
        "edges_post_is_seed": struct["edges_post_is_seed"]}


def decoder_asymmetry() -> dict:
    """⑥의 경보 해독기가 두 GF 세포를 읽는 비 (원 단위 환산). `[확실]`"""
    rd = json.loads((ROOT / "reports" / "f3_gf_readouts.json").read_text(encoding="utf-8"))
    alarm = rd["readouts"]["circuit_gf"]["alarm"]
    sides = rd["readouts"]["circuit_gf"]["spec"]["sides"]
    raw = [w / s for w, s in zip(alarm["weights"], alarm["std"])]
    by_side = dict(zip(sides, raw))
    return {"feature_order": sides,
            "standardised_weights": alarm["weights"],
            "feature_std": alarm["std"],
            "raw_unit_weights": {k: round(v, 6) for k, v in by_side.items()},
            "abs_ratio_left_over_right": round(abs(by_side["left"] / by_side["right"]), 1)}


def falls() -> dict:
    """폐루프 기록 전체의 낙상 셈 (문자열 셈 — JSON을 메모리에 올리지 않는다). `[확실]`"""
    n_true = n_false = n_files = 0
    for path in sorted((ROOT / "reports").glob("f3_*records_*.json")):
        text = path.read_text(encoding="utf-8")
        n_files += 1
        n_true += text.count('"fell": true')
        n_false += text.count('"fell": false')
    return {"n_record_files": n_files, "n_episode_rows": n_true + n_false,
            "n_fell_true": n_true,
            "note": "[확실] 규칙 5 — 분모에 모든 에피소드를 남긴다"}


def side_env(name: str) -> dict:
    path = ROOT / "dist" / "d456_review_package" / "data_key" / name
    if not path.is_file():
        return {"status": "[모름] 표가 이 작업공간에 없다"}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    envs: dict[str, set[int]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        envs[r.get("side", "")].add(int(r["env"]))
        counts[r.get("side", "")] += 1
    return {(k or "no_ball"): {"n_rows": counts[k], "env_min": min(v), "env_max": max(v),
                               "n_envs": len(v)} for k, v in sorted(envs.items())}


def main() -> int:
    summary = json.loads((D458 / "d458_summary.json").read_text(encoding="utf-8"))
    payload = {
        "stage": "d458_verification",
        "registered": "D458 (기술 검증) · D459 (등록)",
        "note": ("[확실] 새 시뮬레이션·GPU·학습 없음. 기존 그래프 표·기존 폐루프 기록·"
                 "D458 CPU 단위시험 산출만 읽어 모았다"),
        "equivalence_tests": equivalence(),
        "gf_input_statistics": gf_input_statistics(),
        "gfio_realisation_link": summary["c1_gfio_link"],
        "decoder_asymmetry": decoder_asymmetry(),
        "closed_loop_falls": falls(),
        "side_environment_overlap": {"d450": side_env("d450_episodes.csv"),
                                     "d452": side_env("d452_episodes.csv")},
    }
    payload["_provenance"] = {
        "source": "reports/d458/{d458_summary,gf_stats,d458_struct}.json · "
                  "reports/f3_gf_readouts.json · reports/f3_*records_*.json · "
                  "dist/d456_review_package/data_key/d45{0,2}_episodes.csv",
        "script": "scripts/d459_register_d458_numbers.py",
        "run_id": "d458_verification",
        "generating_commit_inferred": _git("rev-parse", "--short=12", "HEAD"),
        "collected_at_commit": _git("rev-parse", "--short=7", "HEAD"),
        "collected_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "trimmed_keys": [],
        "note": "[확실] 측정이 아니라 기존 기록의 재집계다 — 원자료는 바뀌지 않았다",
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote results/p0/{OUT.name} ({OUT.stat().st_size} bytes)")
    print("max |z|:", payload["equivalence_tests"]["max_abs_z_over_conditions"])
    print("falls:", payload["closed_loop_falls"]["n_fell_true"], "/",
          payload["closed_loop_falls"]["n_episode_rows"])
    print("decoder ratio:", payload["decoder_asymmetry"]["abs_ratio_left_over_right"])
    print("concentrate Σw² ratio:",
          payload["gf_input_statistics"]["concentrate_sumsq_ratio"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
