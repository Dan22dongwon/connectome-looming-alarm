"""본 실험 2단계 주 분석 표 (사전 등록 문안 4·5항, D191·D192).

**대리 평가 기준**이다 `[확실]`: 여기 쓰는 `avoid_rate`는 학습 회가 남긴 대리
신호 평가값이고, 실제 카메라+감지기의 폐루프 값은 따로 재서(D178) 간격을 적는다.

적는 것 (입력별):

1. **시드별 회피율 + 군집 부트스트랩 구간** (군집 = 시드, 10,000회, 흐름 20271101)
2. **붕괴율** - 체크포인트가 전부 비자격이어서 모방(it 0)으로 떨어진 시드의 비율.
   붕괴한 시드도 **분모에 남는다**(규칙 5).
3. **RL 기여** (선택 − 모방), 없는 값은 0으로 메우지 않는다.
4. **정면 띠(±5°)는 따로** (D112) - 전체 회피율에 섞지 않는다.
5. **① 대비 회수율** (X − ⑤) / (① − ⑤) (D94). ⑤ 하한은 ⑤a·⑤b 중 **높은 쪽**(D99).

입력 간 비교 (사전 등록 5항): 같은 시드를 공유하므로 **시드별 짝 차이의 평균**을
시드 군집 부트스트랩한다. 구간이 0을 **포함하지 않을 때만** 순서를 주장한다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from scripts import f3_multiplicity as mc
from scripts import f3_seed_table as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
OUT_PATH = REPORTS / "f3_stage2_table.json"

#: 원문서의 번호와 신호 이름 (원 식별자를 그대로 쓴다, 규칙 7)
LABELS = {
    "oracle": "① 정답",
    "surrogate_circuit_pattern": "② DN 패턴 (31세포)",
    "surrogate_circuit_shuffled": "③ 섞은 회로",
    "surrogate_engineered": "④ 공학식",
    "constant_alarm": "⑤a 항상 경보",
    "constant_silent": "⑤b 항상 침묵",
    "surrogate_circuit_gf": "⑥ GF 단독 (DNp01 2세포)",
    "surrogate_ttc_integrator": "⑦ 단순 TTC 적분",
}
#: 회피율 표에 싣는 입력 (⑤는 하한이라 따로 둔다)
MAIN_INPUTS = ("oracle", "surrogate_circuit_pattern", "surrogate_circuit_shuffled",
               "surrogate_engineered", "surrogate_circuit_gf",
               "surrogate_ttc_integrator")
#: ⑤ 하한 후보 (D99: 둘 중 **높은 쪽**이 하한이다)
FLOOR_INPUTS = ("constant_alarm", "constant_silent")
#: 2단계 명부의 시드 (D192)
STAGE2_SEEDS = (20271101, 20261019, 20250615, 20240312, 20230907)

#: 2단계 명부 **밖**에서 합치는 회 (D191·D192).
#:
#: 왜 합치나 `[확실]`: D192가 ①을 2시드, ⑤b를 4시드만 명부에 넣은 이유는 나머지가
#: **같은 설정(가중치 0.01 · mse)으로 이미 돌아** 규칙 4에 따라 다시 돌리지 않은
#: 것이고, D191은 "①은 2단계에서 시드 5개가 되므로 분산 측정이 그 안에서
#: 이뤄진다"고 적었다. 그러니 합치는 것이 등록된 바이고, **합친 사실과 출처를
#: 보고서에 남긴다**. 같은 시드가 명부에 이미 있으면 **명부 쪽을 남긴다**.
EXTRA_SOURCES = (
    {"signal": "oracle", "seed": 20271101,
     "source": "f3_sweepmse_oracle_w0.01_seed20271101.json",
     "reason": "① 시드 1 - 쓸기(mse·w0.01)에서 같은 설정으로 돌았다 (D186·D192)"},
    {"signal": "oracle", "seed": 20261019,
     "source": "f3_rejudge_oracle_w0.01_seed20261019.json",
     "reason": "① 시드 2 - 재판정에서 같은 설정으로 돌았다 (D190·D192)"},
    {"signal": "oracle", "seed": 20250615,
     "source": "f3_rejudge_oracle_w0.01_seed20250615.json",
     "reason": "① 시드 3 - 재판정에서 같은 설정으로 돌았다 (D190·D192)"},
    {"signal": "constant_silent", "seed": 20271101,
     "source": "f3_rejudge_floor_w0.01.json",
     "reason": "⑤b 시드 1 - 재판정에서 같은 설정으로 돌았다 (D190·D192)"},
)

#: 사용자가 적은 짝과 **무엇을 묻는지** (사전 등록 5항)
PAIRS = (
    ("surrogate_circuit_gf", "surrogate_circuit_pattern",
     "⑥ 대 ② - 단일 GF 2세포가 DN 집단 31세포를 이기나 (H2: 배선 구조)"),
    ("surrogate_circuit_gf", "surrogate_engineered",
     "⑥ 대 ④ - 생물 회로가 공학식을 이기나"),
    ("surrogate_circuit_gf", "surrogate_ttc_integrator",
     "⑥ 대 ⑦ - 회로가 단순 적분을 이기나"),
    ("surrogate_circuit_pattern", "surrogate_circuit_shuffled",
     "② 대 ③ - H2: 배선 구조가 값을 만드나 (같은 세포 수, 섞은 그래프)"),
    ("surrogate_circuit_pattern", "surrogate_ttc_integrator",
     "② 대 ⑦ - 구조 대 단순 적분"),
    ("surrogate_circuit_pattern", "surrogate_engineered",
     "② 대 ④ - 생물 대 공학 (D94의 주 결과표 항목)"),
)


def load_reports(reports_dir: Path | str = REPORTS,
                 prefix: str = "f3_stage2_") -> list[dict]:
    """`reports/f3_stage2_*.json`에서 회마다 한 줄씩 읽는다.

    `.partial.json`은 **읽지 않는다** `[확실]`: 중간 저장이라 끝난 회의 값과
    섞이면 같은 시드가 두 번 들어간다.

    신호·시드가 없는 파일도 **읽지 않는다** `[확실]`: 이 표의 출력
    (`f3_stage2_table.json`)이 같은 글롭에 걸려서 빈 줄 하나가 `n_runs`에
    들어가고 있었다 - 회가 아닌 파일은 회 수에서 빠진다.
    """
    out = []
    for path in sorted(Path(reports_dir).glob(f"{prefix}*.json")):
        if path.name.endswith(".partial.json"):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = st.seed_row(payload)
        if not row.get("signal") or row.get("seed") is None:
            continue
        row["source"] = path.name
        ev = payload.get("eval") or {}
        bs = ev.get("bearing_sides") or {}
        frontal = bs.get("frontal") or {}
        row["avoid_ci95"] = ev.get("avoid_ci95") or (ev.get("ci95") if
                                                     isinstance(ev.get("ci95"), list)
                                                     else None)
        row["frontal_n"] = frontal.get("n")
        row["frontal_deg"] = bs.get("frontal_deg")
        row["balanced"] = bs.get("balanced")
        out.append(row)
    return out


def _frontal_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """정면 띠를 시드 군집 부트스트랩에 넣을 모양으로 바꾼다 (n은 띠의 n)."""
    made = []
    for r in rows:
        n = r.get("frontal_n")
        rate = r.get("frontal_avoid_rate")
        if not n or rate is None:
            continue
        made.append({"seed": r.get("seed"), "avoid_rate": rate,
                     "n_ball": int(n), "n_avoided": round(float(rate) * int(n))})
    return made


def _floor(rows: Sequence[Mapping[str, Any]]) -> dict:
    """⑤ 하한 = ⑤a·⑤b 중 **높은 쪽** (D99). 둘 다 없으면 메우지 않는다."""
    cands = []
    for signal in FLOOR_INPUTS:
        mine = [r for r in rows if r.get("signal") == signal]
        if not mine:
            continue
        boot = st.cluster_bootstrap(mine)
        if boot.get("point") is None:
            continue
        cands.append({"signal": signal, "label": LABELS[signal],
                      "rate": boot["point"], "ci95": boot["ci95"],
                      "n_seeds": boot["n_seeds"],
                      "per_seed_rates": boot.get("per_seed_rates")})
    if not cands:
        return {"signal": None, "rate": None,
                "basis": "D99: ⑤ 중 높은 쪽. **⑤ 회가 없다** - 0으로 메우지 않는다",
                "candidates": []}
    best = max(cands, key=lambda c: c["rate"])
    return {**best, "candidates": cands,
            "basis": ("D99: 하한은 ⑤a·⑤b 중 **높은 쪽**이다 "
                      f"(⑤a·⑤b 중 {LABELS[best['signal']]}가 높다)")}


def _recovery(point: float | None, oracle_point: float | None,
              floor_rate: float | None) -> dict:
    """회수율 (X − ⑤) / (① − ⑤) (D94). 분모가 0이거나 값이 없으면 적지 않는다."""
    base = {"registered": "D94: (X − ⑤) / (① − ⑤)",
            "oracle_point": oracle_point, "floor_rate": floor_rate}
    if point is None or oracle_point is None or floor_rate is None:
        return {**base, "value": None,
                "reason": "① 또는 ⑤ 값이 없다 - 0으로 메우지 않는다"}
    denom = oracle_point - floor_rate
    if abs(denom) < 1e-9:
        return {**base, "value": None, "reason": "분모(① − ⑤)가 0이다"}
    return {**base, "value": round((point - floor_rate) / denom, 4)}


def _load_extra(reports_dir: Path | str,
                extra: Sequence[Mapping[str, Any]],
                have: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[dict],
                                                            list[dict]]:
    """명부 밖의 회를 읽어 합친다. 없으면 **적고**, 중복이면 명부 쪽을 남긴다."""
    seen = {(r.get("signal"), r.get("seed")) for r in have}
    rows, notes, missing = [], [], []
    for item in extra:
        key = (item["signal"], item["seed"])
        path = Path(reports_dir) / item["source"]
        if not path.is_file():
            missing.append({**item, "why": "파일이 없다 - 0으로 메우지 않는다"})
            continue
        if key in seen:
            notes.append({**item, "skipped": "중복 - 명부의 회를 남긴다"})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = st.seed_row(payload)
        if row.get("signal") != item["signal"] or row.get("seed") != item["seed"]:
            missing.append({**item, "why": f"파일 안의 신호·시드가 다르다 "
                                           f"({row.get('signal')}·{row.get('seed')})"})
            continue
        ev = payload.get("eval") or {}
        bs = ev.get("bearing_sides") or {}
        row["source"] = item["source"]
        row["from_roster"] = False
        row["frontal_n"] = (bs.get("frontal") or {}).get("n")
        row["frontal_deg"] = bs.get("frontal_deg")
        row["balanced"] = bs.get("balanced")
        rows.append(row)
        seen.add(key)
        notes.append({**item, "merged": True, "avoid_rate": row.get("avoid_rate")})
    return rows, notes, missing


def build(reports_dir: Path | str = REPORTS, *,
          prefix: str = "f3_stage2_",
          extra: Sequence[Mapping[str, Any]] = (),
          iters: int = st.BOOTSTRAP_ITERS,
          seed: int = st.BOOTSTRAP_SEED) -> dict:
    """2단계 주 분석 표를 만든다. 없는 입력은 **없다고 적는다**(규칙 5)."""
    rows = load_reports(reports_dir, prefix)
    for row in rows:
        row["from_roster"] = True
    extra_rows, extra_notes, extra_missing = _load_extra(reports_dir, extra, rows)
    rows = rows + extra_rows
    floor = _floor(rows)
    inputs: dict[str, Any] = {}
    missing: list[str] = []
    for signal in MAIN_INPUTS:
        mine = sorted((r for r in rows if r.get("signal") == signal),
                      key=lambda r: STAGE2_SEEDS.index(r["seed"])
                      if r.get("seed") in STAGE2_SEEDS else 99)
        if not mine:
            missing.append(signal)
        boot = st.cluster_bootstrap(mine, iters=iters, seed=seed)
        frontal_rows = _frontal_rows(mine)
        inputs[signal] = {
            "label": LABELS[signal],
            "seeds": [{k: r.get(k) for k in
                       ("seed", "avoid_rate", "n_ball", "n_avoided",
                        "selected_iteration", "collapsed", "rl_reward_delta",
                        "frontal_avoid_rate", "frontal_n", "balanced",
                        "source", "from_roster")}
                      for r in mine],
            "cluster_bootstrap": boot,
            "collapse": st.collapse_rate(mine),
            "rl_contribution": st.rl_contribution(mine),
            "frontal": {
                "frontal_deg": next((r.get("frontal_deg") for r in mine
                                     if r.get("frontal_deg") is not None), None),
                "registered": "D112: 정면 띠(±5°)는 **따로** 적는다",
                "per_seed": [{"seed": r["seed"], "avoid_rate": r["avoid_rate"],
                              "n": r["n_ball"]} for r in frontal_rows],
                "cluster_bootstrap": st.cluster_bootstrap(frontal_rows, iters=iters,
                                                          seed=seed)},
            "n_seeds_caveat": (None if boot["n_seeds"] == len(STAGE2_SEEDS) else
                               f"2단계 명부의 시드는 {boot['n_seeds']}개다 "
                               f"(다른 입력은 {len(STAGE2_SEEDS)}개) - D192"),
        }
    oracle_point = inputs.get("oracle", {}).get("cluster_bootstrap", {}).get("point")
    for signal, block in inputs.items():
        block["recovery_vs_oracle"] = _recovery(
            block["cluster_bootstrap"].get("point"), oracle_point,
            floor.get("rate"))
    pairs = []
    for a, b, question in PAIRS:
        rows_a = [r for r in rows if r.get("signal") == a]
        rows_b = [r for r in rows if r.get("signal") == b]
        diff = st.paired_diff(rows_a, rows_b, iters=iters, seed=seed)
        pairs.append({"a": a, "b": b, "label_a": LABELS[a], "label_b": LABELS[b],
                      "question": question, **diff})
    return {
        "stage": "f3_stage2_table",
        "registered": "D191·D192 (사전 등록 문안 4·5항)",
        "basis": ("**대리 평가 기준**이다 - 실제 카메라+감지기의 폐루프 값은 "
                  "D178의 간격 측정에서 따로 적는다"),
        "split": "dev (규칙 11: test 분할은 열지 않았다)",
        "n_runs": len(rows),
        "floor": floor,
        "inputs": inputs,
        "missing_inputs": missing,
        "extra_runs": extra_notes,
        "extra_missing": extra_missing,
        "pairs": pairs,
        # 다중 비교 보정은 **병기**다 (D197) - 위의 `pairs`가 등록 판정이다
        "multiplicity": mc.correct(pairs, basis="대리 (2단계 학습 회)"),
        "pair_rule": ("사전 등록 5항: 구간이 0을 **포함하지 않을 때만** 순서를 "
                      "주장한다. 입력별 구간은 기술용이다"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reports", default=str(REPORTS), help="보고서 폴더")
    ap.add_argument("--prefix", default="f3_stage2_", help="보고서 이름 앞머리")
    ap.add_argument("--no-extra", action="store_true",
                    help="명부 밖의 회(① 3시드·⑤b 1시드)를 합치지 않는다")
    ap.add_argument("--out", default=str(OUT_PATH), help="쓸 파일")
    args = ap.parse_args(argv)
    out = build(args.reports, prefix=args.prefix,
                extra=(() if args.no_extra else EXTRA_SOURCES))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    print(f"{len(out['inputs'])} 입력 · {out['n_runs']} 회 → {args.out}")
    for signal, block in out["inputs"].items():
        boot = block["cluster_bootstrap"]
        if boot.get("point") is None:
            print(f"  {block['label']}: 없다")
            continue
        print(f"  {block['label']}: {boot['point']} {boot['ci95']} "
              f"(시드 {boot['n_seeds']}) · 붕괴 {block['collapse']['n_collapsed']}"
              f"/{block['collapse']['n_seeds']} · RL 기여 평균 "
              f"{block['rl_contribution']['mean']} · 회수율 "
              f"{block['recovery_vs_oracle']['value']}")
    print("  짝 비교:")
    for p in out["pairs"]:
        order = p["direction"] if p["order_claimable"] else "순서 주장 못함 (0 포함)"
        print(f"    {p['label_a']} − {p['label_b']}: {p['point']} {p['ci95']} "
              f"→ {order}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
