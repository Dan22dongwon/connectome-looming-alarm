"""D465: GF 입력 다중집합의 **정적 서명 검사기** (시뮬레이션·GPU·학습 0).

D463의 `d463_joint_test.py`는 보존 판정을 **간선 단위 합·제곱합**과 **평균 오차**로
했는데, 둘 다 정리가 요구하는 조건이 아니다 (4차 재심사 C2).

- 정리의 충분통계는 **세포별로 합한** 가중치의 다중집합이다. 간선 단위 합·제곱합은
  같은 세포로 두 간선이 몰려도 그대로이므로 **붕괴를 못 본다**.
- 평균 차가 작다는 것은 **분포가 같다**는 뜻이 아니다. 보존은 **그래프의 성질**이므로
  정적으로 **정확히** 판정해야 한다.

이 검사기는 팔마다 다음을 **정확 비교**한다.

1. `marginal`: (GF, 세포형, 반구)별 **세포별 합산 가중치 다중집합**.
2. `joint`: 세포별 **가중치 벡터** (w_left, w_right)의 다중집합((세포형, 반구)별).
3. `donor_duplicate_cells`: 한 세포가 같은 GF로 **두 간선 이상**을 보내는 수.
4. `moved_edges`: 간선의 전시냅스 세포가 원본 대비 **세포형 / 반구**가 바뀐 수.

쓰기: .venv/bin/python -I scripts/d465_multiset_check.py [출력 JSON]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SHARE_COUNTS = (0, 10, 25, 49)


def load():
    E = pd.read_parquet(ROOT / "data/derived/v0.3.0/edges.parquet")
    N = pd.read_parquet(ROOT / "data/derived/v0.3.0/neurons.parquet")
    side = dict(zip(N.neuron_id.astype(str), N.side.astype(str)))
    ctype = dict(zip(N.neuron_id.astype(str), N.cell_type.astype(str)))
    gf = [str(x) for x in N.loc[N.cell_type == "DNp01", "neuron_id"]]
    gl = [g for g in gf if side[g] == "left"][0]
    gr = [g for g in gf if side[g] == "right"][0]
    e = E.astype({"pre_id": str, "post_id": str})
    gsub = e[e.post_id.isin(gf)].reset_index(drop=True)
    return E, N, side, ctype, gf, gl, gr, gsub


E, N, SIDE, CTYPE, GF, GL, GR, GSUB = load()


def share_graph(k: int) -> pd.DataFrame:
    """D463 `scripts/d463_joint_test.py:share_graph` 와 **같은 코드**를 그대로 쓴다."""
    g = GSUB.copy()
    donors = [p for p in g.loc[g.post_id == GL, "pre_id"] if CTYPE[p] == "LC4"]
    idx = g.index[(g.post_id == GR) & (g.pre_id.map(CTYPE) == "LC4")][:k]
    for j, row in enumerate(idx):
        g.loc[row, "pre_id"] = donors[j % len(donors)]
    return g


def sumonly(g: pd.DataFrame) -> pd.DataFrame:
    """음성 대조 1 — 군별 **합만** 보존하고 가중치를 균일화한다 (d458_struct.py와 동일)."""
    e = g.copy()
    for _, sub in e.groupby(["post_id", e.pre_id.map(CTYPE), e.pre_id.map(SIDE)]):
        tot, n = int(sub.synapse_count.sum()), len(sub)
        base = np.full(n, tot // n)
        base[: tot - int(base.sum())] += 1
        e.loc[sub.index, "synapse_count"] = base
    return e


def concentrate(g: pd.DataFrame) -> pd.DataFrame:
    """음성 대조 2 — 군별 합은 보존, 가중치를 한 간선에 몬다 (나머지 간선은 1시냅스)."""
    e = g.copy()
    for _, sub in e.groupby(["post_id", e.pre_id.map(CTYPE), e.pre_id.map(SIDE)]):
        tot, n = int(sub.synapse_count.sum()), len(sub)
        w = np.ones(n, dtype=int)
        w[0] = tot - (n - 1)
        e.loc[sub.index, "synapse_count"] = w
    return e


def per_cell(g: pd.DataFrame, post: str) -> pd.Series:
    """`post` 로 가는 간선을 **세포별로 합한** 가중치."""
    sub = g[g.post_id == post]
    return sub.groupby("pre_id").synapse_count.sum()


def marginal_signature(g: pd.DataFrame, post: str) -> dict:
    """(세포형, 반구)별 **세포별 합산 가중치 다중집합**. 정리의 충분통계다."""
    w = per_cell(g, post)
    out: dict[str, list[int]] = {}
    for cell, tot in w.items():
        out.setdefault(f"{CTYPE[cell]}|{SIDE[cell]}", []).append(int(tot))
    return {k: sorted(v) for k, v in sorted(out.items())}


def joint_signature(g: pd.DataFrame) -> dict:
    """세포별 **가중치 벡터** (왼쪽 GF, 오른쪽 GF)의 다중집합 — 결합분포의 충분통계다."""
    wl, wr = per_cell(g, GL), per_cell(g, GR)
    cells = sorted(set(wl.index) | set(wr.index))
    out: dict[str, list] = {}
    for c in cells:
        vec = (int(wl.get(c, 0)), int(wr.get(c, 0)))
        out.setdefault(f"{CTYPE[c]}|{SIDE[c]}", []).append(vec)
    return {k: sorted(v) for k, v in sorted(out.items())}


def arm_report(name: str, g: pd.DataFrame, base_marg: dict | None,
               base_joint: dict | None) -> dict:
    dup = {}
    for post, label in ((GL, "GF_left"), (GR, "GF_right")):
        sub = g[g.post_id == post]
        counts = Counter(sub.pre_id)
        dup[label] = {
            "n_edges": int(len(sub)),
            "n_input_cells": int(len(counts)),
            "n_cells_with_multiple_edges": int(sum(1 for v in counts.values() if v > 1)),
            "n_duplicate_edges": int(sum(v - 1 for v in counts.values() if v > 1)),
            "per_cell_sum": int(per_cell(g, post).sum()),
            "per_cell_sumsq": int((per_cell(g, post) ** 2).sum()),
            "per_edge_sum": int(sub.synapse_count.sum()),
            "per_edge_sumsq": int((sub.synapse_count ** 2).sum()),
        }
    shared = int((g.groupby("pre_id").post_id.nunique() == 2).sum())
    # 전시냅스 세포가 원본 간선 대비 세포형 / 반구가 바뀐 간선 수
    moved_side = int(sum(1 for i in g.index
                         if SIDE[g.at[i, "pre_id"]] != SIDE[GSUB.at[i, "pre_id"]]))
    moved_type = int(sum(1 for i in g.index
                         if CTYPE[g.at[i, "pre_id"]] != CTYPE[GSUB.at[i, "pre_id"]]))
    marg = {"GF_left": marginal_signature(g, GL), "GF_right": marginal_signature(g, GR)}
    joint = joint_signature(g)
    rec = {
        "shared_presyn_cells": shared,
        "per_gf": dup,
        "edges_whose_presyn_changed_hemisphere": moved_side,
        "edges_whose_presyn_changed_cell_type": moved_type,
        "marginal_group_multiset_preserved": (base_marg is None or marg == base_marg),
        "joint_vector_multiset_preserved": (base_joint is None or joint == base_joint),
    }
    if base_marg is not None:
        diffs = []
        for lab in ("GF_left", "GF_right"):
            keys = set(marg[lab]) | set(base_marg[lab])
            for key in sorted(keys):
                a, b = base_marg[lab].get(key, []), marg[lab].get(key, [])
                if a != b:
                    diffs.append({"gf": lab, "group": key,
                                  "n_cells": [len(a), len(b)],
                                  "sum": [int(sum(a)), int(sum(b))],
                                  "sumsq": [int(sum(x * x for x in a)),
                                            int(sum(x * x for x in b))]})
        rec["marginal_differences"] = diffs
    rec["signature_sha"] = {
        "marginal": _sha(marg),
        "joint": _sha(joint),
    }
    return rec, marg, joint


def _sha(obj) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()[:16]


def main(out_path: str) -> int:
    out: dict = {
        "stage": "d465_multiset_check",
        "what": ("[확실] 정적 서명 검사 — 세포별 합산 가중치 다중집합(주변)과 "
                 "가중치 벡터 다중집합(결합)을 정확 비교한다. 시뮬레이션·GPU 0"),
        "basis": {"edges": "data/derived/v0.3.0/edges.parquet",
                  "share_graph": "scripts/d463_joint_test.py:share_graph 와 동일한 코드",
                  "reference_arm": "share_0 (= 무손상 GF 하위그래프)"},
        "arms": {},
        "negative_controls": {},
    }
    base_rec, base_marg, base_joint = arm_report("share_0", share_graph(0), None, None)
    out["arms"]["share_0"] = base_rec
    for k in SHARE_COUNTS[1:]:
        rec, _, _ = arm_report(f"share_{k}", share_graph(k), base_marg, base_joint)
        out["arms"][f"share_{k}"] = rec
    for name, fn in (("sumonly", sumonly), ("concentrate", concentrate)):
        rec, _, _ = arm_report(name, fn(share_graph(0)), base_marg, base_joint)
        out["negative_controls"][name] = rec

    arms = out["arms"]
    out["verdict"] = {
        "share_0": "reference",
        "marginal_preserved_arms": [k for k, v in arms.items()
                                    if v["marginal_group_multiset_preserved"]],
        "marginal_broken_arms": [k for k, v in arms.items()
                                 if not v["marginal_group_multiset_preserved"]],
        "joint_broken_arms": [k for k, v in arms.items()
                              if not v["joint_vector_multiset_preserved"]],
        "negative_controls_detected": {
            n: (not v["marginal_group_multiset_preserved"])
            for n, v in out["negative_controls"].items()},
        "hemisphere_moves_present": {k: v["edges_whose_presyn_changed_hemisphere"]
                                     for k, v in arms.items()},
        "note": ("[확실] 반구를 넘는 간선 재배정이 있으면 (세포형, 반구)별 다중집합은 "
                 "보존되지 않는다. 방위 0°에서 좌우 이득이 같아 **입력률만** 같아지는 "
                 "특수 조건일 뿐이고, 일반 방위에서는 주변분포도 바뀐다"),
    }
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    for k, v in list(arms.items()) + list(out["negative_controls"].items()):
        print(f"{k:14s} 공유{v['shared_presyn_cells']:3d} | "
              f"R세포 {v['per_gf']['GF_right']['n_input_cells']:3d} "
              f"중복간선 {v['per_gf']['GF_right']['n_duplicate_edges']:2d} | "
              f"세포별Σw² L {v['per_gf']['GF_left']['per_cell_sumsq']:6d} "
              f"R {v['per_gf']['GF_right']['per_cell_sumsq']:6d} | "
              f"반구이동 {v['edges_whose_presyn_changed_hemisphere']:3d} | "
              f"주변보존 {v['marginal_group_multiset_preserved']!s:5s} "
              f"결합보존 {v['joint_vector_multiset_preserved']!s:5s}")
    print("판정:", json.dumps(out["verdict"], ensure_ascii=False)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else str(ROOT / "reports/d465/multiset_check.json")))
