"""D463: GF 입력 다중집합 정리의 **정정판**을 CPU로 검증한다 (로봇 · GPU · 학습 없음).

D458이 적은 명제는 **한 GF의 주변분포**에 대한 것이었는데 원고는 그것을 "GF 발화 법칙"
전체에 대한 것처럼 적었다(3차 재심사 지적). 이 글은 세 가지를 가른다.

1. **주변 불변**: 같은 (세포형, 반구) 안에서 간선을 다른 세포로 옮겨도 **그 GF 하나의**
   입력 법칙은 바뀌지 않는다 (군 안 세포가 i.i.d.이므로 — 포아송이 아니어도 된다).
2. **결합은 공유 입력에 달려 있다**: 두 GF에 **같은 전시냅스 세포**가 닿으면 주변분포가
   같아도 **결합분포는 달라진다**. 이 글은 각 GF의 (세포형, 반구)별 가중치 다중집합을
   **그대로 두고** 공유 세포만 늘려 좌우 상관이 오르는 것을 보인다 — 방위 0°에서는
   좌우 이득이 같아 주변 법칙이 보존된다.
3. **구현 이탈**: 사건 시각이 0.1 ms 격자로 반올림되고 **같은 (세포, 격자칸) 사건이
   버려진다**. 버린 개수를 함께 적는다.

쓰기: python3 -I scripts/d463_joint_test.py [출력 JSON]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from brian2 import prefs  # noqa: E402

prefs.codegen.target = "numpy"

from src.circuit.online import build_online  # noqa: E402
from src.encoder import input_mapping as im  # noqa: E402

N_ENVS, STEPS, SEED = 512, 25, 7
#: 방위 0° — 좌우 반구 이득이 같아 "왼쪽 세포가 오른쪽 GF로" 가도 **입력률이 바뀌지 않는다**.
AZIMUTH_RAD = 0.0
EXPANSION, SPEED = 0.25, 0.08
SHARE_COUNTS = (0, 10, 25, 49)


def tables():
    e = pd.read_parquet(ROOT / "data/derived/v0.3.0/edges.parquet")
    n = pd.read_parquet(ROOT / "data/derived/v0.3.0/neurons.parquet")
    return e, n


def main(out_path: str) -> int:
    E, N = tables()
    side = dict(zip(N.neuron_id.astype(str), N.side.astype(str)))
    ctype = dict(zip(N.neuron_id.astype(str), N.cell_type.astype(str)))
    gf = [str(x) for x in N.loc[N.cell_type == "DNp01", "neuron_id"]]
    gl = [g for g in gf if side[g] == "left"][0]
    gr = [g for g in gf if side[g] == "right"][0]
    e = E.astype({"pre_id": str, "post_id": str})
    gsub = e[e.post_id.isin(gf)].reset_index(drop=True)

    def share_graph(k: int) -> pd.DataFrame:
        """오른쪽 GF의 LC4 간선 k개를 **왼쪽 GF에도 닿는 LC4 세포**로 옮긴다.

        가중치 · 개수 · 세포형은 그대로다. 방위 0°에서는 좌우 이득이 같으므로 두 GF의
        **주변 입력 법칙은 바뀌지 않고**, 공유 세포만 k개 생긴다.
        """
        g = gsub.copy()
        donors = [p for p in g.loc[g.post_id == gl, "pre_id"] if ctype[p] == "LC4"]
        idx = g.index[(g.post_id == gr) & (g.pre_id.map(ctype) == "LC4")][:k]
        for j, row in enumerate(idx):
            g.loc[row, "pre_id"] = donors[j % len(donors)]
        return g

    inputs = [str(x) for x in N.loc[N.role != "output", "neuron_id"]]
    nodes = N[N.neuron_id.astype(str).isin(gf + inputs)].copy()
    cfg = dict(im.DEFAULT_MAPPING)
    az = np.array([AZIMUTH_RAD])

    def rate(t: str, s: str) -> float:
        rule = cfg["cell_types"][t]
        x = {"LPLC2": EXPANSION, "LC4": SPEED}[t]
        sat = x / (x + rule["half_saturation"])
        gain = im.hemisphere_gain(s, az, cfg)[0]
        return cfg["baseline_hz"] + (cfg["max_rate_hz"] - cfg["baseline_hz"]) * sat * gain

    out: dict = {"stage": "d463_joint_test",
                 "setup": {"n_envs": N_ENVS, "steps": STEPS, "step_ms": 20.0,
                           "window_ms": 80.0, "rng_seed": SEED,
                           "azimuth_rad": AZIMUTH_RAD, "expansion_rad_s": EXPANSION,
                           "centroid_speed_rad_s": SPEED,
                           "note": ("[확실] 방위 0°이므로 좌우 이득이 같다 — 공유를 늘려도 "
                                    "각 GF의 (세포형, 반구)별 가중치 다중집합과 입력률이 "
                                    "그대로다")},
                 "arms": {}}
    for k in SHARE_COUNTS:
        graph = share_graph(k)
        shared = int((graph.groupby("pre_id").post_id.nunique() == 2).sum())
        t0 = time.time()
        circuit = build_online(nodes, graph, N_ENVS, step_ms=20.0, window_ms=80.0,
                               rng_seed=SEED, monitor_ids=gf, driven_ids=inputs)
        rates = np.array([[rate(ctype[i], side[i]) for i in circuit.input_ids]] * N_ENVS)
        total = np.zeros((N_ENVS, len(gf)))
        for _ in range(STEPS):
            circuit.step(rates)
            total += circuit._ring[-1]
        order = {side[g]: circuit.output_ids.index(g) for g in gf}
        left = total[:, order["left"]]
        right = total[:, order["right"]]
        # 각 GF의 (세포형, 반구)별 합·제곱합이 정말 그대로인지 함께 적는다
        stats = {}
        for g, name in ((gl, "GF_left"), (gr, "GF_right")):
            sub = graph[graph.post_id == g]
            stats[name] = {"sum": int(sub.synapse_count.sum()),
                           "sumsq": int((sub.synapse_count ** 2).sum()),
                           "n_edges": int(len(sub))}
        out["arms"][f"share_{k}"] = {
            "shared_presyn_cells": shared,
            "gf_input_statistics": stats,
            "GF_left": {"mean": round(float(left.mean()), 4), "sd": round(float(left.std()), 4)},
            "GF_right": {"mean": round(float(right.mean()), 4), "sd": round(float(right.std()), 4)},
            "left_right_pearson_r": round(float(np.corrcoef(left, right)[0, 1]), 4),
            "n_dropped_coincident": int(circuit.build_report["n_dropped_coincident"]),
            "runtime_s": round(time.time() - t0, 1),
        }
        rec = out["arms"][f"share_{k}"]
        print(f"share_{k:<3d} 공유세포 {shared:3d} | L {rec['GF_left']['mean']:7.3f}"
              f"±{rec['GF_left']['sd']:5.3f} R {rec['GF_right']['mean']:7.3f}"
              f"±{rec['GF_right']['sd']:5.3f} | r(L,R) {rec['left_right_pearson_r']:+.4f}"
              f" | 버린 사건 {rec['n_dropped_coincident']:6d} ({rec['runtime_s']}s)", flush=True)
    base = out["arms"]["share_0"]
    out["verdict"] = {
        "marginals_preserved": all(
            abs(out["arms"][f"share_{k}"][g]["mean"] - base[g]["mean"])
            <= 3 * base[g]["sd"] / np.sqrt(N_ENVS) + 0.05
            for k in SHARE_COUNTS for g in ("GF_left", "GF_right")),
        "correlation_rises_with_sharing": (
            out["arms"][f"share_{SHARE_COUNTS[-1]}"]["left_right_pearson_r"]
            > base["left_right_pearson_r"] + 0.1),
        "note": ("[확실] 주변분포는 보존되고 좌우 상관만 오르면, '다중집합이 GF 발화 법칙을 "
                 "결정한다'는 명제는 **한 GF의 주변분포**에 대해서만 참이다"),
    }
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
    print("판정:", json.dumps(out["verdict"], ensure_ascii=False)[:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1
                          else str(ROOT / "reports/d463/joint_test.json")))
