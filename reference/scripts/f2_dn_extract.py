"""F-2: FlyWire v783에서 **LC4·LPLC2 → 하강 뉴런(DN)** 연결을 뽑는다 (D60).

- 시냅스 임계값은 기존 추출과 **같은 값**을 쓴다(`graph_manifest.json`의 `edge_threshold.primary`).
- DN 집합은 주석표의 `super_class`가 descending인 뉴런이다(GF = DNp01 포함).
- **뉴런 ID·개수는 실제 추출 결과만 쓴다**(CLAUDE.md 규칙 2).
- LC4·LPLC2의 "시야 위치"는 주석에 **수용야가 없으므로** 해부 좌표(soma/pos)를 대리값으로
  쓰고, 그 사실을 결과에 적는다. 망막위상 가정은 검증하지 않았다 `[모름]`.

    python scripts/f2_dn_extract.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
DERIVED = PROJECT_ROOT / "data" / "derived" / "v0.2.0"
OUT = PROJECT_ROOT / "reports" / "f2_dn_targets.json"


def main() -> int:
    manifest = json.loads((DERIVED / "graph_manifest.json").read_text(encoding="utf-8"))
    threshold = int(manifest["edge_threshold"]["primary"])

    annotations = pd.read_csv(
        RAW / "flywire_annotations_v3.2.0" / "Supplemental_file1_neuron_annotations.tsv",
        sep="\t", low_memory=False)
    annotations["root_id"] = annotations["root_id"].astype("int64")

    seeds = annotations[annotations["cell_type"].isin(["LC4", "LPLC2"])]
    dns = annotations[annotations["super_class"].astype(str)
                      .str.contains("descending", case=False, na=False)]
    seed_ids = set(seeds["root_id"])
    dn_ids = set(dns["root_id"])

    connections = pd.read_feather(RAW / "flywire_783" / "proofread_connections_783.feather")
    connections = connections.rename(columns={"pre_pt_root_id": "pre_id",
                                              "post_pt_root_id": "post_id",
                                              "syn_count": "synapse_count"})
    picked = connections[connections["pre_id"].isin(seed_ids)
                         & connections["post_id"].isin(dn_ids)]
    # 같은 쌍이 신경망 영역마다 나뉘어 있으므로 합친다 (기존 추출과 같은 규칙)
    pairs = (picked.groupby(["pre_id", "post_id"], as_index=False)["synapse_count"].sum())
    kept = pairs[pairs["synapse_count"] >= threshold].copy()

    type_of = dict(zip(seeds["root_id"], seeds["cell_type"]))
    dn_type = dict(zip(dns["root_id"], dns["cell_type"].fillna("미분류")))
    dn_side = dict(zip(dns["root_id"], dns.get("side", pd.Series(index=dns.index, dtype=object))))
    kept["pre_type"] = kept["pre_id"].map(type_of)
    kept["dn_type"] = kept["post_id"].map(dn_type)

    pos = seeds.set_index("root_id")[["pos_x", "pos_y", "pos_z"]].astype(float)
    kept = kept.join(pos, on="pre_id")

    rows = []
    for (dn_id, dn_name), group in kept.groupby(["post_id", "dn_type"]):
        weights = group["synapse_count"].to_numpy(dtype=float)
        centre = {axis: float(np.average(group[f"pos_{axis}"], weights=weights))
                  for axis in ("x", "y", "z")}
        rows.append({
            "dn_id": int(dn_id), "dn_type": str(dn_name),
            "side": str(dn_side.get(dn_id, "")),
            "n_inputs": int(len(group)),
            "synapses": int(weights.sum()),
            "n_lc4": int((group["pre_type"] == "LC4").sum()),
            "n_lplc2": int((group["pre_type"] == "LPLC2").sum()),
            "syn_lc4": int(group.loc[group["pre_type"] == "LC4", "synapse_count"].sum()),
            "syn_lplc2": int(group.loc[group["pre_type"] == "LPLC2", "synapse_count"].sum()),
            "input_centre_pos": centre,
        })
    rows.sort(key=lambda r: -r["synapses"])

    payload = {
        "dataset": "FlyWire v783 (proofread_connections_783)",
        "annotations": "flywire_annotations_v3.2.0",
        "edge_threshold_synapses": threshold,
        "n_seed_cells": {"LC4": int((seeds["cell_type"] == "LC4").sum()),
                         "LPLC2": int((seeds["cell_type"] == "LPLC2").sum())},
        "n_descending_neurons_in_dataset": int(len(dn_ids)),
        "n_dn_targets": len(rows),
        "n_edges_kept": int(len(kept)),
        "n_pairs_before_threshold": int(len(pairs)),
        "dn_targets": rows,
        "position_note": ("[확실] `input_centre_pos`는 그 DN에 들어오는 LC4·LPLC2 세포의 "
                          "**해부 좌표**를 시냅스 수로 가중평균한 값이다. 주석에 수용야(시야 "
                          "위치)가 없어 해부 좌표를 대리값으로 썼고, 망막위상 가정은 검증하지 "
                          "않았다 `[모름]`."),
        "note": "[확실] 실제 추출 결과만 적었다. 문헌 수치는 넣지 않았다.",
    }
    OUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[f2] DN 표적 {len(rows)}개 / 간선 {len(kept)} (임계값 {threshold} 시냅스) -> {OUT}")
    for r in rows[:15]:
        print(f"  {r['dn_type']:12s} {r['dn_id']} 시냅스 {r['synapses']:5d} "
              f"(LC4 {r['syn_lc4']:4d} / LPLC2 {r['syn_lplc2']:4d}), 입력 세포 {r['n_inputs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
