"""하강 뉴런 하나의 **v783 추출 프로필** (D226, 실험 없음 · GPU 0).

주석(`Supplemental_file1_neuron_annotations.tsv` v3.2.0)과 연결표
(`proofread_connections_783.feather`)에서 **그 유형의 세포 정보·입력·출력**을 뽑는다.
문헌 진술은 여기 넣지 않는다 - 이 보고서는 **추출값만**이다 (규칙 2·6).

**범위의 한계** `[확실]`: v783 연결표는 **뇌**다. 하강 뉴런의 주 표적인 **배신경삭
(VNC)**은 이 표에 **없다**. 그래서 여기 적히는 "출력"은 **뇌 안 출력뿐**이고,
"이 뉴런의 출력이 적다"로 읽으면 안 된다.

    python scripts/f3_dn_profile.py --types DNp04,DNp01
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ANNOTATIONS = (PROJECT_ROOT / "data" / "raw" / "flywire_annotations_v3.2.0"
               / "Supplemental_file1_neuron_annotations.tsv")
CONNECTIONS = (PROJECT_ROOT / "data" / "raw" / "flywire_783"
               / "proofread_connections_783.feather")
OUT = PROJECT_ROOT / "reports" / "f3_dn_profile.json"
#: 뇌 안에서만 센다는 것을 보고서가 **스스로** 말하게 한다
SCOPE = ("[확실] v783 연결표는 **뇌**다 - 하강 뉴런의 배신경삭(VNC) 표적은 이 "
         "표에 없다. '출력'은 **뇌 안 출력뿐**이다")
CELL_FIELDS = ("root_id", "side", "super_class", "cell_class", "cell_sub_class",
               "flow", "nerve", "top_nt", "top_nt_conf", "known_nt",
               "known_nt_source", "ito_lee_hemilineage", "hartenstein_hemilineage",
               "soma_x", "soma_y", "soma_z", "pos_x", "pos_y", "pos_z",
               "vfb_id", "fbbt_id", "status", "hemibrain_type")


def _clean(value) -> Any:
    """`NaN`은 **`None`**으로 적는다 - 0이나 빈 문자열로 바꾸지 않는다 (규칙 5)."""
    import math

    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _share(frame, column, total: int, top: int) -> list[dict]:
    got = frame.groupby(column)["syn_count"].sum().sort_values(ascending=False)
    return [{"name": str(k), "synapses": int(v),
             "share": (round(float(v) / total, 4) if total else None)}
            for k, v in got.head(top).items()]


def profile(cell_type: str, *, annotations=ANNOTATIONS, connections=CONNECTIONS,
            top: int = 10) -> dict:
    """그 유형의 세포·입력·출력. 없으면 **없다고 적는다**(만들지 않는다)."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.feather as pf

    ann = pd.read_csv(annotations, sep="\t", low_memory=False)
    rows = ann[ann["cell_type"].astype(str) == str(cell_type)]
    if rows.empty:
        return {"cell_type": cell_type, "n_cells": 0,
                "reason": "주석에 그 유형이 없다 - 추측하지 않는다 (규칙 2)"}
    cells = [{k: _clean(r.get(k)) for k in CELL_FIELDS if k in rows.columns}
             for _, r in rows.iterrows()]
    roots = [int(x) for x in rows["root_id"]]

    label = ann.set_index("root_id")[["cell_type", "super_class"]]
    table = pf.read_table(connections, memory_map=True)
    out: dict[str, Any] = {
        "cell_type": cell_type, "n_cells": len(roots), "cells": cells,
        "annotations": str(annotations), "connections": str(connections),
        "scope": SCOPE}
    for side, column, partner in (("inputs", "post_pt_root_id", "pre_pt_root_id"),
                                  ("outputs", "pre_pt_root_id", "post_pt_root_id")):
        picked = pa.array(roots, type=table[column].type)
        frame = table.filter(pc.is_in(table[column], value_set=picked)).to_pandas()
        total = int(frame["syn_count"].sum())
        joined = frame.join(label, on=partner)
        joined["cell_type"] = joined["cell_type"].fillna("(주석 없음)")
        joined["super_class"] = joined["super_class"].fillna("(주석 없음)")
        per_partner = frame.groupby(partner)["syn_count"].sum()
        out[side] = {
            "n_edges": len(frame), "n_synapses": total,
            "n_partner_cells": int(per_partner.shape[0]),
            "n_partner_cells_ge5": int((per_partner >= 5).sum()),
            "by_cell_type": _share(joined, "cell_type", total, top),
            "by_super_class": _share(joined, "super_class", total, len(label)),
            "by_neuropil": _share(frame, "neuropil", total, top),
        }
    visual = {e["name"]: e["synapses"] for e in out["inputs"]["by_cell_type"]}
    seeds = int(visual.get("LC4", 0)) + int(visual.get("LPLC2", 0))
    out["seed_input_share"] = {
        "LC4": int(visual.get("LC4", 0)), "LPLC2": int(visual.get("LPLC2", 0)),
        "share_of_all_input": (round(seeds / out["inputs"]["n_synapses"], 4)
                               if out["inputs"]["n_synapses"] else None),
        "note": "LC4 + LPLC2가 **뇌 안 입력 시냅스**에서 차지하는 비중"}
    return out


def build(types: Sequence[str], **kwargs) -> dict:
    return {"stage": "f3_dn_profile", "registered": "D226",
            "dataset": "FlyWire v783 · 주석 v3.2.0",
            "scope": SCOPE, "no_experiment": True,
            "types": {t: profile(t, **kwargs) for t in types},
            "note": ("[확실] 추출값만이다 - 문헌 진술은 `docs/dnp04_review.md`에 "
                     "따로 적고 출처를 붙인다 (규칙 2·6)")}


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="DN 프로필 추출 (D226)")
    parser.add_argument("--types", default="DNp04,DNp01")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args(argv)

    payload = build([t for t in args.types.split(",") if t], top=args.top)
    Path(args.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                                         default=str) + "\n", encoding="utf-8")
    for name, got in payload["types"].items():
        if not got.get("n_cells"):
            print(f"{name}: {got.get('reason')}")
            continue
        print(f"\n=== {name} ({got['n_cells']}세포) ===")
        seeds = got["seed_input_share"]
        print(f"  입력 {got['inputs']['n_synapses']} 시냅스 · LC4 {seeds['LC4']} + "
              f"LPLC2 {seeds['LPLC2']} = {seeds['share_of_all_input']:.1%}")
        print(f"  출력(뇌 안) {got['outputs']['n_synapses']} 시냅스 · "
              f"표적 세포 {got['outputs']['n_partner_cells']}")
        for entry in got["outputs"]["by_cell_type"][:5]:
            print(f"     → {entry['name']:<12} {entry['synapses']}")
    print(f"\n[dn-profile] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
