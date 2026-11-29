"""(g) **GF 입력량 보존 좌우 교차 섞기** (P0-4 · D396, 2026-11-16 심사 지시).

왜 필요한가 `[확실]`: 기존 세 섞기는 모두 GF로 들어오는 **시냅스 합을 14~22 % 늘린다**
(원래 1,601 → 1,829~1,953). 그래서 "좌우 분리가 깨져 손해가 난다"는 해석과 "입력이
늘어 작동점이 어긋나 손해가 난다"는 해석이 갈리지 않는다. 이 모듈은 **입력량을
정확히 보존하면서 좌우 대응만 깨는** 그래프를 만든다.

연산 `[확실]`: GF로 들어가는 간선 가운데 **시냅스 수가 같은** 좌·우 쌍을 골라
**뒤 끝(post_id)을 맞바꾼다**. 간선 `(a → GF좌, w)`와 `(b → GF우, w)`가
`(a → GF우, w)`와 `(b → GF좌, w)`가 된다.

**정확히 보존하는 것** (가중치가 같은 쌍만 바꾸므로 산술적으로 보장된다):

- GF 세포마다의 입력 **시냅스 합** - 같은 `w`가 나가고 들어온다
- GF 세포마다의 입력 **차수** - 한 개가 나가고 한 개가 들어온다
- 전시냅스 세포마다의 **출력 차수**와 출력 시냅스 합 - 간선은 자기 가중치를 들고 간다
- 전체 가중치 다중집합과 **간선-가중치 짝**
- GF가 아닌 간선 **전부** - 건드리지 않는다

**깨는 것**: 좌우 대응 하나. `pre_side != post_side`인 간선이 생긴다.

**함께 달라지는 것** (숨기지 않고 보고한다) `[확실]`:

- 어느 **세포**가 어느 쪽 GF에 가는지 (이것이 개입의 목적이다)
- 한 GF가 받는 입력의 **세포 유형 구성**(LC4 대 LPLC2 비율)이 조금 달라질 수 있다
  - `report.pre_type_mix_before/after`에 적는다
- 그래프 전체에서 바뀌는 간선은 **GF 입력 간선뿐**이다 - 전역 섞기와 달리 재배선
  범위가 좁다. 그래서 이 그래프는 "전역 섞기의 입력 통제판"이 아니라
  **"좌우 교차만 가하는 최소 개입"** 이다.

`[확실]` 이 그래프가 원래 그래프와 거의 같으면 구조 대조로서 **식별 불가**다.
`report.edges_changed_fraction`과 `report.ipsilateral_fraction_after`가 그 판단에
필요한 수치를 낸다. 판단 자체는 사람이 한다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass
class GfioShuffleReport:
    """입력량 보존 교차 섞기의 보고. **보존한 것과 달라진 것을 나눠 적는다.**"""

    seed: int
    n_edges: int
    gf_ids: tuple[str, ...]
    n_gf_in_edges: int
    n_pairs_available: int
    n_swaps_applied: int
    n_swaps_skipped_duplicate: int
    edges_changed: int
    edges_changed_fraction: float
    gf_edges_changed_fraction: float
    ipsilateral_fraction_before: float
    ipsilateral_fraction_after: float
    gf_ipsilateral_fraction_before: float
    gf_ipsilateral_fraction_after: float
    gf_in_sum_before: dict[str, float]
    gf_in_sum_after: dict[str, float]
    gf_in_sum_preserved: bool
    gf_in_degree_preserved: bool
    pre_out_degree_preserved: bool
    pre_out_sum_preserved: bool
    weight_multiset_preserved: bool
    edge_weight_pairing_preserved: bool
    duplicate_edges_created: int
    non_gf_edges_untouched: bool
    pre_type_mix_before: dict[str, dict[str, int]]
    pre_type_mix_after: dict[str, dict[str, int]]
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["gf_ids"] = list(self.gf_ids)
        return out


def _ipsi(frame: pd.DataFrame) -> float:
    if not len(frame) or not {"pre_side", "post_side"} <= set(frame.columns):
        return 0.0
    same = (frame["pre_side"].astype(str) == frame["post_side"].astype(str)).sum()
    return float(same) / float(len(frame))


def _type_mix(frame: pd.DataFrame, gf_ids: Sequence[str]) -> dict[str, dict[str, int]]:
    """GF마다 들어오는 간선의 전시냅스 **세포 유형** 구성."""
    out: dict[str, dict[str, int]] = {}
    if "pre_type" not in frame.columns:
        return out
    for gid in gf_ids:
        mine = frame[frame["post_id"].astype(str) == str(gid)]
        out[str(gid)] = {str(k): int(v) for k, v in
                         mine["pre_type"].astype(str).value_counts().items()}
    return out


def available_pairs(edges: pd.DataFrame, gf_ids: Sequence[str]) -> int:
    """맞바꿀 수 있는 자리 수 (가중치 값마다 좌·우 가운데 **적은 쪽**의 합)."""
    gf = [str(x) for x in gf_ids]
    mine = edges[edges["post_id"].astype(str).isin(gf)]
    if not len(mine) or "post_side" not in mine.columns:
        return 0
    sides = sorted(set(mine["post_side"].astype(str)))
    if len(sides) != 2:
        return 0
    left = mine[mine["post_side"].astype(str) == sides[0]]["synapse_count"].value_counts()
    right = mine[mine["post_side"].astype(str) == sides[1]]["synapse_count"].value_counts()
    return int(sum(min(int(left[w]), int(right[w]))
                   for w in sorted(set(left.index) & set(right.index))))


def swap_gf_inputs_across_hemisphere(
    edges: pd.DataFrame,
    gf_ids: Sequence[str],
    seed: int,
    *,
    fraction: float = 1.0,
) -> tuple[pd.DataFrame, GfioShuffleReport]:
    """GF 입력 간선의 좌·우를 **가중치가 같은 쌍끼리** 맞바꾼다 (D396).

    `fraction`은 **가능한 쌍 가운데 몇 할을 바꿀지**다. 1.0이면 가능한 만큼 전부
    바꾼다. 실현마다 **어느 쌍이 바뀌는지**가 시드로 갈린다.
    """
    work = edges.reset_index(drop=True).copy()
    gf = [str(x) for x in gf_ids]
    required = {"pre_id", "post_id", "synapse_count", "pre_side", "post_side"}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"입력량 보존 교차 섞기에 필요한 열이 없다: {sorted(missing)}")

    post = work["post_id"].astype(str).to_numpy(dtype=object)
    pre = work["pre_id"].astype(str).to_numpy(dtype=object)
    weight = work["synapse_count"].to_numpy()
    in_gf = np.array([p in set(gf) for p in post])
    gf_rows = np.flatnonzero(in_gf)
    sides = work["post_side"].astype(str).to_numpy(dtype=object)
    side_names = sorted({str(sides[i]) for i in gf_rows})
    if len(side_names) != 2:
        raise ValueError(f"GF의 쪽이 둘이 아니다: {side_names}")
    left_name, right_name = side_names

    before_frame = work.copy()
    before_sum = {g: float(work.loc[work["post_id"].astype(str) == g,
                                    "synapse_count"].sum()) for g in gf}
    before_degree = {g: int((work["post_id"].astype(str) == g).sum()) for g in gf}
    before_out_degree = work["pre_id"].astype(str).value_counts().to_dict()
    before_out_sum = work.groupby(work["pre_id"].astype(str))["synapse_count"].sum()
    before_pairs = set(zip(pre.tolist(), post.tolist()))

    #: 가중치 값마다 좌·우 자리를 모아 짝을 만든다. 시드로 **섞은 뒤** 앞에서부터.
    rng = np.random.default_rng(int(seed))
    by_weight: dict[Any, dict[str, list[int]]] = {}
    for i in gf_rows:
        slot = by_weight.setdefault(weight[i], {left_name: [], right_name: []})
        slot[str(sides[i])].append(int(i))
    pairs: list[tuple[int, int]] = []
    for value in sorted(by_weight, key=lambda v: (float(v), str(v))):
        slot = by_weight[value]
        a = list(slot[left_name])
        b = list(slot[right_name])
        rng.shuffle(a)
        rng.shuffle(b)
        pairs.extend(zip(a, b))
    n_available = len(pairs)
    rng.shuffle(pairs)
    n_take = int(round(float(fraction) * n_available))
    pairs = pairs[:max(0, n_take)]

    present = set(before_pairs)
    applied, skipped = 0, 0
    for i, j in pairs:
        a, x = pre[i], post[i]
        b, y = pre[j], post[j]
        if (a, y) in present or (b, x) in present:
            skipped += 1                 # 중복 간선을 만들지 않는다
            continue
        present.discard((a, x))
        present.discard((b, y))
        present.add((a, y))
        present.add((b, x))
        post[i], post[j] = y, x
        sides[i], sides[j] = sides[j], sides[i]
        applied += 1

    out = work.copy()
    out["post_id"] = post
    out["post_side"] = sides
    if "post_type" in out.columns:
        #: 뒤 끝이 **GF 사이에서만** 움직이므로 `post_type`은 그대로 유효하다
        #: (둘 다 DNp01이다). 그래도 바뀐 자리를 숨기지 않으려고 유형을 다시 적는다.
        type_of = dict(zip(work["post_id"].astype(str), work["post_type"].astype(str)))
        out["post_type"] = [type_of.get(str(p), None) for p in post]
    if "inclusion_reason" in out.columns:
        out.loc[in_gf, "inclusion_reason"] = "structure_control_gf_input_preserving"

    after_sum = {g: float(out.loc[out["post_id"].astype(str) == g,
                                  "synapse_count"].sum()) for g in gf}
    after_degree = {g: int((out["post_id"].astype(str) == g).sum()) for g in gf}
    after_out_degree = out["pre_id"].astype(str).value_counts().to_dict()
    after_out_sum = out.groupby(out["pre_id"].astype(str))["synapse_count"].sum()
    changed = int(sum(1 for pair in zip(out["pre_id"].astype(str),
                                        out["post_id"].astype(str))
                      if pair not in before_pairs))
    pair_list = list(zip(out["pre_id"].astype(str), out["post_id"].astype(str)))
    duplicates = len(pair_list) - len(set(pair_list))
    non_gf_same = before_frame.loc[~in_gf].reset_index(drop=True).equals(
        out.loc[~in_gf].reset_index(drop=True))

    report = GfioShuffleReport(
        seed=int(seed), n_edges=int(len(out)), gf_ids=tuple(gf),
        n_gf_in_edges=int(in_gf.sum()),
        n_pairs_available=int(n_available), n_swaps_applied=int(applied),
        n_swaps_skipped_duplicate=int(skipped),
        edges_changed=changed,
        edges_changed_fraction=round(changed / max(1, len(out)), 6),
        gf_edges_changed_fraction=round(changed / max(1, int(in_gf.sum())), 6),
        ipsilateral_fraction_before=round(_ipsi(before_frame), 6),
        ipsilateral_fraction_after=round(_ipsi(out), 6),
        gf_ipsilateral_fraction_before=round(_ipsi(before_frame.loc[in_gf]), 6),
        gf_ipsilateral_fraction_after=round(_ipsi(out.loc[in_gf]), 6),
        gf_in_sum_before=before_sum, gf_in_sum_after=after_sum,
        gf_in_sum_preserved=bool(before_sum == after_sum),
        gf_in_degree_preserved=bool(before_degree == after_degree),
        pre_out_degree_preserved=bool(before_out_degree == after_out_degree),
        pre_out_sum_preserved=bool(before_out_sum.sort_index().equals(
            after_out_sum.sort_index())),
        weight_multiset_preserved=bool(
            sorted(work["synapse_count"].tolist()) == sorted(out["synapse_count"].tolist())),
        edge_weight_pairing_preserved=bool(
            (work["synapse_count"].to_numpy() == out["synapse_count"].to_numpy()).all()),
        duplicate_edges_created=int(duplicates),
        non_gf_edges_untouched=bool(non_gf_same),
        pre_type_mix_before=_type_mix(before_frame, gf),
        pre_type_mix_after=_type_mix(out, gf),
        note=("[확실] 가중치가 같은 좌·우 쌍의 뒤 끝만 맞바꿨다. GF 입력 합·차수, "
              "전시냅스 출력 차수·합, 가중치 다중집합과 간선-가중치 짝이 **정확히** "
              "보존된다. 달라진 것은 어느 세포가 어느 쪽 GF에 가느냐 하나다"),
    )
    return out, report


def gfio_graphs(edges: pd.DataFrame, gf_ids: Sequence[str],
                seeds: Sequence[int]) -> dict[int, tuple[pd.DataFrame, GfioShuffleReport]]:
    """실현 여러 개를 한 번에. 시드마다 **어느 쌍이 교차하는지**가 다르다."""
    return {int(s): swap_gf_inputs_across_hemisphere(edges, gf_ids, int(s))
            for s in seeds}
