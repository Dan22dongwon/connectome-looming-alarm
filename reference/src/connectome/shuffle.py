"""구조 대조 그래프 (기술문서 2장 "구조 대조 생성", 연구설계 4장).

    [추정] LC4 제거, LPLC2 제거, 억제 입력 제거, 연결 수 균등화, 같은 차수의
    연결 재배치 ... (연구설계 4장)

여기서는 "같은 차수의 연결 재배치"를 만든다. 보존하는 것:

- 각 전시냅스 뉴런의 출력 차수와 각 후시냅스 뉴런의 입력 차수 (이중 간선 교환)
- 간선 부호 구성 (부호는 간선에 붙어 따라다닌다)
- 시냅스 수(가중치) **분포** (전체 간선에 대해 무작위 순열)

보존하지 않는 것: 어떤 세포가 어떤 표적에 가는지, 세포별 총 시냅스 수.

[확실] 이 그래프가 원래 그래프와 거의 같은 순열밖에 만들지 못하면 구조
대조로서 **식별 불가**다. `shuffle_report`가 그 판단에 필요한 수치를 낸다.
판단 자체는 사람이 한다.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass
class ShuffleReport:
    seed: int
    n_edges: int
    n_swaps_attempted: int
    n_swaps_applied: int
    edges_changed: int
    edges_changed_fraction: float
    weights_permuted: bool
    weight_positions_changed: int
    degree_preserved: bool
    sign_multiset_preserved: bool
    weight_multiset_preserved: bool
    reaches_output: bool
    n_sources_reaching_output: int
    max_possible_rewirings: int
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _degree(edges: pd.DataFrame, column: str) -> dict[str, int]:
    return edges[column].astype(str).value_counts().to_dict()


def max_possible_rewirings(edges: pd.DataFrame) -> int:
    """구조상 바뀔 수 있는 간선 수의 상한.

    출력 노드가 하나뿐이면 어떤 교환도 같은 간선 집합을 돌려주므로 0이다.
    (이 파일럿의 direct 그래프는 출력이 GF 좌/우 2개다.)
    """
    posts = edges["post_id"].astype(str).nunique()
    if posts < 2:
        return 0
    return int(len(edges))


def shuffle_edges(
    edges: pd.DataFrame,
    seed: int,
    *,
    swap_factor: int = 20,
    permute_weights: bool = True,
) -> tuple[pd.DataFrame, ShuffleReport]:
    """차수 보존 이중 간선 교환 + 가중치 순열."""
    rng = np.random.default_rng(int(seed))
    work = edges.reset_index(drop=True).copy()
    pre = work["pre_id"].astype(str).to_numpy()
    post = work["post_id"].astype(str).to_numpy()
    original = set(zip(pre, post))
    present = set(original)

    attempts = int(swap_factor) * len(work)
    applied = 0
    for _ in range(attempts):
        i, j = rng.integers(0, len(work), size=2)
        if i == j:
            continue
        a, x = pre[i], post[i]
        b, y = pre[j], post[j]
        if a == b or x == y:
            continue
        if (a, y) in present or (b, x) in present:
            continue          # 중복 간선을 만들지 않는다
        present.discard((a, x))
        present.discard((b, y))
        present.add((a, y))
        present.add((b, x))
        post[i], post[j] = y, x
        applied += 1

    out = work.copy()
    out["post_id"] = post
    weight_changes = 0
    if permute_weights and "synapse_count" in out.columns:
        order = rng.permutation(len(out))
        new_counts = out["synapse_count"].to_numpy()[order]
        weight_changes = int(np.count_nonzero(new_counts != out["synapse_count"].to_numpy()))
        out["synapse_count"] = new_counts
    out["inclusion_reason"] = "structure_control"
    # 후시냅스 끝이 바뀌었으므로 원래 행에서 따라온 post_* 메타데이터는 더 이상
    # 이 간선을 설명하지 않는다. 남겨 두면 읽는 사람이 속는다 - 지운다.
    # (pre_id는 움직이지 않으므로 pre_* 는 그대로 유효하다.)
    stale = [c for c in ("post_type", "post_side") if c in out.columns]
    out = out.drop(columns=stale)

    changed = int(sum(1 for pair in zip(out["pre_id"].astype(str), out["post_id"].astype(str))
                      if pair not in original))
    report = ShuffleReport(
        seed=int(seed),
        n_edges=int(len(out)),
        n_swaps_attempted=attempts,
        n_swaps_applied=applied,
        edges_changed=changed,
        edges_changed_fraction=changed / max(len(out), 1),
        weights_permuted=bool(permute_weights),
        weight_positions_changed=weight_changes,
        degree_preserved=(_degree(out, "pre_id") == _degree(edges, "pre_id")
                          and _degree(out, "post_id") == _degree(edges, "post_id")),
        sign_multiset_preserved=(sorted(out["sign"].astype(str)) == sorted(edges["sign"].astype(str))
                                 if "sign" in out.columns else True),
        weight_multiset_preserved=(sorted(out["synapse_count"]) == sorted(edges["synapse_count"])
                                   if "synapse_count" in out.columns else True),
        reaches_output=False,
        n_sources_reaching_output=0,
        max_possible_rewirings=max_possible_rewirings(edges),
    )
    return out, report


@dataclass
class HemiShuffleReport:
    """반구 보존 섞기의 보고 (D218). **보존한 것과 재기만 한 것을 구별해 적는다.**"""

    seed: int
    n_edges: int
    n_in_scope: int
    classes: dict[str, int]
    n_swaps_attempted: int
    n_swaps_applied: int
    edges_changed: int
    edges_changed_fraction: float
    max_possible_rewirings: int
    identifiable: bool
    identifiability_note: str
    degree_preserved: bool
    ipsilateral_fraction_before: float
    ipsilateral_fraction_after: float
    weights_permuted: bool
    pre_out_sum_preserved: bool
    post_in_sum_preserved: bool
    post_in_sum_deviation: dict[str, float]
    scope_pre_types: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ipsilateral_fraction(edges: pd.DataFrame) -> float:
    """`pre_side == post_side`인 간선 비율. 쪽 열이 없으면 `nan`이 아니라 0.0이다."""
    if not {"pre_side", "post_side"} <= set(edges.columns) or not len(edges):
        return 0.0
    same = (edges["pre_side"].astype(str) == edges["post_side"].astype(str)).sum()
    return float(same) / float(len(edges))


def hemi_max_possible_rewirings(edges: pd.DataFrame) -> int:
    """반구 제약 아래 바뀔 수 있는 간선 수의 상한.

    `[확실]`: 교환은 **같은 (전 반구, 후 반구) 조합 안에서만** 일어나므로, 그 조합의
    후 세포가 **두 개 미만**이면 어떤 교환도 같은 간선 집합을 돌려준다 - 그 조합의
    간선은 상한에 넣지 않는다. 이것이 D218이 "먼저 재겠다"고 적은 식별 가능성 수치다.
    """
    if not {"pre_side", "post_side"} <= set(edges.columns):
        return 0
    total = 0
    for _, part in edges.groupby([edges["pre_side"].astype(str),
                                  edges["post_side"].astype(str)]):
        if part["post_id"].astype(str).nunique() >= 2:
            total += int(len(part))
    return total


def shuffle_edges_within_hemisphere(
    edges: pd.DataFrame,
    seed: int,
    *,
    swap_factor: int = 20,
    scope_pre_types: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, HemiShuffleReport]:
    """**반구 보존** 차수 보존 이중 간선 교환 (D218, 결과 전 고정된 정의).

    기존 `shuffle_edges`와 다른 점 `[확실]`:

    1. **제약** - 두 간선의 `(pre_side, post_side)` 조합이 **같을 때만** 교환한다
       → **동측 비율이 정확히 보존된다**(1.0은 1.0으로 남는다). 기존 섞기는 동측
       비율을 1.0 → 0.48로 무너뜨려 좌우 정보를 통째로 없앤다.
    2. **가중치** - **전역 순열하지 않는다**. 간선이 자기 `synapse_count`를 그대로
       들고 가므로 **전 세포의 출력 시냅스 합은 정확히 보존**되고, **후 세포의 입력
       시냅스 합은 재배선만큼 달라진다** - 그 편차를 "가능한 한 보존"이라 주장하지
       않고 **수치로 재서 적는다**(규칙 6).
    3. **범위** - `scope_pre_types`를 주면 그 전 유형의 간선만 섞고 나머지는
       **건드리지 않는다**.

    차수는 이중 간선 교환이므로 정확히 보존된다. `post_side`는 교환이 반구를 지키므로
    **그대로 유효해서 남기고**, `post_type`은 더 이상 그 간선을 설명하지 않으므로
    **지운다**(남겨 두면 읽는 사람이 속는다).
    """
    rng = np.random.default_rng(int(seed))
    work = edges.reset_index(drop=True).copy()
    if not {"pre_side", "post_side"} <= set(work.columns):
        raise ValueError("반구 보존 섞기에는 `pre_side`·`post_side` 열이 필요하다")

    scope = tuple(scope_pre_types or ())
    if scope:
        if "pre_type" not in work.columns:
            raise ValueError("`scope_pre_types`를 쓰려면 `pre_type` 열이 필요하다")
        in_scope = work["pre_type"].astype(str).isin(scope).to_numpy()
    else:
        in_scope = np.ones(len(work), dtype=bool)

    pre = work["pre_id"].astype(str).to_numpy()
    post = work["post_id"].astype(str).to_numpy()
    original = set(zip(pre, post))
    present = set(original)
    side_key = (work["pre_side"].astype(str) + "→"
                + work["post_side"].astype(str)).to_numpy()

    #: 조합마다 **그 안에서만** 짝을 뽑는다 - 반구를 건널 기회를 아예 주지 않는다
    groups: dict[str, np.ndarray] = {}
    for name in np.unique(side_key[in_scope]):
        groups[str(name)] = np.flatnonzero(in_scope & (side_key == name))
    classes = {name: int(len(idx)) for name, idx in groups.items()}

    attempts = int(swap_factor) * int(in_scope.sum())
    applied = 0
    names = [n for n, idx in groups.items() if len(idx) >= 2]
    if names:
        weights = np.asarray([len(groups[n]) for n in names], dtype=float)
        weights /= weights.sum()
        for _ in range(attempts):
            name = names[int(rng.choice(len(names), p=weights))]
            idx = groups[name]
            i, j = idx[rng.integers(0, len(idx), size=2)]
            if i == j:
                continue
            a, x = pre[i], post[i]
            b, y = pre[j], post[j]
            if a == b or x == y:
                continue
            if (a, y) in present or (b, x) in present:
                continue              # 중복 간선을 만들지 않는다
            present.discard((a, x))
            present.discard((b, y))
            present.add((a, y))
            present.add((b, x))
            post[i], post[j] = y, x
            applied += 1

    out = work.copy()
    out["post_id"] = post
    out.loc[in_scope, "inclusion_reason"] = "structure_control_hemisphere"
    #: 후 끝이 바뀌었으므로 `post_type`은 더 이상 유효하지 않다. `post_side`는
    #: 교환이 반구를 지키므로 **그대로 유효하다** - 남긴다.
    if "post_type" in out.columns:
        out = out.drop(columns=["post_type"])

    changed = int(sum(1 for pair in zip(out["pre_id"].astype(str),
                                        out["post_id"].astype(str))
                      if pair not in original))
    upper = hemi_max_possible_rewirings(work[in_scope])

    def sums(frame, column):
        return frame.groupby(frame[column].astype(str))["synapse_count"].sum()

    deviation = {"mean_abs": 0.0, "max_abs": 0.0,
                 "mean_abs_relative": 0.0, "max_abs_relative": 0.0}
    post_ok = True
    pre_ok = True
    if "synapse_count" in out.columns:
        before_pre, after_pre = sums(work, "pre_id"), sums(out, "pre_id")
        pre_ok = bool(before_pre.sort_index().equals(after_pre.sort_index()))
        before, after = sums(work, "post_id"), sums(out, "post_id")
        shared = sorted(set(before.index) | set(after.index))
        before = before.reindex(shared, fill_value=0).astype(float)
        after = after.reindex(shared, fill_value=0).astype(float)
        diff = (after - before).abs()
        base = before.replace(0.0, np.nan)
        relative = (diff / base).fillna(0.0)
        post_ok = bool(diff.max() == 0.0)
        deviation = {"mean_abs": float(diff.mean()), "max_abs": float(diff.max()),
                     "mean_abs_relative": float(relative.mean()),
                     "max_abs_relative": float(relative.max())}

    identifiable = bool(changed > 0)
    note = ("바뀐 간선이 있다 - 구조 대조로 쓸 수 있다"
            if identifiable else
            "바뀐 간선이 **0개**다 - 반구 제약 아래 이 그래프는 거의 항등이고 "
            "**식별 불가**다. '기여 없음'으로 읽지 말고 이 사실을 보고한다 (D218)")
    report = HemiShuffleReport(
        seed=int(seed), n_edges=int(len(out)), n_in_scope=int(in_scope.sum()),
        classes=classes, n_swaps_attempted=int(attempts),
        n_swaps_applied=int(applied), edges_changed=changed,
        edges_changed_fraction=changed / max(int(in_scope.sum()), 1),
        max_possible_rewirings=upper,
        identifiable=identifiable, identifiability_note=note,
        degree_preserved=(_degree(out, "pre_id") == _degree(work, "pre_id")
                          and _degree(out, "post_id") == _degree(work, "post_id")),
        ipsilateral_fraction_before=_ipsilateral_fraction(work),
        ipsilateral_fraction_after=_ipsilateral_fraction(out),
        weights_permuted=False,
        pre_out_sum_preserved=pre_ok,
        post_in_sum_preserved=post_ok,
        post_in_sum_deviation=deviation,
        scope_pre_types=scope,
    )
    return out, report


def check_reaches_output(
    edges: pd.DataFrame,
    source_ids: Iterable[str],
    output_ids: Iterable[str],
) -> dict[str, Any]:
    """입력 세포에서 출력 세포까지 신호 경로가 남아 있는지 (단순 도달성)."""
    outputs = {str(o) for o in output_ids}
    adjacency: dict[str, set[str]] = {}
    for a, b in zip(edges["pre_id"].astype(str), edges["post_id"].astype(str)):
        adjacency.setdefault(a, set()).add(b)

    reaching = []
    for source in {str(s) for s in source_ids}:
        seen, stack = set(), [source]
        found = False
        while stack:
            node = stack.pop()
            if node in outputs and node != source:
                found = True
                break
            for nxt in adjacency.get(node, ()):  # noqa: B007
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if found:
            reaching.append(source)
    return {"n_sources": len({str(s) for s in source_ids}),
            "n_reaching": len(reaching),
            "reaches_output": bool(reaching)}


def shuffled_graphs(
    neurons: pd.DataFrame,
    edges: pd.DataFrame,
    seeds: Sequence[int],
    *,
    output_cell_type: str = "DNp01",
    output_ids: Iterable[str] | None = None,
    **kwargs,
) -> list[tuple[pd.DataFrame, ShuffleReport]]:
    """여러 시드의 구조 대조 그래프와 그 보고서.

    `output_ids`를 주면 그 집합을 출력으로 본다 (DN 그래프는 출력 유형이 17개라
    세포 유형 이름 하나로는 고를 수 없다, D114). 주지 않으면 예전처럼
    `output_cell_type`으로 고른다.
    """
    if output_ids is not None:
        outputs = [str(x) for x in output_ids]
    else:
        outputs = [str(x) for x in neurons.loc[neurons["cell_type"] == output_cell_type,
                                               "neuron_id"]]
    sources = [str(x) for x in edges["pre_id"].unique()]
    result = []
    for seed in seeds:
        shuffled, report = shuffle_edges(edges, seed, **kwargs)
        reach = check_reaches_output(shuffled, sources, outputs)
        report.reaches_output = reach["reaches_output"]
        report.n_sources_reaching_output = reach["n_reaching"]
        if report.max_possible_rewirings == 0:
            report.note = "[확실] 출력 노드가 1개뿐이라 재배치가 불가능하다 - 구조 대조로 식별 불가"
        elif report.edges_changed_fraction < 0.1:
            report.note = ("[확실] 간선의 10% 미만만 바뀌었다 - 원래 그래프와 거의 같은 순열이다. "
                           "구조 대조로 식별 불가에 가깝다")
        result.append((shuffled, report))
    return result
