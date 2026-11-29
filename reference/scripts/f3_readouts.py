"""판독 이름 → (그래프 · 읽을 세포 · 차원 줄이기). **한 곳에서만** 정한다 (D200).

왜 한 곳인가 `[확실]`: "GF가 특별한가"를 재려면 다른 하강 뉴런 유형의 판독이 ⑥과
**같은 절차**를 따라야 한다. 절차가 갈라지지 않게 하는 가장 확실한 방법은 **같은
함수**를 쓰는 것이다. 그래서 이 모듈은 **이름을 세포 목록으로 바꾸는 일만** 하고,
특징 만들기·해독기 적합·경보 보정은 기존 함수(`f3_fit_alarm`·`f3_fit_decoder`·
`f3_alarm_timing`)가 그대로 한다.

이름 규약:

- `circuit_pattern`       : 손대지 않은 회로의 DN 전부, **세포별** (비교 ②)
- `circuit_gf`            : 같은 회로의 DNp01 **2세포** (비교 ⑥)
- `circuit_shuffled`      : **섞은** 회로의 DN 전부, 세포별 (비교 ③)
- `circuit_dn_<유형>`     : 같은 회로의 그 유형 **2세포** (Q1 특이성)
- `circuit_shuffled_gf`   : 섞은 회로의 **DNp01 자리** 2세포 (Q2, ③과 같은 실현)
- `circuit_shuffled_gf_s<시드>` : 같은 판독의 **다른 섞기 실현** (Q2, D201)
- `circuit_pattern_hemi2` : 같은 회로의 DN 전부를 **좌·우 반구 합 2차원**으로 (Q3 차원)
- `circuit_pattern_hemi2_s<시드>` : 같은 2차원 판독을 **섞은** 회로에서 (Q3 배선, D204)

유형 목록과 세포 ID는 **추출 결과에서만** 온다(규칙 2). 한쪽에만 세포가 있는 유형은
판독을 만들 수 없으므로 빼지만 **사유와 함께 목록에 남긴다**(규칙 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

#: ⑥의 세포 유형 (등록된 이름이고 그래프에서 확인한다 - 여기에 ID는 쓰지 않는다)
GF_CELL_TYPE = "DNp01"
#: Q1 판독 이름의 머리
DN_PREFIX = "circuit_dn_"
#: Q2·Q3 판독 이름
SHUFFLED_GF = "circuit_shuffled_gf"
#: Q2의 **섞기 실현** 머리 - `circuit_shuffled_gf_s<시드>` (D201)
SHUFFLED_GF_PREFIX = "circuit_shuffled_gf_s"
#: (e) **반구 보존 섞기** 판독 (D218). 기존 섞기와 **이름도 그래프 열쇠도 갈린다** -
#: 열쇠가 겹치면 같은 간선 표를 쓰게 되어 기존 ③을 한 번 더 재는 셈이 된다.
HEMI_GF_PREFIX = "circuit_hemi_gf_s"
#: (f) **가중치 보존 전역 섞기** 판독 (D388). 전역 섞기와 **같은 교환**이지만
#: `permute_weights=False`로 돌려 **가중치가 자기 간선을 따라** 움직인다 - 그래서
#: 좌우 분리만 깨지고 가중치 배치는 그대로다(D387의 두 축을 가른다). 이름도 그래프
#: 열쇠도 기존 섞기와 **갈린다** - 겹치면 같은 간선 표를 써서 기존 ②를 다시 재게 된다.
KEEPW_GF_PREFIX = "circuit_keepw_gf_s"
#: (g) **GF 입력량 보존 좌우 교차 섞기** 판독 (P0-4 · D396). GF로 들어가는 간선
#: 가운데 **가중치가 같은** 좌·우 쌍의 뒤 끝을 맞바꾼다 - GF 세포마다의 입력 합과
#: 차수가 **정확히** 보존되고 좌우 대응만 깨진다. 기존 세 섞기는 모두 GF 입력합을
#: 14~22 % 늘리므로(2026-11-16 감사) 그 교란을 뺀 대조다. 이름도 그래프 열쇠도
#: 다른 섞기와 **갈린다**.
GFIO_GF_PREFIX = "circuit_gfio_gf_s"
HEMI_HEMI2_PREFIX = "circuit_hemi_hemi2_s"
#: 구조 대조의 **등록된 섞기 시드** (출처: `src/eval/compare.SHUFFLE_SEEDS`,
#: "구조 대조 최소 5그래프"). 여기 베끼지 않고 **시험으로 묶는다**(규칙 2).
SHUFFLE_SEEDS = (1, 2, 3, 4, 5)
PATTERN_HEMI2 = "circuit_pattern_hemi2"
#: Q3 판독의 **섞기 실현** 머리 - `circuit_pattern_hemi2_s<시드>` (D204).
#: Q2와 **같은 시드 묶음**(`SHUFFLE_SEEDS`)을 쓴다 - 같은 간선 표를 다시 돌리지
#: 않도록 `graph_key`가 Q2의 실현과 묶어 준다.
PATTERN_HEMI2_PREFIX = "circuit_pattern_hemi2_s"
#: 등록된 세 회로 판독 (이 모듈이 **지금과 똑같이** 풀어 줘야 하는 이름)
REGISTERED = {
    "circuit_pattern": ("intact", None, "per_cell", "② DN 패턴 (세포별)"),
    "circuit_gf": ("intact", GF_CELL_TYPE, "per_cell", "⑥ GF 단독 (DNp01 2세포)"),
    "circuit_shuffled": ("shuffled", None, "per_cell", "③ 섞은 회로 (세포별)"),
}


@dataclass(frozen=True)
class Readout:
    """한 판독: 어느 그래프에서 · 어느 세포를 · 어떻게 줄여 읽는가."""

    name: str
    graph: str                       # "intact" | "shuffled"
    ids: list[str]
    reduce: str                      # "per_cell" | "hemisphere"
    label: str
    question: str                    # "등록" | "Q1" | "Q2" | "Q3"
    cell_type: str | None = None
    sides: Mapping[str, str] = field(default_factory=dict)
    #: 섞을 때 쓸 시드. `None`이면 **설정의 `pilot.seed`** (③과 같은 실현)
    shuffle_seed: int | None = None

    @property
    def n_features(self) -> int:
        return 2 if self.reduce == "hemisphere" else len(self.ids)

    @property
    def graph_key(self) -> str:
        """같은 간선 표를 쓰는 판독끼리 묶는 열쇠 (회로를 그 수만큼만 돌린다)."""
        if self.graph == "hemi_shuffled":
            #: (e) 반구 보존 섞기는 **따로** 만든다 (D218)
            return f"hemi:{self.shuffle_seed}"
        if self.graph == "shuffled_keepw":
            #: (f) 가중치 보존 전역 섞기도 **따로** 만든다 (D388)
            return f"keepw:{self.shuffle_seed}"
        if self.graph == "shuffled_gfio":
            #: (g) 입력량 보존 좌우 교차 섞기도 **따로** 만든다 (D396)
            return f"gfio:{self.shuffle_seed}"
        if self.graph != "shuffled":
            return "intact"
        return ("shuffled" if self.shuffle_seed is None
                else f"shuffled:{self.shuffle_seed}")

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "graph": self.graph,
                "graph_key": self.graph_key, "shuffle_seed": self.shuffle_seed,
                "reduce": self.reduce,
                "label": self.label, "question": self.question,
                "cell_type": self.cell_type, "n_cells": len(self.ids),
                "n_features": self.n_features, "neuron_ids": list(self.ids),
                "sides": [self.sides.get(i) for i in self.ids]}


def output_rows(neurons) -> list[dict[str, str]]:
    """출력 뉴런(DN) 줄, **그래프 순서 그대로**. 순서가 특징 순서다."""
    frame = neurons.loc[neurons["role"] == "output", ["neuron_id", "cell_type", "side"]]
    return [{"neuron_id": str(r["neuron_id"]), "cell_type": str(r["cell_type"]),
             "side": str(r["side"])} for r in frame.to_dict("records")]


def paired_dn_types(neurons) -> dict[str, list[dict[str, Any]]]:
    """좌·우 쌍이 있는 유형 목록과, 빠진 유형 + **사유**.

    "쌍이 있다"는 **양쪽에 세포가 하나 이상** 있다는 뜻이다. 세포 수가 2가 아닌
    유형은 빼지 않고 그 수를 적는다 - 걸러야 할 일이 생기면 보고에서 가른다.
    """
    rows = output_rows(neurons)
    by_type: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_type.setdefault(row["cell_type"], []).append(row)
    included, excluded = [], []
    for cell_type in sorted(by_type):
        group = by_type[cell_type]
        sides: dict[str, int] = {}
        for row in group:
            sides[row["side"]] = sides.get(row["side"], 0) + 1
        entry = {"cell_type": cell_type, "n_cells": len(group), "sides": sides,
                 "neuron_ids": [row["neuron_id"] for row in group]}
        if sides.get("left", 0) >= 1 and sides.get("right", 0) >= 1:
            included.append(entry)
        else:
            present = ", ".join(f"{k} {v}" for k, v in sorted(sides.items()))
            excluded.append({**entry, "reason":
                             f"좌·우 쌍이 아니다 (있는 쪽: {present}) - 쪽 판독을 "
                             f"⑥과 같은 꼴로 만들 수 없다"})
    return {"included": included, "excluded": excluded}


def _ids_of_type(neurons, cell_type: str) -> list[str]:
    return [row["neuron_id"] for row in output_rows(neurons)
            if row["cell_type"] == cell_type]


def spec(name: str, neurons) -> Readout:
    """이름을 판독으로 푼다. 모르는 이름은 **추측하지 않고 멈춘다**(규칙 2)."""
    rows = output_rows(neurons)
    all_ids = [row["neuron_id"] for row in rows]
    sides = {row["neuron_id"]: row["side"] for row in rows}
    if name in REGISTERED:
        graph, cell_type, reduce, label = REGISTERED[name]
        ids = all_ids if cell_type is None else _ids_of_type(neurons, cell_type)
        if not ids:
            raise SystemExit(f"{name}: 그래프에 읽을 세포가 없다 ({cell_type})")
        return Readout(name, graph, ids, reduce, label, "등록", cell_type, sides)
    if name == SHUFFLED_GF:
        ids = _ids_of_type(neurons, GF_CELL_TYPE)
        if not ids:
            raise SystemExit(f"{name}: 그래프에 {GF_CELL_TYPE}이 없다")
        return Readout(name, "shuffled", ids, "per_cell",
                       f"Q2 섞은 회로의 {GF_CELL_TYPE} 자리 {len(ids)}세포",
                       "Q2", GF_CELL_TYPE, sides)
    if name.startswith(SHUFFLED_GF_PREFIX):
        tail = name[len(SHUFFLED_GF_PREFIX):]
        if not tail.isdigit() or int(tail) not in SHUFFLE_SEEDS:
            raise SystemExit(f"{name}: 등록된 섞기 시드가 아니다 "
                             f"(후보: {sorted(SHUFFLE_SEEDS)})")
        ids = _ids_of_type(neurons, GF_CELL_TYPE)
        if not ids:
            raise SystemExit(f"{name}: 그래프에 {GF_CELL_TYPE}이 없다")
        return Readout(name, "shuffled", ids, "per_cell",
                       f"Q2 섞은 회로(시드 {tail})의 {GF_CELL_TYPE} 자리 "
                       f"{len(ids)}세포", "Q2", GF_CELL_TYPE, sides,
                       shuffle_seed=int(tail))
    if name.startswith(KEEPW_GF_PREFIX):
        # (f) GF 자리를 **가중치 보존 전역 섞기**에서 읽는다 (D388). 질문은 Q5 -
        # Q2(가중치를 순열하는 기존 섞기)와 **다른 귀무 모형**이므로 1단계의 분모를
        # 건드리지 않는다.
        tail = name[len(KEEPW_GF_PREFIX):]
        if not tail.isdigit() or int(tail) not in SHUFFLE_SEEDS:
            raise SystemExit(f"{name}: 등록된 섞기 시드가 아니다 "
                             f"(후보: {sorted(SHUFFLE_SEEDS)})")
        ids = _ids_of_type(neurons, GF_CELL_TYPE)
        if not ids:
            raise SystemExit(f"{name}: 그래프에 {GF_CELL_TYPE}이 없다")
        return Readout(name, "shuffled_keepw", ids, "per_cell",
                       f"Q5 가중치 보존 전역 섞기(시드 {tail})의 {GF_CELL_TYPE} 자리 "
                       f"{len(ids)}세포", "Q5", GF_CELL_TYPE, sides,
                       shuffle_seed=int(tail))
    if name.startswith(GFIO_GF_PREFIX):
        # (g) GF 자리를 **입력량 보존 좌우 교차 섞기**에서 읽는다 (D396). 질문은 Q6 -
        # "좌우 분리의 손실이 GF 입력량 증가로 설명되는가"다. 다른 섞기와 **다른
        # 귀무 모형**이므로 앞선 비교의 분모를 건드리지 않는다.
        tail = name[len(GFIO_GF_PREFIX):]
        if not tail.isdigit() or int(tail) not in SHUFFLE_SEEDS:
            raise SystemExit(f"{name}: 등록된 섞기 시드가 아니다 "
                             f"(후보: {sorted(SHUFFLE_SEEDS)})")
        ids = _ids_of_type(neurons, GF_CELL_TYPE)
        if not ids:
            raise SystemExit(f"{name}: 그래프에 {GF_CELL_TYPE}이 없다")
        return Readout(name, "shuffled_gfio", ids, "per_cell",
                       f"Q6 입력량 보존 좌우 교차 섞기(시드 {tail})의 "
                       f"{GF_CELL_TYPE} 자리 {len(ids)}세포", "Q6", GF_CELL_TYPE,
                       sides, shuffle_seed=int(tail))
    if name == PATTERN_HEMI2:
        if not all_ids:
            raise SystemExit(f"{name}: 그래프에 출력 뉴런이 없다")
        return Readout(name, "intact", all_ids, "hemisphere",
                       f"Q3 DN {len(all_ids)}세포를 좌·우 반구 합 2차원으로",
                       "Q3", None, sides)
    if name.startswith(PATTERN_HEMI2_PREFIX):
        # Q3 판독의 **배선 대조** (D204): 같은 2차원 판독을 섞은 회로에서 읽는다.
        # 세포 집합은 섞어도 그대로이므로 반구 합은 그대로 정의된다 `[확실]`.
        tail = name[len(PATTERN_HEMI2_PREFIX):]
        if not tail.isdigit() or int(tail) not in SHUFFLE_SEEDS:
            raise SystemExit(f"{name}: 등록된 섞기 시드가 아니다 "
                             f"(후보: {sorted(SHUFFLE_SEEDS)})")
        if not all_ids:
            raise SystemExit(f"{name}: 그래프에 출력 뉴런이 없다")
        return Readout(name, "shuffled", all_ids, "hemisphere",
                       f"Q3 섞은 회로(시드 {tail})의 DN {len(all_ids)}세포를 "
                       f"좌·우 반구 합 2차원으로", "Q3", None, sides,
                       shuffle_seed=int(tail))
    if name.startswith(HEMI_GF_PREFIX):
        # (e) GF 자리를 **반구 보존 섞기**에서 읽는다 (D218). 질문은 Q4 - Q2(기존
        # 섞기)와 **다른 귀무 모형**이므로 1단계의 분모를 건드리지 않는다.
        tail = name[len(HEMI_GF_PREFIX):]
        if not tail.isdigit() or int(tail) not in SHUFFLE_SEEDS:
            raise SystemExit(f"{name}: 등록된 섞기 시드가 아니다 "
                             f"(후보: {sorted(SHUFFLE_SEEDS)})")
        ids = _ids_of_type(neurons, GF_CELL_TYPE)
        if not ids:
            raise SystemExit(f"{name}: 그래프에 {GF_CELL_TYPE}이 없다")
        return Readout(name, "hemi_shuffled", ids, "per_cell",
                       f"Q4 반구 보존 섞기(시드 {tail})의 {GF_CELL_TYPE} 자리 "
                       f"{len(ids)}세포", "Q4", GF_CELL_TYPE, sides,
                       shuffle_seed=int(tail))
    if name.startswith(HEMI_HEMI2_PREFIX):
        # (e)의 **주 시험** (D231): 반구별 총 입력이 정확히 보존되므로 이 판독에서는
        # 입력 양이 고정된 채 배선만 흩어진다.
        tail = name[len(HEMI_HEMI2_PREFIX):]
        if not tail.isdigit() or int(tail) not in SHUFFLE_SEEDS:
            raise SystemExit(f"{name}: 등록된 섞기 시드가 아니다 "
                             f"(후보: {sorted(SHUFFLE_SEEDS)})")
        if not all_ids:
            raise SystemExit(f"{name}: 그래프에 출력 뉴런이 없다")
        return Readout(name, "hemi_shuffled", all_ids, "hemisphere",
                       f"Q4 반구 보존 섞기(시드 {tail})의 DN {len(all_ids)}세포를 "
                       f"좌·우 반구 합 2차원으로", "Q4", None, sides,
                       shuffle_seed=int(tail))
    if name.startswith(DN_PREFIX):
        cell_type = name[len(DN_PREFIX):]
        paired = {row["cell_type"] for row in paired_dn_types(neurons)["included"]}
        if cell_type not in paired:
            raise SystemExit(f"{name}: 좌·우 쌍이 있는 유형이 아니다 (후보: "
                             f"{sorted(paired)})")
        ids = _ids_of_type(neurons, cell_type)
        return Readout(name, "intact", ids, "per_cell",
                       f"Q1 {cell_type} {len(ids)}세포", "Q1", cell_type, sides)
    raise SystemExit(f"모르는 판독 이름: {name}")


def specificity_names(neurons) -> list[str]:
    """D200 1단계가 돌릴 **새 판독** 이름 (Q1 전부 → Q2 → Q3)."""
    names = [DN_PREFIX + row["cell_type"]
             for row in paired_dn_types(neurons)["included"]]
    shuffles = [SHUFFLED_GF] + [f"{SHUFFLED_GF_PREFIX}{s}" for s in SHUFFLE_SEEDS]
    return names + shuffles + [PATTERN_HEMI2]


def gf_shuffle_readouts() -> list[str]:
    """Q2 **GF 자리 섞기** 판독 이름 (실현 6개 - 등록된 섞기 시드, D201)."""
    return [SHUFFLED_GF] + [f"{SHUFFLED_GF_PREFIX}{s}" for s in SHUFFLE_SEEDS]


def hemi_preserving_names() -> list[str]:
    """(e) **반구 보존 섞기** 판독 10개 (D218): GF 5 + Q3 hemi2 5.

    `specificity_names`·`hemi2_shuffle_names`와 **따로 둔다** `[확실]`: 그 목록들은
    끝난 배치의 등록 명단이고, 거기에 이름을 더하면 (가)(나)의 분모가 바뀐다.
    """
    return ([f"{HEMI_GF_PREFIX}{s}" for s in SHUFFLE_SEEDS]
            + [f"{HEMI_HEMI2_PREFIX}{s}" for s in SHUFFLE_SEEDS])


def hemi2_shuffle_names() -> list[str]:
    """D204가 돌릴 **Q3 배선 대조** 판독 이름 (섞기 실현 5개).

    `specificity_names`(D200·D201의 1단계 목록)와 **따로 둔다** `[확실]`: 그 목록은
    이미 돈 19회의 등록 목록이고, 거기에 이름을 더하면 끝난 배치의 등록이 바뀐다.
    """
    return [f"{PATTERN_HEMI2_PREFIX}{s}" for s in SHUFFLE_SEEDS]


def reduce_counts(counts, readout: Readout):
    """창 발화 수를 그 판독의 특징으로 줄인다.

    `per_cell`은 그대로 두고, `hemisphere`는 **좌 합 · 우 합** 두 열로 줄인다
    (`f3_detect.hemisphere_counts`와 같은 양이고 순서도 같다).
    """
    import numpy as np

    array = np.asarray(counts, dtype=float)
    if readout.reduce == "per_cell":
        return array
    if array.shape[-1] != len(readout.ids):
        raise SystemExit(f"{readout.name}: 열 수가 세포 수와 다르다 "
                         f"({array.shape[-1]} 대 {len(readout.ids)})")
    left = [i for i, nid in enumerate(readout.ids)
            if readout.sides.get(nid) == "left"]
    right = [i for i, nid in enumerate(readout.ids)
             if readout.sides.get(nid) == "right"]
    return np.stack([array[..., left].sum(axis=-1),
                     array[..., right].sum(axis=-1)], axis=-1)


def frame_features(spikes_ms, readout: Readout, n_frames: int, fps: float,
                   window_ms: float) -> list[list[float]]:
    """프레임마다의 경보 해독기 입력 (기존 함수를 그대로 쓴다)."""
    from scripts.f3_detect import hemisphere_counts
    from scripts.f3_fit_alarm import per_frame_features

    if readout.reduce == "hemisphere":
        return [[left, right] for left, right in
                hemisphere_counts(spikes_ms, dict(readout.sides), n_frames, fps,
                                  window_ms)]
    return per_frame_features(spikes_ms, readout.ids, n_frames, fps, window_ms)


def direction_features(spikes_ms, readout: Readout, n_frames: int, fps: float,
                       window_ms: float, until_frame: int | None = None) -> list[float]:
    """방향 해독기 입력: 특징마다 **창 발화 수의 최댓값** 하나 (D117·D167)."""
    import numpy as np

    from scripts.f3_detect import per_cell_window_max

    if readout.reduce == "hemisphere":
        rows = frame_features(spikes_ms, readout, n_frames, fps, window_ms)
        last = int(n_frames - 1 if until_frame is None
                   else min(int(until_frame), n_frames - 1))
        return [float(v) for v in np.max(np.asarray(rows[:last + 1], dtype=float),
                                         axis=0)]
    return per_cell_window_max(spikes_ms, readout.ids, n_frames, fps, window_ms,
                               until_frame=until_frame)
