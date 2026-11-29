"""정책 스텝마다 이어 돌리는 회로 (폐루프 신호 경로, D160·D154 조건 4).

왜 이렇게 만드는가 `[확실]`:

- `scripts/f3_detect.py`의 `circuit_spike_series`는 **클립 전체**의 입력 스파이크를 미리
  만들어 한 번에 돌린다. 폐루프에서는 다음 프레임이 **정책의 행동에 달려 있어서** 미리
  만들 수 없다. 그래서 스파이크 생성기를 들고 **스텝마다 20 ms씩** 이어 돌린다.
- 환경 32개를 각각의 망으로 만들면 브라이언2 망이 32개가 되고 `run()` 호출도 32배다.
  대신 **같은 회로를 환경 수만큼 복제해 한 망에** 넣는다 - 연결은 환경 안에서만 생기므로
  (복제 간 간선 없음) 서로 독립이고, `run()` 한 번으로 32환경이 같이 간다.
- 출력 뉴런 복제본을 **앞에 모아** 두어 `SpikeMonitor`가 출력만 기록한다(입력 세포까지
  기록하면 에피소드마다 수백만 스파이크가 쌓인다).

창 발화 수는 `scripts/f3_detect.py: window_signal`과 **같은 뜻**이다(최근 `window_ms`
안의 발화 수). 그래서 대리 신호·오프라인 측정과 같은 축에서 비교된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from brian2 import (
    Network,
    NeuronGroup,
    SpikeGeneratorGroup,
    SpikeMonitor,
    Synapses,
    defaultclock,
    mV,
    ms,
    seed as brian_seed,
)

from src.circuit import params as cp
from src.circuit.adapted import (
    ADAPTED_EQS,
    ADAPTED_RESET,
    ADAPTED_THRESHOLD,
    DT_DEFAULT,
    edge_weights,
)


def replicate_ids(template: Sequence[str], n_envs: int) -> list[str]:
    """`nid@env` 꼴로 복제한다. 순서는 **세포별로 환경이 붙어** 있다."""
    return [f"{nid}@{env}" for nid in template for env in range(int(n_envs))]


def replicate_edges(edges: pd.DataFrame, n_envs: int) -> pd.DataFrame:
    """간선을 환경마다 복제한다. **환경을 넘는 간선은 만들지 않는다**."""
    if not len(edges):
        return edges.copy()
    parts = []
    for env in range(int(n_envs)):
        part = edges.copy()
        part["pre_id"] = [f"{x}@{env}" for x in edges["pre_id"].astype(str)]
        part["post_id"] = [f"{x}@{env}" for x in edges["post_id"].astype(str)]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


@dataclass
class OnlineCircuit:
    """환경 `n_envs`개를 복제해 들고, 스텝마다 창 발화 수를 돌려준다."""

    n_envs: int
    output_ids: list[str]
    input_ids: list[str]
    step_ms: float
    window_ms: float
    network: Network
    neurons: NeuronGroup
    generator: SpikeGeneratorGroup
    spikes: SpikeMonitor
    params: dict
    dt: Any
    build_report: dict = field(default_factory=dict)
    time_ms: float = 0.0
    _read: int = 0
    _ring: list = field(default_factory=list)
    _rngs: list = field(default_factory=list)

    # -------------------------------------------------------------- #
    @property
    def window_steps(self) -> int:
        return max(1, int(round(self.window_ms / self.step_ms)))

    def counts_in_window(self) -> np.ndarray:
        """(n_envs, n_outputs) 최근 창 안의 발화 수."""
        if not self._ring:
            return np.zeros((self.n_envs, len(self.output_ids)))
        return np.sum(np.stack(self._ring[-self.window_steps:]), axis=0)

    def reset_envs(self, env_ids: Sequence[int], *, episode: int = 0) -> None:
        """그 환경들의 막전위·시냅스 전압과 창 기록을 비운다 (에피소드 경계)."""
        if len(self.output_ids) == 0:
            return
        for env in env_ids:
            idx = self._env_slice(int(env))
            self.neurons.v[idx] = self.params["v_0"]
            self.neurons.g[idx] = 0 * mV
            self._rngs[int(env)] = np.random.default_rng(
                abs(hash((self.build_report.get("rng_seed", 0), int(env), int(episode))))
                % (2 ** 63))
        for frame in self._ring:
            for env in env_ids:
                frame[int(env), :] = 0.0

    def _env_slice(self, env: int) -> np.ndarray:
        """그 환경에 속한 모든 뉴런의 색인 (세포별로 환경이 붙어 있다)."""
        total = len(self.output_ids) + len(self.input_ids)
        return np.arange(env, total * self.n_envs, self.n_envs)

    # -------------------------------------------------------------- #
    def step(self, rates_hz=None, *, spikes_ms=None) -> np.ndarray:
        """한 스텝(= `step_ms`) 이어 돌리고 창 발화 수를 돌려준다.

        `rates_hz`: (n_envs, n_inputs) 입력률. 스텝 동안의 Poisson 표본을 뽑는다
        (`input_mapping.rates_to_spike_trains`와 같은 규칙: 구간마다 Poisson 개수,
        구간 안 시각은 균일).
        `spikes_ms`: 시험용 - (env, 입력 색인, 스텝 안 시각 ms) 목록을 직접 준다.
        """
        start = self.time_ms
        indices, times = [], []
        n_in = len(self.input_ids)
        if spikes_ms is not None:
            for env, cell, offset in spikes_ms:
                indices.append(int(cell) * self.n_envs + int(env))
                times.append(start + float(offset))
        elif rates_hz is not None:
            rates = np.asarray(rates_hz, dtype=float)
            if rates.shape != (self.n_envs, n_in):
                raise ValueError(f"입력률 모양이 {rates.shape}, 기대 "
                                 f"{(self.n_envs, n_in)}")
            seconds = self.step_ms / 1000.0
            for env in range(self.n_envs):
                rng = self._rngs[env]
                row = rates[env]
                positive = np.nonzero(row > 0)[0]
                if not len(positive):
                    continue
                counts = rng.poisson(row[positive] * seconds)
                for cell, count in zip(positive, counts):
                    if not count:
                        continue
                    offsets = np.sort(rng.random(int(count))) * self.step_ms
                    for offset in offsets:
                        indices.append(int(cell) * self.n_envs + int(env))
                        times.append(start + float(offset))
        # 같은 (세포, 스텝 격자) 쌍은 하나만 남긴다 - 브라이언2가 거부한다
        # (`SpikeTrainDrive`와 같은 처리, 버린 개수를 센다)
        dropped = 0
        if indices:
            step_grid = float(self.dt / ms)
            order = np.argsort(np.asarray(times), kind="stable")
            idx_arr = np.asarray(indices)[order]
            t_arr = np.round(np.asarray(times)[order] / step_grid) * step_grid
            keep, seen = [], set()
            for k, (i, t) in enumerate(zip(idx_arr, t_arr)):
                key = (int(i), int(round(t / step_grid)))
                if key in seen:
                    dropped += 1
                    continue
                seen.add(key)
                keep.append(k)
            idx_arr, t_arr = idx_arr[keep], t_arr[keep]
            self.generator.set_spikes(idx_arr, t_arr * ms)
        else:
            self.generator.set_spikes([], [] * ms)
        self.build_report["n_dropped_coincident"] = (
            int(self.build_report.get("n_dropped_coincident", 0)) + dropped)
        self.network.run(self.step_ms * ms)
        self.time_ms = start + self.step_ms
        # 새로 쌓인 스파이크만 읽는다 (감시자 배열은 뒤로만 자란다)
        all_i = np.asarray(self.spikes.i)
        new = all_i[self._read:]
        self._read = len(all_i)
        frame = np.zeros((self.n_envs, len(self.output_ids)))
        if len(new):
            counts = np.bincount(new, minlength=len(self.output_ids) * self.n_envs)
            frame = counts[:len(self.output_ids) * self.n_envs].reshape(
                len(self.output_ids), self.n_envs).T.astype(float)
        self._ring.append(frame)
        if len(self._ring) > self.window_steps:
            self._ring = self._ring[-self.window_steps:]
        return self.counts_in_window()


def build_online(neurons: pd.DataFrame, edges: pd.DataFrame, n_envs: int, *,
                 params: Mapping[str, Any] | None = None, dt=DT_DEFAULT,
                 step_ms: float = 20.0, window_ms: float = 80.0,
                 rng_seed: int = 0, output_role: str = "output",
                 monitor_ids: Sequence[str] | None = None,
                 driven_ids: Sequence[str] | None = None,
                 unknown_sign: str = "zero") -> OnlineCircuit:
    """복제 회로를 세운다. 기록할 뉴런 복제본이 **앞쪽에 모여** 있다.

    `monitor_ids`를 주면 그 세포만 기록한다(⑥ GF 단독처럼 **같은 망에 다른 판독**).
    `driven_ids`를 주면 그 세포만 외부 입력을 받는다 - 기본값(기록하지 않는 나머지
    전부)으로 두면 판독에서 뺀 출력 세포까지 입력 세포로 취급되어 **불응기가 0으로
    바뀐다**(회로가 달라진다). 두 집합을 따로 받는 이유가 그것이다.
    """
    p = dict(params if params is not None else cp.upstream_params())
    defaultclock.dt = dt
    brian_seed(int(rng_seed))

    all_ids = [str(x) for x in neurons["neuron_id"]]
    outputs = (list(dict.fromkeys(str(x) for x in monitor_ids)) if monitor_ids is not None
               else [str(x) for x in neurons.loc[neurons["role"] == output_role,
                                                 "neuron_id"]])
    unknown = sorted(set(outputs) - set(all_ids))
    if unknown:
        raise ValueError(f"monitor_ids에 그래프 밖 뉴런이 있다: {unknown[:5]}")
    others = [nid for nid in all_ids if nid not in set(outputs)]
    template = outputs + others
    ids = replicate_ids(template, n_envs)
    index_of = {nid: i for i, nid in enumerate(ids)}

    group = NeuronGroup(N=len(ids), model=ADAPTED_EQS, method="linear",
                        threshold=ADAPTED_THRESHOLD, reset=ADAPTED_RESET,
                        refractory="rfc", name="online_neurons", namespace=p)
    group.v = p["v_0"]
    group.g = 0 * mV
    group.rfc = p["t_rfc"]
    group.clamped = False

    synapses = Synapses(group, group, "w : volt", on_pre="g += w", delay=p["t_dly"],
                        name="online_synapses", namespace=p)
    repeated = replicate_edges(edges, n_envs)
    if len(repeated):
        synapses.connect(i=[index_of[str(x)] for x in repeated["pre_id"]],
                         j=[index_of[str(x)] for x in repeated["post_id"]])
        weights, weight_report = edge_weights(repeated, p, unknown_sign=unknown_sign)
        synapses.w = weights
    else:
        synapses.active = False
        weight_report = {"n_edges": 0}

    # 입력 세포마다 생성기 한 줄, 환경 순서로 붙인다
    driven = (list(dict.fromkeys(str(x) for x in driven_ids)) if driven_ids is not None
              else others)
    unknown = sorted(set(driven) - set(all_ids))
    if unknown:
        raise ValueError(f"driven_ids에 그래프 밖 뉴런이 있다: {unknown[:5]}")
    generator = SpikeGeneratorGroup(max(1, len(driven) * n_envs), [], [] * ms,
                                    name="online_drive")
    link = Synapses(generator, group, "w_ext : volt", on_pre="v_post += w_ext",
                    name="online_drive_syn")
    if driven:
        targets = [index_of[f"{nid}@{env}"] for nid in driven for env in range(n_envs)]
        link.connect(i=list(range(len(targets))), j=targets)
        link.w_ext = p["w_syn"] * p["f_poi"]
        for idx in targets:                      # upstream model.py:poi와 같은 처리
            group.rfc[idx] = 0 * ms
    else:
        link.active = False

    # 출력 복제본만 기록한다 (앞쪽 연속 구간)
    n_out = len(outputs) * n_envs
    monitor = SpikeMonitor(group[:n_out] if n_out else group, name="online_spikes")
    network = Network(group, synapses, generator, link, monitor)
    circuit = OnlineCircuit(
        n_envs=int(n_envs), output_ids=outputs, input_ids=driven,
        step_ms=float(step_ms), window_ms=float(window_ms), network=network,
        neurons=group, generator=generator, spikes=monitor, params=p, dt=dt,
        build_report={"n_neurons": len(ids), "n_edges": int(len(repeated)),
                      "n_envs": int(n_envs), "weights": weight_report,
                      "rng_seed": int(rng_seed), "dt_ms": float(dt / ms),
                      "step_ms": float(step_ms), "window_ms": float(window_ms),
                      "n_dropped_coincident": 0})
    circuit._rngs = [np.random.default_rng(abs(hash((rng_seed, env, 0))) % (2 ** 63))
                     for env in range(int(n_envs))]
    return circuit
