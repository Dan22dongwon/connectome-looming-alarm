"""D458 CPU unit test: does GF output depend on WHICH presyn cell carries which edge,
or only on per-(GF, type, side) weight multisets / sums?  No robot, no GPU.

Graphs (all use the real v0.3.0 edge table, GF-only readout):
  intact      : original
  relabel_k   : pre_id of GF-input edges permuted WITHIN each (pre type, pre side) group
                -> specific synapse wiring changes, per-group weight multiset preserved
  sumonly     : per-(GF,type,side) synapse SUM preserved but weights made uniform
                (multiset changed, sum kept)  -> tests whether sum alone is sufficient
  hemi_s1     : registered hemisphere-preserving shuffle (sum changes)
Input: constant rates by hemisphere (a ball on the left): left cells high, right cells low,
computed with the real hemisphere_gain rule. 64 parallel trials x 0.5 s.
"""
import sys, json, time
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd
from brian2 import ms, prefs
prefs.codegen.target = 'numpy'
from src.circuit.online import build_online
from src.encoder import input_mapping as im
from src.connectome import shuffle as shuf
import f3_closed_loop as fcl

E = pd.read_parquet('data/derived/v0.3.0/edges.parquet'); N = pd.read_parquet('data/derived/v0.3.0/neurons.parquet')
gf = [str(x) for x in N.loc[N.cell_type == 'DNp01', 'neuron_id']]
# GF-only readout: only edges onto GF matter (feedforward). Keep the GF sub-circuit for speed.
def gf_sub(edges):
    e = edges.astype({'pre_id': str, 'post_id': str})
    return e[e.post_id.isin(gf)].reset_index(drop=True)
side = dict(zip(N.neuron_id.astype(str), N.side.astype(str))); ctype = dict(zip(N.neuron_id.astype(str), N.cell_type.astype(str)))
def relabel(edges, seed):
    e = gf_sub(edges).copy(); rng = np.random.default_rng(seed)
    pools = {}
    for (t, s), idx in e.groupby([e.pre_id.map(ctype), e.pre_id.map(side)]).groups.items():
        pool = [p for p in N.neuron_id.astype(str) if ctype[p] == t and side[p] == s]
        # move each edge to a random distinct presyn cell of the same type & side (no duplicates per post)
        for post, sub in e.loc[idx].groupby('post_id'):
            new = rng.choice(pool, size=len(sub), replace=False)
            e.loc[sub.index, 'pre_id'] = new
    return e
def sumonly(edges):
    e = gf_sub(edges).copy()
    for _, sub in e.groupby(['post_id', e.pre_id.map(ctype), e.pre_id.map(side)]):
        tot, n = int(sub.synapse_count.sum()), len(sub)
        base = np.full(n, tot // n); base[: tot - base.sum()] += 1
        e.loc[sub.index, 'synapse_count'] = base
    return e
graphs = {'intact': gf_sub(E), 'relabel_1': relabel(E, 1), 'relabel_2': relabel(E, 2),
          'sumonly': sumonly(E),
          'concentrate': None,
          'hemi_s1': gf_sub(shuf.shuffle_edges_within_hemisphere(E, seed=1, scope_pre_types=fcl.HEMI_SCOPE)[0])}
def concentrate(edges):
    # counterexample: same per-group SUM, but each group's whole weight on ONE edge (others 1 synapse)
    e = gf_sub(edges).copy()
    for _, sub in e.groupby(['post_id', e.pre_id.map(ctype), e.pre_id.map(side)]):
        tot, n = int(sub.synapse_count.sum()), len(sub)
        w = np.ones(n, dtype=int); w[0] = tot - (n - 1)
        e.loc[sub.index, 'synapse_count'] = w
    return e
graphs['concentrate'] = concentrate(E)
inputs = [str(x) for x in N.loc[N.role != 'output', 'neuron_id']]
nodes = N[N.neuron_id.astype(str).isin(gf + inputs)].copy()
# a left ball: expansion 1.5 rad/s, centroid speed 0.5 rad/s, azimuth -0.3 rad, confidence 1
cfg = dict(im.DEFAULT_MAPPING)
az = np.array([-0.3])
def rate(t, s):
    rule = cfg['cell_types'][t]; x = {'LPLC2': XL, 'LC4': XC}[t]
    sat = x / (x + rule['half_saturation']); g = im.hemisphere_gain(s, az, cfg)[0]
    return cfg['baseline_hz'] + (cfg['max_rate_hz'] - cfg['baseline_hz']) * sat * g
R_ENVS, STEPS = 128, 25
import os; XL=float(os.environ['XL']); XC=float(os.environ['XC'])
out = {}
for name, e in graphs.items():
    t0 = time.time()
    c = build_online(nodes, e, R_ENVS, step_ms=20.0, window_ms=80.0, rng_seed=7,
                     monitor_ids=gf, driven_ids=inputs)
    rates = np.array([[rate(ctype[i], side[i]) for i in c.input_ids]] * R_ENVS)
    tot = np.zeros((R_ENVS, len(gf)))
    for _ in range(STEPS):
        c.step(rates)
        tot += c._ring[-1]
    order = [c.output_ids.index(g) for g in gf]
    res = {side[g]: tot[:, k].tolist() for g, k in zip(gf, order)}
    out[name] = res
    print(f"{name:10s} GF_left mean {np.mean(res['left']):6.2f} sd {np.std(res['left']):5.2f} | "
          f"GF_right mean {np.mean(res['right']):6.2f} sd {np.std(res['right']):5.2f}  ({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open(sys.argv[1], 'w'))
