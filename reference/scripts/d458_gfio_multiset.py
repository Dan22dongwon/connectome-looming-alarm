"""D458: are the five gfio realisations distributionally identical at the GF inputs?"""
import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import pandas as pd, numpy as np
from src.connectome import shuffle as shuf, shuffle_gfio as sgf
import f3_closed_loop as fcl
E = pd.read_parquet('data/derived/v0.3.0/edges.parquet'); N = pd.read_parquet('data/derived/v0.3.0/neurons.parquet')
side = dict(zip(N.neuron_id.astype(str), N.side.astype(str))); ctype = dict(zip(N.neuron_id.astype(str), N.cell_type.astype(str)))
gf = [str(x) for x in N.loc[N.cell_type == 'DNp01', 'neuron_id']]
def signature(edges):
    e = edges.astype({'pre_id': str, 'post_id': str}); e = e[e.post_id.isin(gf)]
    # per presyn cell: (type, side, weight to GF_L, weight to GF_R) -> multiset = exact sufficient statistic
    gl = [g for g in gf if side[g] == 'left'][0]; gr = [g for g in gf if side[g] == 'right'][0]
    rows = []
    for p, sub in e.groupby('pre_id'):
        wl = int(sub.loc[sub.post_id == gl, 'synapse_count'].sum()); wr = int(sub.loc[sub.post_id == gr, 'synapse_count'].sum())
        rows.append((ctype[p], side[p], wl, wr))
    return tuple(sorted(rows))
fam = {
 'gfio': lambda s: sgf.swap_gf_inputs_across_hemisphere(E, gf, s)[0],
 'hemi': lambda s: shuf.shuffle_edges_within_hemisphere(E, seed=s, scope_pre_types=fcl.HEMI_SCOPE)[0],
 'keepw': lambda s: shuf.shuffle_edges(E, seed=s, permute_weights=False)[0],
 'global': lambda s: shuf.shuffle_edges(E, seed=s)[0],
}
intact = signature(E)
for name, f in fam.items():
    sigs = [signature(f(s)) for s in range(1, 6)]
    distinct = len(set(sigs))
    print(f"{name:7s} distinct GF-input signatures among 5 seeds: {distinct}; equal to intact: {[s == intact for s in sigs]}")
# also: does the gfio edge set differ between seeds at all?
sets = [set(map(tuple, sgf.swap_gf_inputs_across_hemisphere(E, gf, s)[0][['pre_id','post_id']].astype(str).values)) for s in range(1,6)]
print('gfio edge-set differences vs s1:', [len(sets[0] ^ x)//2 for x in sets])
