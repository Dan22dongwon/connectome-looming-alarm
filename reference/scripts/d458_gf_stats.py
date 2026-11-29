"""D458: GF input sufficient statistics for intact and every shuffle family (CPU, read-only)."""
import sys, json
sys.path.insert(0, '.')
import numpy as np, pandas as pd
from src.connectome import shuffle as shuf
from src.connectome import shuffle_gfio as sgf
sys.path.insert(0, 'scripts')
import f3_readouts as fr
import f3_closed_loop as fcl
E = pd.read_parquet('data/derived/v0.3.0/edges.parquet')
N = pd.read_parquet('data/derived/v0.3.0/neurons.parquet')
side = dict(zip(N.neuron_id.astype(str), N.side.astype(str)))
ctype = dict(zip(N.neuron_id.astype(str), N.cell_type.astype(str)))
gf = [str(x) for x in N.loc[N.cell_type == 'DNp01', 'neuron_id']]
def stats(edges):
    e = edges.copy(); e['pre_id'] = e.pre_id.astype(str); e['post_id'] = e.post_id.astype(str)
    e = e[e.post_id.isin(gf)]
    out = {}
    for g in gf:
        sub = e[e.post_id == g]
        row = {}
        for t in ['LC4', 'LPLC2']:
            for s in ['left', 'right']:
                w = sub[(sub.pre_id.map(ctype) == t) & (sub.pre_id.map(side) == s)].synapse_count.to_numpy()
                row[f'{t}_{s}'] = dict(n=int(len(w)), sum=int(w.sum()), sumsq=int((w**2).sum()))
        row['total'] = int(sub.synapse_count.sum())
        out[f'GF_{side[g]}'] = row
    # presyn cells shared by both GFs (source of L-R noise correlation)
    pres = e.groupby('pre_id').post_id.nunique()
    out['presyn_to_both_GF'] = int((pres == 2).sum())
    return out
res = {'intact': stats(E)}
seeds = sorted(fr.SHUFFLE_SEEDS)
for s in seeds:
    res[f'global_s{s}'] = stats(shuf.shuffle_edges(E, seed=s)[0])
    res[f'keepw_s{s}'] = stats(shuf.shuffle_edges(E, seed=s, permute_weights=False)[0])
    res[f'hemi_s{s}'] = stats(shuf.shuffle_edges_within_hemisphere(E, seed=s, scope_pre_types=fcl.HEMI_SCOPE)[0])
    res[f'gfio_s{s}'] = stats(sgf.swap_gf_inputs_across_hemisphere(E, gf, s)[0])
json.dump(res, open(sys.argv[1], 'w'), indent=1)
def ipsi(r, g):
    sd = g.split('_')[1]; o = 'right' if sd == 'left' else 'left'
    ip = r[g][f'LC4_{sd}']['sum'] + r[g][f'LPLC2_{sd}']['sum']; co = r[g][f'LC4_{o}']['sum'] + r[g][f'LPLC2_{o}']['sum']
    return ip, co
print(f"{'graph':12s} | GF_L ipsi/contra (LPLC2 n,sum) | GF_R ipsi/contra | total L,R | shared")
for k, r in res.items():
    l = ipsi(r, 'GF_left'); rr = ipsi(r, 'GF_right')
    print(f"{k:12s} | {l} | {rr} | {r['GF_left']['total']},{r['GF_right']['total']} | {r['presyn_to_both_GF']}")
