"""D458 (resumed): structural facts + sufficient statistics for the counterexample graphs.
Read-only: parquet tables only, no circuit simulation."""
import sys, json
sys.path.insert(0, '.')
import numpy as np, pandas as pd
E = pd.read_parquet('data/derived/v0.3.0/edges.parquet')
N = pd.read_parquet('data/derived/v0.3.0/neurons.parquet')
side = dict(zip(N.neuron_id.astype(str), N.side.astype(str)))
ctype = dict(zip(N.neuron_id.astype(str), N.cell_type.astype(str)))
gf = [str(x) for x in N.loc[N.cell_type == 'DNp01', 'neuron_id']]
out = {}
out['n_neurons'] = int(len(N)); out['roles'] = N.role.value_counts().to_dict()
out['n_edges'] = int(len(E)); out['signs'] = E.sign.value_counts().to_dict()
out['cell_type_counts'] = N.cell_type.value_counts().to_dict()
out['gf_ids_side'] = {g: side[g] for g in gf}
e = E.astype({'pre_id': str, 'post_id': str})
out['edges_pre_is_output'] = int(e.pre_id.isin(N.loc[N.role=='output','neuron_id'].astype(str)).sum())
out['edges_post_is_seed'] = int(e.post_id.isin(N.loc[N.role=='seed','neuron_id'].astype(str)).sum())
g_in = e[e.post_id.isin(gf)]
out['gf_input_edges'] = int(len(g_in))
out['gf_input_synapses'] = int(g_in.synapse_count.sum())
out['duplicate_pre_post_pairs'] = int(g_in.groupby(['pre_id','post_id']).size().gt(1).sum())
out['pre_cells_to_gf'] = int(g_in.pre_id.nunique())
out['pre_cells_to_both_gf'] = int((g_in.groupby('pre_id').post_id.nunique() == 2).sum())
# unique (type, side) groups driving each GF, and n/sum/sumsq
def stat(sub):
    w = sub.synapse_count.to_numpy()
    return dict(n=int(len(w)), sum=int(w.sum()), sumsq=int((w**2).sum()),
                wmax=int(w.max()) if len(w) else 0, wmed=float(np.median(w)) if len(w) else 0.0)
def groups(edges):
    d = {}
    ee = edges.astype({'pre_id': str, 'post_id': str})
    ee = ee[ee.post_id.isin(gf)]
    for g in gf:
        for t in ['LC4','LPLC2']:
            for s in ['left','right']:
                sub = ee[(ee.post_id==g) & (ee.pre_id.map(ctype)==t) & (ee.pre_id.map(side)==s)]
                if len(sub): d[f'GF_{side[g]}|{t}_{s}'] = stat(sub)
    return d
def sumonly(edges):
    ee = edges.astype({'pre_id': str, 'post_id': str}); ee = ee[ee.post_id.isin(gf)].copy()
    for _, sub in ee.groupby(['post_id', ee.pre_id.map(ctype), ee.pre_id.map(side)]):
        tot, n = int(sub.synapse_count.sum()), len(sub)
        base = np.full(n, tot // n); base[: tot - base.sum()] += 1
        ee.loc[sub.index, 'synapse_count'] = base
    return ee
def concentrate(edges):
    ee = edges.astype({'pre_id': str, 'post_id': str}); ee = ee[ee.post_id.isin(gf)].copy()
    for _, sub in ee.groupby(['post_id', ee.pre_id.map(ctype), ee.pre_id.map(side)]):
        tot, n = int(sub.synapse_count.sum()), len(sub)
        w = np.ones(n, dtype=int); w[0] = tot - (n - 1)
        ee.loc[sub.index, 'synapse_count'] = w
    return ee
out['groups_intact'] = groups(E)
out['groups_sumonly'] = groups(sumonly(E))
out['groups_concentrate'] = groups(concentrate(E))
print(json.dumps(out, ensure_ascii=False, indent=1))
