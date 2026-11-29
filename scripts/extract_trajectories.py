"""[확실] Recreate only the displayed recorded-state traces, without physics simulation."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
if args.out.exists():raise SystemExit('Refusing to overwrite output')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n')
rows=list(csv.DictReader((OUT/'data/d450_episodes.csv').open()));traces=[];cache={}
for r in rows:
 if r['block']!='0' or r['has_ball']!='1':continue
 p=OUT/r['npz'].replace('data/derived/','data/recorded_npz/')
 if str(p) not in cache:cache[str(p)]=np.load(p,allow_pickle=False)
 z=cache[str(p)];e=int(r['env']);origin=z['root_pos'][0,e].astype(float)
 raw_hit=bool(np.any(z['hit'][:,e]>0))
 if raw_hit != bool(int(r['hit_raw'])) or r['hit_raw']!=r['hit_record']:raise AssertionError('Raw hit/episode table mismatch')
 def arr(k):return z[k][:,e].astype(float).round(6).tolist()
 traces.append({'id':'d450-b0-e'+r['ep']+'-env'+r['env']+'-'+r['arm'],'pair':'b0-e'+r['ep']+'-env'+r['env'],'arm':r['arm'],'outcome':'hit' if raw_hit else 'avoid','side':r['side'],'bearing_deg':float(r['bearing_deg']),'launch_step':int(r['launch_step']),'dt_s':0.02,'source_npz':r['npz'],'source_sha256':sha(p),'origin':origin.round(6).tolist(),'root':arr('root_pos'),'ball':arr('ball_pos'),'score':arr('score'),'alarm':arr('alarm'),'cmd_vy':arr('cmd_vy'),'hit':arr('hit'),'kind':'recorded-state trajectory visualization, not simulator rendering'})
dump(args.out,{'selection':'Every block-0 ball episode for all 3 arms; 32 matched trajectories, 96 traces. Full 20 ms sampling, six decimals for display only. Reproduction uses unrounded episode data.','traces':traces})
print('Recreated 96 recorded traces; no simulation')
