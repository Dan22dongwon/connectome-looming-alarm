"""[확실] Reaggregate existing episode records. No neural/robot simulation."""
import argparse,io,csv,hashlib,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference/scripts'))
from f4_paired_stats import paired_report,clopper_pearson
ARMS=['G0','G1sym','TTC_d321']
def rows_for(tag):
 rows=list(csv.DictReader(io.StringIO((ROOT/'data'/f'{tag}_episodes.csv').read_text())))
 seen=set()
 for r in rows:
  k=tuple(r[x] for x in ['block','ep','env','arm'])
  if k in seen:raise ValueError('Duplicate episode: '+str(k))
  seen.add(k)
  if r['hit_record'] not in ['0','1'] or r['has_ball'] not in ['0','1']:raise ValueError('Missing outcome retained as an error, never converted to success')
 return rows

def close(a,b,path=''):
 if isinstance(a,dict):
  for k,v in a.items():close(v,b[k],path+'/'+k)
 elif isinstance(a,(list,tuple)):
  if len(a)!=len(b):raise AssertionError(path+' length')
  for i,(x,y) in enumerate(zip(a,b)):close(x,y,path+f'/{i}')
 elif isinstance(a,(float,int)) and not isinstance(a,bool):
  if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12):raise AssertionError(f'{path}: {a} != {b}')
 elif a!=b:raise AssertionError(f'{path}: {a} != {b}')

def d450():
 rows=rows_for('d450');ball=[r for r in rows if r['has_ball']=='1'];pairs={}
 for r in ball:pairs.setdefault((r['block'],r['ep'],r['env']),{})[r['arm']]=r['hit_record']=='0'
 if len(rows)!=1536 or len(pairs)!=256 or any(set(v)!=set(ARMS) for v in pairs.values()):raise ValueError('Incomplete D450 paired denominator')
 ref=json.loads((ROOT/'reference/results/f4/f4_d450_confirm.json').read_text())['analysis']
 out={'per_arm':{},'comparisons':{}}
 for arm in ARMS:
  rs=[r for r in ball if r['arm']==arm];k=sum(r['hit_record']=='0' for r in rs)
  out['per_arm'][arm]={'ball_episodes':len(rs),'avoid':k,'avoid_rate':k/len(rs),'avoid_cp95':list(clopper_pearson(k,len(rs)))}
  close(out['per_arm'][arm],ref['per_arm'][arm],arm)
 for label,a,b in [('primary','G0','TTC_d321'),('secondary','G1sym','TTC_d321'),('exploratory','G0','G1sym')]:
  count=[sum(x[a] and x[b] for x in pairs.values()),sum(x[a] and not x[b] for x in pairs.values()),sum(not x[a] and x[b] for x in pairs.values()),sum(not x[a] and not x[b] for x in pairs.values())]
  rep=paired_report(*count);close(rep,ref[label],label)
  out['comparisons'][label]={'arms':[a,b],**rep}
 out['coverage']='All three paired tables, McNemar p, conditional CP and supplementary Newcombe intervals; per-arm counts and CP intervals. Null-event timing and cluster sensitivity are retained in archived results, not rerun by this command.'
 return out

def d452():
 import d452_analysis as ana
 rows=rows_for('d452')
 if len(rows)!=576 or any(r['has_ball']!='1' for r in rows):raise ValueError('Incomplete D452 denominator')
 avoid={a:{} for a in ARMS};pairs={}
 for r in rows:
  b,e=int(r['block']),int(r['env']);avoid[r['arm']][(b,e)]=r['hit_record']=='0'
  if r['side']=='left':pairs[r['pair']]=((b,e),(b,e+16),b,int(r['stratum']))
 if len(pairs)!=96 or any(len(v)!=192 for v in avoid.values()):raise ValueError('Missing mirror pairs')
 ref=json.loads((ROOT/'reference/results/f4/f4_d452_confirm.json').read_text())['analysis']
 out={h:ana.interaction(avoid,'G0',b,pairs) for h,b in [('H1','TTC_d321'),('H2','G1sym')]}
 adj=ana.holm({h:out[h]['p_studentized_signflip'] for h in ['H1','H2']})
 for h in adj:out[h]['p_holm']=adj[h];close(out[h],ref[h],h)
 out['asymmetry']={a:ana.asymmetry(avoid,a,pairs) for a in ARMS};close(out['asymmetry'],ref['asymmetry'],'asymmetry')
 out['side_avoid']={}
 for a in ARMS:
  for side in ['left','right']:
   rs=[r for r in rows if r['arm']==a and r['side']==side];out['side_avoid'][a+'|'+side]={'avoid':sum(r['hit_record']=='0' for r in rs),'n':len(rs)}
 close(out['side_avoid'],ref['side_avoid'],'side_avoid')
 out['coverage']='H1/H2 registered 200,000-draw studentized sign flips, Holm(2), exact supplementary sign flips, bootstrap/t/cluster intervals, side counts, asymmetry. Mechanism signals remain archived; not recalculated here.'
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',choices=['d450','d452','all']);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
 if args.out.exists():raise SystemExit('Refusing to overwrite an existing output: '+str(args.out))
 tags=['d450','d452'] if args.experiment=='all' else [args.experiment]
 result={'confidence':'[확실]','status':'PASS','new_experiment':False,'results':{t:globals()[t]() for t in tags},'source_sha256':{t:hashlib.sha256((ROOT/'data'/f'{t}_episodes.csv').read_bytes()).hexdigest() for t in tags}}
 args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':'PASS','experiments':tags,'output':str(args.out)}))
if __name__=='__main__':main()
