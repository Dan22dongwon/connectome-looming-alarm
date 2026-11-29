"""[확실] Verify all public episode contact outcomes directly from recorded NPZ arrays."""
import argparse,csv,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);args=p.parse_args()
if args.out.exists():raise SystemExit('Refusing to overwrite output')
cache={};errors=[];count=0
for tag in ['d450','d452']:
 with (OUT/'data'/f'{tag}_episodes.csv').open() as f: rows=list(csv.DictReader(f))
 for r in rows:
  p=OUT/r['npz'].replace('data/derived/','data/recorded_npz/')
  if str(p) not in cache:
   cache[str(p)]=np.load(p,allow_pickle=False)
   if any(cache[str(p)][k].dtype.kind not in 'biuf' for k in cache[str(p)].files):raise ValueError('Non-numeric payload in recorded NPZ')
   with zipfile.ZipFile(p) as zf:
    if zf.comment or any('/' in n or '\\' in n for n in zf.namelist()):raise ValueError('Unexpected NPZ metadata/path')
  z=cache[str(p)];e=int(r['env']);hit=bool(np.any(z['hit'][:,e]>0));count+=1
  if hit!=bool(int(r['hit_raw'])):errors.append({'run':tag,'block':r['block'],'ep':r['ep'],'env':e,'kind':'raw_hit_mismatch'})
  if r['hit_raw']!=r['hit_record']:errors.append({'run':tag,'block':r['block'],'ep':r['ep'],'env':e,'kind':'raw_vs_registered_difference_requires_review'})
report={'confidence':'[확실]','rows_checked':count,'npz_files_checked':len(cache),'errors':errors,'status':'FAIL' if errors else 'PASS','source_files':[{'path':str(Path(p).relative_to(OUT)),'sha256':hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in sorted(cache)],'scope':'All D450/D452 CSV raw/registered hit outcomes checked against existing NPZ hit arrays. Other signal extraction fields were not all rederived.'}
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='source_files'}))
