"""[확실] Validate every relative public artifact link without a browser."""
import argparse,json,re,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];SITE=ROOT/'dist'
paths={'favicon.svg','scripts/preview_site.py','SHA256SUMS','validation/resume-20261129.json','validation/security-history-c34ea46.json'};errors=[]
m=json.loads((ROOT/'experiments/manifest.json').read_text())
for r in m['records']:
 paths.update([r['result'],*r['code'],*r['media'],*r.get('input_files',[]),*[f['file'] for f in r['figures']]])
paths.update(s['path'] for s in m['script_inventory'])
for r in json.loads((ROOT/'experiments/report-inventory.json').read_text())['records']:paths.add(r['file'])
for r in json.loads((ROOT/'media/index.json').read_text()):paths.update(r[k] for k in ['file','timeline','result','records'])
for r in json.loads((ROOT/'figures/index.json').read_text()):paths.update([r['file'],r['png'],*r['sources']])
for r in json.loads((ROOT/'figures/archive/index.json').read_text()):paths.add(r['file'])
for r in json.loads((ROOT/'validation/public-raw-hit-crosscheck.json').read_text())['source_files']:paths.add(r['path'])
for p in paths:
 if not (SITE/p).is_file():errors.append(p)
p=argparse.ArgumentParser();p.add_argument('--base-url');a=p.parse_args();http=[]
if a.base_url:
 for rel in ['','app.js','style.css','experiments/manifest.json','data/d450_episodes.csv','media/featured.mp4','figures/d450-avoid.svg','README.md']:
  req=urllib.request.Request(a.base_url.rstrip('/')+'/'+rel,method='HEAD')
  with urllib.request.urlopen(req,timeout=5) as r:http.append({'path':rel or 'index.html','status':r.status,'bytes':r.headers.get('Content-Length')})
report={'confidence':'[확실]','status':'PASS' if not errors and all(r['status']==200 for r in http) else 'FAIL','existing_artifact_paths_checked':len(paths),'errors':errors,'http':http,'scope':'Manifest-linked existing files and representative HTTP responses; DOM tests cover rendered-link construction. Not browser rendering.'}
print(json.dumps(report,indent=2));raise SystemExit(bool(errors))
