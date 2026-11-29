"""[확실] CPU-only release hashes and frozen paper-number bindings."""
import argparse,io,csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference/scripts'))
import check_paper_numbers as paper

def verify(record=None):
 manifest=json.loads((ROOT/'experiments/manifest.json').read_text());files=json.loads((ROOT/'provenance/export-map.json').read_text())
 selected=[r for r in manifest['records'] if r['id']==record] if record else manifest['records']
 if record and not selected:raise ValueError('Unknown record '+record)
 targets={r['result'] for r in selected};errors=[];checked=0
 for r in files:
  if record and r['path'] not in targets:continue
  p=ROOT/r['path'];checked+=1
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r['release_sha256']:errors.append(r['path'])
 rows=list(csv.DictReader(io.StringIO((ROOT/'reference/paper/numbers.csv').read_text())));numbers=0;pending=0
 for r in rows:
  if r['결과_파일'].strip() in paper._PENDING or r['값'].strip() in paper._PENDING:pending+=1;continue
  if record and 'reference/results/'+r['결과_파일'] not in targets:continue
  numbers+=1
  try:
   actual=paper.value_for(r['결과_파일'],r['경로'])
   if not paper.same_number(r['값'],actual):errors.append(r['번호']+' number mismatch')
   errors+=paper.source_problems(r)
  except Exception as e:errors.append(r['번호']+': '+str(e))
 return {'confidence':'[확실]','status':'FAIL' if errors else 'PASS','hashes_checked':checked,'paper_numbers_checked':numbers,'pending_ledger_rows':pending,'errors':errors,'scope':'Integrity and paper/result numeric bindings only; not a simulation rerun or proof of scientific validity.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--record');a=p.parse_args();r=verify(a.record);print(json.dumps(r,ensure_ascii=False,indent=2));raise SystemExit(bool(r['errors']))
