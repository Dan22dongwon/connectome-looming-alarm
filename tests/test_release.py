"""[확실] CPU-only artifact, denominator, lineage and failure-path regression tests."""
import csv,gzip,hashlib,importlib.util,json,math,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import reproduce,verify
M=json.loads((ROOT/'experiments/manifest.json').read_text())
class ReleaseTests(unittest.TestCase):
 def test_manifest_is_exhaustive_for_archived_results(self):
  results={str(p.relative_to(ROOT)) for p in (ROOT/'reference/results').rglob('*') if p.is_file() and p.name!='MANIFEST.csv'}
  self.assertEqual(results,{r['result'] for r in M['records']});self.assertEqual(len(M['records']),441)
 def test_unique_ids_and_links(self):
  ids={r['id'] for r in M['records']};self.assertEqual(len(ids),len(M['records']))
  for r in M['records']:
   for p in [r['result'],*r['code'],*r['media'],*[f['file'] for f in r['figures']]]:self.assertTrue((ROOT/p).is_file(),p)
  for s in M['script_inventory']:
   self.assertTrue((ROOT/s['path']).is_file());self.assertTrue(set(s['linked_records'])<=ids)
 def test_integrity_and_paper_numbers(self):
  r=verify.verify();self.assertEqual(r['errors'],[]);self.assertEqual(r['paper_numbers_checked'],988)
 def test_gzip_archives_integrity(self):
  rows=json.loads((ROOT/'experiments/report-inventory.json').read_text())['records'];self.assertEqual(len(rows),1554)
  for r in rows:
   b=(ROOT/r['file']).read_bytes();self.assertEqual(hashlib.sha256(b).hexdigest(),r['compressed_sha256']);self.assertEqual(hashlib.sha256(gzip.decompress(b)).hexdigest(),r['uncompressed_release_sha256'])
 def test_d450_registered_primary_negative_and_secondary(self):
  r=reproduce.d450();self.assertEqual([r['per_arm'][a]['avoid'] for a in reproduce.ARMS],[178,231,169]);self.assertAlmostEqual(r['comparisons']['primary']['mcnemar_exact_p'],0.4261600154669939);self.assertEqual(r['comparisons']['primary']['pairs'],256)
 def test_d452_registered_reaggregation(self):
  r=reproduce.d452();self.assertEqual(r['H1']['pairs'],96);self.assertAlmostEqual(r['H1']['delta_right_minus_left'],67/96);self.assertAlmostEqual(r['H2']['delta_right_minus_left'],54/96)
 def test_missing_row_fails_not_silently_dropped(self):
  rows=reproduce.rows_for('d450')
  with patch.object(reproduce,'rows_for',return_value=rows[1:]):
   with self.assertRaises(ValueError):reproduce.d450()
 def test_wrong_outcome_fails_stored_comparison(self):
  rows=reproduce.rows_for('d450');rows[0]['hit_record']='1' if rows[0]['hit_record']=='0' else '0'
  with patch.object(reproduce,'rows_for',return_value=rows):
   with self.assertRaises(AssertionError):reproduce.d450()
 def test_duplicate_and_unknown_outcomes_fail(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);(p/'data').mkdir();rows=reproduce.rows_for('d450')
   for mutation in ['duplicate','missing']:
    rs=[dict(r) for r in rows]
    if mutation=='duplicate':rs.append(rs[0])
    else:rs[0]['hit_record']=''
    with (p/'data/d450_episodes.csv').open('w') as f:
     w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
    with patch.object(reproduce,'ROOT',p):
     with self.assertRaises(ValueError):reproduce.rows_for('d450')
 def test_reproduction_never_overwrites_output(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'existing.json';p.write_text('keep')
   r=subprocess.run([sys.executable,'-B',str(ROOT/'scripts/reproduce.py'),'d450','--out',str(p)],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertEqual(p.read_text(),'keep')
 def test_media_have_source_and_verified_pairing(self):
  media=json.loads((ROOT/'media/index.json').read_text());self.assertEqual(len(media),110);self.assertTrue(any(r['outcome']=='hit' for r in media));self.assertTrue(any(r['outcome']=='avoid' for r in media))
  for r in media:
   self.assertTrue(r['pair_verified']);self.assertEqual(r['controller'],'v1');self.assertTrue(r['checkpoint_sha256'].startswith('91507a3a'))
   for k in ['file','timeline','result','records']:self.assertTrue((ROOT/r[k]).is_file())
   t=json.loads((ROOT/r['timeline']).read_text());self.assertEqual(len(t['steps']),r['frames'])
 def test_recorded_trajectory_coverage(self):
  rows=json.loads((ROOT/'data/d450-trajectories.json').read_text())['traces'];self.assertEqual(len(rows),96)
  pairs={}
  for r in rows:
   pairs.setdefault(r['pair'],set()).add(r['arm']);self.assertEqual(len(r['root']),300);self.assertEqual(r['dt_s'],.02)
   self.assertEqual(r['outcome']=='hit',any(v>0 for v in r['hit']))
  self.assertEqual(len(pairs),32);self.assertTrue(all(v==set(reproduce.ARMS) for v in pairs.values()))
 def test_no_unexecuted_simulation_pass(self):
  for r in M['records']:self.assertNotEqual(r['levels']['L3'],'PASS');self.assertNotEqual(r['levels']['L4'],'PASS')
 def test_no_restricted_binaries_in_release(self):
  for p in ROOT.rglob('*'):
   if any(x in p.parts for x in ['.git','.venv','dist','output','node_modules']):continue
   self.assertNotIn(p.suffix.lower(),{'.pt','.pth','.usd','.usda','.usdc','.urdf','.parquet','.pem','.key'})
if __name__=='__main__':unittest.main()
