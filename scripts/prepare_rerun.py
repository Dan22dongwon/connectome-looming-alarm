"""[확실] Prepare paths in a NEW workspace; no download, experiment or GPU invocation."""
import argparse,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--work-dir',type=Path,required=True);p.add_argument('--materialize',action='store_true');a=p.parse_args();c=json.loads(a.config.read_text());dest=a.work_dir.resolve()
if dest==ROOT or ROOT in dest.parents:raise SystemExit('Choose a workspace outside the public evidence repository')
missing=[k for k,v in c['inputs'].items() if not Path(v).exists()]
r={'mode':'materialize' if a.materialize else 'dry-run','missing_inputs':missing,'simulation_executed':False,'turnkey_level4':'BLOCKED until all per-run checkpoints/calibrations/gates are resolved'}
print(json.dumps(r,indent=2))
if not a.materialize:raise SystemExit(bool(missing))
if missing:raise SystemExit('Missing required inputs; no workspace created')
if dest.exists():raise SystemExit('Refusing to overwrite workspace')
shutil.copytree(ROOT/'reference',dest)
for file in dest.rglob('*'):
 if file.is_file() and file.suffix in ['.py','.sh','.yaml','.toml']:
  t=file.read_text();file.write_text(t.replace('<LOCAL_HOME>',c['local_home']))
for rel,src in c['inputs'].items():
 target=dest/rel
 if not target.resolve().is_relative_to(dest):raise SystemExit('Input target escapes workspace')
 if target.exists():raise SystemExit('Input target already exists: '+rel)
 target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(Path(src).resolve(),target_is_directory=Path(src).is_dir())
print('Workspace prepared. No code executed. Review and record local substitutions before any rerun.')
