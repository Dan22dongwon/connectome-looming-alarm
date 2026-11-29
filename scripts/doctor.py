"""[확실] Inspect CPU environment without importing simulator code."""
import importlib.metadata,json,platform,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
r={'python':platform.python_version(),'python_family_ok':sys.version_info[:2]==(3,12),'recorded_python':'3.12.15','quick_d450':'standard library only','gpu_used':False,'packages':{},'inputs':{p:(ROOT/p).is_file() for p in ['data/d450_episodes.csv','data/d452_episodes.csv','experiments/manifest.json']}}
for name,expected in [('numpy','2.5.4'),('matplotlib','3.11.2')]:
 try:installed=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:installed=None
 r['packages'][name]={'expected':expected,'installed':installed,'match':installed==expected}
print(json.dumps(r,indent=2));raise SystemExit(not all(r['inputs'].values()) or not r['python_family_ok'])
