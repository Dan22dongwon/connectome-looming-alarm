"""[확실] Build a GitHub Pages-compatible tree without Git metadata or private files."""
from pathlib import Path
import shutil
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'dist'
if OUT.exists():shutil.rmtree(OUT)
OUT.mkdir()
for p in (ROOT/'web').iterdir():shutil.copy2(p,OUT/p.name)
for name in ['experiments','reference','data','media','figures','provenance','validation','docs','scripts']:
 shutil.copytree(ROOT/name,OUT/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for name in ['README.md','README.ko.md','LICENSE','LICENSE-DATA','NOTICE','requirements-analysis.txt','CITATION.cff','SHA256SUMS']:
 if (ROOT/name).exists():shutil.copy2(ROOT/name,OUT/name)
(OUT/'.nojekyll').write_text('')
print('Static site built: dist/ (no external CDN, no login, no server runtime)')
