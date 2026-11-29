"""[확실] Bounded-pattern scan of files, gzip contents, and all public Git blobs/commits."""
import argparse,gzip,hashlib,ipaddress,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PATTERNS={'personal_email':re.compile(r'[\w.+-]{1,100}@(?:gmail\.com|outlook\.com|naver\.com)'), 'local_home':re.compile(r'/(?:home|Users)/(?!<)[A-Za-z][A-Za-z0-9_-]*(?:/|\b)'), 'credential':re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[A-Z0-9]{16}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[A-Za-z0-9-]{20,}|hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{35,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)'), 'internal_host':re.compile(r'[\w.-]{1,100}\.ts\.net')}
NETWORKS=[ipaddress.ip_network(n) for n in ['10.0.0.0/8','172.16.0.0/12','192.168.0.0/16','100.64.0.0/10']]
IP=re.compile(r'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])')
def scan_blob(name,b):
 if b.startswith(b'\x1f\x8b'):
  try:b=gzip.decompress(b)
  except OSError:return [{'path':name,'kind':'gzip_extraction_failure'}]
 try:t=b.decode('utf-8')
 except UnicodeError:return []
 found=[]
 for kind,pat in PATTERNS.items():
  if kind=='personal_email' and not any(x in t for x in ['@gmail.com','@outlook.com','@naver.com']):continue
  for match in pat.finditer(t):found.append({'path':name,'kind':kind,'line':t.count('\n',0,match.start())+1})
 for m in IP.finditer(t):
  try:ip=ipaddress.ip_address(m.group())
  except ValueError:continue
  # [확실] Network base constants document classifiers; they are not concrete endpoints.
  if any(ip==net.network_address for net in NETWORKS):continue
  if any(ip in net for net in NETWORKS):found.append({'path':name,'kind':'private_network_endpoint','line':t.count('\n',0,m.start())+1})
 return found

def scan(history=False):
 findings=[];files=0;largest=[]
 for p in ROOT.rglob('*'):
  if not p.is_file() or any(x in p.relative_to(ROOT).parts for x in ['.git','dist','.venv','output','__pycache__','node_modules']):continue
  b=p.read_bytes();files+=1;findings+=scan_blob(str(p.relative_to(ROOT)),b)
  if len(b)>10_000_000:largest.append({'path':str(p.relative_to(ROOT)),'bytes':len(b)})
 objects=0;commits=0
 if history:
  lines=subprocess.check_output(['git','rev-list','--objects','--all'],cwd=ROOT,text=True).splitlines()
  for line in lines:
   oid,_,path=line.partition(' ');kind=subprocess.check_output(['git','cat-file','-t',oid],cwd=ROOT,text=True).strip()
   if kind not in ['blob','commit']:continue
   b=subprocess.check_output(['git','cat-file',kind,oid],cwd=ROOT);findings+=scan_blob('git:'+oid+':'+path,b);objects+=1;commits+=kind=='commit'
 return {'confidence':'[확실]','status':'FAIL' if findings else 'PASS','files_scanned':files,'git_objects_scanned':objects,'commits_scanned':commits,'findings':findings,'files_over_10MB':largest,'scope':'Known credential forms, private email, home paths, private endpoints and internal hostnames; gzip decoded. Network-base constants and public business contact are not private endpoints. Not an exhaustive legal or secret-absence guarantee.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--history',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args();r=scan(a.history)
 if a.out:
  if a.out.exists():raise SystemExit('Refusing to overwrite scan report')
  a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2)+'\n')
 print(json.dumps(r,indent=2));raise SystemExit(bool(r['findings']))
