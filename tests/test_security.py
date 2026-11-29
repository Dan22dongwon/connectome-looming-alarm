"""[확실] Ensure release scans reject representative disclosures and extraction failures."""
import gzip,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from security_scan import scan_blob
class SecurityTests(unittest.TestCase):
 def test_credential_is_detected(self):
  self.assertTrue(scan_blob('fixture',('gh'+'p_'+'x'*36).encode()))
 def test_compressed_private_email_is_detected(self):
  self.assertTrue(scan_blob('fixture.gz',gzip.compress(('private'+'@gmail.com').encode())))
 def test_truncated_gzip_fails_closed(self):
  self.assertEqual(scan_blob('broken.gz',b'\x1f\x8bnot-a-gzip')[0]['kind'],'gzip_extraction_failure')
 def test_public_source_url_and_loopback_are_allowed(self):
  self.assertEqual(scan_blob('fixture',b'https://github.com/isaac-sim/IsaacLab ; http://127.0.0.1:8766'),[])
if __name__=='__main__':unittest.main()
