import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from v3.geometry_preflight import LibrarySession,check_library

class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        r=Path(self.tmp.name); self.l=r/'ldraw'; self.s=r/'shadow'; self.cache=r/'cache'
        for p in (self.l/'parts',self.l/'p',self.s/'parts'): p.mkdir(parents=True)
        (self.l/'LDConfig.ldr').write_text('0 color\n')
        (self.l/'parts/a.dat').write_text('1 16 0 0 0 1 0 0 0 1 0 0 0 1 b.dat\n')
        (self.l/'p/b.dat').write_text('0 geometry\n')
        (self.s/'parts/a.dat').write_text('0 snap\n')
        self.m=r/'test.mpd'; self.m.write_text('0 FILE main.ldr\n0 NOFILE\n')
        self.parts=[{'part_id':'a.dat'}]
    def session(self,strict=False): return LibrarySession(self.l,self.s,self.cache,strict=strict,verbose=False)
    def run_check(self,s): return check_library(self.m,self.parts,self.l,self.s,session=s)
    def test_shared_and_persistent_cache(self):
        s=self.session(); a=self.run_check(s); self.assertEqual(a['status'],'PASS'); self.assertEqual(a['content_reads'],4)
        b=self.run_check(s); self.assertEqual(b['content_reads'],0)
        c=self.run_check(self.session()); self.assertEqual(c['content_reads'],0)
        self.assertEqual(a['geometry_fingerprint'],c['geometry_fingerprint'])
    def test_modification_and_strict(self):
        a=self.run_check(self.session())
        (self.s/'parts/a.dat').write_text('0 modified snap\n')
        b=self.run_check(self.session()); self.assertEqual(b['content_reads'],1)
        self.assertNotEqual(a['geometry_fingerprint'],b['geometry_fingerprint'])
        c=self.run_check(self.session(strict=True)); self.assertEqual(c['content_reads'],4)
        self.assertEqual(b['geometry_fingerprint'],c['geometry_fingerprint'])
    def test_missing_dependency_not_hidden_by_cache(self):
        self.run_check(self.session()); (self.l/'p/b.dat').unlink()
        self.assertEqual(self.run_check(self.session())['status'],'FAIL')
    def test_embedded_specific_per_mpd(self):
        s=self.session(); a=self.run_check(s)
        self.m.write_text('0 FILE main.ldr\n0 NOFILE\n0 FILE b.dat\n0 different embedded geometry\n0 NOFILE\n')
        b=self.run_check(s); self.assertNotEqual(a['geometry_fingerprint'],b['geometry_fingerprint'])
    def test_read_error_has_no_cache_entry(self):
        s=self.session()
        with patch.object(s,'_read',side_effect=TimeoutError('test timeout')):
            with self.assertRaises(TimeoutError): self.run_check(s)
        self.assertEqual(s.entries,{})
    def test_actual_read_timeout(self):
        import time
        s=LibrarySession(self.l,self.s,read_timeout=0.05,verbose=False)
        with patch.object(Path,'read_bytes',side_effect=lambda:time.sleep(1)):
            with self.assertRaises(TimeoutError): s._read(self.l/'LDConfig.ldr')

if __name__=='__main__': unittest.main()
