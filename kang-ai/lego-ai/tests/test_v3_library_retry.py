import hashlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from v3 import geometry_preflight as pre
spec=importlib.util.spec_from_file_location('retry_runner',SCRIPTS/'build_geometry_v3.py')
runner=importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)

class RetryTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup)
        self.root=Path(t.name).resolve(); self.p=self.root/'part.dat'; self.p.write_bytes(b'0 abc\n')
        self.session=pre.LibrarySession(self.root,self.root,verbose=False)
        self.a=[1,2,6,4,5]; self.b=[1,2,6,4,6]

    def record(self,stamps,reads):
        with patch.object(pre,'_stamp',side_effect=stamps), patch.object(self.session,'_read',side_effect=reads), patch.object(pre.time,'sleep'):
            return self.session.record('geo','part.dat',self.p,with_refs=True)

    def test_metadata_retry(self):
        row=self.record([self.a,self.b,self.b,self.b],[b'0 abc\n']*2)
        self.assertEqual(row['stamp'],self.b)
        self.assertEqual(row['sha256'],hashlib.sha256(b'0 abc\n').hexdigest())
        self.assertEqual(self.session.reads,1)

    def test_content_change_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'content changed'):
            self.record([self.a,self.b,self.b,self.b],[b'0 abc\n',b'0 xyz\n'])
        self.assertFalse(self.session.entries)

    def test_continuous_churn_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'after 4 attempts'):
            self.record([self.a,self.b]*4,[b'0 abc\n']*4)
        self.assertFalse(self.session.entries)

    def test_short_read_retried(self):
        row=self.record([self.a]*4,[b'0 ab',b'0 abc\n'])
        self.assertEqual(row['sha256'],hashlib.sha256(b'0 abc\n').hexdigest())

    def test_timeout_not_swallowed(self):
        with self.assertRaises(TimeoutError): self.record([self.a],[TimeoutError('timeout')])
        self.assertFalse(self.session.entries)

    def migration_fixture(self):
        w=self.root; source=w/'input.mpd'; source.write_text('mpd'); cfg={'test':True}
        config=w/'geometry_config.json'; runner.write(config,cfg)
        a=runner.Assembly.__new__(runner.Assembly); a.work=w; a.state_path=w/'geometry_state.json'; a.config=config; a.cfg=cfg; a.uid='test'
        a.signature={'source_sha256':runner.sha(source),'code':{'generate_errors_v4.py':'same'},'runner_sha256':'new','preflight_sha256':'new'}
        old={**a.signature,'runner_sha256':runner.PRE_RETRY_RUNNER_SHA,'preflight_sha256':runner.PRE_RETRY_PREFLIGHT_SHA}
        done={}
        for k in ('split','parts_001','snaps_001','connectivity_001','errors_001','convert_001_normal','convert_001_missing_001'):
            p=w/k; p.write_text(k); done[k]={k:runner.sha(p)}
        state={'signature':old,'done':done,'library_fingerprint':'original'}; runner.write(a.state_path,state)
        return a,state

    def test_migration_preserves_all(self):
        a,state=self.migration_fixture(); a.prepare()
        self.assertEqual(a.state['done'],state['done']); self.assertEqual(a.state['library_fingerprint'],'original')
        self.assertEqual(runner.read(a.work/'geometry_state.before_library_retry.json'),state)
        a.prepare(); self.assertEqual(a.state['done'],state['done'])

    def test_migration_detects_tampered_output(self):
        a,state=self.migration_fixture(); (a.work/'errors_001').write_text('changed')
        with self.assertRaisesRegex(RuntimeError,'Completed output changed'): a.prepare()
        self.assertEqual(runner.read(a.state_path),state)

    def test_migration_rejects_unknown_signature(self):
        a,state=self.migration_fixture(); state['signature']['code']={'generate_errors_v4.py':'changed'}; runner.write(a.state_path,state)
        with self.assertRaisesRegex(RuntimeError,'Geometry signature changed'): a.prepare()
        self.assertEqual(runner.read(a.state_path),state)

if __name__=='__main__': unittest.main()
