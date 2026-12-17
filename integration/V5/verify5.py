"""Regression checks for geometry, part mapping and launcher rollback. No live services."""
import sys,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch,Mock
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deploy,parts5,json
class Test(unittest.TestCase):
    def test_confirm(self):
        p=dict(part='T123',poly=[[0,0],[.2,0],[.2,.2],[0,.2]],contrast=False)
        for reason in ('orientation','placement','neural'):
            a=dict(p,signal=reason)
            self.assertEqual(parts5.confirmed([a],[a])[0]['confirmed_by'],reason)
            for b in [dict(a,part='T124'),dict(a,signal=None),dict(a,poly=[[.5,.5],[1,.5],[1,1]])]:
                self.assertFalse(parts5.confirmed([a],[b]))
        a=dict(p,signal=None,contrast=True,reference='T101')
        self.assertFalse(parts5.confirmed([a],[dict(a,reference='T102')]))
    def test_catalog(self):
        rows=json.loads((deploy.ROOT/'Core/Bindings.json').read_bytes())['items']
        self.assertEqual(len(set(x['stage'] for x in rows)),96)
        for row in rows:
            self.assertEqual(len(set(len(row[k]) for k in ('parts','ids','slots','uncertain'))),1)
    def test_switch(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(deploy,'ctl'),patch.object(deploy,'prop',return_value='active') as prop,patch.object(deploy.time,'sleep'):
            p=Path(tmp)/'test.py'
            p.write_bytes(b'mock')
            with self.assertRaises(RuntimeError):deploy.switch(p)
            with patch.object(deploy,'KNOWN',{deploy.sha(p)}):
                deploy.switch(p)
                self.assertEqual(p.read_bytes(),deploy.stub())
                deploy.switch(p,True)
                self.assertEqual(p.read_bytes(),b'mock')
                prop.return_value='failed'
                with self.assertRaises(RuntimeError):deploy.switch(p)
                self.assertEqual(p.read_bytes(),b'mock')
    def test_demo_restore(self):
        with patch.object(deploy,'ctl') as ctl,patch.object(deploy,'prop',return_value='inactive'),patch.object(deploy,'command',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):deploy.demo({})
            ctl.assert_called_with('start',deploy.UNIT)
    def test_reject_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):deploy.verify_disk(Path(tmp))
if __name__=='__main__':
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):unittest.main()
