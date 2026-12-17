"""Exercise bridge decisions and rollback without contacting AWS or systemd."""
import sys,unittest,tempfile,subprocess
from unittest.mock import patch,Mock
from pathlib import Path,PurePosixPath
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridge5,deploy

class Test(unittest.TestCase):
    def test_linux_header_upgrade(self):
        import hashlib,json,zipfile,rebuild
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=b'synthetic test'
            part='archive/constants/0'
            records={name:{part:[hashlib.sha256(data).hexdigest(),[None,'payload',len(data)]]}
                     for name in ('camera','field','detector')}
            with zipfile.ZipFile(root/'graphs.zip','w') as archive:
                archive.writestr('graph.json',json.dumps(records))
                archive.writestr('payload',data)
            def write(p,system):
                with zipfile.ZipFile(p,'w') as archive:
                    info=zipfile.ZipInfo(part)
                    info.create_system=system
                    archive.writestr(info,data)
                return rebuild.sha256(p)
            ref=write(root/'ref',0)
            old=write(root/'camera.ts',3)
            self.assertNotEqual(ref,old)
            (root/'models.json').write_text(json.dumps({k+'.ts':ref for k in records}))
            with patch.dict(rebuild.LEGACY_LINUX,{'camera.ts':old}):
                rebuild.build(root)
                rebuild.build(root)
                for k in records:self.assertEqual(rebuild.sha256(root/(k+'.ts')),ref)
                (root/'camera.ts').write_bytes(b'unknown')
                with self.assertRaises(ValueError):rebuild.build(root)
                self.assertEqual((root/'camera.ts').read_bytes(),b'unknown')

    def test_bridge(self):
        for v5,new,expected in [
            ('normal',dict(verdict='error',sites=2),'error'),
            ('retake',dict(verdict='error',sites=1),'error'),
            ('normal',dict(verdict='normal',sites=0),'normal'),
            ('normal',dict(verdict='retake',sites=0),'retake'),
            ('normal',dict(verdict='error',sites=0),'retake'),
            ('retake',dict(verdict='normal',sites=0),'retake'),
            ('error',dict(verdict='error',sites=0),'error'),
            ('error',dict(verdict='error',sites=1),'error'),
            ('error',subprocess.TimeoutExpired('child',1),'error'),
            ('error',dict(verdict='normal',sites=0),'error'),
            ('normal',dict(verdict='error',sites=1,details=[]),'retake'),('unavailable',None,'unavailable'),
            ('normal',subprocess.TimeoutExpired('child',1),'retake'),
            ('normal',subprocess.CalledProcessError(2,'child'),'retake'),
            ('normal',dict(verdict='normal',sites=0,calls=dict(camera=1,field=1,local=1,expert=1,detector=0)),'retake'),
            ('retake',ValueError(),'retake')]:
            ns={'infer':lambda job:v5}
            exec('def cycle(): return infer(dict(image="YWJj",step_id="truck-11"))',ns)
            b=SimpleNamespace(**ns)
            # Rebind module globals exactly as for an imported bridge.
            import types
            m=types.ModuleType('mock_bridge')
            m.__dict__["__builtins__"]=__builtins__
            m.infer=b.infer
            m.cycle=types.FunctionType(b.cycle.__code__,m.__dict__)
            def part(raw,stage,prior,budget):
                self.assertEqual(raw,b'abc')
                self.assertEqual(stage,'truck-11')
                self.assertTrue(0<budget<=205)
                if isinstance(new,Exception):raise new
                new.setdefault('calls',dict(camera=1,field=1,local=1,expert=1,detector=1))
                new.setdefault('details',[dict(uid='T001',design='3001',basis='placement')]*new['sites'])
                return new
            f=Mock(side_effect=part)
            bridge5.extend(m,f)
            self.assertEqual(m.cycle(),expected)
            self.assertEqual(f.call_count,int(v5 in ('normal','retake','error')))
    def test_probe(self):
        import probe5
        good=dict(state='NORMAL',model='v5_binary-e25',threshold=0.47,error_score=0.3)
        with self.assertRaises(ValueError):probe5.verify(dict(good,error_score=0.8))
        with self.assertRaises(ValueError):probe5.verify(dict(good,model='wrong'))

    def test_failure_detail(self):
        p=SimpleNamespace(returncode=2,stderr=b'ignored\nV5_DIAG imports ModuleNotFoundError torch\n')
        with patch.object(bridge5.subprocess,'run',return_value=p),patch('builtins.print') as out:
            with self.assertRaises(subprocess.CalledProcessError):bridge5.local(b'x','truck-11','normal',60)
            self.assertNotIn('ignored',str(out.call_args_list))
            self.assertIn('ModuleNotFoundError',str(out.call_args_list))
if __name__=='__main__':
    import io,contextlib
    with contextlib.redirect_stdout(io.StringIO()):unittest.main()
