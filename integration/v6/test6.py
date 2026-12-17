"""Exercise bridge decisions and rollback without contacting AWS or systemd."""
import sys,unittest,tempfile,subprocess
from unittest.mock import patch,Mock
from pathlib import Path,PurePosixPath
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bridge6,deploy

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
            ('error',None,'error'),('unavailable',None,'unavailable'),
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
                return new
            f=Mock(side_effect=part)
            bridge6.extend(m,f)
            self.assertEqual(m.cycle(),expected)
            self.assertEqual(f.call_count,int(v5 in ('normal','retake')))
    def test_activation(self):
        with tempfile.TemporaryDirectory() as tmp:
            drop=Path(tmp)/'test.conf'
            root=PurePosixPath('/opt/V6')
            def ctl(*args):
                return str(deploy.OLD) if 'WorkingDirectory' in args else (str(root/'bridge6.py') if drop.exists() else 'bridge.py run')
            with patch.object(deploy,'PY',PurePosixPath('/usr/bin/python3.9')),patch.object(deploy,'DROP',drop),patch.object(deploy,'ROOT',root),patch.object(deploy,'ctl',ctl),patch.object(deploy,'active',return_value=True),patch.object(deploy,'restart') as restart:
                deploy.activate({})
                self.assertTrue(deploy.owned())
                deploy.rollback()
                self.assertFalse(drop.exists())
                restart.side_effect=[RuntimeError(),None]
                with self.assertRaises(RuntimeError):deploy.activate({})
                self.assertFalse(drop.exists())
                drop.write_text('unrelated')
                with self.assertRaises(RuntimeError):deploy.rollback()
                self.assertEqual(drop.read_text(),'unrelated')
    def test_old_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            drop=Path(tmp)/'override'
            root=PurePosixPath('/opt/new')
            old=PurePosixPath('/home/unit/prior')
            cfg='# RIBOO v6 '+str(old)+'\n[Service]\nExecStart=\nExecStart=/usr/bin/python3.9 '+str(old)+'/bridge6.py run\n'
            drop.write_text(cfg)
            def ctl(*args):
                return str(deploy.OLD) if 'WorkingDirectory' in args else drop.read_text()
            with patch.object(deploy,'PY',PurePosixPath('/usr/bin/python3.9')),patch.object(deploy,'DROP',drop),patch.object(deploy,'ROOT',root),patch.object(deploy,'ctl',ctl),patch.object(deploy,'active',return_value=True),patch.object(deploy,'restart'):
                paths=Mock()
                paths.home.return_value=old.parent
                paths.return_value.resolve.return_value=old
                with patch.object(deploy,'Path',paths):
                    self.assertEqual(deploy.previous(),cfg)
                    deploy.activate({},True)
                self.assertIn('/usr/bin/python3.9 -I',drop.read_text())
                self.assertTrue(deploy.owned())
                drop.write_text('unrelated')
                with self.assertRaises(RuntimeError):deploy.activate({},True)
                self.assertEqual(drop.read_text(),'unrelated')
    def test_probe(self):
        import probe61
        good=dict(state='NORMAL',model='v5_binary-e25',threshold=0.47,error_score=0.3)
        with self.assertRaises(ValueError):probe61.verify(dict(good,error_score=0.8))
        with self.assertRaises(ValueError):probe61.verify(dict(good,model='wrong'))

    def test_failure_detail(self):
        p=SimpleNamespace(returncode=2,stderr=b'ignored\nV6_DIAG imports ModuleNotFoundError torch\n')
        with patch.object(bridge6.subprocess,'run',return_value=p),patch('builtins.print') as out:
            with self.assertRaises(subprocess.CalledProcessError):bridge6.local(b'x','truck-11','normal',60)
            self.assertNotIn('ignored',str(out.call_args_list))
            self.assertIn('ModuleNotFoundError',str(out.call_args_list))
if __name__=='__main__':unittest.main()
