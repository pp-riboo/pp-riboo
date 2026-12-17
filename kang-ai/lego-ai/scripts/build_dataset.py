#!/usr/bin/env python3
"""Run the uploaded LEGO V2 pipeline on a new MPD in an isolated workspace.
Install as lego-ai/scripts/build_dataset.py. Original scripts are not modified.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

FILES = ('split_steps.py', 'parse_parts.py', 'parse_snaps.py', 'connectivity.py',
         'collision.py', 'generate_errors_v4.py', 'convert_models.py',
         'match_instances.py', 'batch_convert_models_42.py',
         'render_dataset_v2_train.py', 'batch_render_v2.py', 'validate_dataset_v2.py')
STAGES = ('split', 'parts', 'snaps', 'connectivity', 'errors', 'convert', 'render', 'validate')
TYPES = ('missing', 'wrong_position', 'wrong_rotation')
REQUIRED = ('rgb.png', 'instance_mask.png', 'instance_visual.png', 'object_mask.png', 'target_mask.png', 'annotation.json')
MAC_BLENDER = '~/blender/blender-4.2.1-macos-arm64/Blender.app/Contents/MacOS/Blender'


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def nonempty(path):
    return path.is_file() and path.stat().st_size > 0


def model_names(path):
    names = re.findall(r'^\s*0[ \t]+FILE[ \t]+(.+?)\s*$', path.read_text(encoding='utf-8-sig'), re.M | re.I)
    require(names, 'MPD에 0 FILE 헤더가 없습니다.')
    require(len({n.replace('\\', '/').lower() for n in names}) == len(names), 'MPD에 중복 FILE 이름이 있습니다.')
    return names


def patch(name, src, a, target, blender):
    """Exact source adaptations for the user's uploaded V2 scripts; fail on drift."""
    def replace(old, new, count=1):
        nonlocal src
        found = src.count(old)
        require(found == count, f'{name}: 패치 대상 불일치 ({found}/{count}): {old[:75]!r}. 원본 버전을 확인하세요.')
        src = src.replace(old, new)

    # Preserve all algorithms; only change product namespace, dynamic counts,
    # input/settings, and a few defensive checks.
    if name == 'split_steps.py':
        replace('ROOT / "assets" / "31146.mpd"', 'ROOT / "input.mpd"')
        replace('TARGET = "31146 - Truck.ldr"', 'TARGET = __PIPELINE_TARGET_PLACEHOLDER__')
        replace('트럭 모델을 찾지 못했습니다.', '대상 모델을 찾지 못했습니다.')
    if name == 'generate_errors_v4.py':
        replace('range(1, 30)', 'range(1, len(list((ROOT / "models" / "normal" / ' + repr(a.submodel) + ').glob("step_*.mpd"))) + 1)', 2)
    if name == 'match_instances.py':
        replace('r"step_(\\d+)"', 'r"step_(\\d+)$"')
    if name == 'batch_convert_models_42.py':
        replace('BLENDER = (\n    Path.home()\n    / "blender/blender-4.2.1-macos-arm64"\n    / "Blender.app/Contents/MacOS/Blender"\n)', 'BLENDER = Path(' + repr(str(blender)) + ')')
        replace('if len(normal_models) != 29:', 'if not normal_models:')
        replace('if len(error_models) != 115:', 'if not error_models:')
    if name == 'batch_render_v2.py':
        replace('if len(labels) != 115:', 'if not labels:')
        replace('VIEWS = 20', f'VIEWS = {a.views}')
        replace('RESOLUTION = 512', f'RESOLUTION = {a.resolution}')
        replace('SAMPLES = 32', f'SAMPLES = {a.samples}')
        replace('BLENDERPROC = shutil.which("blenderproc")', 'BLENDERPROC = ' + repr(a.blenderproc))
        replace(').is_file()\n            for view', ').is_file()\n            and (variant_dir / f"view_{view:04d}" / filename).stat().st_size > 0\n            for view')
        replace('or annotation["target_step"] != step', 'or annotation["target_step"] != step\n                        or annotation["product_id"] != ' + repr(a.product_id) + '\n                        or annotation["submodel"] != ' + repr(a.submodel) + '\n                        or annotation["source_error_label"] != label')
        replace('seed = 10000 + index', f'seed = {a.seed_base} + index')
    if name == 'render_dataset_v2_train.py':
        replace('bproc.init()', 'if bpy.app.version[:3] != (4, 2, 1):\n    raise RuntimeError("BlenderProc must use Blender 4.2.1")\nbproc.init()')
    if name == 'validate_dataset_v2.py':
        replace('VIEWS = 20', f'VIEWS = {a.views}')
        replace('RESOLUTION = (512, 512)', f'RESOLUTION = ({a.resolution}, {a.resolution})')
        replace('rgb.shape == (512, 512, 3)', 'rgb.shape == (*RESOLUTION, 3)')
        replace('mask.shape == (512, 512)', 'mask.shape == RESOLUTION')
        replace('visual.shape[:2] == (512, 512)', 'visual.shape[:2] == RESOLUTION')
        replace('np.full(n, 512, dtype=np.int32)', 'np.full(n, max(RESOLUTION), dtype=np.int32)', 2)
        replace('SAMPLES = 32', f'SAMPLES = {a.samples}')
        replace('EXPECTED_GROUPS = 115', 'EXPECTED_GROUPS = len(list(ERROR_MODELS.glob("step_*/*/label.json")))')
        replace('expected_classes = {\n        "missing": 37,\n        "wrong_position": 50,\n        "wrong_rotation": 28,\n    }', 'expected_classes = Counter(load_json(p)["error_type"] for p in label_paths)')
        replace('STATS["checked_views"] == 4600', 'STATS["checked_views"] == EXPECTED_GROUPS * VIEWS * 2')
        replace('STATS["checked_pairs"] == 2300', 'STATS["checked_pairs"] == EXPECTED_GROUPS * VIEWS')
        replace('STATS["class_normal"] == 2300\n        and STATS["class_missing"] == 740\n        and STATS["class_wrong_position"] == 1000\n        and STATS["class_wrong_rotation"] == 560', 'STATS["class_normal"] == EXPECTED_GROUPS * VIEWS\n        and all(STATS["class_" + kind] == expected_classes[kind] * VIEWS\n                for kind in ("missing", "wrong_position", "wrong_rotation"))')
    # Namespaces used by the uploaded source. Product and submodel are validated
    # identifiers (no path separators, quotes, or Python syntax).
    src = src.replace('"31146"', repr(a.product_id)).replace('"truck"', repr(a.submodel))
    src = src.replace('f"truck_', 'f"' + a.submodel + '_')
    if name == 'split_steps.py':
        replace('__PIPELINE_TARGET_PLACEHOLDER__', repr(target))
    compile(src, name, 'exec')
    return src


class Pipeline:
    def __init__(self, a, root, source, target, blender):
        self.a, self.root, self.source, self.target, self.blender = a, root, source, target, blender
        self.work = root / 'runs' / a.product_id / a.submodel / a.run_id
        require(self.work.resolve().is_relative_to(root / 'runs'), 'Invalid workspace')
        self.scripts = self.work / 'scripts'
        self.normal = self.work / 'models' / 'normal' / a.submodel
        self.errors = self.work / 'models' / 'errors_v4' / a.submodel
        self.blends = self.work / 'models' / 'blend_42'
        self.dataset = self.work / 'dataset' / 'train_v2'
        self.state_path = self.work / 'pipeline_state.json'
        self.ldraw = Path(a.ldraw or root / 'assets' / 'ldraw').expanduser().resolve()
        self.shadow = Path(a.shadow or root / 'assets' / 'shadow').expanduser().resolve()
        require((self.ldraw / 'parts').is_dir() and (self.ldraw / 'p').is_dir() and nonempty(self.ldraw / 'LDConfig.ldr'), f'LDraw 라이브러리 불완전: {self.ldraw}')
        require((self.shadow / 'parts').is_dir(), f'Shadow 라이브러리 누락: {self.shadow}')
        require(all(nonempty(root / 'scripts' / f) for f in FILES), '필수 스크립트가 누락되었습니다: ' + ', '.join(f for f in FILES if not nonempty(root / 'scripts' / f)))
        # Prepare all patches before creating any workspace.
        self.patched = {f: patch(f, (root/'scripts'/f).read_text(encoding='utf-8-sig'), a, target, blender) for f in FILES}
        self.signature = dict(input_sha256=sha(source), product_id=a.product_id, submodel=a.submodel,
                              target=target, views=a.views, resolution=a.resolution, samples=a.samples,
                              limit=a.limit, max_move=a.max_move, seed_base=a.seed_base,
                              blender=str(blender), blenderproc=a.blenderproc, python=sys.executable,
                              ldraw=str(self.ldraw), shadow=str(self.shadow),
                              scripts={f: hashlib.sha256(s.encode()).hexdigest() for f,s in self.patched.items()})

    def prepare(self):
        if self.work.exists():
            require(self.state_path.is_file(), f'관리 상태 파일이 없는 기존 폴더입니다. 새 --run-id 사용: {self.work}')
            self.state = read_json(self.state_path)
            require(self.state['signature'] == self.signature, '입력/설정/스크립트 변경 감지. 새 --run-id를 사용하세요.')
            require(sha(self.work/'input.mpd') == self.signature['input_sha256'], '작업 MPD가 변경되었습니다.')
            for f, digest in self.signature['scripts'].items():
                require(sha(self.scripts/f) == digest, f'작업 스크립트 변경: {f}')
            for name, path in [('ldraw', self.ldraw), ('shadow', self.shadow)]:
                require((self.work/'assets'/name).resolve() == path, f'라이브러리 경로 변경: {name}')
        else:
            self.scripts.mkdir(parents=True)
            shutil.copy2(self.source, self.work/'input.mpd')
            (self.work/'assets').mkdir()
            for name, path in [('ldraw', self.ldraw), ('shadow', self.shadow)]:
                (self.work/'assets'/name).symlink_to(path, target_is_directory=True)
            for f, s in self.patched.items():
                (self.scripts/f).write_text(s, encoding='utf-8')
            self.state = {'signature': self.signature, 'done': {}}
            self.save()
        print('[WORKSPACE]', self.work, flush=True)

    def save(self):
        write_json(self.state_path, self.state)

    def run_cmd(self, name, cmd):
        log = self.work/'logs'/f'{name}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = list(map(str, cmd))
        print('[RUN]', name, '| log:', log, flush=True)
        with log.open('a', encoding='utf-8') as out:
            out.write('\n$ '+repr(cmd)+'\n'); out.flush()
            with subprocess.Popen(cmd, cwd=self.work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1) as proc:
                try:
                    for line in proc.stdout:
                        out.write(line); out.flush()
                        print(line, end='', flush=True)
                    if proc.wait():
                        raise RuntimeError(f'실행 실패 ({proc.returncode}): {name}. 로그: {log}')
                except KeyboardInterrupt:
                    proc.terminate()
                    proc.wait()
                    raise

    def py(self, name, script, *args):
        self.run_cmd(name, [sys.executable, '-u', self.scripts/script, *args])

    def steps(self):
        numbers = sorted(int(p.stem.split('_')[-1]) for p in self.normal.glob('step_*.mpd') if nonempty(p))
        require(numbers and numbers == list(range(1, len(numbers)+1)), '정상 단계 누락 또는 불연속')
        return numbers

    def labels(self, allow_empty=False):
        paths = sorted(self.errors.glob('step_*/*/label.json'))
        require(paths or allow_empty, '오류 모델이 생성되지 않았습니다. 결합점 지원 및 오류 생성 로그 확인 필요.')
        require({p.parent for p in paths} == {p.parent for p in self.errors.glob('step_*/*/model.mpd')}, '오류 MPD와 라벨 불일치')
        steps = set(self.steps())
        for p in paths:
            d = read_json(p)
            require(d['product_id']==self.a.product_id and d['submodel']==self.a.submodel, f'제품 메타데이터 불일치: {p}')
            require(d['target_step'] in steps and p.parent.parent.name == f"step_{d['target_step']:03d}", f'단계 불일치: {p}')
            require(d['error_type'] in TYPES and re.fullmatch(d['error_type']+r'_\d+',p.parent.name) and nonempty(p.parent/'model.mpd'), f'오류 모델 불일치: {p}')
        return paths

    def asset(self, stage, step):
        dirs = {'parts':('parsed_parts',''), 'snaps':('parsed_snaps','_snaps'), 'connectivity':('connectivity','_connections')}
        folder, suffix = dirs[stage]
        return self.work/'assets'/folder/f'{self.a.submodel}_step_{step:03d}{suffix}.json'

    def check(self, stage):
        if stage == 'split': return len(self.steps())
        if stage in ('parts','snaps','connectivity'):
            for step in self.steps():
                p = self.asset(stage,step)
                d = read_json(p)
                require(bool(d), f'빈 분석 결과: {p}')
            return len(self.steps())
        labels = self.labels()
        if stage == 'errors': return len(labels)
        if stage == 'convert':
            expected = {self.blends/'normal'/self.a.submodel/f'step_{s:03d}.blend' for s in self.steps()}
            expected |= {self.blends/'errors'/self.a.submodel/p.parent.parent.name/f'{p.parent.name}.blend' for p in labels}
            require(all(nonempty(p) for p in expected), 'BLEND 파일 누락 또는 빈 파일')
            summary = read_json(self.work/'logs'/'blend_conversion_42'/'summary.json')
            require(summary['failed']==0 and summary['success']==len(expected), 'BLEND 변환 요약 불일치')
            return len(expected)
        if stage in ('render','validate'):
            count = len(labels)*self.a.views*2
            summary = read_json(self.dataset/'render_summary.json')
            require(len(summary)==len(labels), '렌더링 요약 개수 불일치')
            require(len(list(self.dataset.rglob('rgb.png')))==count, 'RGB 개수 불일치')
            for p in labels:
                for variant in ('normal','error'):
                    for i in range(self.a.views):
                        view = self.dataset/p.parent.parent.name/p.parent.name/variant/f'view_{i:04d}'
                        require(all(nonempty(view/f) for f in REQUIRED), f'렌더링 결과 누락: {view}')
            if stage == 'validate':
                report = read_json(self.work/'results'/'validation'/'validation_v2.json')
                require(report['status']=='PASS', '전체 데이터 검증 FAIL: results/validation/validation_v2.json 확인')
            return count
        raise RuntimeError(stage)

    def execute(self, stage):
        if stage == 'split':
            self.py('split','split_steps.py')
        elif stage in ('parts','snaps','connectivity'):
            scripts = {'parts':'parse_parts.py','snaps':'parse_snaps.py','connectivity':'connectivity.py'}
            for s in self.steps():
                self.py(f'{stage}_{s:03d}',scripts[stage],'--step',s)
        elif stage == 'errors':
            completed = self.state.setdefault('error_steps', {})
            for s in self.steps():
                folder = self.errors/f'step_{s:03d}'
                collision = self.work/'assets'/'collision'/f'{self.a.submodel}_step_{s:03d}_collision.json'
                if str(s) in completed:
                    actual = {str(p.relative_to(folder)):sha(p) for p in folder.glob('*/*') if p.is_file()}
                    require(actual==completed[str(s)] and nonempty(collision), f'완료 오류 단계 파일 변경: {s}. 새 run-id를 사용하세요.')
                    continue
                # A stopped error generation may leave stale candidates; quarantine only
                # this run's incomplete step, never delete the original project files.
                if folder.exists():
                    recovery = self.work/'logs'/'recovery'/f'step_{s:03d}_{time.time_ns()}'
                    recovery.parent.mkdir(parents=True, exist_ok=True)
                    folder.rename(recovery)
                self.run_cmd(f'errors_{s:03d}', [self.blender,'-b','--python-exit-code','1','--python',self.scripts/'generate_errors_v4.py','--','--step',s,'--limit',self.a.limit,'--max-move',self.a.max_move])
                require(nonempty(collision), f'충돌 검사 결과 누락: {s}')
                self.labels(allow_empty=True)
                completed[str(s)] = {str(p.relative_to(folder)):sha(p) for p in folder.glob('*/*') if p.is_file()}
                self.save()
        elif stage == 'convert':
            self.py('convert','batch_convert_models_42.py')
            self.check('convert')
            # Check that all converted files can actually be opened by Blender 4.2.1.
            expression = (
                'import bpy; from pathlib import Path\n'
                'root = Path(' + repr(str(self.blends)) + ')\n'
                'files = sorted(root.rglob("*.blend"))\n'
                'for path in files:\n'
                '    with bpy.data.libraries.load(str(path)) as (src, dst):\n'
                '        if not src.objects: raise RuntimeError(str(path) + " has no objects")\n'
                '    print("[READABLE]", path)\n'
                'print("Readable BLEND files:", len(files))\n'
            )
            self.run_cmd('check_blends', [self.blender, '-b', '--python-exit-code', '1', '--python-expr', expression])
        elif stage == 'render':
            self.py('render','batch_render_v2.py')
        elif stage == 'validate':
            self.py('validate','validate_dataset_v2.py')

    def run(self):
        self.prepare()
        # Linux/macOS lock: prevents simultaneous writers to the same run.
        import fcntl
        with (self.work/'pipeline.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.state = read_json(self.state_path)
            for idx, stage in enumerate(STAGES, 1):
                if stage in self.state['done']:
                    count = self.check(stage)
                    require(count==self.state['done'][stage], f'완료 단계 변경: {stage}')
                    print(f'[SKIP {idx}/{len(STAGES)}] {stage}: {count}', flush=True)
                else:
                    print(f'[{idx}/{len(STAGES)}] {stage}', flush=True)
                    self.execute(stage)
                    count = self.check(stage)
                    self.state['done'][stage] = count
                    self.save()
                    print(f'[PASS] {stage}: {count}', flush=True)
                if self.a.stop_after == stage:
                    break
            print('[OUTPUT]', self.work, flush=True)
            if 'validate' in self.state['done']:
                print('[COMPLETE] RGB:', self.state['done']['render'], '| dataset:', self.dataset, flush=True)
                print('라벨 무결성 검사 통과. 물리적 유효성/공식 단계/실제 사진 성능은 별도 검증 필요.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--product-id')
    p.add_argument('--submodel', default='main', help='출력 식별자; MPD 내부 이름은 --target')
    p.add_argument('--target', help='MPD 내부의 정확한 0 FILE 이름; 기본 첫 번째 모델')
    p.add_argument('--list-models', action='store_true')
    p.add_argument('--run-id', default='v2')
    p.add_argument('--views', type=int, default=20)
    p.add_argument('--resolution', type=int, default=512)
    p.add_argument('--samples', type=int, default=32)
    p.add_argument('--limit', type=int, default=5, help='단계별 오류 종류당 최대 후보 수')
    p.add_argument('--max-move', type=float, default=60)
    p.add_argument('--seed-base', type=int)
    p.add_argument('--ldraw', type=Path)
    p.add_argument('--shadow', type=Path)
    p.add_argument('--blender', default=MAC_BLENDER)
    p.add_argument('--blenderproc', default='blenderproc')
    p.add_argument('--prepare', action='store_true', help='스크립트 준비만 하고 실제 실행하지 않음')
    p.add_argument('--stop-after', choices=STAGES, default='validate')
    a = p.parse_args()
    root = a.project_root.expanduser().resolve()
    source = a.input.expanduser().resolve()
    require(nonempty(source) and source.suffix.lower()=='.mpd', f'입력 MPD 확인: {source}')
    names = model_names(source)
    if a.list_models:
        for name in names: print(name)
        return
    require(a.product_id, '--product-id 필요')
    for value in (a.product_id,a.submodel,a.run_id):
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',value), f'잘못된 식별자: {value}')
    require(min(a.views,a.resolution,a.samples,a.limit)>0 and a.max_move>0, '설정값은 양수여야 합니다.')
    target = a.target or names[0]
    target = next((n for n in names if n.lower()==target.lower()), None)
    require(target and not target.lower().endswith('.dat'), '대상 모델을 찾지 못했습니다. --list-models 사용')
    if a.seed_base is None:
        a.seed_base = int(hashlib.sha256(f'{a.product_id}/{a.submodel}'.encode()).hexdigest()[:7],16)
    require(a.seed_base>=0, 'seed-base must be nonnegative')
    blender = Path(a.blender).expanduser().resolve()
    require(blender.is_file(), f'Blender 실행 파일 없음: {blender}')
    version = subprocess.check_output([str(blender),'--version'],text=True).splitlines()[0]
    require(re.match(r'^Blender 4\.2\.1(?:\s|$)', version), f'Blender 4.2.1 필요: {version}')
    bp = shutil.which(a.blenderproc)
    require(bp, f'BlenderProc 실행 파일 없음: {a.blenderproc}')
    a.blenderproc = str(Path(bp).absolute())
    import numpy
    from PIL import Image
    print('[TARGET]',target,'|',version,flush=True)
    runner = Pipeline(a,root,source,target,blender)
    if a.prepare:
        runner.prepare()
        print('[PREPARED] 실행하지 않았습니다. --prepare를 빼고 재실행하세요.')
    else:
        runner.run()


if __name__=='__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print('[FAIL]',exc,file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print('\n[STOP] 동일 명령으로 재개하세요.',file=sys.stderr)
        sys.exit(130)
