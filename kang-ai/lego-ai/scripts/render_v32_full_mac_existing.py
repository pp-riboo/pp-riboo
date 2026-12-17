#!/usr/bin/env python3
"""Render existing V3.2 full geometry on Mac; never invoke the geometry builder.
Requires the previously released full-generation + Mac + launch-fix packages.
Does not modify their code, so an existing run contract can be resumed unchanged.
"""
from __future__ import annotations
import argparse
import collections
import fcntl
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'v32_full'
sys.path.insert(0, str(HERE))
import generate as g
from v3.render_common import read, digest, require


def load_verified_plan():
    p = read(g.PLAN)
    require(p['plan_sha256'] == digest({k: v for k, v in p.items() if k != 'plan_sha256'}), 'Plan SHA-256 mismatch')
    require(p['profile']['profile_id'] == g.PROFILE and p['profile']['resolution'] == 512 and p['summary']['max_unique_rgb_images'] == 9984, 'Wrong full plan')
    stages = p['stages']
    require(len(stages) == 312 and len({s['stage_id'] for s in stages}) == 312, 'Expected 312 distinct stages')
    require(dict(collections.Counter(s['stage_id'].rsplit('/', 1)[0] for s in stages)) == g.EXPECTED, 'Unexpected assembly scope')
    for s in stages:
        require(s['stage_id'] == f"{s['product_id']}/{s['assembly_id']}/step_{s['step']:03d}", 'Invalid stage ID')
    return p


def completed_geometry_report(plan):
    reports = sorted((g.RUNS / g.PROFILE).glob('geometry_report_convert_*.json'), key=lambda p: p.name, reverse=True)
    require(bool(reports), 'No completed conversion report; existing geometry cannot be reused safely')
    for path in reports:
        r = read(path)
        if r.get('plan_sha256') != plan['plan_sha256']:
            continue
        # Latest finished report for the identical plan must pass, not merely an older report.
        rows = r.get('assemblies', [])
        require(r.get('status') == 'PASS' and r.get('stop_after') == 'convert' and len(rows) == len(g.EXPECTED) and {x['assembly'] for x in rows} == set(g.EXPECTED) and all(x.get('status') == 'PASS' for x in rows), 'Latest matching conversion report did not pass: ' + str(path))
        print('[EXISTING GEOMETRY REPORT PASS]', path, flush=True)
        return path
    raise RuntimeError('No conversion report matches the saved plan')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', default='full_v32_312_mac_fix')
    p.add_argument('--blender', type=Path, default=g.MAC_BLENDER)
    p.add_argument('--blenderproc', default='blenderproc')
    p.add_argument('--temp-dir', type=Path, default=Path('/tmp') / ('lego_v32_' + str(os.getuid())))
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    require(sys.platform == 'darwin', 'Mac-only entry point; use a separate port for Windows')
    require(re.fullmatch(r'full_v32_[A-Za-z0-9_-]+', a.run_id) is not None, 'Invalid full run ID')
    # The existing Mac launch-fix runner is mandatory.
    require(hasattr(g.render, 'BlenderWorkerFailure') and hasattr(g.render, 'blenderproc_command'), 'Install the Mac launch-fix package first')
    with (g.RESULTS / 'full_generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = load_verified_plan()
        completed_geometry_report(plan)
        a.blender = a.blender.expanduser().resolve()
        a.blenderproc = shutil.which(a.blenderproc)
        g.mac_env(a)
        # Confirm the precise managed Blender path, not custom Blender.app.
        cmd = g.render.blenderproc_command(a.blenderproc, HERE / 'v3/render_rgbd_v32_worker.py')
        require('--blender-install-path' in cmd and '--custom-blender-path' not in cmd, 'Mac launch-fix not installed')
        print('[RENDER ONLY PREFLIGHT PASS] No MPD/Shadow/LDraw regeneration or library scan', flush=True)
        if a.preflight_only:
            return 0
        # render_all -> process_stage keeps geometry locks, plan/source SHA checks,
        # conversion-report checks, canonical cache contracts and per-task hashes.
        # No build_geometry_v3 subprocess, no mutation of geometry state.
        return g.render_all(a, plan, 0)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('[STOP] Resume with the same code and run ID.', file=sys.stderr)
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print('[FAIL]', exc, file=sys.stderr)
        sys.exit(1)
