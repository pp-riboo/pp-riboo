#!/usr/bin/env python3
"""Phase 1: inspect MPDs and write deterministic V3 dataset plans only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from v3.config import load_catalog, load_profile
from v3.inspect_mpd import inspect, key
from v3.plan_dataset import build_plan

ROOT=Path(__file__).resolve().parents[2]


def write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    # Single-process planning only. Replace complete JSON atomically.
    import tempfile
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write('\n')
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def inspect_catalog(input_dir,catalog):
    files=sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower()=='.mpd')
    reports=[];errors=[];targets=[]
    by_file={}
    for f in files:
        if f.name.casefold() in by_file:
            errors.append(f'Duplicate case-insensitive filename: {f.name}')
            continue
        try:
            r=inspect(f);reports.append(r);by_file[f.name.casefold()]=r
        except (ValueError, OSError, RecursionError) as exc:
            errors.append(f'{f.name}: {exc}')
    known={s['source_file'].casefold() for s in catalog['sources']}
    unregistered=[r['source_file'] for r in reports if r['source_file'].casefold() not in known]
    for source in catalog['sources']:
        r=by_file.get(source['source_file'].casefold())
        if r is None:
            errors.append(f"Missing or invalid source: {source['source_file']}");continue
        by_target={key(m['name']):m for m in r['models']}
        for t in source['targets']:
            uid=f"{source['product_id']}/{t['assembly_id']}"
            m=by_target.get(key(t['target']))
            if m is None:
                errors.append(f'{uid}: target not found: {t["target"]}');continue
            if t['status']=='enabled' and (not m['has_multistage'] or not m['expanded_part_references']):
                errors.append(f'{uid}: enabled but no multistage assembly');continue
            if t['status']=='enabled' and r['unresolved_external_models']:
                errors.append(f'{uid}: unresolved external model references');continue
            targets.append({**t,**m,'target':m['name'],'uid':uid,'product_id':source['product_id'],
                            'source_file':r['source_file'],'source_sha256':r['sha256'],
                            'authors':r['authors'],'license_headers':r['license_headers']})
    enabled=[t for t in targets if t['status']=='enabled']
    return {'status':'FAIL' if errors else 'PASS','files_discovered':len(files),'files_parsed':len(reports),
            'product_groups':len({t['product_id'] for t in targets}), 'enabled_assemblies':len(enabled),
            'enabled_top_level_stages':sum(t['top_level_stages'] for t in enabled),
            'unregistered_files':unregistered,'errors':errors,'targets':targets,'mpd_reports':reports,
            'scope':'MPD syntax and catalog only. External LDraw/Shadow availability, Blender conversion, physical validity and official stages are not verified.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=ROOT/'assets'/'omr')
    p.add_argument('--catalog',type=Path,default=Path(__file__).with_name('products_v3.json'))
    p.add_argument('--config',type=Path,default=Path(__file__).with_name('profile.json'))
    p.add_argument('--output-dir',type=Path,default=ROOT/'results'/'v3_planning')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inspect-only',action='store_true')
    mode.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if not args.input_dir.is_dir():
        raise ValueError(f'Input directory not found: {args.input_dir}')
    catalog=load_catalog(args.catalog)
    report=inspect_catalog(args.input_dir,catalog)
    write_json(args.output_dir/'mpd_inspection.json',report)
    for t in report['targets']:
        print(f"[{t['status']:10s}] {t['uid']:28s} steps={t['top_level_stages']:3d} parts={t['expanded_part_references']:4d} max_added={t['max_parts_added_in_stage']:3d}")
    print(f"MPDs: {report['files_parsed']}/{report['files_discovered']}, product groups: {report['product_groups']}")
    print(f"Enabled assemblies: {report['enabled_assemblies']}, stages: {report['enabled_top_level_stages']}")
    if report['unregistered_files']:
        print('Unregistered MPDs (not planned):',report['unregistered_files'])
    for e in report['errors']:
        print('[ERROR]',e,file=sys.stderr)
    print('Inspection:',report['status'])
    if report['errors']:
        return 1
    if args.dry_run:
        profile=load_profile(args.config)
        plan=build_plan(report['targets'],profile)
        out=args.output_dir/f"{profile['profile_id']}_plan.json"
        write_json(out,plan)
        print(json.dumps(plan['summary'],indent=2))
        print('Plan SHA256:',plan['plan_sha256'])
        print('Saved:',out)
        print('PLAN_ONLY: no geometry, Blender or rendering executed.')
    return 0


if __name__=='__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print('[FAIL]',exc,file=sys.stderr)
        sys.exit(1)
