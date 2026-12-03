"""Check new experiment model dependencies before learning/inference.

Opt-in for new pipelines. Frozen historical experiments are not rewritten.
This checks provenance compatibility, NOT model accuracy or app approval.
"""
import argparse
import hashlib
import json
from pathlib import Path


def validate_contract(contract, root):
    root = Path(root).resolve()
    if contract.get('schema_version') != 1:
        raise ValueError('Unsupported contract schema')
    components = contract.get('components', [])
    if not components:
        raise ValueError('No model components')
    nodes = {}
    for node in components:
        name = node.get('id')
        if not isinstance(name, str) or not name or name in nodes:
            raise ValueError('Missing/duplicate component identifier')
        nodes[name] = node
        relative = Path(node.get('checkpoint', ''))
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Checkpoint must be project-relative')
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'{name}: missing checkpoint within root')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != node.get('sha256'):
            raise ValueError(f'{name}: checkpoint hash mismatch')
        if not isinstance(node.get('output_schema'), str) or not node['output_schema']:
            raise ValueError(f'{name}: output feature schema required')
        if node.get('training_state') not in {'upstream_frozen', 'trained_head', 'finetuned_backbone'}:
            raise ValueError(f'{name}: distinguish frozen/head/backbone learning')
        if not isinstance(node.get('inputs'), dict):
            raise ValueError(f'{name}: explicit input producers required')
    for name, node in nodes.items():
        for source, expected in node['inputs'].items():
            if source not in nodes or not isinstance(expected, dict):
                raise ValueError(f'{name}: unknown input producer')
            active = nodes[source]
            if expected.get('sha256') != active['sha256'] or expected.get('output_schema') != active['output_schema']:
                raise ValueError(f'{name}: stale input producer {source}; retrain or explicitly validate a new bundle on development data')
    done, stack = set(), set()
    def visit(name):
        if name in stack:
            raise ValueError('Cyclic model input graph')
        if name in done:
            return
        stack.add(name)
        for source in nodes[name]['inputs']:
            visit(source)
        stack.remove(name); done.add(name)
    for name in nodes:
        visit(name)
    return {'passed': True, 'components':len(nodes), 'app_approval':False,
            'scope':'Declared feature producer compatibility only; not accuracy/actual-gradient certification'}


def feature_cache_key(inputs, preprocessing, sample_sha256, geometry_sha256=None):
    """Fingerprint ALL feature producers, preprocessing, sample and normal CAD."""
    if not inputs or not preprocessing or not sample_sha256:
        raise ValueError('Cache provenance is required')
    data = {'inputs':inputs,'preprocessing':preprocessing,'sample_sha256':sample_sha256,'geometry_sha256':geometry_sha256}
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    try:
        result=validate_contract(json.loads(args.manifest.read_text(encoding='utf-8')),args.root)
    except (ValueError, OSError, KeyError, TypeError) as error:
        # Do not echo caller paths or serialized input values.
        print(json.dumps({'passed':False,'error_type':type(error).__name__,'reason':'Model dependency contract failed; check local manifest.'}))
        raise SystemExit(2)
    print(json.dumps(result))


if __name__=='__main__':main()
