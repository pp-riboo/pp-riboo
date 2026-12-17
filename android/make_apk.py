import hashlib, pathlib
root = pathlib.Path(__file__).resolve().parent
target = root / 'RIBOO-v96.apk'
data = b''.join((root / f'RIBOO-v96.{n:02d}.part').read_bytes() for n in range(1,6))
if hashlib.sha256(data).hexdigest() != 'c614f9211e3c1d14e4c571aa834c8ac01b5d7c69a41da879d764f4a07a0bbae3':
    raise ValueError('Corrupt download, check all five parts')
with target.open('xb') as f: f.write(data)
print('RIBOO-v96.apk verified')
