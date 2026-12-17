import hashlib, pathlib
root = pathlib.Path(__file__).resolve().parent
target = root / 'RIBOO-v98.apk'
data = b''.join((root / f'RIBOO-v98.{n:02d}.part').read_bytes() for n in range(1,6))
if hashlib.sha256(data).hexdigest() != 'fb9b79e3cb25600f21de66b11ec913e7afaa21ea196a6565977f91c47bb48895':
    raise ValueError('Corrupt download, check all five parts')
with target.open('xb') as f: f.write(data)
print('RIBOO-v98.apk verified')
