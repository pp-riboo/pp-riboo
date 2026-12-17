import hashlib, pathlib
root = pathlib.Path(__file__).resolve().parent
target = root / 'RIBOO-v95.apk'
data = b''.join((root / f'RIBOO-v95.{n:02d}.part').read_bytes() for n in range(1,6))
if hashlib.sha256(data).hexdigest() != '5e5464e7d76f3bb7bd893e8030e9bc20498347ce83cc04a7f74925bef45486f1':
    raise ValueError('Corrupt download, check all five parts')
with target.open('xb') as f: f.write(data)
print('RIBOO-v95.apk verified')
