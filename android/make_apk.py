import hashlib, pathlib
root = pathlib.Path(__file__).resolve().parent
target = root / 'RIBOO-v99.apk'
data = b''.join((root / f'RIBOO-v99.{n:02d}.part').read_bytes() for n in range(1,6))
if hashlib.sha256(data).hexdigest() != '74b7202f1a0d5e13e0ff540ec705b7b2a43dc10089a6b053525d81e3f293e24f':
    raise ValueError('Corrupt download, check all five parts')
with target.open('xb') as f: f.write(data)
print('RIBOO-v99.apk verified')
