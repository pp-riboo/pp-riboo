import hashlib, pathlib
root = pathlib.Path(__file__).resolve().parent
target = root / 'RIBOO-v100.apk'
data = b''.join((root / f'RIBOO-v100.{n:02d}.part').read_bytes() for n in range(1,6))
if hashlib.sha256(data).hexdigest() != 'bd21a09e2a92b35ceac186c9711c7d722ceb9fcf564ef9a0dd293ace327b9b6d':
    raise ValueError('Corrupt download, check all five parts')
with target.open('xb') as f: f.write(data)
print('RIBOO-v100.apk verified')
