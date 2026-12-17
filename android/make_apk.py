import hashlib, pathlib
root = pathlib.Path(__file__).resolve().parent
target = root / 'RIBOO-v101.apk'
data = b''.join((root / f'RIBOO-v101.{n:02d}.part').read_bytes() for n in range(1,6))
if hashlib.sha256(data).hexdigest() != '16cbcf2167c364a64ba01598225c1fd7baf7ec30fd4f56fff6416451d9554375':
    raise ValueError('Corrupt download, check all five parts')
with target.open('xb') as f: f.write(data)
print('RIBOO-v101.apk verified')
