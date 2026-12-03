"""Install the verified experimental bundle; never overwrite existing models."""
import argparse,hashlib,io,json,stat,urllib.request,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/pp-riboo/pp-riboo/releases/download/truck-real-v60-experimental/truck-real-v60-experimental.zip'
SHA256='6477f836b7d94271cbb09c404abada9a1d6767b0f92500c82d003051b686940e'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path);ap.add_argument('--directory',type=Path,default=ROOT/'models');args=ap.parse_args()
    target=args.directory.resolve();destination=target/'truck-real-v60'
    if destination.exists():raise SystemExit('Model directory already exists; no files overwritten.')
    if args.archive:data=args.archive.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=120) as response:data=response.read(110_000_001)
    if len(data)>110_000_000 or hashlib.sha256(data).hexdigest()!=SHA256:raise SystemExit('Archive checksum/size mismatch.')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members=z.infolist()
        if len(members)>100 or sum(i.file_size for i in members)>140_000_000:raise SystemExit('Unexpected archive size.')
        manifest=json.loads(z.read('truck-real-v60/MANIFEST.json'));declared={r['path']:r for r in manifest['files']};seen=set()
        for member in members:
            rel=PurePosixPath(member.filename)
            if rel.is_absolute() or '..' in rel.parts or '\\' in member.filename or rel.parts[0]!='truck-real-v60' or stat.S_ISLNK(member.external_attr>>16):raise SystemExit('Unsafe archive member.')
            name='/'.join(rel.parts[1:]);seen.add(name)
            if name=='MANIFEST.json':continue
            if name not in declared or hashlib.sha256(z.read(member)).hexdigest()!=declared[name]['sha256']:raise SystemExit('File integrity mismatch.')
        if seen!=set(declared)|{'MANIFEST.json'}:raise SystemExit('Unexpected manifest members.')
        for member in members:
            path=(target/member.filename).resolve()
            if not path.is_relative_to(destination):raise SystemExit('Unsafe extraction path.')
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(member))
    print('Experimental model installed. Automatic assembly approval remains disabled.')

if __name__=='__main__':main()
