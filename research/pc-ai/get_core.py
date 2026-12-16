"""Download and verify only the published Team v1 asset, never execute embedded scripts."""
import hashlib,subprocess,zipfile,json,shutil
from pathlib import Path
d=json.loads(Path(__file__).with_name('checksums.json').read_bytes())
archive=Path('Riboo-Team-v1.zip')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    if not archive.exists():
        part=archive.with_suffix('.part')
        if part.exists():raise FileExistsError('Check existing partial ZIP before retry')
        subprocess.run(['curl','-q','--proto','=https','-fSL','--retry','2','-o',str(part),
         'https://github.com/pp-riboo/pp-riboo/releases/download/riboo-team-v1/Riboo-Team-v1.zip'],check=True)
        if sha(part)!=d['team_zip']:raise ValueError('ZIP hash mismatch')
        part.rename(archive)
    if sha(archive)!=d['team_zip']:raise ValueError('ZIP hash mismatch')
    target=Path('Core')
    if target.exists():raise FileExistsError('Core already exists. Run python verify.py Core')
    target.mkdir()
    with zipfile.ZipFile(archive) as z:
        for key,h in d['files'].items():
            path=Path(key)
            if not path.resolve().is_relative_to(target.resolve()):raise ValueError('unexpected file')
            path.parent.mkdir(exist_ok=True,parents=True)
            with z.open(key) as src,path.open('xb') as dest:shutil.copyfileobj(src,dest)
            if sha(path)!=h:raise ValueError('bad file '+key)
    print('Verified Core',len(d['files']))
if __name__=='__main__':main()
