"""Mac operator CLI. Run with Python 3.9+ from the extracted directory."""
import argparse, hashlib, re, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
HOST='ubuntu@13.125.241.136'
UPLOAD=['install98.py','jobs.py','device98.py','auth98.sql','baseline.sha256']
def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','apply','rollback'])
    p.add_argument('--key',type=Path,help='Existing EC2 SSH private key; omit for SSH agent/config')
    p.add_argument('--backup',help='Backup path printed by apply')
    args=p.parse_args()
    if args.mode=='rollback':
        if not re.fullmatch('/var/backups/riboo98-[0-9]{8}-[0-9]{6}',args.backup or ''):
            p.error('Use --backup /var/backups/riboo98-YYYYMMDD-HHMMSS')
        action='--rollback '+args.backup
    else:
        if args.backup:p.error('Backup is for rollback only')
        action='auto'+(' --apply' if args.mode=='apply' else '')
    opts=['-o','StrictHostKeyChecking=yes','-o','ForwardAgent=no','-o','ConnectTimeout=12']
    if args.key:
        key=args.key.expanduser().resolve(strict=True)
        if not key.is_file() or key.stat().st_mode&0o077 or key.suffix.lower()=='.zip' or key.name=='riboo-v5-device':
            p.error('Use the existing EC2 SSH key, private to your Mac user. Never use the app key.')
        opts+=['-o','IdentitiesOnly=yes','-i',str(key)]
    ssh=['ssh',*opts,HOST]
    manifest={n:h for h,n in (row.split() for row in (HERE/'SHA256SUMS').read_text().splitlines())}
    for name in UPLOAD+['smoke98.py']:
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=manifest[name]:
            sys.exit('Checksum mismatch: '+name)
    remote=subprocess.check_output(ssh+['umask 077; mktemp -d /tmp/riboo98.XXXXXXXXXX'],text=True).strip()
    if not re.fullmatch('/tmp/riboo98[.][a-zA-Z0-9]{10}',remote):sys.exit('Unexpected staging location')
    print('Remote staging:',remote,flush=True)
    subprocess.run(['scp',*opts,*[str(HERE/n) for n in UPLOAD],HOST+':'+remote+'/'],check=True)
    checks=''.join(manifest[n]+'  '+n+'\n' for n in UPLOAD)
    subprocess.run(ssh+['cd '+remote+' && sha256sum -c -'],input=checks,text=True,check=True)
    subprocess.run(ssh+['cd '+remote+' && sudo -n python3 -I -B install98.py '+action],check=True)
    if args.mode=='apply':
        print('Server restarted. Checking HTTPS from Mac. If this fails review the backup path above.',flush=True)
        subprocess.run([sys.executable,'-I','-B',str(HERE/'smoke98.py')],check=True)

if __name__=='__main__':main()

