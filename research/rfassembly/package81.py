"""Deliver only the signed preview, public-safe instructions and synthetic walkthrough. Never export reference photos."""
from build81 import W,OUT,A
from pathlib import Path
import os,hashlib,re,sys,json
D=W/'dist'/'Riboo-31146-v81'
APK=OUT/'yaneodo-dev.apk'
V=A/'private/v81'
DIG='1e21eb0b57cbe06d71b9340803a416acfa9f35d104c16a42319c9921bbaa6b81'
def put(name,b):
    assert D.resolve()==D and D.is_relative_to(W/'dist') and re.fullmatch(r'[A-Za-z0-9_.-]+',name)
    p=D/name
    assert p.resolve()==p and p.parent==D
    if p.exists():
        assert p.read_bytes()==b,'do not replace earlier files'
    else:
        with p.open('xb')as f:f.write(b)
    assert p.read_bytes()==b
    print(name,len(b),flush=True)
def init():
    assert D.resolve()==D
    data=APK.read_bytes()
    assert hashlib.sha256(data).hexdigest()==DIG
    D.mkdir(exist_ok=True)
    put('Riboo-31146-v81.apk',data)
    put('Start-31146-USB.cmd',b'@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\nif not exist "..\\..\\research\\rfassembly\\Start-31146-USB.cmd" (\r\n echo Run this launcher from the original Riboo project folder.\r\n pause\r\n exit /b 1\r\n)\r\ncall "..\\..\\research\\rfassembly\\Start-31146-USB.cmd"\r\nendlocal\r\n')
    put('SHA256.txt',(DIG+'  Riboo-31146-v81.apk\n').encode('ascii'))
if __name__=='__main__':init()
