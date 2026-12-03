"""Download only explicitly selected ZIP members, verifying CRC32 and preserving provenance."""
from pathlib import Path
import hashlib, json, shutil, struct, subprocess, zlib

ROOT = Path(__file__).resolve().parent
URL = 'https://www.lsta.media.kyoto-u.ac.jp/resource/data/EgoOops/videos-processed-720p.zip'
ARCHIVE_SIZE = 5624517940

def curl_range(start, end, target):
    subprocess.run(['curl.exe', '--fail', '--silent', '--show-error', '--retry', '2', '--max-time', '300',
                    '--range', f'{start}-{end}', URL, '--output', str(target)], check=True)
    if target.stat().st_size != end-start+1:
        raise ValueError('Range response length differs; refusing full-file download')

def main():
    ann = ROOT.parent/'origami_errors'/'EgoOops-annotations'
    for src, name in [(ann/'meta'/'metadata.json','metadata.json'),
                      (ann/'meta'/'mistake_classes.json','mistake_classes.json'),(ann/'LICENSE','LICENSE-EgoOops')]:
        shutil.copyfile(src, ROOT/name)
    entries = json.loads((ROOT/'zip-index.json').read_text())
    selected = [r for r in entries if r['name'].endswith('.MP4') and '/cardboard/' not in r['name']]
    assert len(selected)==40 and sum(r['compressed'] for r in selected)<2_000_000_000
    manifest=[]
    for row in selected:
        parts=Path(row['name']).parts
        target=ROOT/'videos'/parts[-2]/parts[-1]
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            header=ROOT/'member-header.bin'
            curl_range(row['offset'],row['offset']+255,header)
            head=header.read_bytes()
            assert head[:4]==b'PK\x03\x04'
            name_len,extra_len=struct.unpack_from('<HH',head,26)
            start=row['offset']+30+name_len+extra_len
            raw=ROOT/'member-compressed.bin'
            curl_range(start,start+row['compressed']-1,raw)
            decompressor=zlib.decompressobj(-15)
            crc=0; size=0
            with raw.open('rb') as source, target.open('wb') as dest:
                while chunk:=source.read(1024*1024):
                    plain=decompressor.decompress(chunk); dest.write(plain)
                    crc=zlib.crc32(plain,crc); size+=len(plain)
                plain=decompressor.flush(); dest.write(plain)
                crc=zlib.crc32(plain,crc); size+=len(plain)
            assert size==row['size'] and crc==row['crc32'], 'ZIP member integrity failure'
            raw.unlink()
        data=target.read_bytes()
        assert len(data)==row['size'] and zlib.crc32(data)==row['crc32']
        manifest.append({**row,'path':target.relative_to(ROOT).as_posix(),'sha256':hashlib.sha256(data).hexdigest()})
        (ROOT/'video-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(f'{len(manifest)}/{len(selected)} {target.name} {len(data)} bytes',flush=True)
    (ROOT/'source.json').write_text(json.dumps({
        'dataset':'EgoOops','license':'CC-BY-SA-4.0','attribution':'Yuto Haneji et al., Kyoto University, EgoOops (ICCVW 2025)',
        'project_url':'https://y-haneji.github.io/EgoOops-project-page/',
        'annotations_url':'https://github.com/Y-Haneji/EgoOops-annotations',
        'paper_url':'https://arxiv.org/html/2410.05343v3','archive_url':URL,'archive_size_bytes':ARCHIVE_SIZE,
        'downloaded_compressed_video_bytes':sum(r['compressed'] for r in selected),
        'video_count':len(manifest),'selection':'All 40 non-cardboard videos. Cardboard excluded before decoding due transfer budget.',
        'participant_ids':'Not supplied by downloaded metadata; only video-disjoint evaluation can be asserted.',
        'metadata_sha256':hashlib.sha256((ROOT/'metadata.json').read_bytes()).hexdigest(),
        'retrieved_date':'2026-11-27','modifications':'Selected videos; later sampled RGB frames and fitted research classifier. Original annotations retained.',
        'zip_index_sha256':hashlib.sha256((ROOT/'zip-index.json').read_bytes()).hexdigest(),
        'pretrained_encoder':{'name':'torchvision MobileNetV3-Small IMAGENET1K_V1',
            'url':'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth',
            'sha256':'047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f',
            'terms':'Torchvision code BSD-3-Clause. Pretrained weights may be subject to original ImageNet dataset terms; research use here.',
            'terms_url':'https://github.com/pytorch/vision#models'},
        'decoder':{'package':'av','version':'19.0.2','license':'BSD-3-Clause','source':'https://github.com/PyAV-Org/PyAV',
                   'notes':'Wheel bundles FFmpeg libraries; preserve their separate conditions when redistributing.'}
    },indent=2),encoding='utf-8')

if __name__=='__main__': main()
