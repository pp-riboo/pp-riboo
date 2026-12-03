"""Validate all original blobs, decode canonical display pixels, retain no raw EXIF."""
from pathlib import Path
import hashlib
import urllib.request
from PIL import Image
import numpy as np
from preprocess import HERE,RESEARCH,read,write,sha,pixel_sha,decode,save_clean_png,validate_protocol


def git_blob(blob):
    return hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()


def acquire():
    protocol, lock=validate_protocol()
    completed=HERE/'acquisition.json';progress_path=HERE/'acquisition-progress.json'
    if completed.exists():
        result=read(completed);assert result['protocol_sha256']==lock['protocol_sha256']
        for row in result['rows']:assert sha(RESEARCH/row['image'])==row['processed_sha256']
        return result['rows']
    if progress_path.exists():
        progress=read(progress_path);assert progress['protocol_sha256']==lock['protocol_sha256']
    else:
        progress=dict(protocol_sha256=lock['protocol_sha256'],rows=[],network_budget_reserved=0,
                      network_bytes_observed=0,raw_local_reused=0,failed_attempts=0)
        write(progress_path,progress)
    destination=HERE/'eval-images';destination.mkdir(exist_ok=True)
    done={row['id']:row for row in progress['rows']}
    for case in protocol['cases']:
        if case['id'] in done:
            assert sha(RESEARCH/done[case['id']]['image'])==done[case['id']]['processed_sha256']
            continue
        assert sha(HERE/'protocol.json')==lock['protocol_sha256']
        local=RESEARCH/'external_v18/public/pixie'/case['source']
        blob=None;origin=None
        if local.is_file():
            candidate=local.read_bytes()
            if len(candidate)==case['original_size'] and git_blob(candidate)==case['original_blob_sha']:
                blob=candidate;origin='validated_existing_project_raw';progress['raw_local_reused']+=1
        if blob is None:
            progress['network_budget_reserved']+=case['original_size']
            assert progress['network_budget_reserved']<=protocol['network_budget_reserved_cap_bytes']
            write(progress_path,progress)
            url='https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/'+protocol['original_commit']+'/'+case['source']
            try:
                with urllib.request.urlopen(url,timeout=40) as response:blob=response.read(case['original_size']+1)
                progress['network_bytes_observed']+=len(blob)
            except Exception:
                progress['failed_attempts']+=1;write(progress_path,progress);raise
            origin='anonymous_pinned_public_download'
        assert len(blob)==case['original_size'] and git_blob(blob)==case['original_blob_sha']
        calibration=read(RESEARCH/'resources_v42/sources'/f'{case["model"]}-calibration.json')
        rgb,intrinsic,metadata=decode(blob,calibration,previous_dimensions_wh=case['previous_dimensions_wh'])
        path=destination/(case['id']+'.png');save_clean_png(path,rgb)
        old_path=RESEARCH/case['previous_image'];assert sha(old_path)==case['previous_image_sha256']
        previous_rgb=np.array(Image.open(old_path).convert('RGB'))
        same_pixels=pixel_sha(rgb)==pixel_sha(previous_rgb)
        same_K=bool(np.array_equal(intrinsic,np.asarray(case['previous_intrinsic'])))
        orientation_unchanged=metadata['exif_orientation'] in [None,1]
        if orientation_unchanged:
            assert same_pixels and same_K, 'Orientation1/absent must reproduce old processed pixels and K'
        row=dict(case,image=path.relative_to(RESEARCH).as_posix(),intrinsic=intrinsic.tolist(),
            processed_sha256=sha(path),pixel_sha256=pixel_sha(rgb),previous_pixel_sha256=pixel_sha(previous_rgb),
            processed_pixels_unchanged=same_pixels,intrinsic_unchanged=same_K,
            metadata_orientation_unchanged=orientation_unchanged,exif_removed=True,
            original_blob_verified=True,original_origin=origin,**metadata)
        progress['rows'].append(row);done[row['id']]=row;write(progress_path,progress)
        print('Canonical display RGB',len(progress['rows']),'/',len(protocol['cases']),
              'orientation',metadata['exif_orientation'],'unchanged',same_pixels and same_K,flush=True)
    assert len(progress['rows'])==112
    counts={str(code):sum(r['exif_orientation']==code for r in progress['rows'])
            for code in [None,1,2,3,4,5,6,7,8]}
    result=dict(progress,orientation_counts=counts,
        metadata_orientation_unchanged_count=sum(r['metadata_orientation_unchanged'] for r in progress['rows']),
        processed_pixels_unchanged_count=sum(r['processed_pixels_unchanged'] for r in progress['rows']),
        posthoc_convention_sensitivity=True,independent_validation=False,
        provider_K_GT_display_convention_verified=False,raw_files_persisted=False,new_gt_read=False)
    write(completed,result)
    return result['rows']


if __name__=='__main__':acquire()
