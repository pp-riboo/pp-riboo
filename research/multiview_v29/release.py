"""Package only a development-selected, frozen research model and normal supports."""
from run import *
def main():
    lock=read(OUT/'frozen.json');arm=lock['selected_arm'];assert sha(OUT/(arm+'.pt'))==lock['checkpoints'][arm]
    banks=read(AREA/'banks.json');banks={c:v for c,v in banks.items() if not c.startswith('MB:')}
    synthetic=[r for r in read(ROOT/'research/omr_error_v27/records.json') if r['source']=='synthetic_omr' and r['label']==0 and r['category']=='OMR21340-panel-0']
    synthetic.sort(key=lambda r:hashlib.sha256(('v29/ref/'+r['image']).encode()).hexdigest());banks['OMR21340-manual-book2']=[r['image'] for r in synthetic[:12]]
    path=AREA/'runtime-reference-plan.json'
    if path.exists():assert read(path)==banks
    else:write(path,banks)
    ck=torch.load(OUT/(arm+'.pt'),weights_only=True);net=Net().cuda().eval();net.load_state_dict(ck['state']);k=read(AREA/'protocol.json')['reference_count'][arm];f=Features();meta={}
    for c,refs in banks.items():
        cal=calibration(net,f.calibration({c:refs},k))[c]
        name='bank-'+c+'.pt';torch.save(dict(items=[f.image(p) for p in refs],calibration=cal),OUT/name)
        meta[c]=dict(file=name,sha256=sha(OUT/name),count=len(refs),normal_inputs=[dict(path=p,sha256=sha(ROOT/p)) for p in refs])
    enc=ROOT/'research/lego_mad_v2/weights/resnet18-f37072fd.pth'
    write(OUT/'manifest.json',dict(id='lego-multiview-v29-experimental',title='v29 다중 시점 비교 · 연구 전용 · 승인 금지',domain='lego_multiview_v29',model_version='v29-'+arm,data_version='MAD-real-plus-new-MobileBrick-96',license='MAD CC BY-NC-SA 4.0; MobileBrick public research source (repository MIT); OMR/parts source terms; ImageNet weights',checkpoint=arm+'.pt',checkpoint_sha256=sha(OUT/(arm+'.pt')),encoder_path=enc.relative_to(ROOT).as_posix(),encoder_sha256=sha(enc),core_sha256=sha(AREA/'core.py'),reference_count=k,banks=meta,expected_state_ids=list(meta),context_label='정상 다중 시점 참조가 준비된 연구 대상',limitations=['연구 점수이며 누락 확률이 아닙니다. 기본 가이드 승인과 분리됩니다.','MAD 실제 누락 시험은 과거 자료 재사용입니다. MobileBrick 새 사진은 정상 참조 일관성만 검사하며 오류 정답은 없습니다.','대상의 정상 다중 시점 사진을 미리 제공해야 합니다. 미등록 작품 자동 인식·부품 ID·수정 동작은 미완성입니다.','정렬은 시점 검색과 국소 특징 비교이며 검증된 3D 자세가 아닙니다.']))
    print('Released experimental bundle',arm,flush=True)
if __name__=='__main__':main()
