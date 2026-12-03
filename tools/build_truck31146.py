"""Build a documented partial reconstruction; never label it a downloaded OMR.

Only the first three truck steps have authored part transforms. PDF step numbers
are extracted separately; an OMR STEP marker is never assumed to match them.
"""
import hashlib
import json
from pathlib import Path
import pymupdf
from omr_import import Importer

ROOT = Path(__file__).resolve().parents[1]
AREA = ROOT / 'assets/guides/truck31146'
LIB = ROOT / 'assets/ldraw-public/7445329b39b9f28d23e0b4ee8121e9faddddc8fb'
RESOURCE = ROOT / 'unity/Assets/Yaneodo/Resources/Lego'
URL = 'https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6497655.pdf'
# Visual review: Unity top/bottom renders agree with official PDF pages 4-5.
# This flag applies only to the three authored steps, not the remaining set.
REVIEWED = True

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def instruction_index():
    pdf = AREA / 'sources/6497655.pdf'
    rows = []
    with pymupdf.open(pdf) as doc:
        for page in range(4, 66):
            component = 'truck' if page < 47 else 'helicopter'
            nums = set()
            for block in doc[page-1].get_text('dict')['blocks']:
                for line in block.get('lines', []):
                    for span in line['spans']:
                        if span['text'].strip().isdigit() and abs(span['size']-26)<.1:
                            nums.add(int(span['text']))
            for step in sorted(nums):
                rows.append(dict(id=f'{component}-{step:02}', component=component,
                    manual_step=step, pdf_pages=[page],
                    source_url=URL+f'#page={page}', model_key=None,
                    added_part_ids=[], mapping_status='not_mapped', ai_enabled=False))
    assert [r['manual_step'] for r in rows if r['component']=='truck']==list(range(1,64))
    assert [r['manual_step'] for r in rows if r['component']=='helicopter']==list(range(1,34))
    # Step 30 has a four-part inset assembly continuing onto page 62.
    next(r for r in rows if r['id']=='helicopter-30')['pdf_pages']=[61,62]
    return dict(schema_version=1, product_number='31146', variant='main',
        manual_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
        source_url=URL, whole_omr_acquired=False, page_index_method='PDF 26pt numbered headings; contiguous sequence validated',
        instruction_image_redistribution_permitted=False, steps=rows)

def build():
    source=AREA/'authored/initial-three-steps.ldr'
    source.parent.mkdir(parents=True, exist_ok=True)
    # Standard LDraw plate long axis is X; turn it to Z. Coordinates are LDU.
    source.write_text('''0 31146 main truck - partial manual reconstruction, steps 1-3 only
0 Name: initial-three-steps.ldr
0 Author: Yaneodo project
0 !LICENSE Licensed under CC BY 4.0 : see CAreadme.txt
0 // Manually placed against LEGO manual 6497655 pages 4-5; NOT downloaded OMR
1 4 0 0 0 1 0 0 0 1 0 0 0 1 4304.dat
0 STEP
1 71 0 0 150 0 0 -1 0 1 0 1 0 0 91988.dat
0 STEP
1 0 0 8 150 0 0 -1 0 1 0 1 0 0 2445.dat
''', encoding='utf-8')
    asset=Importer(source,LIB).convert('truck31146-initial')
    for i,part in enumerate(asset['parts'],1):
        part['id']=f'truck31146-part-{i:03}'
    index=instruction_index()
    for n in range(1,4):
        key=f'truck31146-step-{n:02}'
        selected=f'truck31146-part-{n:03}'
        stage=dict(asset,model_key=key,parts=asset['parts'][:n],
            instruction_mapping_reviewed=REVIEWED,
            source_kind='manual_reconstruction_from_public_ldraw_parts',
            whole_product_model=False, ai_enabled=False,
            motions=[dict(key='assemble', part_ids=[selected], start_offset=dict(x=0,y=-.025 if n==3 else .025,z=0))])
        save(RESOURCE/(key+'.json'),stage)
        index['steps'][n-1].update(model_key=key, added_part_ids=[selected],
            mapping_status='visually_reviewed_partial' if REVIEWED else 'authored_pending_visual_review')
    save(AREA/'instruction-index.json',index)
    save(ROOT/'unity/Assets/Yaneodo/Resources/Truck31146/instruction-index.json',index)
    save(AREA/'authored/provenance.json',dict(
        source_kind='manual_reconstruction',whole_omr_acquired=False,
        manual_url=URL,manual_pages=[4,5],reviewed=REVIEWED,
        physical_fit_verified=False,source_sha256=asset['source_sha256'],
        dependency_sha256=asset['dependency_sha256'],
        limitations=['3 of 96 numbered steps mapped', 'No actual 31146 photo training or diagnosis',
                    'No original whole-set OMR; no substituted wheel holders',
                    'Reference PDF is local-only; retain LDraw part author/license headers']))
    print(json.dumps(dict(indexed_steps=len(index['steps']),mapped_steps=3,whole_omr_acquired=False,reviewed=REVIEWED)))

if __name__=='__main__':build()
