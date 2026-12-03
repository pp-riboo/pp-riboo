"""Data contract checks: partial reconstruction must not become whole-set approval."""
import hashlib
import json
import unittest
from build_truck31146 import ROOT, AREA, LIB, instruction_index

class TruckContractTests(unittest.TestCase):
    def test_manual_component_numbering_and_continuation(self):
        data=instruction_index()
        self.assertEqual(len(data['steps']),96)
        self.assertEqual(len({r['id'] for r in data['steps']}),96)
        self.assertEqual(next(r for r in data['steps'] if r['id']=='helicopter-30')['pdf_pages'],[61,62])
        self.assertEqual(data['steps'][-1]['manual_step'],33)
        self.assertFalse(data['whole_omr_acquired'])

    def test_only_mapped_parts_can_have_motion_and_ai_stays_disabled(self):
        data=json.loads((AREA/'instruction-index.json').read_text(encoding='utf-8'))
        mapped=[r for r in data['steps'] if r['model_key']]
        self.assertEqual([r['id'] for r in mapped],['truck-01','truck-02','truck-03'])
        self.assertFalse(any(r['ai_enabled'] for r in data['steps']))
        for n,row in enumerate(mapped,1):
            asset=json.loads((ROOT/'unity/Assets/Yaneodo/Resources/Lego'/f"{row['model_key']}.json").read_text(encoding='utf-8'))
            self.assertEqual(len(asset['parts']),n)
            self.assertTrue(asset['instruction_mapping_reviewed'])
            self.assertFalse(asset['whole_product_model'])
            self.assertEqual(asset['motions'][0]['part_ids'],row['added_part_ids'])
            self.assertLessEqual(set(row['added_part_ids']),{p['id'] for p in asset['parts']})
            self.assertEqual(asset['source_kind'],'manual_reconstruction_from_public_ldraw_parts')
            for part in asset['parts']:
                self.assertLess(max(part['triangles']),len(part['vertices'])//3)

    def test_public_dependencies_unchanged(self):
        proof=json.loads((AREA/'authored/provenance.json').read_text())
        for name,expected in proof['dependency_sha256'].items():
            candidates=[LIB/sub/name for sub in ('parts','p','')]
            actual=next(p for p in candidates if p.is_file())
            self.assertEqual(hashlib.sha256(actual.read_bytes()).hexdigest(),expected)

if __name__=='__main__':unittest.main()
