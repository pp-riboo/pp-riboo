"""Bounded anonymous metadata inspection, no training or external uploads."""
from pathlib import Path
import json,urllib.request,hashlib
HERE=Path(__file__).resolve().parent
SOURCES={
 'graspclutter-api.json':'https://huggingface.co/api/datasets/GraspClutter6D/GraspClutter6D',
 'graspclutter-tree.json':'https://huggingface.co/api/datasets/GraspClutter6D/GraspClutter6D/tree/main?recursive=false',
 'graspclutter-README.md':'https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D/raw/main/README.md',
 'sparrta-api.json':'https://huggingface.co/api/datasets/turhancan97/SpaRRTa-Lego',
 'tracking-api.json':'https://www.kaggle.com/api/v1/datasets/list/hbahruz/multiple-lego-tracking-dataset',
 'bricks-metadata.txt':'https://zenodo.org/records/18952529/files/2026-03-17_CIDET_VO3_BricksDetectionDataset_metadata.txt?download=1',
}

def main():
 out=[]
 for name,url in SOURCES.items():
  try:
   with urllib.request.urlopen(url,timeout=45) as response:b=response.read(8_000_001)
   assert len(b)<=8_000_000
   (HERE/name).write_bytes(b)
   out.append(dict(path=name,source=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
  except Exception as error:out.append(dict(path=name,source=url,error=type(error).__name__))
 (HERE/'metadata-acquisition.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
 for row in out:print(row['path'],row.get('bytes',row.get('error')))

if __name__=='__main__':main()
