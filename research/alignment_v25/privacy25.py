"""Scan new artifacts, including short local account names, without printing them."""
from utils25 import *
import re,zipfile

def main():
 patterns=set()
 for key in ['USERPROFILE','USERNAME','COMPUTERNAME']:
  value=os.environ.get(key,'')
  if value:
   patterns.add(value.encode('utf-8'));patterns.add(value.encode('utf-16-le'))
   patterns.add(json.dumps(value,ensure_ascii=True)[1:-1].encode('ascii'))
   patterns.add(json.dumps(value,ensure_ascii=False)[1:-1].encode('utf-8'))
 files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
 files += [R.parent/'docs/surface-learning-v25.md',R.parent/'README.md']
 checked=0;metadata=0;findings=[]
 for p in files:
  if p.suffix in ['.py','.json','.md','.log']:data=p.read_bytes()
  elif p.suffix=='.pt' and zipfile.is_zipfile(p):
   with zipfile.ZipFile(p) as z:data=b''.join(z.read(n) for n in z.namelist() if n.endswith('data.pkl'))
   metadata+=1
  else:continue
  checked+=1
  if any(value in data for value in patterns) or re.search(rb'(?i)[A-Z]:[\\/]+Users[\\/]',data):findings.append(p.relative_to(R.parent).as_posix())
 result={'passed':not findings,'checked_artifacts':checked,'torch_metadata_checked':metadata,'short_local_account_names_included':True,'UTF8_UTF16_and_JSON_escaped_forms_checked':True,'findings':findings,'scope':'New v25 text, logs, tensor metadata and updated project documents; public source media untouched','uploads':False}
 dump(ROOT/'results/privacy-check.json',result);print(json.dumps({k:v for k,v in result.items() if k!='findings'}))
 assert not findings,'Local identifiers found; inspect private local findings file'

if __name__=='__main__':main()
