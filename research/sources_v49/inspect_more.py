from pathlib import Path
import urllib.request,urllib.parse,json,hashlib
HERE=Path(__file__).resolve().parent

def get(url,cap=8_000_000):
 with urllib.request.urlopen(url,timeout=45) as response:b=response.read(cap+1)
 assert len(b)<=cap
 return b

def main():
 urls={
  'tracking-metadata.json':'https://www.kaggle.com/api/v1/datasets/view/hbahruz/multiple-lego-tracking-dataset',
  'ycbv-tree.json':'https://huggingface.co/api/datasets/bop-benchmark/ycbv/tree/main?recursive=false',
  'graspclutter-split_info.7z':'https://huggingface.co/datasets/GraspClutter6D/GraspClutter6D/resolve/main/split_info.7z',
 }
 records=[]
 for name,url in urls.items():
  try:
   b=get(url);(HERE/name).write_bytes(b);records.append(dict(path=name,url=url,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
  except Exception as e:records.append(dict(path=name,error=type(e).__name__))
  print(records[-1],flush=True)
 files=[];token=None
 for page in range(40):
  params={'pageSize':1000}
  if token:params['pageToken']=token
  a=json.loads(get('https://www.kaggle.com/api/v1/datasets/list/hbahruz/multiple-lego-tracking-dataset?'+urllib.parse.urlencode(params)))
  files.extend(dict(name=f['name'],bytes=f['totalBytes']) for f in a['datasetFiles'])
  print('tracking metadata page',page+1,'files',len(files),flush=True)
  token=a.get('nextPageToken')
  if not token:break
 (HERE/'tracking-files.json').write_text(json.dumps(dict(files=files,complete=not bool(token)),indent=2),encoding='utf-8')
 (HERE/'extra-metadata-acquisition.json').write_text(json.dumps(records,indent=2),encoding='utf-8')

if __name__=='__main__':main()
