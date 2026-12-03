from utils21 import *
def main():
 d=read(R/'alignment_v19/source/mobilebrick-index.json');index={r['name']:r for r in d['rows']};rows=read(OLD/'development-records.json');selected=[]
 for r in rows:
  name=r['sequence']+'/gt_depth/'+Path(r['path']).stem+'.png';selected.append({**index[name],'split':r['split'],'sequence':r['sequence']})
 assert len(selected)==3040 and all(r['split'] in ['train','dev'] for r in selected)
 p=ROOT/'source/selection.json';selection={'files':selected,'protocol_sha256':sha(ROOT/'protocol.json'),'roles_source_sha256':sha(OLD/'development-records.json')}
 if p.exists():assert read(p)==selection
 else:dump(p,selection)
 source=(R/'alignment_v19/acquire.py').read_text(encoding='utf-8');prefix=source[:source.index('def main():')];body=source[source.index(' missing=[]'):source.index('\nif __name__')].replace('max_workers=12','max_workers=16')
 ns={'__file__':str(ROOT/'acquire21.py')};exec(compile(prefix,str(ROOT/'acquire21.py'),'exec'),ns);ns.update(ROOT=ROOT,d=d,selected=selected,selection_path=p)
 exec(compile('def download():\n records=[]\n'+body+'\ndownload()',str(ROOT/'acquire21.py'),'exec'),ns)
if __name__=='__main__':main()
