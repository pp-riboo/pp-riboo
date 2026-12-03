from utils22 import *
def main():
 assert not(ROOT/'results/test-start.json').exists();lock=read(ROOT/'results/frozen.json');assert 'dependency_lock_sha256' not in lock
 item={'vendor':{p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'vendor').rglob('*') if p.is_file() and p.suffix=='.py'},'v21_sources':read(V21/'results/frozen.json')['sources'],'v21_local_sha256':sha(V21/'results/local.pt'),'v20_sources':read(V20/'results/external-start.json')['sources'],'sam_sha256':sha(ROOT/'weights/sam_vit_b_01ec64.pth'),'before_test':True};dump(ROOT/'source/dependency-lock.json',item);lock['dependency_lock_sha256']=sha(ROOT/'source/dependency-lock.json');dump(ROOT/'results/frozen.json',lock);print('Dependencies frozen before testing',flush=True)
if __name__=='__main__':main()
