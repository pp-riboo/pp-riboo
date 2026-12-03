from common import *
def main():
    src=V12 if 'V12' in globals() else R/'preservation_v12';(ROOT/'results/normalization.json').write_bytes((src/'results/cycle-normalization.json').read_bytes());dump(ROOT/'results/runtime.json',{'segmentation_sha256':sha(ROOT/'results/segmentation.pt'),'normalization_sha256':{'classifiers':sha(ROOT/'results/normalization.json'),'aligned':sha(ROOT/'results/aligned-normalization.json')},'can_advance':False,'notes':'Original normal reference first; for aligned inference provide the original candidate pool as additional references. No arbitrary new-work support supplied.'})
if __name__=='__main__':main()
