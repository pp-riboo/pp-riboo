from utils26 import *
import controlled26
from features26 import grid_features

if __name__=='__main__':
 controlled26.grid_features=grid_features
 original_dump=controlled26.dump
 def write_new(path,value):
  if Path(path).name=='controlled-development.json':path=ROOT/'results/controlled-surface-validity.json'
  original_dump(path,value)
 controlled26.dump=write_new
 controlled26.main()
