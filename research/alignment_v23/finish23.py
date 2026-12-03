from utils23 import *
import score23,verify23,report23,package23,release_check23
def main():
 assert (ROOT/'results/test-complete.json').exists()
 for stage in [score23.main,verify23.main,report23.main,package23.main,release_check23.main]:stage()
if __name__=='__main__':main()
