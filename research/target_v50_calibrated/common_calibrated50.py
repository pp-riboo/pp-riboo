"""Same v50 model/data/loss; revised pre-test checkpoint selection and calibration."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;DATA=HERE.parent/'target_v50'
sys.path.insert(0,str(DATA))
from common50 import *
HERE=Path(__file__).resolve().parent;DATA=HERE.parent/'target_v50'
shared.HERE=HERE


def source_hashes():
    return {n:sha(HERE/n) for n in ['common_calibrated50.py','selection50.py','train50.py','runtime50.py']}
