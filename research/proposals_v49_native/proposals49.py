"""Checked shim to the unchanged v49 generator and its shared SAM cache.

No SAM model/cache is duplicated. Only the context CNN's training resolution
differs in this experiment; proposal code and cached masks remain identical.
"""
from pathlib import Path
import hashlib
import importlib.util
import sys

SHARED_SOURCE_PATH = 'proposals_v49/proposals49.py'
SHARED_SOURCE_SHA256 = '0fc6ed4fafb7636ddabc506a7427678de48f08f3a8534aa151f176079889d3ed'
_RESEARCH = Path(__file__).resolve().parent.parent
_SOURCE = _RESEARCH / SHARED_SOURCE_PATH


def verify_shared_source():
    digest=hashlib.sha256(_SOURCE.read_bytes()).hexdigest()
    assert digest == SHARED_SOURCE_SHA256, 'Shared proposal source changed'
    return digest


verify_shared_source()
_NAME = 'proposals49_shared_for_native640'
_SPEC = importlib.util.spec_from_file_location(_NAME, _SOURCE)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_NAME] = _MODULE
_SPEC.loader.exec_module(_MODULE)
ProposalGenerator = _MODULE.ProposalGenerator
pixel_sha256 = _MODULE.pixel_sha256
bbox = _MODULE.bbox
box_iou = _MODULE.box_iou
BASE_LIMIT = _MODULE.BASE_LIMIT
ADDITION_LIMIT = _MODULE.ADDITION_LIMIT
BUDGETS = _MODULE.BUDGETS
