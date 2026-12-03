"""Bounded proposal expansion; no labels, CAD answers, or full-frame fallback.

The caller retains CAD-conditioned ranking. Existing proposals stay at the front.
New unions are region hypotheses, not accurate part masks. SAM reuses the frozen
local v22 ViT-B weights; it is loaded only on the first uncached SAM request.
"""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import uuid

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
SIDE = 256
FRAME_AREA = SIDE * SIDE
BASE_LIMIT = 20
ADDITION_LIMIT = 40
BUDGETS = dict(sam=16, multithreshold=8, union=10, bbox_context=6)
SAM_PARAMETERS = dict(points_per_side=12, points_per_batch=64,
                      pred_iou_thresh=.88, stability_score_thresh=.90,
                      box_nms_thresh=.7, crop_n_layers=0,
                      min_mask_region_area=64)


def pixel_sha256(rgb):
    """The actual RGB pixels and native shape identify a cached SAM result."""
    digest = hashlib.sha256(np.asarray(rgb.shape, dtype='<u8').tobytes())
    digest.update(np.ascontiguousarray(rgb).tobytes())
    return digest.hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bbox(mask, pad=.05):
    yy, xx = np.where(mask)
    if len(xx) == 0:
        return None
    result = np.array([xx.min(), yy.min(), xx.max()+1, yy.max()+1], dtype=float)
    extent = result[2:] - result[:2]
    result[:2] -= extent * pad
    result[2:] += extent * pad
    return np.clip(result, 0, SIDE).tolist()


def box_iou(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    inter = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2])).prod()
    union = np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2]) - inter
    return float(inter / max(1e-9, union))


def box_gap(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    gap = np.maximum(0, np.maximum(a[:2], b[:2])-np.minimum(a[2:], b[2:]))
    return float(np.linalg.norm(gap))


def _box_area(box):
    return float((box[2]-box[0]) * (box[3]-box[1]))


def _mask_row(mask, probability, source, box=None, **metadata):
    mask = np.asarray(mask, dtype=bool)
    assert mask.shape == (SIDE, SIDE) and mask.any()
    return dict(mask=mask.copy(), box=bbox(mask) if box is None else list(box),
                mean_probability=float(probability[mask].mean()), source=source, **metadata)


def _components(probability, threshold):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (probability > threshold).astype('uint8'), 8)
    ids = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= 8]
    ids.sort(key=lambda k: (-int(stats[k, cv2.CC_STAT_AREA]),
                           int(stats[k, cv2.CC_STAT_TOP]), int(stats[k, cv2.CC_STAT_LEFT])))
    return [_mask_row(labels == k, probability, 'multithreshold_component',
                      threshold=float(threshold)) for k in ids[:20]]


class ProposalGenerator:
    def __init__(self, use_sam=True):
        self.use_sam = bool(use_sam)
        self._sam_generator = None
        self._sam_config = None
        self._sam_config_sha = None
        self.last_stats = {}

    def _configuration(self):
        if self._sam_config is None:
            checkpoint = RESEARCH / 'alignment_v22/weights/sam_vit_b_01ec64.pth'
            if not checkpoint.is_file():
                raise FileNotFoundError('Existing project SAM checkpoint is unavailable; no download fallback.')
            self._sam_config = dict(
                model='vit_b', checkpoint_sha256=file_sha256(checkpoint),
                parameters=SAM_PARAMETERS, native_long_edge=768,
                canonical_mask_side=SIDE, feasible_mask_fraction=[.001, .65],
                retained_cache_masks=48, source_sha256=file_sha256(Path(__file__)),
                provenance='frozen local alignment_v22 SAM reused, not newly trained')
            packed = json.dumps(self._sam_config, sort_keys=True, separators=(',', ':')).encode()
            self._sam_config_sha = hashlib.sha256(packed).hexdigest()
        return self._sam_config, self._sam_config_sha

    def _infer_sam(self, native):
        import torch
        if self._sam_generator is None:
            vendor = RESEARCH / 'alignment_v22/vendor'
            if not (vendor/'segment_anything').is_dir():
                raise FileNotFoundError('Existing project SAM vendor is unavailable.')
            sys.path.insert(0, str(vendor))
            from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
            checkpoint = RESEARCH/'alignment_v22/weights/sam_vit_b_01ec64.pth'
            sam = sam_model_registry['vit_b'](checkpoint=str(checkpoint))
            sam = sam.cuda().eval().requires_grad_(False)
            self._sam_generator = SamAutomaticMaskGenerator(sam, **SAM_PARAMETERS)
        h, w = native.shape[:2]
        size = (max(1, round(w * 768 / max(w, h))), max(1, round(h * 768 / max(w, h))))
        image = cv2.resize(native, size)
        with torch.inference_mode():
            items = self._sam_generator.generate(image)
        candidates = []
        for item in items:
            mask = cv2.resize(np.asarray(item['segmentation'], dtype='uint8'), (SIDE, SIDE),
                              interpolation=cv2.INTER_NEAREST) > 0
            if not .001 <= float(mask.mean()) <= .65:
                continue
            iou = float(item['predicted_iou'])
            stability = float(item['stability_score'])
            if not np.isfinite([iou, stability]).all():
                continue
            candidates.append(dict(mask=mask, predicted_iou=iou, stability_score=stability))
        candidates.sort(key=lambda r: (-r['predicted_iou']*r['stability_score'],
                                       -r['predicted_iou'], -r['stability_score'],
                                       tuple(bbox(r['mask'], pad=0)),
                                       hashlib.sha256(r['mask'].tobytes()).hexdigest()))
        return candidates[:48]

    def _sam_masks(self, native):
        config, config_sha = self._configuration()
        image_sha = pixel_sha256(native)
        directory = HERE/'sam-cache'
        directory.mkdir(exist_ok=True)
        path = directory / f'{image_sha}-{config_sha}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as cache:
                assert str(cache['image_sha'].item()) == image_sha
                assert str(cache['config_sha'].item()) == config_sha
                masks = cache['masks']
                scores = cache['scores']
                assert masks.ndim == 3 and masks.shape[1:] == (SIDE, SIDE)
                assert len(masks) <= 48 and scores.shape == (len(masks), 2)
                assert np.isfinite(scores).all()
                rows = [dict(mask=mask.astype(bool), predicted_iou=float(score[0]),
                             stability_score=float(score[1])) for mask, score in zip(masks, scores)]
            self.last_stats['sam_cache_hit'] = True
            return rows
        rows = self._infer_sam(native)
        masks = np.stack([r['mask'] for r in rows]).astype('uint8') if rows else np.zeros((0, SIDE, SIDE), 'uint8')
        scores = np.array([[r['predicted_iou'], r['stability_score']] for r in rows], dtype=np.float64).reshape(-1, 2)
        temporary = directory / f'{path.stem}.pending-{uuid.uuid4().hex}.npz'
        np.savez_compressed(temporary, masks=masks, scores=scores, image_sha=np.array(image_sha),
                            config_sha=np.array(config_sha),
                            configuration=np.array(json.dumps(config, sort_keys=True)))
        temporary.replace(path)
        self.last_stats['sam_cache_hit'] = False
        return rows

    @staticmethod
    def _union_rows(nodes, probability):
        # At most 28 component nodes: all baseline nodes plus accepted threshold nodes.
        nodes = nodes[:28]
        boxes = [bbox(n['mask'], pad=0) for n in nodes]
        pairs = []
        for a, b in itertools.combinations(range(len(nodes)), 2):
            intersection = (nodes[a]['mask'] & nodes[b]['mask']).sum()
            if intersection / max(1, min(nodes[a]['mask'].sum(), nodes[b]['mask'].sum())) > .8:
                continue
            union_box = [min(boxes[a][0], boxes[b][0]), min(boxes[a][1], boxes[b][1]),
                         max(boxes[a][2], boxes[b][2]), max(boxes[a][3], boxes[b][3])]
            diagonal = np.linalg.norm(np.array(union_box[2:])-union_box[:2])
            gap = box_gap(boxes[a], boxes[b])
            if gap <= .2 * diagonal:
                pairs.append((gap / max(1., diagonal), _box_area(union_box), a, b))
        pairs.sort()
        triples = set()
        for center in range(len(nodes)):
            neighbors = sorted((box_gap(boxes[center], boxes[j]), j)
                               for j in range(len(nodes)) if j != center)
            if len(neighbors) >= 2:
                triples.add(tuple(sorted([center, neighbors[0][1], neighbors[1][1]])))

        def make(indices):
            mask = np.logical_or.reduce([nodes[j]['mask'] for j in indices])
            tight = bbox(mask, pad=0)
            area = _box_area(tight)
            if area > .65*FRAME_AREA or float(mask.mean()) > .65 or mask.sum()/max(1., area) < .08:
                return None
            diagonal = float(np.linalg.norm(np.array(tight[2:])-tight[:2]))
            # The nearby components must form a connected graph, avoiding a far third island.
            reached = {indices[0]}
            for _ in indices:
                reached.update(j for j in indices if any(box_gap(boxes[i], boxes[j]) <= .2*diagonal
                                                        for i in tuple(reached)))
            if len(reached) != len(indices):
                return None
            return _mask_row(mask, probability, 'component_union',
                             component_indices=list(indices), component_count=len(indices),
                             precise_cad_mask=False)

        result = []
        for _, _, a, b in pairs:
            row = make((a, b))
            if row is not None:
                result.append(row)
        # Interleave pair and triple hypotheses so the budget cannot exclude every triple.
        triple_rows = [row for key in sorted(triples) if (row := make(key)) is not None]
        interleaved = []
        for index in range(max(len(result), len(triple_rows))):
            if index < len(result):
                interleaved.append(result[index])
            if index < len(triple_rows):
                interleaved.append(triple_rows[index])
        return interleaved

    def generate(self, native, prob, baseprops, cache_key=None):
        """Return fresh dictionaries; masks/boxes of baseline proposals are unchanged.

        External cache_key is accepted for caller compatibility but deliberately
        not stored or used for cache identity. Actual pixels and configuration
        prevent incorrect reuse and avoid recording user-supplied identifiers.
        """
        native = np.asarray(native)
        probability = np.asarray(prob)
        if native.dtype != np.uint8 or native.ndim != 3 or native.shape[2] != 3 or min(native.shape[:2]) < 1:
            raise ValueError('native must be nonempty uint8 RGB')
        if probability.shape != (SIDE, SIDE) or not np.isfinite(probability).all():
            raise ValueError('prob must be a finite 256x256 map')
        if probability.min() < -1e-6 or probability.max() > 1+1e-6:
            raise ValueError('prob must contain probabilities in [0,1]')
        probability = np.clip(probability.astype('float32', copy=True), 0, 1)
        if len(baseprops) > BASE_LIMIT:
            raise ValueError('More than 20 baseline proposals would violate the preserved baseline contract')
        result = []
        for source in baseprops:
            mask = np.asarray(source['mask'], dtype=bool)
            box = np.asarray(source['box'], float)
            if mask.shape != (SIDE, SIDE) or not mask.any():
                raise ValueError('baseline masks must be nonempty canonical 256x256')
            if box.shape != (4,) or not np.isfinite(box).all() or (box < 0).any() or (box > SIDE).any() or not (box[2:] > box[:2]).all():
                raise ValueError('baseline boxes must be valid canonical 256 coordinates')
            row = dict(source)
            row['mask'] = mask.copy()
            row['box'] = box.tolist()
            row.setdefault('source', 'baseline')
            result.append(row)
        baseline_count = len(result)
        self.last_stats = dict(baseline_count=baseline_count, sam_enabled=self.use_sam,
                               sam_cache_hit=None, added_by_kind={}, duplicate_boxes=0,
                               oversized_boxes=0, whole_frame_fallback=False)

        def add(candidates, budget, kind):
            accepted = []
            for row in candidates:
                if len(accepted) >= budget or len(result)-baseline_count >= ADDITION_LIMIT:
                    break
                # Apply the frame-area bound to every new box, including thin masks spanning a board.
                if _box_area(row['box']) > .65*FRAME_AREA:
                    self.last_stats['oversized_boxes'] += 1
                    continue
                if any(box_iou(row['box'], old['box']) > .98 for old in result):
                    self.last_stats['duplicate_boxes'] += 1
                    continue
                result.append(row)
                accepted.append(row)
            self.last_stats['added_by_kind'][kind] = len(accepted)
            return accepted

        if self.use_sam:
            rows = []
            for item in self._sam_masks(native):
                mask = np.asarray(item['mask'], dtype=bool)
                if mask.shape == (SIDE, SIDE) and .001 <= float(mask.mean()) <= .65:
                    rows.append(_mask_row(mask, probability, 'sam_vit_b',
                                          predicted_iou=item['predicted_iou'],
                                          stability_score=item['stability_score'],
                                          reused_frozen_v22_weights=True))
            add(rows, BUDGETS['sam'], 'sam')
        low = _components(probability, .25)
        high = _components(probability, .75)
        interleaved = [row for pair in itertools.zip_longest(low, high) for row in pair if row is not None]
        components = add(interleaved, BUDGETS['multithreshold'], 'multithreshold')
        component_nodes = result[:baseline_count] + components
        add(self._union_rows(component_nodes, probability), BUDGETS['union'], 'union')
        contexts = []
        # Component seeds first, then SAM hypotheses; never expand a union into a larger union.
        seeds = component_nodes + [r for r in result if r['source'] == 'sam_vit_b']
        for seed in seeds:
            box = np.asarray(seed['box'], float)
            center = (box[:2]+box[2:])*.5
            half_extent = (box[2:]-box[:2])*.625
            left, top = np.floor(np.maximum(0, center-half_extent)).astype(int)
            right, bottom = np.ceil(np.minimum(SIDE, center+half_extent)).astype(int)
            if right <= left or bottom <= top:
                continue
            mask = np.zeros((SIDE, SIDE), dtype=bool)
            mask[top:bottom, left:right] = True
            contexts.append(_mask_row(mask, probability, 'bbox_context',
                                      box=[left, top, right, bottom], expansion=1.25,
                                      seed_source=seed['source'], precise_cad_mask=False))
        add(contexts, BUDGETS['bbox_context'], 'bbox_context')
        self.last_stats['total_count'] = len(result)
        self.last_stats['added_count'] = len(result)-baseline_count
        assert len(result) <= BASE_LIMIT+ADDITION_LIMIT
        return result
