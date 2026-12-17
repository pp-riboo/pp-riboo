"""Strict expansion of assembly-only DAT definitions; never drop meshes."""
from pathlib import Path
import re
import numpy as np


def norm(s):
    return s.strip().replace("\\", "/").lower()


def embedded_dat(path):
    blocks = {}; name = None
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"0\s+FILE\s+(.+)", line.strip(), re.I)
        if match:
            name = norm(match[1]); name = name if name.endswith(".dat") else None
            if name is not None:
                if name in blocks: raise ValueError(f"Duplicate embedded DAT: {name}")
                blocks[name] = []
        elif line.strip().upper() == "0 NOFILE": name = None
        elif name is not None: blocks[name].append(line)
    return blocks


def definition(name, ldraw, embedded):
    name = norm(name)
    if name in embedded: return embedded[name]
    if any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError(f"Unsafe part path: {name}")
    for p in (Path(ldraw)/"parts"/name, Path(ldraw)/"p"/name, Path(ldraw)/name):
        if p.is_file(): return p.read_text(encoding="utf-8-sig", errors="strict").splitlines()
    raise ValueError(f"No DAT definition: {name}")


def children(part, ldraw, embedded):
    """Only expand a pure multi-part reference file. Reject direct geometry."""
    result = []
    pos = np.array(part["position"], dtype=float)
    rot = np.array(part["matrix"], dtype=float)
    for line in definition(part["part_id"], ldraw, embedded):
        tokens = line.strip().split(maxsplit=14)
        if not tokens or tokens[0] == "0": continue
        if tokens[0] != "1" or len(tokens) != 15:
            raise ValueError(f"DAT has direct geometry or unsupported line: {part['part_id']}")
        name = norm(tokens[14]); color = tokens[1]
        if not name.endswith(".dat") or color == "24":
            raise ValueError(f"Unsupported component: {name}/{color}")
        p = np.array(tokens[2:5], dtype=float)
        r = np.array(tokens[5:14], dtype=float).reshape(3,3)
        if not np.isfinite(p).all() or not np.isfinite(r).all(): raise ValueError("Non-finite transform")
        result.append({"part_id": name, "color": str(part["color"]) if color == "16" else color,
                       "position": (rot @ p + pos).tolist(), "matrix": (rot @ r).tolist()})
    if len(result) < 2: raise ValueError(f"Not a multi-reference assembly: {part['part_id']}")
    return result


def rounding_compatible(expected, actual, strict_tol=1e-4, max_delta=1.5e-3):
    """Bounded fallback for rounded, nearly rigid LDraw matrices; not arbitrary transforms."""
    a=np.asarray(expected,dtype=float); b=np.asarray(actual,dtype=float)
    if a.shape!=(3,3) or b.shape!=(3,3) or not np.isfinite(a).all() or not np.isfinite(b).all(): return False
    da,db=np.linalg.det(a),np.linalg.det(b)
    if da*db<=0 or max(abs(abs(da)-1),abs(abs(db)-1))>0.004: return False
    ea=np.max(np.abs(a.T@a-np.eye(3))); eb=np.max(np.abs(b.T@b-np.eye(3)))
    delta=np.max(np.abs(a-b))
    # Only relax for genuinely nonorthogonal source transforms, with a tiny bound.
    if not (strict_tol < ea <= 0.004 and eb<=0.004 and strict_tol < delta <= max_delta): return False
    ua,_,va=np.linalg.svd(a); ub,_,vb=np.linalg.svd(b)
    return bool(np.max(np.abs(ua@va-ub@vb))<=max_delta)


POSITION_FALLBACK_M = 25e-6


def bounded_transform_compatible(expected, actual, distance, strict_position=1e-6, strict_rotation=1e-4):
    """Match tiny translation drift, including nested MPD transform rounding.

    A caller must independently enforce exact type/color and unique candidates.
    Never modify the mesh transform or the expected/error label transform.
    """
    a=np.asarray(expected,dtype=float); b=np.asarray(actual,dtype=float)
    if a.shape!=(3,3) or b.shape!=(3,3) or not np.isfinite(a).all() or not np.isfinite(b).all(): return False
    if not np.isfinite(distance) or not (0 <= distance <= POSITION_FALLBACK_M): return False
    delta=np.max(np.abs(a-b))
    if delta<=strict_rotation:
        return bool(distance>strict_position and np.linalg.det(a)*np.linalg.det(b)>0)
    return rounding_compatible(a,b,strict_tol=strict_rotation)


def resolve_groups(parts, objects, candidates, expand, fallback=None):
    """Reserve exact direct matches first, then unique component matches. All objects consumed."""
    used=set(); groups={}; pending=[]
    def choose(part):
        return [i for i in candidates(part) if i not in used]
    for part in parts:
        ids=choose(part)
        if len(ids)>1: raise ValueError(f"Ambiguous direct match: {part['instance_id']} {ids}")
        if ids:
            used.add(ids[0]); groups[part['instance_id']]=[(part, objects[ids[0]])]
        else: pending.append(part)
    # All strict direct matches are reserved before considering rounding fallback.
    # Reject shared claims rather than greedily assigning by traversal order.
    if fallback is not None:
        proposals={}; claims={}
        for part in pending:
            ids=[i for i in fallback(part) if i not in used]
            if len(ids)>1: raise ValueError(f"Ambiguous rounded match: {part['instance_id']} {ids}")
            if ids:
                i=ids[0]
                if i in claims: raise ValueError(f"Shared rounded match: {claims[i]} and {part['instance_id']}")
                claims[i]=part['instance_id']; proposals[part['instance_id']]=i
        for part in pending:
            i=proposals.get(part['instance_id'])
            if i is not None:
                used.add(i); groups[part['instance_id']]=[(part,objects[i])]
        pending=[p for p in pending if p['instance_id'] not in proposals]
    def visit(part, chain=()):
        ids=choose(part)
        if len(ids)>1: raise ValueError(f"Ambiguous component {part['part_id']}: {ids}")
        if ids:
            used.add(ids[0]); return [(part,objects[ids[0]])]
        if fallback is not None:
            ids=[i for i in fallback(part) if i not in used]
            if len(ids)>1: raise ValueError(f"Ambiguous rounded component {part['part_id']}: {ids}")
            if ids:
                used.add(ids[0]); return [(part,objects[ids[0]])]
        name=norm(part['part_id'])
        if name in chain or len(chain)>=8: raise ValueError(f"Cyclic/deep compound: {name}")
        result=[]
        for child in expand(part): result.extend(visit(child,chain+(name,)))
        return result
    for part in pending:
        try: groups[part['instance_id']]=visit(part)
        except ValueError as exc: raise ValueError(f"Unmatched {part['instance_id']} {part['part_id']}: {exc}") from exc
    if len(used)!=len(objects): raise ValueError(f"Unmatched Blender objects: {[i for i in range(len(objects)) if i not in used]}")
    return groups
