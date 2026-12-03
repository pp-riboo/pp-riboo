"""Export two bounded local repair demonstrations from pinned LDraw part data."""
import argparse
import json
from pathlib import Path

from fetch_omr_dependencies import DEST, SHA, download, refs
from omr_import import Importer

ROOT = Path(__file__).resolve().parents[1]
AUTHORED = ROOT / "assets/guides/truck31146/authored"
RESOURCE = ROOT / "unity/Assets/Yaneodo/Resources/Lego"
MANUAL = "https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6497655.pdf"
STEPS = {
    11: {
        "pages": [9, 10],
        "ids": ["s11-base", "s11-long-plate", "s11-gray-left", "s11-gray-right"],
        "moving": ["s11-gray-left", "s11-gray-right"],
        "offset": [0, .018, 0],
    },
    40: {
        "pages": [11, 12, 26, 27],
        "ids": ["s40-front-left", "s40-front-right", "s40-rear-left", "s40-rear-right",
                "s40-bonnet", "s40-side-cover", "s40-opposite-cover"],
        "moving": ["s40-side-cover"],
        "offset": [0, 0, -.018],
    },
}


def load_source(name, fetch_missing):
    for directory in ("parts", "p"):
        path = DEST / directory / name
        if path.is_file():
            return path.read_bytes()
    if not fetch_missing:
        raise FileNotFoundError(f"{name} missing; rerun with --fetch-missing")
    return download(name)[2]


def licenses_for(source, fetch_missing):
    pending = set(refs(source.read_text(encoding="utf-8").splitlines()))
    attribution = {}
    while pending:
        name = pending.pop()
        if name in attribution:
            continue
        lines = load_source(name, fetch_missing).decode("utf-8-sig").splitlines()
        attribution[name] = [line for line in lines if line.startswith(("0 Author:", "0 !LICENSE"))]
        if len(attribution[name]) != 2:
            raise ValueError(f"Missing source credit in {name}")
        pending.update(refs(lines))
    return attribution


def build(fetch_missing):
    credits = {}
    for step, spec in STEPS.items():
        source = AUTHORED / f"repair-{step}.ldr"
        credits.update(licenses_for(source, fetch_missing))
        key = f"truck31146-repair-{step}"
        asset = Importer(source, DEST).convert(key)
        for part, part_id in zip(asset["parts"], spec["ids"], strict=True):
            part["id"] = part_id
            del part["colors"]
            part["vertices"] = [round(value, 7) for value in part["vertices"]]
        asset.update(
            instruction_mapping_reviewed=True, manual_url=MANUAL,
            manual_pages=spec["pages"], manual_step=step, component="truck",
            source_kind="manually_reconstructed_local_repair", whole_product_model=False,
            pose_registration_verified=False, library_revision=SHA,
            motions=[dict(key="assemble", part_ids=spec["moving"],
                          start_offset=dict(zip(("x", "y", "z"), spec["offset"])))],
        )
        if step == 11:
            asset["motions"].append(dict(
                key="seat-long-plate", part_ids=["s11-long-plate"],
                start_offset=dict(x=0, y=.021, z=0)))
        (RESOURCE / f"{key}.json").write_text(
            json.dumps(asset, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        print(f"{key}: {len(asset['parts'])} physical part instances")
    notice = [
        "31146 local repair models, steps 11 and 40. Authored part placement by Yaneodo.",
        "Illustrations and photos are excluded from these meshes.",
        f"Reference booklet: {MANUAL}", f"LDraw parts library mirror revision {SHA}",
        "https://library.ldraw.org/  https://creativecommons.org/licenses/by/4.0/",
        "Meshes transformed, triangulated and converted to metres from the following files.",
    ]
    for name in sorted(credits):
        notice.extend(["", name, *credits[name]])
    (RESOURCE / "truck31146-repair-attribution.txt").write_text("\n".join(notice) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-missing", action="store_true",
                        help="download missing official DAT assets from the pinned mirror")
    build(parser.parse_args().fetch_missing)
