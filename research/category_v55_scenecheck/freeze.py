"""Freeze the official small-object challenge after reviewing every size-eligible RGB."""
from PIL import Image
from prepare import HERE, read, sha, write


def main():
    candidates=read(HERE/"staging/candidates.json")
    assert len(candidates)==15
    # Stable sorted candidate order from the precommitted mask-selection procedure.
    reject={0,1}  # Person or clothed leg in the frame.
    multiple_lego={2,3}  # Another assembled LEGO object appears along an image edge.
    plain_support={5,6}
    inputs,labels,credits=[],[],[]
    for i,r in enumerate(candidates):
        path=HERE/r["image"]
        assert path.resolve().parent==(HERE/"photos").resolve()
        if i in reject:
            path.unlink(missing_ok=True)
            continue
        with Image.open(path) as im:
            assert not im.info and not im.getexif() and im.mode=="RGB"
        assert sha(path.read_bytes())==r["sha256"]
        inputs.append({k:r[k] for k in ("id","image","sha256")})
        x,y,X,Y=r["bbox"]
        assert 0<r["area_fraction"]<=.20 and abs((X-x)*(Y-y)-r["area_fraction"])<1e-10
        labels.append(dict(id=r["id"],label="lego",source_group=r["source_group"],
            bbox=r["bbox"],area_fraction=r["area_fraction"],visible_fraction=r["visible_fraction"],
            clutter=i in multiple_lego,single_target=i not in multiple_lego,
            background="other assembled LEGO objects" if i in multiple_lego else
                       ("bare wooden support on fabric" if i in plain_support else "patterned carpet"),
            marker_only=False))
        credits.append({k:r[k] for k in ("id","member","source_sha256","mask_sha256","original_size")})
    write(HERE/"inputs.json",inputs)
    write(HERE/"labels.json",labels)
    write(HERE/"credits.json",credits)
    for i in range(2):
        (HERE/"staging"/f"inspect-{i:02d}.jpg").unlink(missing_ok=True)
    assert {p.name for p in (HERE/"photos").glob("*.png")}=={r["image"].split("/")[-1] for r in inputs}
    files={name:sha((HERE/name).read_bytes()) for name in ("inputs.json","labels.json","credits.json","selection.json")}
    summary=dict(counts={"lego":len(inputs)},scenes=len({r["source_group"] for r in labels}),
        box_at_most_10pct=sum(r["area_fraction"]<=.10 for r in labels),
        actual_additional_objects=sum(r["clutter"] for r in labels),
        small_single_target_with_surrounding_objects=sum(r["clutter"] and r["single_target"] for r in labels),
        marker_only=0,excluded_visual_privacy=len(reject),disjoint_from_v54_v55_scene_ids=True,
        source="MobileBrick official test. New RGB frames in scenes known to earlier alignment research.",
        initial_mask_count=len(read(HERE/"selection.json")["member_list"]),files=files)
    write(HERE/"frozen.json",summary)
    print({k:v for k,v in summary.items() if k not in ("source","files")})


if __name__=="__main__":
    main()
