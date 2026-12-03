"""Look up similar recorded error cases and inspect a part-specific site locally."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from assess import enrollment, ranked
from intake import object_crop
from vision import HERE, PRIVATE, encode, features, load_frozen, match_patch, read
from wedge import auto_site, brightness, cut, load as load_wedge, picture


def manual_page(step):
    data=read(HERE.parents[1]/"assets/guides/truck31146/instruction-index.json")
    return next(r["pdf_pages"] for r in data["steps"] if r["component"]=="truck" and r["manual_step"]==step)


def on_original(point,frame):
    l,t,r,b=frame
    return [l+point[0]*(r-l),t+point[1]*(b-t)]


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image",type=Path,help="Upright phone photo of the truck on the table")
    source.add_argument("--capture",help="Private imported ID, e.g. s18-c2-v2")
    parser.add_argument("--step",type=int,help="Truck manual step selected by the user")
    parser.add_argument("--site",type=float,nargs=4,metavar=("L","T","R","B"),
                        help="Step 11 only. Normalized box in the upright ORIGINAL photograph")
    opt=parser.parse_args()
    rows=read(PRIVATE/"manifest.json")
    by_id={r["id"]:r for r in rows}
    if opt.capture:
        if opt.capture not in by_id:
            parser.error("Unknown imported ID")
        row=by_id[opt.capture]
        im=picture(row)
        frame=row["box"]
        f=features(row)
    else:
        with Image.open(opt.image) as original:
            im,frame=object_crop(original)
        f={k:t.cuda() for k,t in encode(im).items()}
    bank=enrollment(rows)
    if opt.step is not None:
        bank={k:r for k,r in bank.items() if r["step"]==opt.step}
    if not bank:
        parser.error("No registered examples at the selected step")
    if opt.site and opt.step!=11:
        parser.error("--site requires --step 11")
    gallery={k:features(r) for k,r in bank.items()}
    model=load_frozen()
    matches=ranked(f,gallery,model)
    result=dict(overall_assembly="unverified",auto_advance=False,coordinate_system="upright original photo",
                source_crop=frame,registered_alternatives=len(bank),selected_step=opt.step,
                is_gallery_reference=bool(opt.capture and any(r["id"]==opt.capture for r in bank.values())),
                similar_error_examples=[dict(case=k,cosine=s,manual_pages=manual_page(bank[k]["step"])) for k,s in matches[:3]])
    if opt.step==11:
        wedge,lock=load_wedge()
        site=auto_site(im,f,wedge,lock)
        l,t,r,b=frame
        if opt.site:
            L,T,R,B=opt.site
            if not(l<=L<R<=r and t<=T<B<=b):
                parser.error("Specify the marked wedge site inside the detected truck crop")
            box=[(L-l)/(r-l),(T-t)/(b-t),(R-l)/(r-l),(B-t)/(b-t)]
        else:
            box=site["box"]
        crop=cut(im,box)
        fraction=brightness(crop)
        deep=float(8*wedge.appearance(encode(crop)["global_feat"].cuda()).item())
        result["wedge_check"]=dict(source="user_box" if opt.site else "automatic_site",
                box=on_original(box[:2],frame)+on_original(box[2:],frame),
                visible_by_color=fraction>=lock["brightness_threshold"],visible_by_learned_head=deep>=0,
                observations_agree=(fraction>=lock["brightness_threshold"])==(deep>=0),
                neutral_light_fraction=round(fraction,4),manual_page=10)
    if opt.step==40:
        key="s40-c1"
        support=bank[key]
        refbox=read(HERE/"regions.json")["cases"][key]["views"][str(support["view"])]
        idx=int(match_patch(gallery[key],refbox,f,model).argmax())
        result["area_to_compare"]=dict(reference=support["id"],point=on_original(f["xy"][idx].tolist(),frame),
            observation="Check smooth red hood side cover against exposed studs.",manual_page=27)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
