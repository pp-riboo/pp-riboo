"""Keep three actual camera views of a verified installation slot (no image compositing)."""
import hashlib
from io import BytesIO
from PIL import Image
from prepare import ROOT, REV, BASE, get, write_json


def main():
    # Zero-based indices in the authors' GIF. Positive and negative queries
    # are consecutive captures on the worktable; reference is a later photo.
    rows=[("reference",41,[100,52,120,74],True),
          ("query_absent",36,[97,159,112,175],False),
          ("query_present",37,[97,159,112,175],True),
          ("query_present_closeup",42,[95,23,132,61],True)]
    paths=[]
    with Image.open(BytesIO(get("Images/build.gif"))) as frames:
        for role,n,box,present in rows:
            frames.seek(n)
            rgb=frames.convert("RGB")
            p=ROOT/"photos"/f"ocular-cone-f{n:02d}.png"
            Image.frombytes("RGB",rgb.size,rgb.tobytes()).save(p)
            w,h=rgb.size
            paths.append(dict(role=role,path=p.relative_to(ROOT).as_posix(),frame_zero_based=n,
                              present=present,bbox_xyxy=[v/(w if i%2==0 else h) for i,v in enumerate(box)],
                              sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    write_json("slot-cases.json",dict(
        license="https://creativecommons.org/licenses/by-sa/4.0/",source=BASE+"Images/build.gif",
        role="external_evaluation_only",group="one_physical_ocular_assembly_one_author_sequence",
        cases=[dict(case_id="microscope-ocular-cone",component="ocular",step=13,manual_page=66,
            design_id="4742",expected_shape="4x4x2 cone with an open centre",
            design_evidence="The only piece added in this submodel step of the authors' LDraw is 4742.dat. The camera shows a black truncated cone over the open central mount, in a different colour from the CAD. Exact underside mould marks are not available.",
            negative_label="normal earlier progress; not an observed assembly error",frames=paths)]))


if __name__=="__main__":
    main()
