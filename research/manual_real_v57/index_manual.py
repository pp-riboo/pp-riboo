"""Map LDraw insertion records to the printed pages, without loading any photo annotations."""
from collections import Counter, defaultdict
import hashlib
from prepare import ROOT, BASE, PDF, get, write_json


# Read from the rendered 71-page book. Pages 70-71 contain only the inventory.
# A new build section restarts its printed local step number.
MODULES = {
    "mikroskop.ldr": ("microscope", [*range(1,10),11,12,13,14,27,*range(41,54),69]),
    "top_part_ocular.ldr": ("ocular", list(range(54,69))),
    "led.ldr": ("LED",[10]),
    "moving_part.ldr": ("moving carrier",list(range(23,26))),
    "distance_adjust.ldr": ("focus adjuster",[*range(15,23),26]),
    "objective high-m.ldr": ("high-power objective",list(range(35,41))),
    "objective low-m.ldr": ("low-power objective",list(range(28,35))),
}


def extract(source):
    steps={}
    module=None
    pending=[]
    for line in source.splitlines():
        if line.startswith("0 FILE ") or line.strip()=="0 NOFILE" or line.startswith(("0 STEP","0 ROTSTEP")):
            if pending:
                steps[module].append(pending)
                pending=[]
            if line.startswith("0 FILE "):
                module=line[7:].strip().lower()
                steps[module]=[]
            elif line.strip()=="0 NOFILE":
                module=None
        elif line.startswith("1 "):
            fields=line.split(maxsplit=14)
            pending.append((fields[14].lower(),int(fields[1])))
    if pending:
        steps[module].append(pending)
    assert set(steps)==set(MODULES)
    assert sorted(i for _,pages in MODULES.values() for i in pages)==list(range(1,70))
    return steps


def main():
    source=get("Just_Plans_and_Parts/Mikroscope_plan.ldr")
    assert hashlib.sha256(source).hexdigest()=="a45f8a2511ccb9a64ae1da194b92e6cf407afef178d10f0ce75fa383797f3656"
    index=defaultdict(list)
    calls=0
    for module,steps in extract(source.decode("latin1")).items():
        name,pages=MODULES[module]
        assert len(steps)==len(pages),(module,len(steps),len(pages))
        for step,(insertions,page) in enumerate(zip(steps,pages),start=1):
            counts=Counter((filename[:-4],color) for filename,color in insertions if filename.endswith(".dat"))
            for (design,color),qty in counts.items():
                calls+=1
                index[design].append(dict(component=name,step=step,manual_page=page,color_code=color,
                                          quantity=qty,manual_url=BASE+PDF+f"#page={page}"))
    for matches in index.values():
        matches.sort(key=lambda row:row["manual_page"])
    output=dict(source=BASE+"Just_Plans_and_Parts/Mikroscope_plan.ldr",
                source_sha256=hashlib.sha256(source).hexdigest(),manual=BASE+PDF,
                license="https://creativecommons.org/licenses/by-sa/4.0/",
                coverage="All LDraw type-1 .dat additions in the seven submodels across printed pages 1-69, one record per design and colour per addition step. Submodel attachment and final inventory pages 70-71 do not add individual parts. Physical authors' photos can use alternative colours. Alternative mould numbers are not indexed.",
                modules=len(MODULES),assembly_pages=69,direct_designs=len(index),entries=calls,
                designs=dict(sorted(index.items())))
    write_json("manual-index.json",output)
    print("Explicit designs",len(index),"step-colour records",calls)


if __name__=="__main__":
    main()
