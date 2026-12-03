"""Score one separately published fixed-camera workstation after the primary model freeze."""
import argparse
from intervention import change,real_removal
from score import Inference,verify_lock
from network import HERE,R,digest,read,write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    verify_lock()
    source=R/"category_v56_pair_extra"
    manifest=source/"manifest.json"
    rows=read(manifest)["rows"]
    assert rows and all(r["split"]=="holdout" and r["scope"]=="whole" for r in rows)
    original=read(R/"category_v56_pairs/manifest.json")["rows"]
    assert {r["group"] for r in rows}.isdisjoint(r["group"] for r in original)
    output=HERE/"additional-real.json"
    if args.verify:
        report=read(output)
        assert report["model_lock"]==digest(HERE/"frozen.json") and report["manifest_hash"]==digest(manifest)
        assert report["real"]["whole"]==change(report["real"]["rows"],("present","cleared"))
    else:
        result=real_removal(Inference(),rows)
        report=dict(real=result,manifest_hash=digest(manifest),model_lock=digest(HERE/"frozen.json"))
        write_json(output,report)
    print(report["real"]["whole"])


if __name__=="__main__":
    main()
