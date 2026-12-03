"""Diagnose the relative effects of changed scores and the two already frozen gates."""
import json
from verify import HERE, read, totals

def main():
    lock=read(HERE/"frozen.json")
    comparisons={}
    for name in ("legacy","fresh_families","external_known_boxes"):
        data=read(HERE/f"{name}-scores.json")
        comparisons[name]={f"{model}_at_{gate}":totals(data["queries"],data["catalog"],model,lock[gate])
                           for model in ("v52","v54") for gate in ("v52_gate","gate")}
    with (HERE/"operating-points.json").open("x",encoding="utf8") as f:
        json.dump({"purpose":"post-freeze diagnostic; no new threshold, model choice or application",
                   "gate_names":{"gate":"v54 calibrated","v52_gate":"v52 calibrated"},
                   "groups":comparisons},f,indent=2)
    for k,arms in comparisons.items():
        print(k,{a:(c["correct"],c["wrong"]) for a,c in arms.items()})

if __name__=="__main__":
    main()
