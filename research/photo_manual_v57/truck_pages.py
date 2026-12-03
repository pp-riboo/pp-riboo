"""Count right links, wrong links and abstentions on real photographed loose parts."""
from collections import Counter, defaultdict
import json
import argparse
from lookup import HERE,RESEARCH,manual


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--expanded",action="store_true",help="Include the additional 4x4 plate verified after inspection")
    expanded=parser.parse_args().expanded
    def pages(design):
        indexed={"4304","91988","2445","3023"}
        if expanded:
            indexed.add("3031")
        if design not in indexed:
            return []
        return manual(design,"31146")
    rows=json.loads((RESEARCH/"parts_real_v57/predictions.json").read_text("utf-8"))
    groups=defaultdict(Counter)
    examples=[]
    for row in rows:
        truth=row["part_id"]
        relevant=bool(pages(truth))
        for model in ("v54","v57"):
            observed=row[model]["observed_design"]
            refs=pages(observed)
            result="right_link" if refs and truth==observed else "wrong_link" if refs else "no_link"
            key=f"{row['role']}/{model}"
            bucket=groups[key]
            bucket[result]+=1
            bucket["photos"]+=1
            bucket["truth_in_verified_index"]+=int(relevant)
            if result!="no_link":
                examples.append(dict(role=row["role"],model=model,result=result,truth=truth,
                                     observed=observed,photo=f"{row['root']}/{row['path']}",
                                     possible_steps=[(r["component"],r["manual_step"],r["pdf_page"]) for r in refs]))
    output="truck-pages-extended.json" if expanded else "truck-pages.json"
    (HERE/output).write_text(json.dumps(dict(
        scope="Right link requires exact visual ID. Loose objects have no known current stage.",
        index="five designs, including 3031 indexed after evaluation" if expanded else "four original designs",
        groups=groups,linked_photos=examples),ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    print(json.dumps(groups))


if __name__=="__main__":
    main()
