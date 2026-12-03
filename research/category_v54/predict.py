"""Local single-image category prediction with no photo upload or output file."""
import argparse
from pathlib import Path
import torch
from model import LABELS,load_arm,read_image,resize,tensor,route

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo",type=Path)
    parser.add_argument("--arm",choices=("tuned","linear"),default="tuned",
                        help="Use the fine-tuned or the frozen-encoder classifier")
    args=parser.parse_args()
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=load_arm(args.arm,device)
    with torch.inference_mode():
        probs=model(tensor(resize(read_image(args.photo)))[None].to(device)).softmax(1)
    i=route(probs).item()
    import json
    print(json.dumps(dict(model=args.arm,category=(LABELS+["retake"])[i],scores=dict(zip(LABELS,probs[0].cpu().tolist())),
                          research_only=True,can_advance=False)))

if __name__=="__main__":
    main()
