from data import *
from baseline import Net as Base
from model import Net
from deployment import blend,baseline_model
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--image',type=Path,required=True);parser.add_argument('--key',required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
lock=read(OUT/'frozen.json');assert sha(OUT/'model.pt')==lock['model_sha256'];ck=torch.load(OUT/'model.pt',weights_only=True);assert args.key in ck['keys'] and not args.key.startswith('paper-')
cls=Base if lock['winner']=='balanced_global' else Net;m=cls(len(ck['keys'])).cuda().eval();m.load_state_dict(ck['state'])
with Image.open(args.image) as im:a=torch.from_numpy(np.array(im.convert('RGB').resize((224,224)))).permute(2,0,1)[None]
with torch.no_grad():p=m(image(a),torch.tensor([ck['keys'].index(args.key)],device='cuda'))[0].softmax(1)[0].cpu()
if lock['winner']=='blended_local':
 teacher=baseline_model()
 with torch.no_grad():bp=teacher(image(a),torch.tensor([ck['keys'].index(args.key)],device='cuda'))[0].softmax(1).cpu()
 p=blend(p[None],bp,lock)[0]
result=dict(source='model',version='v41',model_key=args.key,raw_category=LABELS[int(p.argmax())],confidence=float(p.max()),status='research_only',can_advance=False,real_photo_validated=False,part_id=None)
args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
