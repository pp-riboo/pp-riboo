"""Photo/CAD backbone fine-tuning; native-aspect crops expected, RGB 0..255."""
from pathlib import Path
import sys
V46=Path(__file__).resolve().parent
sys.path.insert(0,str(V46.parent/'region_v44'))
from spatial import *

class MatchingCNN(torch.nn.Module):
 def __init__(self):
  super().__init__();self.backbone=SpatialView();self.metric=Metric()
 def initialize(self):
  self.backbone.load_state_dict(torch.load(RESEARCH/'alignment_v22/results/ranker.pt',weights_only=True,map_location='cpu')['state']);self.metric.load_state_dict(torch.load(ROOT/'target_metric/model.pt',weights_only=True,map_location='cpu')['state']);return self
 def encode(self,images,role='query',with_tokens=False):
  e=self.backbone.encoder;x=norm(images.float());x=e.maxpool(e.relu(e.bn1(e.conv1(x))));x=e.layer4(e.layer3(e.layer2(e.layer1(x))));sp=self.backbone.spatial(x);raw=F.normalize(self.backbone.projector(torch.cat([x.mean((2,3)),F.adaptive_avg_pool2d(sp,(3,3)).flatten(1)],1)),dim=1);z=self.metric.query(raw) if role=='query' else self.metric.reference(raw)
  if not with_tokens:return z
  tokens=F.normalize(F.adaptive_avg_pool2d(sp,(4,4)).flatten(2).transpose(1,2),dim=2);return z,tokens
 def forward(self,images,role='query'):return self.encode(images,role)

def load_model(baseline=False,device='cuda'):
 model=MatchingCNN()
 if baseline:model.initialize()
 else:
  lock=read(V46/'frozen.json');assert sha(V46/'model.pt')==lock['model_sha256'];model.load_state_dict(torch.load(V46/'model.pt',weights_only=True,map_location='cpu')['state'])
 return model.to(device).eval()

@torch.inference_mode()
def embeddings(model,images,role='query',batch_size=32):
 return torch.cat([model(x.cuda().float(),role).float().cpu() for x in images.split(batch_size)])
