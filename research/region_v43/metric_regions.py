"""Separate candidate: preserve the frozen foreground-only comparison."""
from train_target_metric import Metric
from regions import *

class MetricRegions(Regions):
 def __init__(self):
  super().__init__();self.metric=Metric().cuda().eval();self.metric.load_state_dict(torch.load(ROOT/'target_metric/model.pt',weights_only=True,map_location='cpu')['state']);self.transformed=set()
 @torch.inference_mode()
 def bank(self,key,paths):
  bank=super().bank(key,paths)
  if key not in self.transformed:self.banks[key]=self.metric.reference(bank);self.transformed.add(key)
  return self.banks[key]
 @torch.inference_mode()
 def proposals(self,image,prob,threshold):
  rows=super().proposals(image,prob,threshold)
  if rows:
   mapped=self.metric.query(torch.stack([r['embedding'] for r in rows]))
   for row,z in zip(rows,mapped):row['embedding']=z
  return rows
