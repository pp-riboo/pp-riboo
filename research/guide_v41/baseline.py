import torch
from torchvision.models import mobilenet_v3_small
LABELS=['normal','missing','wrong_position','wrong_orientation','underfold','wrong_crease','wrong_direction']
class Net(torch.nn.Module):
    def __init__(self,contexts):
        super().__init__();base=mobilenet_v3_small(weights=None);self.features=base.features
        self.context=torch.nn.Embedding(contexts,32);self.head=torch.nn.Sequential(torch.nn.Linear(608,128),torch.nn.SiLU(),torch.nn.Dropout(.15),torch.nn.Linear(128,len(LABELS)))
        self.mask=torch.nn.Sequential(torch.nn.Conv2d(576,64,1),torch.nn.SiLU(),torch.nn.Conv2d(64,1,1))
    def forward(self,x,context):
        f=self.features(x);pooled=f.mean((2,3));return self.head(torch.cat([pooled,self.context(context)],1)),self.mask(f),pooled
