"""Local GPU training. External evaluation images and labels are not inputs."""
from collections import Counter
from copy import deepcopy
import json
import os
import random
import time

os.environ.update(HF_HUB_OFFLINE="1",WANDB_MODE="disabled",DO_NOT_TRACK="1")
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from model import HERE,R,LABELS,WEIGHTS,Router,digest,read,read_image,resize,tensor,route,measures


class Photos(Dataset):
    def __init__(self, rows, augment=False):
        self.images=[resize(read_image(R/r["path"],r["crop"])) for r in rows]
        self.labels=torch.tensor([LABELS.index(r["label"]) for r in rows])
        self.augment=augment
        self.transform=T.Compose([T.RandomHorizontalFlip(),T.RandomAffine(12,translate=(.07,.07),
            scale=(.85,1.12),fill=(128,128,128),interpolation=T.InterpolationMode.BILINEAR),
            T.ColorJitter(.25,.22,.22,.025),T.RandomGrayscale(.08)])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self,i):
        im=self.images[i]
        return tensor(self.transform(im) if self.augment else im),self.labels[i]


@torch.no_grad()
def embeddings(model, ds):
    return torch.cat([model.encode(x.cuda()) for x,_ in DataLoader(ds,batch_size=64)])


def cpu_state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def main():
    if (HERE/"frozen.json").exists():
        raise FileExistsError("Preserve the completed run")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    started=time.monotonic()
    torch.manual_seed(5411)
    random.seed(5411)
    torch.set_num_threads(3)
    manifest = read(HERE/"manifest.json")
    rows=manifest["rows"]
    train=Photos([r for r in rows if r["split"]=="train"])
    dev=Photos([r for r in rows if r["split"]=="dev"])
    truth=dev.labels
    model=Router(pretrained=True).cuda().eval()
    counts=train.labels.bincount().float()
    weights=(len(train)/counts/len(LABELS)).cuda()
    X,Y=embeddings(model,train),train.labels.cuda()
    D=embeddings(model,dev)
    # A supervised fixed-encoder baseline on exactly the same training photographs.
    opt=torch.optim.AdamW(model.head.parameters(),lr=.007,weight_decay=.002)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model.head(X),Y,weight=weights)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p=model.head(D).softmax(1)
        baseline=measures(truth,p.argmax(1),route(p))
    torch.save(cpu_state(model),HERE/"linear.pt")
    for block in model.features[:9]:
        block.requires_grad_(False)
    start_state=cpu_state(model)
    train.augment=True
    sampler=WeightedRandomSampler((1/counts)[train.labels],len(train),replacement=True)
    loader=DataLoader(train,batch_size=48,sampler=sampler,num_workers=0)
    opt=torch.optim.AdamW([dict(params=model.features[9:].parameters(),lr=0.00012),
                           dict(params=model.head.parameters(),lr=.0006)],weight_decay=.003)
    history=[]
    best=-1.
    steps=0
    for epoch in range(1,9):
        model.train()
        for module in model.modules():
            if isinstance(module,torch.nn.BatchNorm2d):
                module.eval()
        losses=[]
        for x,y in loader:
            opt.zero_grad(set_to_none=True)
            logits=model(x.cuda())
            loss=F.cross_entropy(logits,y.cuda(),label_smoothing=.025)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
            opt.step()
            steps+=1
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            p=model.head(embeddings(model,dev)).softmax(1)
        result=measures(truth,p.argmax(1),route(p))
        history.append(dict(epoch=epoch,loss=sum(losses)/len(losses),development=result))
        if result["macro_recall"]>best:
            best=result["macro_recall"]
            chosen=epoch
            chosen_state=cpu_state(model)
        print("Epoch",epoch,"development top correct",result["top_correct"],"/",len(dev),flush=True)
    torch.save(chosen_state,HERE/"tuned.pt")
    changed=sum(not torch.equal(v,chosen_state[k]) for k,v in start_state.items() if k.startswith("features."))
    assert changed>0
    policy=dict(seed=5411,selected_epoch=chosen,objective="maximum development macro-recall; earliest tie",
                probability_gate=.7,legacy_search_gate=.75,eligible_labels=LABELS,approval=False)
    report=dict(source_counts={role:dict(Counter(r["source"] for r in rows if r["split"]==role)) for role in ("train","dev")},
        counts=manifest["counts"],gpu=torch.cuda.get_device_name(),training_seconds=round(time.monotonic()-started,2),
        linear_steps=100,tuned_steps=steps,changed_encoder_tensors=changed,policy=policy,linear_development=baseline,
        tuned_development=history[chosen-1]["development"],history=history,app_applied=False)
    (HERE/"training.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    names=["manifest.json","model.py","train.py","linear.pt","tuned.pt","training.json","evaluate.py","protocol.json"]
    (HERE/"frozen.json").write_text(json.dumps(dict(files={n:digest(HERE/n) for n in names},
         imagenet_weights=digest(WEIGHTS),policy=policy,external_pixels_used=False,app_applied=False,
         legacy_catalog=digest(R.parent/"unity/Assets/Yaneodo/Resources/catalog39.json"),
         legacy_train_render_manifest=digest(R/"guide_v40/records.json")),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
