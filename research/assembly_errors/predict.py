"""Local assembly-error research adapter. No download and no guide approval."""
from pathlib import Path
import hashlib
import json
import torch
from torch import nn
from torchvision import models,transforms
from PIL import Image,ImageOps

# Keep this adapter self-contained for importlib.spec_from_file_location loading.
def encoder():
    network=models.mobilenet_v3_small(weights=None)
    network.classifier=nn.Identity()
    return network

def head():
    return nn.Sequential(nn.Linear(598,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,2))

def preprocess():
    return transforms.Compose([
        transforms.Lambda(lambda im:ImageOps.pad(im.convert('RGB'),(224,224),color=(0,0,0))),
        transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
    ])

class Predictor:
    def __init__(self,bundle_dir):
        torch.set_num_threads(4)
        self.directory=Path(bundle_dir).resolve()
        self.manifest=json.loads((self.directory/'manifest.json').read_text(encoding='utf-8'))
        checkpoint=(self.directory/self.manifest['checkpoint']).resolve()
        if not checkpoint.is_relative_to(self.directory):raise ValueError('Checkpoint escapes bundle directory')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=self.manifest['checkpoint_sha256']:
            raise ValueError('Checkpoint checksum does not match reviewed manifest')
        data=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.encoder=encoder();self.encoder.load_state_dict(data['encoder']);self.encoder.eval()
        self.head=head();self.head.load_state_dict(data['head']);self.head.eval()
        self.mean=data['feature_mean'];self.std=data['feature_std']
        self.temperature=float(data['temperature'])
        self.normal_threshold=float(data['normal_threshold']);self.error_threshold=float(data['error_threshold'])
        self.classes=data['classes'];self.transform=preprocess()

    def predict(self,image:Image.Image,expected_state_id=None):
        if str(expected_state_id) not in self.manifest['expected_state_ids']:
            return {'predicted_label':None,'scores':[],'decision':'uncertain',
                    'reason':'지원하는 IndustReal 기대 상태 번호가 필요합니다. 사진만으로 단계 누락을 확정할 수 없습니다.',
                    'regions':[],'can_advance':False}
        state=int(expected_state_id)
        with torch.inference_mode():
            feature=self.encoder(self.transform(image).unsqueeze(0))
            state_vector=torch.nn.functional.one_hot(torch.tensor([state-1]),22).float()
            values=torch.cat([(feature-self.mean)/self.std,state_vector],dim=1)
            scores=torch.softmax(self.head(values)/self.temperature,dim=1)[0]
        label=int(scores.argmax());confidence=float(scores[label])
        if label==0 and confidence>=self.normal_threshold:
            decision='normal_candidate'
            reason='지정한 IndustReal 기대 상태와 맞는 정상 후보입니다. 연구용 결과이며 조립을 승인하지 않습니다.'
        elif label>0 and confidence>=self.error_threshold:
            decision='suspected_error'
            reason='지정한 IndustReal 기대 상태에서 조립 오류가 의심됩니다. 오류 종류와 위치는 이 모델이 판단하지 않습니다.'
        else:
            decision='uncertain';reason='검증 데이터에서 정한 연구용 판단 기준에 미치지 못했습니다. 다른 각도의 사진이나 사람의 확인이 필요합니다.'
        return {'predicted_label':self.classes[label],
                'scores':[{'label':name,'score':float(scores[i])} for i,name in enumerate(self.classes)],
                'decision':decision,'reason':reason,'regions':[],'can_advance':False,
                'expected_state_id':str(state)}
