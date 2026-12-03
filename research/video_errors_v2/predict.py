"""Trusted local video-only research adapter. No image fallback and no downloads."""
from pathlib import Path
import hashlib, json, math, sys
import torch
from torch import nn
from torchvision import models, transforms
from PIL import ImageOps

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'video_errors'/'.deps'))
import av
if not callable(getattr(av, 'open', None)):
    raise ImportError('PyAV decoder is unavailable; check research/video_errors/.deps installation and file access.')

CLASSES=['normal','mistake']
FRAMES=16

def preprocess(image):
    image=ImageOps.pad(image.convert('RGB'),(224,224),color=(0,0,0))
    return transforms.functional.normalize(transforms.functional.to_tensor(image),(.485,.456,.406),(.229,.224,.225))

def encoder():
    network=models.mobilenet_v3_small(weights=None)
    network.classifier=nn.Identity()
    return network

class TemporalHead(nn.Module):
    def __init__(self,contexts):
        super().__init__()
        self.gru=nn.GRU(576,64,batch_first=True)
        self.classifier=nn.Sequential(nn.Linear(64+contexts,64),nn.ReLU(),nn.Dropout(.3),nn.Linear(64,2))
    def forward(self,x,context):
        values,_=self.gru(x)
        return self.classifier(torch.cat([values.mean(1),context],1))

def _decode_frames(path,start=0.,end=None):
    """Decode 16 temporally ordered midpoint samples inside the supplied segment."""
    path=Path(path)
    if not path.is_file(): raise ValueError('로컬 영상 파일이 필요합니다.')
    with av.open(str(path.resolve()),format='mov',options={'protocol_whitelist':'file','enable_drefs':'0','use_absolute_path':'0'}) as container:
        if not container.streams.video: raise ValueError('영상 스트림이 없는 파일입니다.')
        stream=container.streams.video[0]
        stream.thread_count=2
        if not 0<stream.width<=4096 or not 0<stream.height<=4096 or stream.width*stream.height>1920*1080:
            raise ValueError('영상 해상도는 최대 1920×1080 화소 범위여야 합니다.')
        duration=float(stream.duration*stream.time_base) if stream.duration is not None else float(container.duration/av.time_base)
        origin=float((stream.start_time or 0)*stream.time_base)
        end=duration if end is None else float(end)
        start=float(start)
        if not math.isfinite(start+end+duration) or start<0 or end>duration+.1 or not .25<=end-start<=30.0001:
            raise ValueError('영상 구간은 0.25~30초이며 원본 길이 안에 있어야 합니다.')
        targets=[start+(end-start)*(i+.5)/FRAMES for i in range(FRAMES)]
        container.seek(max(0,int((start+origin)/stream.time_base)),stream=stream,backward=True,any_frame=False)
        images=[];timestamps=[];last_frame=None;last_stamp=None
        for decoded_count,frame in enumerate(container.decode(stream)):
            if decoded_count>=2000: raise ValueError('안전한 프레임 디코딩 한도를 초과한 영상입니다.')
            if frame.pts is None: continue
            stamp=float(frame.pts*stream.time_base)-origin
            last_frame=frame;last_stamp=stamp
            while len(images)<FRAMES and stamp>=targets[len(images)]:
                if stamp>end+.1: raise ValueError('프레임 시각이 요청 구간을 벗어났습니다.')
                images.append(ImageOps.pad(frame.to_image().convert('RGB'),(224,224),color=(0,0,0)))
                timestamps.append(stamp)
            if len(images)==FRAMES: break
        # A stream's duration includes the final frame's display interval. For a
        # short clip the last midpoint can fall after that frame's PTS. Reuse the
        # actual final frame (and its actual timestamp), never fabricate a frame.
        if len(images)<FRAMES and last_frame is not None and start<=last_stamp<=end:
            interval=1/float(stream.average_rate or 30)
            tolerance=min(.25,max(.1,interval*1.5))
            while len(images)<FRAMES and 0<=targets[len(images)]-last_stamp<=tolerance:
                images.append(ImageOps.pad(last_frame.to_image().convert('RGB'),(224,224),color=(0,0,0)))
                timestamps.append(last_stamp)
        if len(images)!=FRAMES: raise ValueError('영상에서 필요한 프레임을 읽지 못했습니다.')
    return images,timestamps

def decode_frames(path,start=0.,end=None):
    try: return _decode_frames(path,start,end)
    except ValueError: raise
    except Exception as exc: raise ValueError('지원되는 로컬 MP4 영상을 읽지 못했습니다.') from exc

def descriptor(features):
    first=features[:,:4].mean(1);last=features[:,-4:].mean(1)
    return torch.cat([features.mean(1),features.std(1),first,last,last-first,
                      (features[:,1:]-features[:,:-1]).abs().mean(1)],1)

def reference_features(desc,reference,raw_std):
    left=desc.reshape(-1,6,576);right=reference.reshape(-1,6,576)
    cosine=1-nn.functional.cosine_similarity(left,right,dim=2,eps=1e-8)
    rms=(((left-right)/raw_std.reshape(1,6,576)).square().mean(2)+1e-8).sqrt()
    return torch.cat([cosine,rms],1)

def design_features(desc,references,state):
    mode=state['mode'];items=[]
    if 'pca' in mode:
        values=(desc-state['raw_mean'])/state['raw_std']
        items.append((values-state['pca_center'])@state['pca_components'].T)
    if 'reference' in mode:items.append(reference_features(desc,references,state['raw_std']))
    return torch.cat(items,1)

class Predictor:
    def __init__(self,bundle_dir):
        torch.set_num_threads(2);self.bundle=Path(bundle_dir)
        self.manifest=json.loads((self.bundle/'manifest.json').read_text(encoding='utf-8'))
        checkpoint=self.bundle/self.manifest['checkpoint']
        if checkpoint.parent.resolve()!=self.bundle.resolve():raise ValueError('Invalid checkpoint path')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=self.manifest['checkpoint_sha256']:
            raise ValueError('체크포인트 해시가 일치하지 않습니다.')
        self.state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.contexts=self.state['context_ids'];self.encoder=encoder().eval();self.encoder.load_state_dict(self.state['encoder'])
    def predict_video(self,path,context_id,start_seconds=0.,end_seconds=None):
        if context_id not in self.contexts:raise ValueError('학습 범위 밖의 절차 ID입니다.')
        images,stamps=decode_frames(path,start_seconds,end_seconds)
        with torch.inference_mode():
            raw=self.encoder(torch.stack([preprocess(im) for im in images])).unsqueeze(0)
            desc=descriptor(raw);ref=self.state['references'][self.contexts.index(context_id)].unsqueeze(0)
            design=design_features(desc,ref,self.state)
            standardized=(design-self.state['design_mean'])/self.state['design_std']
            logit=standardized@self.state['coefficient']+self.state['intercept']
            p=float(torch.sigmoid(logit/self.state['temperature']).item());scores=[1-p,p]
        label=int(scores[1]>scores[0]);nt=self.state['normal_threshold'];et=self.state['error_threshold']
        decision=('normal_candidate' if label==0 and scores[0]>=nt else
                  'suspected_error' if label==1 and scores[1]>=et else 'uncertain')
        reasons={'normal_candidate':'영상 모델의 정상 후보입니다. 완성품 정상 판정이나 조립 승인을 의미하지 않습니다.',
                 'suspected_error':'영상에서 실행 실수가 의심됩니다. 오류 위치·수정 방법은 이 모델이 예측하지 않습니다.',
                 'uncertain':'검증에서 정한 기준에 따라 판단을 보류합니다. 오류 위치·수정 안내·조립 승인에 사용할 수 없습니다.'}
        if nt>1 and et>1:reasons['uncertain']='검증 성능 기준을 충족하지 못해 이 버전은 실제 점수만 제공하고 모든 판단을 보류합니다. 오류 위치·수정 안내·조립 승인에 사용할 수 없습니다.'
        if self.manifest.get('release_policy')=='scores_only_failed_comparison':
            decision='uncertain'
            reasons['uncertain']='검증 자료로 선택한 후보지만 재사용 시험에서 기존 모델보다 성능이 낮아, 이 버전은 실제 점수만 제공하고 모든 판단을 보류합니다. 기존 모델을 대체하지 않으며 오류 위치·수정 안내·조립 승인에 사용할 수 없습니다.'
        return {'predicted_label':CLASSES[label],'scores':[{'label':n,'score':s} for n,s in zip(CLASSES,scores)],
                'decision':decision,'reason':reasons[decision],'frames_used':len(images),'frame_timestamps_seconds':stamps,
                'context_id':context_id,'can_advance':False,'regions':[]}


