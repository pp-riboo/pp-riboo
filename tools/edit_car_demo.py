"""Edit actual app screen recordings, with explicit provenance and limits."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,subprocess,json,hashlib
ROOT=Path(__file__).resolve().parents[1];RAW=ROOT/'tmp/car-demo';WORK=RAW/'edit';WORK.mkdir(exist_ok=True);OUT=ROOT/'dist/car-app-demo';OUT.mkdir(parents=True,exist_ok=True)
FF=imageio_ffmpeg.get_ffmpeg_exe();FONT=ROOT/'unity/Assets/Yaneodo/Resources/Fonts/NotoSansCJKkr-Regular.otf'
fonts={n:ImageFont.truetype(str(FONT),n) for n in (24,28,32,36,42,56,64)}
INK='#172a37';MUTED='#5f7280';TEAL='#087d6b';CORAL='#b84d35';BG='#f3f6f8'
def wrapped(d,x,y,text,size=36,width=1060,color=INK):
 for paragraph in text.split('\n'):
  line=''
  for word in paragraph.split():
   candidate=(line+' '+word).strip()
   if line and d.textlength(candidate,font=fonts[size])>width:d.text((x,y),line,font=fonts[size],fill=color);y+=size+18;line=word
   else:line=candidate
  d.text((x,y),line,font=fonts[size],fill=color);y+=size+18
 return y
def plate(name,kicker,title,body,foot,number=0,color=TEAL):
 im=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(im)
 d.text((80,48),'야, 너도 할 수 있어!  /  자동차 앱 시연',font=fonts[28],fill=TEAL)
 d.line((80,105,1840,105),fill='#d7e1e5',width=2)
 d.rounded_rectangle((80,154,1130,210),radius=18,fill='#e0eee9' if color==TEAL else '#f7e7e1');d.text((104,163),kicker,font=fonts[28],fill=color)
 y=wrapped(d,80,260,title,64,1060)
 y=wrapped(d,80,max(470,y+40),body,36,1060,MUTED)
 d.rounded_rectangle((80,845,1130,995),radius=22,fill='white');wrapped(d,105,865,foot,28,1000,color)
 d.rounded_rectangle((1232,36,1828,1044),radius=30,fill='#dce5e9')
 if number:d.text((80,1028),f'{number:02d} / 05  ·  실제 Android APK 화면 녹화',font=fonts[24],fill=MUTED)
 p=WORK/(name+'.png');im.save(p);return p
def run(args):subprocess.run([FF,'-hide_banner','-loglevel','error',*map(str,args)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
def encode(name,back,source=None,duration=None,still=None):
 out=WORK/(name+'.mp4');args=['-y','-loop','1','-framerate','24','-i',back]
 if source:args+=['-i',source]
 else:args+=['-loop','1','-framerate','24','-i',still]
 args+=['-filter_complex','[1:v]fps=24,scale=540:960,setsar=1[v];[0:v][v]overlay=1260:60:shortest=1,format=yuv420p[out]','-map','[out]','-an']
 if duration:args+=['-t',str(duration)]
 else:args+=['-shortest']
 args+=['-c:v','libx264','-preset','fast','-crf','19','-profile:v','high','-level','4.1','-r','24','-map_metadata','-1','-movflags','+faststart',out];run(args);return out
scenes=[
 ('01-guide','01  가이드 선택','자동차를 고르고,\n따라갈 방식을 정해요','LEGO 31040 · 21단계 · 65개 부품\n매 단계 검사와 막힐 때 검사를 선택합니다.\n이번 녹화는 생성 이미지로 AI를 시험합니다.','실물 촬영 영상이 아닙니다. 앱 화면과 추론 결과는 실제 실행입니다.',TEAL),
 ('02-normal','02  정상 → 다음 단계','조립 방법을 보고,\nAI가 정상인지 확인해요','입체 조립 동작을 먼저 살펴봅니다.\n정상 이미지를 실제 신경망으로 분석합니다.\n정상 추정 후 1단계에서 2단계로 이동합니다.','AI 시험 진행입니다. 검증된 실물 조립 승인과 별도로 기록됩니다.',TEAL),
 ('03-missing','03  누락 → 부품별 수정 안내','바퀴가 빠졌다면,\n끼울 위치와 방향을 봐요','중간 단계를 건너뛰어 21단계를 검사합니다.\n누락 의심 위치와 정상 모습을 비교합니다.\n해당 휠·타이어의 3D 동작과 영상을 봅니다.','오류 결과에 연결된 실제 부품 안내입니다. 건너뛴 단계는 완료로 처리하지 않습니다.',TEAL),
 ('04-ar','04  AR 연결 상태 확인','AR은 아직\n실기기 확인이 필요해요','앱에서 15cm 마커 안내로 들어갑니다.\n이 에뮬레이터에서는 AR 추적을 확인하지 못했습니다.\n3D·영상 안내로 돌아갈 수 있습니다.','실제 레고 위 AR 정렬 성공 영상이 아닙니다. 실기기 카메라·추적 검증이 남아 있습니다.',CORAL),
 ('05-recheck','05  수정 후 다시 검사','새 입력을 분석하고,\n현재 단계를 기록해요','정상 바퀴가 있는 새 이미지를 분석합니다.\n이전 오류를 재사용하지 않고 다시 추론합니다.\n미검사 단계는 완료 목록에 추가하지 않습니다.','자동차 실사진의 정확도는 미검증입니다. 합성 시험 성공을 실사용 완성으로 보지 않습니다.',TEAL)]
clips=[];edits=[]
intro=plate('intro','구현 상태를 확인하는 실제 실행 시연','자동차 가이드,\n지금 어디까지 될까?','가이드 → 정상·누락 AI 검사 → 3D 수정 → 재검사\n새 자동차 APK를 에뮬레이터에서 직접 조작했습니다.','입력: 개발용 합성 이미지  /  판정: 실제 로컬 신경망\n음성 없이 한글 설명으로 안내합니다.')
clips.append(encode('intro',intro,duration=7,still=RAW/'ready.png'));edits.append(dict(name='intro',source='editorial_card',seconds=7))
for i,(name,kicker,title,body,foot,color) in enumerate(scenes,1):
 raw=RAW/(name+'.mp4');assert raw.is_file()
 back=plate(name,kicker,title,body,foot,i,color)
 clips.append(encode(name,back,raw));count,seconds=imageio_ffmpeg.count_frames_and_secs(str(clips[-1]));edits.append(dict(name=name,source=raw.relative_to(ROOT).as_posix(),seconds=seconds,source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest()));print('Edited',name,flush=True)
end=plate('end','현재 구현과 남은 작업','앱의 연결은 구현,\n실사진·AR 검증은 다음','구현: 자동차 21단계·정상 진행·누락 3D·재검사\n미완료: 실사진 일반화·다양한 오류·실기기 AR\n종이접기 2종과 전체 초기 작품 구성도 남아 있습니다.','시연 범위: 1단계 정상과 21단계 목표 바퀴 누락\n다른 부품 누락을 정상으로 추정한 사례가 있어 검증된 승인은 보류합니다.')
clips.append(encode('end',end,duration=10,still=RAW/'05-recheck.png'));edits.append(dict(name='end',source='editorial_card',seconds=10))
concat=WORK/'concat.txt';concat.write_text('\n'.join("file '"+p.as_posix()+"'" for p in clips),encoding='utf-8')
video=OUT/'car-app-demo.mp4';run(['-y','-f','concat','-safe','0','-i',concat,'-c','copy','-map_metadata','-1','-movflags','+faststart',video])
count,seconds=imageio_ffmpeg.count_frames_and_secs(str(video));report=dict(video=video.relative_to(ROOT).as_posix(),width=1920,height=1080,fps=24,frames=count,seconds=seconds,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),edits=edits,real_apk_recording=True,real_neural_inference=True,input_origin='development_synthetic',physical_ar_verified=False,real_photo_accuracy_validated=False,external_ai_used=False)
(ROOT/'docs/car-demo-video.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
