"""Edit actual app screen recordings, with explicit provenance and limits."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,subprocess,json,hashlib
ROOT=Path(__file__).resolve().parents[1];RAW=ROOT/'tmp/car34-demo';WORK=RAW/'edit';WORK.mkdir(exist_ok=True);OUT=ROOT/'dist/car-app-demo-v34';OUT.mkdir(parents=True,exist_ok=True)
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
 if number:d.text((80,1028),f'{number:02d} / 07  ·  실제 Android APK 화면 녹화',font=fonts[24],fill=MUTED)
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
 ('01-guide','01  자동차 가이드','레고 자동차를 고르고,\n따라갈 방식을 정해요','LEGO 31040 기본 자동차 · 21단계\n매 단계 확인과 막힐 때 확인을 제공합니다.\n먼저 생성 이미지로 연결 기능을 시험합니다.','에뮬레이터의 실제 앱 화면입니다. 실물 사진 장면은 7번째에 따로 보여드립니다.',TEAL),
 ('02-normal','02  정상 입력 → 다음 단계','조립 동작을 보고,\n정상 추정으로 진행해요','정상 렌더를 실제 로컬 신경망이 분석합니다.\n1단계를 확인하고 2단계로 이동합니다.\nAI 시험 진행은 검증된 승인과 따로 기록합니다.','개발용 합성 입력 · 기존 v33 단계 모델\n모든 실물 사진이 통과한다는 뜻은 아닙니다.',TEAL),
 ('03-missing','03  뒤 범퍼 누락 → 3D·영상','잘못된 부분에서,\n해당 부품의 동작으로','18단계 뒤 범퍼 누락 입력을 분석합니다.\n결과의 부품 ID로 3D 수정 동작을 연결합니다.\n회전·재생·수정 영상으로 모양을 확인합니다.','개발용 합성 입력 · 실제 AI 결과와 3D 자산 연결\nLDraw 모델 기반 제작이며 AI 3D 자동 생성이 아닙니다.',TEAL),
 ('04-ar','04  에뮬레이터 AR 연결 시험','카메라·추적이 준비돼야\nAR을 시작해요','공식 AR 서비스를 설치하고 가상 카메라를 연결했습니다.\n이 환경에서는 추적 준비가 끝나지 않았습니다.\n18초 후 3D 안내로 돌아갈 수 있게 처리했습니다.','AR 성공 장면을 합성해 넣지 않았습니다.\n실제 ARCore Android 기기에서 마커 추적 검증이 필요합니다.',CORAL),
 ('05-recheck','05  수정 후 새 입력 재검사','새 사진을 다시 분석해,\n다음 단계로 이어가요','뒤 범퍼가 있는 새 정상 렌더를 분석합니다.\n이전 누락 결과를 재사용하지 않습니다.\n시험 진행은 18단계에서 19단계로 이동합니다.','입력은 개발 시점에서 선택한 예시입니다.\n건너뛴 단계는 검사 완료로 바뀌지 않습니다.',TEAL),
 ('06-other-missing','06  다른 부품 누락 방어','부품을 확정하지 못하면,\n정상 통과를 보류해요','21단계의 다른 부품 누락 입력을 보냅니다.\n새 v35 모델이 누락 신호를 의심합니다.\n임의의 앞바퀴 수정 안내 대신 전체 3D로 비교합니다.','새 모델의 개선: 누락을 정상으로 넘기는 오류 감소\n남은 문제: 정상도 자주 보류, 정확한 부품 식별 미검증',CORAL),
 ('07-real-photo','07  실물 레고 사진 입력','실제로 조립한 레고 사진을\n직접 선택해 분석해요','공개 리뷰의 기본 자동차 실사진을 불러옵니다.\n파일명·정답 없이 이미지 픽셀을 분석합니다.\n이 사진은 확신이 부족해 정상 승인을 보류합니다.','사진 출처: iRecommend · Depressor · LEGO 31040 리뷰\n로컬 점검용 참조 사진이며 학습에 사용하지 않았습니다.',CORAL)
]
clips=[];edits=[]
intro=plate('intro','앱 v34 · 새 누락 판단층 v35','레고 자동차 가이드,\n개선된 점과 남은 한계','가이드·정상 진행·뒤 범퍼 수정·재검사\n다른 누락의 진행 보류·실물 사진 선택·AR 점검','합성 입력과 실물 사진을 장면마다 구분합니다.\n결과 화면은 실제 APK와 로컬 AI에서 나온 그대로입니다.')
clips.append(encode('intro',intro,duration=7,still=RAW/'ready.png'));edits.append(dict(name='intro',source='editorial_card',seconds=7))
for i,(name,kicker,title,body,foot,color) in enumerate(scenes,1):
    raw=RAW/(name+'.mp4');assert raw.is_file();back=plate(name,kicker,title,body,foot,i,color);clips.append(encode(name,back,raw));_,secs=imageio_ffmpeg.count_frames_and_secs(str(clips[-1]));edits.append(dict(name=name,source=raw.relative_to(ROOT).as_posix(),seconds=secs,source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest()));print('Edited',name,flush=True)
end=plate('end','평가 결과 · 과장 없이 보는 현재 상태','누락 의심은 늘었지만,\n실사진 완성은 아직','합성 누락 의심: 65 → 321 / 529장\n누락의 잘못된 정상 통과: 65 → 0건\n정상 14장은 모두 보류 / 공개 실사진 3장도 보류','다음 자료: 실물 정상·부품 실제 제거·복원 촬영\n정상 통과율·오경보·부품 위치·실기기 AR 검증이 남았습니다.',color=CORAL)
clips.append(encode('end',end,duration=12,still=RAW/'07-real-photo.png'));edits.append(dict(name='end',source='editorial_card',seconds=12))
concat=WORK/'concat.txt';concat.write_text('\n'.join("file '"+p.as_posix()+"'" for p in clips),encoding='utf-8')
video=OUT/'car-app-demo-v34.mp4';run(['-y','-f','concat','-safe','0','-i',concat,'-c','copy','-map_metadata','-1','-movflags','+faststart',video])
count,seconds=imageio_ffmpeg.count_frames_and_secs(str(video));report=dict(video=video.relative_to(ROOT).as_posix(),width=1920,height=1080,fps=24,frames=count,seconds=seconds,sha256=hashlib.sha256(video.read_bytes()).hexdigest(),edits=edits,real_apk_recording=True,real_neural_inference=True,input_origins=['development_synthetic','public_real_lego_reference'],real_photo_accuracy_validated=False,physical_ar_verified=False,emulator_ar_tracking_verified=False,external_ai_used=False)
(ROOT/'docs/car34-demo-video.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))
