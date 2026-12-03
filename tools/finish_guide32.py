"""Compose locally rendered geometry into a captioned full-build film. No photo AI."""
from pathlib import Path
from collections import Counter
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,json,subprocess,hashlib,shutil,sys

ROOT=Path(__file__).resolve().parents[1];AREA=ROOT/'assets/guides/car32';OUT=ROOT/'dist/guide32';OUT.mkdir(parents=True,exist_ok=True)
PREVIEW=ROOT/'docs/previews/guide32';PREVIEW.mkdir(parents=True,exist_ok=True)
guide=json.loads((AREA/'guide.json').read_text(encoding='utf-8'))
fontpath=ROOT/'unity/Assets/Yaneodo/Resources/Fonts/NotoSansCJKkr-Regular.otf'
fonts={n:ImageFont.truetype(str(fontpath),n) for n in (20,22,24,28,30,34,40,54,62,72)}
BG=(241,243,245);INK=(22,45,51);MUTED=(91,112,119);TEAL=(0,121,102);CORAL=(187,67,46)
FPS=24;INTRO=96;STEP=108;BUILD_END=INTRO+STEP*21;MISSING_END=BUILD_END+72;REPAIR_END=MISSING_END+168;AR_END=REPAIR_END+192;END=AR_END+120

def wrapped(draw,xy,text,size,width,fill=INK,spacing=12):
    x,y=xy;lines=[]
    for paragraph in text.split('\n'):
        line=''
        for word in paragraph.split():
            candidate=(line+' '+word).strip()
            if line and draw.textlength(candidate,font=fonts[size])>width:
                lines.append(line);line=word
            else:line=candidate
        lines.append(line)
    for line in lines:draw.text((x,y),line,font=fonts[size],fill=fill);y+=size+spacing
    return y

def compose(index):
    frame=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(frame)
    raw=Image.open(ROOT/f'tmp/guide32/car/{index:05d}.png').convert('RGB');frame.paste(raw,(580,98))
    d.text((64,36),'야, 너도 할 수 있어!',font=fonts[24],fill=TEAL)
    d.text((1430,37),'LEGO 31040  /  3D GUIDE',font=fonts[22],fill=MUTED)
    d.line((64,94,1856,94),fill=(211,221,224),width=2)
    d.line((526,150,526,930),fill=(213,224,227),width=2)
    total=sum(len(s['part_ids']) for s in guide['steps'][:max(0,min(21,(index-INTRO)//STEP+1))])
    if index<INTRO:
        tag='처음부터 완성까지';title='작은 부품,\n멋진 자동차';body='65개의 부품이\n오프로드 자동차가 되는 과정.\n한 단계씩 함께 만들어 봐요.';detail='공식 설명서 21단계';bottom='조립 → 누락 수정 예시 → 가상 AR 배치';accent=TEAL
    elif index<BUILD_END:
        s=guide['steps'][(index-INTRO)//STEP];tag=f"STEP {s['index']:02d} / 21";title=s['title'];body=s['instruction'];detail=f"이번 단계 {len(s['part_ids'])}개 · 누적 {total}/65개";bottom=f"공식 설명서 {s['manual_page']}쪽 · "+('밑면을 보며 조립해요' if s['index']<=3 else '뒤쪽에서 확인해요' if s['index']>=18 else '완성 위치와 방향을 확인해요');accent=TEAL
        phase=((index-INTRO)%STEP)/STEP
        d.rounded_rectangle((1500,112,1830,164),radius=24,fill=(225,238,233))
        d.text((1520,121),'새 부품 이동 중' if phase<.74 else '자리와 방향 확인',font=fonts[24],fill=TEAL)
    elif index<MISSING_END:
        tag='수정 안내 예시';title='바퀴가\n빠졌다면?';body='앞쪽 바퀴 하나가 없는\n상황을 만들어 보았어요.\n고칠 부품과 위치를 확인해요.';detail='연출된 누락 · AI 판정 아님';bottom='영상은 가이드 표현 예시입니다. 실제 사진 판정 결과가 아닙니다.';accent=CORAL
    elif index<REPAIR_END:
        tag='부품을 이렇게 끼워요';title='위치를 맞추고,\n옆으로 끼워요';body='초록 부품이 움직이는\n경로를 따라가요.\n연한 모양이 도착 자리예요.';detail='타이어 + 휠 → 앞쪽 축';bottom='원래 부품색으로 돌아오면 조립 위치에 도착한 거예요.';accent=TEAL
    elif index<AR_END:
        tag='가상 AR 배치 미리보기';title='책상 위에서도\n같은 동작으로';body='15cm 마커 오른쪽에\n수정 모형이 놓이는\n구성을 미리 보여드려요.';detail='가상 책상 · 실제 기기 촬영 아님';bottom='실제 AR 추적·레고 위 자동 정렬을 검증한 영상은 아닙니다.';accent=TEAL
    else:
        tag='21단계 모두 따라왔어요';title='완성!\n이제 달려볼까요';body='바퀴 네 개, 앞뒤 조명,\n지붕과 안테나를\n마지막으로 확인해 주세요.';detail='65/65개 부품 포함';bottom='3D: Philippe Hurbain · LDraw CCAL 2.0 / 부품: LDraw Library';accent=TEAL
    d.rounded_rectangle((64,148,490,202),radius=20,fill=(224,238,233) if accent==TEAL else (250,230,223))
    d.text((84,159),tag,font=fonts[24],fill=accent)
    y=wrapped(d,(64,236),title,54,430,INK,16)
    y=wrapped(d,(64,max(430,y+44)),body,30,426,MUTED,16)
    d.rounded_rectangle((64,800,490,924),radius=20,fill=(255,255,255))
    wrapped(d,(88,826),detail,24,378,accent,10)
    d.text((590,966),bottom,font=fonts[22],fill=MUTED)
    d.rounded_rectangle((64,1030,1856,1038),radius=4,fill=(215,224,226))
    progress=max(.002,min(1,index/(END-1)));d.rounded_rectangle((64,1030,64+1792*progress,1038),radius=4,fill=accent)
    return frame

def srt_time(f):
    ms=round(f/FPS*1000);return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'

def main():
    if len(sys.argv)>1 and sys.argv[1]=='preview':
        for i in (48,INTRO+STEP*6+50,BUILD_END+36,MISSING_END+70,REPAIR_END+96,END-50):
            path=ROOT/f'tmp/guide32/car/{i:05d}.png'
            if path.exists():compose(i).save(PREVIEW/f'film-{i:05d}.jpg',quality=93)
        print('Composed available preview frames');return
    meta=json.loads((AREA/'render.json').read_text());assert meta['frames']==END
    frames=sorted((ROOT/'tmp/guide32/car').glob('*.png'));assert len(frames)==END and all(p.name==f'{i:05d}.png' for i,p in enumerate(frames))
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();video=OUT/'car-31040-full-guide.mp4'
    cmd=[ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(FPS),'-i','-','-an','-c:v','libx264','-profile:v','high','-level','4.1','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart','-map_metadata','-1',str(video)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for i in range(END):
            frame=compose(i);proc.stdin.write(frame.tobytes())
            if i in (48,INTRO+STEP*6+50,BUILD_END+36,MISSING_END+70,REPAIR_END+96,END-50):frame.save(PREVIEW/f'film-{i:05d}.jpg',quality=93)
            if i%480==0:print('Composited frames',i,'/',END,flush=True)
        proc.stdin.close();error=proc.stderr.read();code=proc.wait();assert code==0,error.decode(errors='replace')
    finally:
        if proc.poll() is None:proc.kill()
    stream=ROOT/'unity/Assets/StreamingAssets/Guide32';stream.mkdir(parents=True,exist_ok=True);shutil.copy2(video,stream/'car-31040-full.mp4')
    captions=[]
    for j,s in enumerate(guide['steps']):
        a=INTRO+j*STEP;b=a+STEP
        captions.append(f"{j+1}\n{srt_time(a)} --> {srt_time(b)}\n{s['index']:02d}. {s['title']}\n{s['instruction']}\n")
    (OUT/'car-31040-ko.srt').write_text('\n'.join(captions),encoding='utf-8')
    for step in range(1,7):
        target=stream/f'step-{step:02d}-repair.mp4'
        subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-framerate','24','-i',str(ROOT/f'tmp/guide32/comet-{step:02d}/%04d.png'),'-c:v','libx264','-profile:v','baseline','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','-an','-map_metadata','-1',str(target)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    count,duration=imageio_ffmpeg.count_frames_and_secs(str(video));assert count==END and abs(duration-END/FPS)<.05
    report=dict(video=video.relative_to(ROOT).as_posix(),width=1920,height=1080,fps=FPS,frames=count,seconds=duration,official_steps=21,physical_parts=65,all_parts_mapped_once=True,car_ai_inference=False,ar_segment='virtual_marker_relative_preview_not_device_capture',real_review_images_in_video=False,sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    (ROOT/'docs/guide32-video.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report))

if __name__=='__main__':main()
