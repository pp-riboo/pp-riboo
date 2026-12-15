"""Local-only Windows photo review for the same 31146 engine as USB."""
import base64, contextlib, hashlib, io, queue, sys, threading, tkinter as tk
from tkinter import ttk, filedialog
from PIL import Image, ImageOps, ImageTk
from usb import BASE

def clean(data):
    with Image.open(io.BytesIO(data),formats=['JPEG','PNG']) as im:
        if im.width*im.height>34000000 or getattr(im,'n_frames',1)!=1:raise ValueError()
        rgb=ImageOps.exif_transpose(im).convert('RGB')
        rgb.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        rgb.info.clear()
        out=io.BytesIO();rgb.save(out,format='PNG')
        return out.getvalue()
def decode(data):
    return Image.open(io.BytesIO(base64.b64decode(data))).convert('RGBA')
def worker():
    try:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            from core92 import boot,analyze,catalog
            e=boot()
        q.put(('ready',list(catalog())))
    except Exception as ex:
        q.put(('fail',type(ex).__name__));return
    while True:
        key,data,mode,prior=jobs.get()
        try:
            a=analyze(e,data,key,mode,prior)
            pic=Image.open(io.BytesIO(data)).convert('RGBA')
            if a['overlay']:pic=Image.alpha_composite(pic,decode(a['overlay']).resize(pic.size))
            q.put(('ok',a,pic,decode(a['guide'])))
        except Exception as ex:q.put(('error',type(ex).__name__))
def show(pic,c):
    pic.thumbnail((380,310),Image.Resampling.LANCZOS)
    c.delete('all');c.pic=ImageTk.PhotoImage(pic);c.create_image(190,155,image=c.pic)
def lock(busy):
    for w in buttons:w.config(state='disabled' if busy else 'normal')
    stage.config(state='disabled' if busy else 'readonly')
def reset(*args):
    global previous,mode,idx
    previous='';mode='first';idx=0;seen.clear()
    for c in panels:c.delete('all')
    state.config(text='조립 사진을 선택하거나 합성 연습을 시작하세요.')
    detail.config(text='자신이 조립하려던 설명서 단계를 먼저 고르세요.')
    sample.config(text='합성 연습 시작');photo.config(text='내 사진 열기')
def run(demo):
    global raw,practice
    try:
        if demo:
            if not practice or idx==0:
                reset();stage.set('truck-14')
            raw=(BASE/'demo'/('%d.png'%idx)).read_bytes()
        else:
            name=filedialog.askopenfilename(filetypes=[('JPEG / PNG','*.png *.jpg *.jpeg')])
            if not name:return
            with open(name,'rb') as f:data=f.read(32000001)
            if len(data)>32000000:raise ValueError()
            raw=clean(data)
            if practice:reset()
        practice=demo
        if hashlib.sha256(raw).digest() in seen:
            detail.config(text='이미 검사한 사진입니다. 새 사진을 고르세요.');return
        lock(True);state.config(text='사진과 3D 모형을 비교 중입니다…')
        for c in panels:c.delete('all')
        detail.config(text=('합성 연습' if practice else '내 사진')+'   /   '+stage.get())
        jobs.put((stage.get(),raw,mode,previous))
    except Exception:detail.config(text='사진을 읽지 못했습니다. 다른 JPG 또는 PNG를 선택하세요.')
def poll():
    global previous,mode,idx
    try:item=q.get_nowait()
    except queue.Empty:root.after(60,poll);return
    if item[0]=='fail':
        state.config(text='시작 실패 · '+item[1]);detail.config(text='GPU와 설치 상태를 확인한 뒤 Check-Core.cmd를 실행하세요.')
        if test:root.destroy()
        return
    lock(False)
    if item[0]=='ready':
        stage.config(values=item[1]);stage.set('truck-14');reset()
        if test:run(True)
    elif item[0]=='error':
        state.config(text='검사 보류 · 다른 사진을 선택하세요.')
        if test:root.destroy();return
    else:
        _,a,pic,guide=item
        show(pic,panels[0]);show(guide,panels[1])
        seen.add(hashlib.sha256(raw).digest())
        s=a['state']
        desc={'REVIEW':'표시된 자리를 확인하세요','ANGLE':'다른 각도에서 확인해 주세요','CLEARED':'이전 위치 경고 해제 · 직접 확인하세요','QUIET':'보이는 부위에 경고 없음','PERSISTS':'같은 위치에 차이가 남았습니다','CONFLICT':'다른 위치에 차이가 있어요','UNCERTAIN':'이전 위치가 보이도록 다시 찍어 주세요','LIMIT':'비교 보류 · 시점을 바꿔 주세요'}
        state.config(text=desc[s]+('   ·   '+a['design']+' / '+a['part'] if a['part'] else ''))
        detail.config(text=('합성 연습' if practice else '내 사진')+'     후보 %d개    ·    3D 대응 %d개    ·    %.1f초'%(a['proposals'],a['matched'],a['ms']/1000))
        if s=='REVIEW':previous=a['part']
        if s=='CLEARED':previous=''
        mode='again' if previous else 'angle' if s=='ANGLE' else 'first'
        photo.config(text='내 사진 열기' if practice else '고친 사진 재검사' if previous else '새 사진 검사')
        if test:
            print(idx,s,a['part'],flush=True)
            if s!=['ANGLE','REVIEW','CLEARED'][idx]:root.destroy();return
            if idx==2:root.ok=True;root.destroy();return
        idx=(idx+1) if practice and ((idx==0 and s=='ANGLE') or (idx==1 and s=='REVIEW')) else 0
        sample.config(text=['합성 연습 시작','다른 각도 예시','복구 예시 재검사'][idx])
        if test:run(True)
    root.after(60,poll)
if __name__=='__main__':
    test='--test' in sys.argv
    root=tk.Tk()
    if test:root.withdraw()
    root.title('리부  /  31146   ·   주력 모델 v81')
    root.configure(bg='#f1f6f7')
    def label(t,size):
        w=tk.Label(root,text=t,font=('Malgun Gothic',size,'bold'),fg='#143c4c',bg='#f1f6f7')
        w.pack(pady=4);return w
    label('리부    /    31146      ·      RF-DETR + DINOv2',16)
    bar=tk.Frame(root,bg='#f1f6f7');bar.pack(pady=5)
    stage=ttk.Combobox(bar,width=18,state='disabled');stage.pack(side='left',padx=7)
    stage.bind('<<ComboboxSelected>>',reset)
    def button(t,f):
        w=tk.Button(bar,text=t,command=f,bg='#00675e',fg='white',font=('Malgun Gothic',11,'bold'),width=16,pady=6,relief='flat')
        w.pack(side='left',padx=4);return w
    photo=button('내 사진 열기',lambda:run(False));sample=button('합성 연습 시작',lambda:run(True))
    buttons=[photo,sample,button('처음부터',reset)]
    state=label('GPU에 검사 모델을 불러오고 있습니다',16)
    group=tk.Frame(root,bg='#f1f6f7');group.pack(padx=14)
    panels=[]
    for j,txt in enumerate(['입력 사진  /  예상 위치','3D 기준  /  권장 시점']):
        tk.Label(group,text=txt,font=('Malgun Gothic',11,'bold'),fg='#143c4c',bg='#f1f6f7').grid(row=0,column=j,pady=5)
        c=tk.Canvas(group,width=380,height=310,bg='white',highlightthickness=0)
        c.grid(row=1,column=j,padx=5);panels.append(c)
    detail=label('잠시 기다려 주세요.',11)
    label('주황색은 차이 후보입니다. 경고가 없어도 완성 여부를 직접 확인하세요.',10)
    practice=False;seen=set();q=queue.Queue();jobs=queue.Queue()
    lock(True);threading.Thread(target=worker,daemon=True).start();root.after(60,poll);root.mainloop()
    if test and not getattr(root,'ok',False):sys.exit(1)
