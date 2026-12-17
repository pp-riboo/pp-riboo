using System;
using System.Collections;
using System.Threading.Tasks;
using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        // Overlay mode shows a registered mesh over the image which was analyzed.
        // Live mode always shows an image and a registration computed from that same
        // image. A failed or stale match hides the guidance. This is object-relative
        // camera registration, not a persistent world anchor or a verified insertion path.
        Texture2D frame86,overlay86;
        int motionId86;
        float position86,start86,stamp86;
        bool animate86,live86,track86,close86;
        string liveText86="";
        void OpenMotion86(){
            if(read86==null||!read86.Alert||mask81==null)return;
            motionLens86=false;sheet86=Sheet86.Motion;
            StartMotion86(false);
        }
        void EndLive86(){
            ++motionId86;
            if(live86&&camera!=null)camera.StopCamera();
            live86=track86=animate86=close86=false;liveText86="";
            Discard81(ref frame86);Discard81(ref overlay86);
        }
        void StartMotion86(bool capture){
            EndLive86();
            if(mesh86==null||read86==null||(!motionLens86&&read86.Index<0))return;
            live86=capture;position86=capture?1:0;animate86=!capture;start86=Time.unscaledTime;
            if(capture){
                liveText86="조립체가 화면 중앙에 오게 놓으세요.";
                StartCoroutine(camera.StartCamera());
            }
            StartCoroutine(Layers86(motionId86,phone86,mesh86,siteMotion87?at87:read86,capture));
        }
        void CloseMotion86(){
            EndLive86();sheet86=siteMotion87?Sheet86.Point:motionLens86?Sheet86.Part:Sheet86.Result;siteMotion87=motionLens86=false;partTitle=Name86(key81);
        }
        static bool SameArea86(Reading86 a,Reading86 b,int slot){
            // Geometric drift can swap mirrored positions. Require temporal agreement
            // and a visible target before drawing over a new frame.
            float diff=0;
            for(int i=0;i<9;i++){float d=a.raw[i]-b.raw[i];diff+=d*d;}
            if(diff>.32f||a.raw[11]<=0||b.raw[11]/a.raw[11]<.77f||b.raw[11]/a.raw[11]>1.31f)return false;
            if(Math.Abs(a.raw[9]-b.raw[9])>.095f||Math.Abs(a.raw[10]-b.raw[10])>.095f)return false;
            return a.Visible(slot)>=32&&b.Visible(slot)>=32;
        }
        IEnumerator Layers86(int token,PhoneModel86 model,PhoneMesh86 shape,Reading86 origin,bool capture){
            var part=motionLens86?shape.Any(lensSlot86):shape.Subject(prior86>=0?prior86:origin.Index);
            var prev=capture?new Reading86(shape.slots.Length):origin;
            var dest=capture?new Reading86(shape.slots.Length):null;
            bool seek=true;
            Color32[] buffer=null;
            byte[] frameBuffer=capture?new byte[Frame86.Pixels*3]:null;
            byte[] layer=new byte[Frame86.Pixels*4];
            int lastFrame=-1,round=0,previousVersion=-1;
            float due=0;
            while(token==motionId86&&local86&&sheet86==Sheet86.Motion&&page==Page.Link81){
                if(animate86){
                    float t=(Time.unscaledTime-start86)/2.6f;
                    position86=Mathf.Clamp01((t-Mathf.Floor(t)) *1.55f-.14f);
                }
                float progress=position86;
                if(capture&&(!camera.Ready||camera.Preview==null)){
                    track86=false;seek=true;yield return null;continue;
                }
                int number=Mathf.RoundToInt(progress*32);
                if(Time.unscaledTime<due||(!capture&&lastFrame==number)||(capture&&previousVersion==camera.Revision86)){
                    yield return null;continue;
                }
                int w=0,h=0;Color32[] colors=null;
                if(capture){
                    var tex=camera.Preview;w=tex.width;h=tex.height;colors=buffer=camera.CopyPreview87(buffer);
                    if(colors==null){track86=false;seek=true;yield return null;continue;}
                    previousVersion=camera.Revision86;
                }
                lastFrame=number;
                bool show=false,valid=false;
                byte[] pixels=null;
                bool reset=seek||round%5==0;
                float sampled=Time.unscaledTime;
                var job=Task.Run(()=>{
                    if(capture){
                        pixels=Frame86.Fit(colors,w,h,true,frameBuffer);
                        valid=model.Follow(shape,pixels,prev,dest,reset);
                        if(!valid||seek||!SameArea86(prev,dest,part.slot))return;
                    }
                    show=model.Draw(part,capture?dest:origin,progress,layer)!=null;
                });
                while(token==motionId86&&!job.IsCompleted)yield return null;
                if(token!=motionId86)yield break;
                if(job.IsFaulted||job.IsCanceled){
                    track86=false;liveText86="정렬을 다시 시작하거나 3D로 확인해 주세요.";yield break;
                }
                if(capture){
                    if(!camera.Ready){track86=false;seek=true;yield return null;continue;}
                    round++;seek=!valid;
                    if(valid){var tmp=prev;prev=dest;dest=tmp;}
                    frame86=Frame86.FromRGB(pixels,frame86);
                    show&=Time.unscaledTime-sampled<1.2f;
                    liveText86=show?"부품을 표시했어요. 천천히 움직여 주세요.":valid?"같은 위치인지 한 번 더 맞추고 있어요.":"위치를 놓쳤어요. 원래 각도로 천천히 돌려 주세요.";
                }
                if(show)overlay86=Frame86.FromRGBA(layer,overlay86);
                track86=show;stamp86=Time.unscaledTime;due=Time.unscaledTime+(capture ? .025f : .032f);
                yield return null;
            }
        }
        void MotionPage86(){
            Tag86(20,70,live86?110:93,live86?"카메라 AR":Training88||siteMotion87&&practiceSite88?"합성 연습":"사진 위 안내",teal,pale);
            Label(139,69,231,30,Name86(key81),15,muted,true,TextAnchor.MiddleRight);
            Label(20,109,350,40,motionLens86?LensName86():PartName86(prior86>=0?prior86:read86.Index),21,ink,true,left86);
            var box=new Rect(20,161,350,height-458);
            bool visible=track86&&(!live86||camera.Ready&&Time.unscaledTime-stamp86<1.3f);
            if(live86&&(!visible||frame86==null))ViewSquare86(box,camera.Preview,true);
            else Detail81(box,live86?frame86:siteMotion87?sitePhoto87:picture81,close86&&!live86?(siteMotion87?siteRect87:motionLens86?targetBox86:spot81):new Rect(0,0,1,1),visible?overlay86:null);
            float y=height-288;
            if(Btn(new Rect(20,y,112,44),animate86?"일시 정지":"재생",pale,teal)){
                animate86=!animate86;if(animate86)start86=Time.unscaledTime-((position86>=.997f?0:position86)+.14f)/1.55f*2.6f;
            }
            float val=PlaybackBar(y+22,position86,146);
            if(Mathf.Abs(val-position86)>.001f){animate86=false;position86=val;}
            if(Btn(new Rect(20,y+55,170,44),live86?"사진으로 복귀":close86?"사진 전체":"자리 확대",Color.white,ink)){
                if(live86)StartMotion86(false);else close86=!close86;return;
            }
            if(Btn(new Rect(200,y+55,170,44),live86?"다시 맞추기":example86?"완성 위치":"카메라 AR",Color.white,teal)){
                if(example86){animate86=false;position86=1f;}else StartMotion86(true);
            }
            string line=live86?(!camera.Ready?"카메라를 준비하고 있어요. 화면이 안 보이면 권한을 확인하고 다시 맞추기를 누르세요.":liveText86):"파란 테두리는 목표 위치예요. 이동은 위치 설명용이며 실제 결합 방향은 설명서를 확인하세요.";
            Label(21,y+107,348,65,line,14,live86&&!visible?amber86:muted,false,left86);
            if(Btn(new Rect(20,height-95,170,60),"3D 돌려보기",pale,teal)){
                bool lens=motionLens86;CloseMotion86();if(lens)LensPlace86();else Run(Place81(prior86>=0?prior86:read86.Index));return;
            }
            if(Btn(new Rect(200,height-95,170,60),siteMotion87?"한 곳 검사로 복귀":motionLens86?"부품으로 돌아가기":example86?"수정 사진 검사":"고친 뒤 다시 찍기")){
                bool lens=motionLens86;CloseMotion86();if(!lens)Shoot86();return;
            }
        }
    }
}
