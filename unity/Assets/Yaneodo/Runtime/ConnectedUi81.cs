using System;
using UnityEngine;
namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        static Rect Region81(Texture2D tex){
            if(tex==null)return new Rect(0,0,1,1);
            var a=tex.GetPixels32();int w=tex.width,h=tex.height,l=w,r=0,b=h,t=0;
            for(int i=0;i<a.Length;i++){
                if(a[i].a<30)continue;
                l=Math.Min(l,i%w);r=Math.Max(r,i%w);b=Math.Min(b,i/w);t=Math.Max(t,i/w);
            }
            if(l>r||b>t)return new Rect(0,0,1,1);
            float side=Mathf.Min(Mathf.Min(w,h),Mathf.Max(.23f*Mathf.Max(w,h),2.8f*Mathf.Max(r-l+1,t-b+1)));
            return new Rect(Mathf.Clamp(.5f*(l+r+1-side),0,w-side)/w,Mathf.Clamp(.5f*(b+t+1-side),0,h-side)/h,side/w,side/h);
        }
        void Detail81(Rect rect,Texture tex,Rect src,Texture2D overlay){
            Card(rect,Color.white);
            if(tex==null)return;
            float d=Mathf.Min(rect.width,rect.height);
            var to=new Rect(rect.center.x-d*.5f,rect.center.y-d*.5f,d,d);
            GUI.DrawTextureWithTexCoords(to,tex,src);
            if(overlay!=null)GUI.DrawTextureWithTexCoords(to,overlay,src);
        }
        void LinkPage81(){
            if(cloud96){CloudPage96();return;}
            Header(partTitle,Page.TruckBook,false);
            if(page!=Page.Link81)return;
            if(result81==null){Intro81();return;}
            var a=result81;
            bool issue=a.state=="REVIEW"||a.state=="PERSISTS";
            bool angle=a.state=="ANGLE"||a.state=="UNCERTAIN";
            bool clear=a.state=="CLEARED";
            bool conflict=a.state=="CONFLICT";
            bool quiet=a.state=="QUIET";
            bool limit=a.state=="LIMIT";
            string title=issue?(a.state=="PERSISTS"?"같은 자리를 다시 확인해요":a.basis=="orientation"?"돌기 방향을 확인해요":a.basis=="placement"?"끼운 위치를 확인해요":"이 부품을 확인해요"):
                clear?"이전 위치의 경고가 사라졌어요":quiet?"보이는 곳에 경고가 없어요":conflict?"다른 위치도 확인해요":limit?"설명서와 직접 비교해요":"다른 각도가 필요해요";
            if(issue&&a.basis=="reference")title="사진에서 차이가 보여요";
            string badge=demo81?"합성 연습":"내 사진";
            Label(20,68,350,23,badge+"   ·   USB 검사   ·   설명서 "+a.page+"쪽",14,teal,true);
            Label(20,93,350,44,title,23,ink,true,TextAnchor.MiddleLeft);
            bool guide=openGuide81&&next81!=null;
            var imageArea=new Rect(20,145,350,Mathf.Max(104,height-484));
            Texture2D shown=guide?next81:picture81;
            bool pair=split81&&before81!=null&&!guide;
            if(pair){
                Detail81(new Rect(20,imageArea.y,170,imageArea.height-30),before81,oldSpot81,null);
                Detail81(new Rect(200,imageArea.y,170,imageArea.height-30),picture81,spot81,null);
                Label(20,imageArea.yMax-27,170,26,"수정 전",15,muted,true,TextAnchor.MiddleCenter);
                Label(200,imageArea.yMax-27,170,26,"수정 후",15,teal,true,TextAnchor.MiddleCenter);
            }else if(zoom81&&!guide)Detail81(imageArea,shown,spot81,showMask81?mask81:null);
            else Picture(imageArea,shown);
            if(!guide&&!pair&&!zoom81&&showMask81&&mask81!=null&&picture81!=null){
                float ratio=Mathf.Min(imageArea.width/picture81.width,imageArea.height/picture81.height);
                float w=picture81.width*ratio,h=picture81.height*ratio;
                GUI.DrawTexture(new Rect(imageArea.center.x-w*.5f,imageArea.center.y-h*.5f,w,h),mask81,ScaleMode.StretchToFill,true);
            }
            float y=imageArea.yMax+8;
            string photoToggle=clear&&before81!=null?(pair?"사진 한 장 보기":"수정 전후 비교"):guide?"검사 사진 보기":"추천 각도 보기";
            bool overlay=mask81!=null&&!guide;
            if(Btn(new Rect(20,y,overlay&&!pair?170:350,41),photoToggle,Color.white,teal,next81!=null)){
                if(clear&&before81!=null)split81=!split81;else openGuide81=!openGuide81;
            }
            if(overlay&&!pair&&Btn(new Rect(200,y,170,41),showMask81?"표시 숨기기":"위치 표시",Color.white,ink))showMask81=!showMask81;
            y+=50;
            string detail=issue?"부품 "+a.design+"   ·   "+(a.index+1)+"번째 위치":
                guide?"추천 촬영 방향":(a.support+" / "+a.expected+"개 위치 비교 가능");
            if(clear)detail="다시 확인한 부품   "+a.design;
            Label(20,y,350,31,detail,18,ink,true,TextAnchor.MiddleLeft);
            string words=issue?"주황색은 설명서의 예상 위치예요. 3D에서 부품 모양과 끼우는 방향을 확인한 뒤 다시 찍어 주세요.":
                clear?"이 자리의 차이가 줄었어요. 가려진 부분까지 맞는지 직접 확인한 뒤 다음으로 넘어가세요.":
                quiet?"확인할 수 있는 부분만 비교했어요. 그림과 한 번 더 맞춰 본 뒤 다음으로 넘어가세요.":
                conflict?"처음과 다른 부위에도 차이가 보입니다. 두 위치를 직접 확인하고 다시 찍어 주세요.":
                limit?"보이지 않는 부품이 남아 있어요. 3D와 설명서를 비교하고, 가린 부분을 비워 주세요.":
                a.state=="UNCERTAIN"?"이전 위치를 확인할 수 없어요. 부품을 가리지 않게 그림처럼 다시 촬영해 주세요.":
                a.confidence?"아직 가려진 곳이 있어요. 조립을 바꾸지 말고 그림처럼 각도만 바꿔 찍어 주세요.":
                "조립체와 기준 모양이 잘 맞지 않아요. 단색 바닥에서 조립체 전체가 보이게 찍어 주세요.";
            if(issue&&a.basis=="reference")words="정상 사진과 달라 보이는 부위예요. 표시된 부품과 옆 부품을 3D로 함께 살펴보세요. 누락 여부는 직접 확인해 주세요.";
            if(a.basis=="disagree")words="사진과 3D가 서로 다른 자리를 가리켜요. 강조한 부위가 함께 보이도록 각도를 바꿔 찍어 주세요.";
            if(a.basis=="unstable")words="각도에 따라 결과가 달라져요. 한쪽 옆면도 함께 보이도록 살짝 돌려서 찍어 주세요.";
            if(a.basis=="no_reference")words="앞서 표시된 자리가 잘 보이지 않아요. 처음 사진과 비슷한 방향에서 다시 찍어 주세요.";
            if(guide&&issue)words="강조된 자리를 향해 찍어 주세요. 부품 위치를 고친 뒤에도 같은 부위를 확인합니다.";
            if(failure81!="")words=failure81;
            Label(20,y+39,350,73,words,15,failure81!=""?coral:muted);
            string tag=guide?"주황색 부위가 잘 보이게 찍어 주세요.":pair?"두 사진에서 같은 위치를 확대한 모습이에요.":("사진과 3D에서 위치가 겹친 후보  "+a.matched+"개");
            Label(20,y+111,350,29,tag,13,muted,false,TextAnchor.MiddleLeft);
            int target=a.index>=0?a.index:(a.which.Length==0?scene.focus:a.which[inspectFocus81%a.which.Length]);
            bool hasTarget=target>=0&&target<info81.parts.Length&&!info81.uncertain[target];
            if(quiet&&!demo81&&a.which.Length>1){
                if(Btn(new Rect(20,height-135,170,44),"다른 부품  ›",Color.white,teal))inspectFocus81=(inspectFocus81+1)%a.which.Length;
            }else if(Btn(new Rect(20,height-135,170,44),demo81?"연습 마치기":"설명서로",Color.white,ink)){Go(Page.TruckBook);return;}
            string three=issue?"3D로 위치 확인":hasTarget?"3D  ·  "+info81.parts[target]:"3D 기준";
            if(issue){
                if(Btn(new Rect(200,height-135,170,44),zoom81&&!guide?"전체 사진":"부품 확대",Color.white,teal)){
                    zoom81=guide||!zoom81;openGuide81=false;
                }
            }else if(Btn(new Rect(200,height-135,170,44),three,Color.white,teal,hasTarget))Run(Place81(target));
            if(issue)Primary("3D 수정 안내",()=>Run(Place81(target)),hasTarget);
            else if(demo81&&(clear||limit||quiet))Primary("설명서로 돌아가기",()=>Go(Page.TruckBook));
            else if(quiet||clear)Primary("직접 확인했어요  ·  다음 단계",Next81);
            else Primary(demo81?"다른 각도 예시 검사":angle?"각도를 바꿔 다시 찍기":"다시 찍거나 선택",Again81);
        }
        void Next81(){
            if(cloud96){if(waiting96||state96!="normal"||(Tracking100&&mask81==null))return;}
            else if(demo81||result81==null||(result81.state!="QUIET"&&result81.state!="CLEARED"))return;
            if(step81!=bookIndex||BookStep.id!=key81){Go(Page.TruckBook);return;}
            if(bookSheet+1<BookStep.pdf_pages.Length)OpenBookStep(bookIndex,bookSheet+1);
            else if(bookIndex+1<arrivalIndex.steps.Length)OpenBookStep(bookIndex+1);
            else FinishManual();
        }
        void Intro81(){
            Label(20,76,350,28,"31146    /    USB 검사",14,teal,true);
            Label(20,110,350,46,"사진에서 부품 위치 찾기",24,ink,true);
            Label(20,159,350,66,"PC의 검사 모델이 사진과 이 단계의 3D를 비교해요. 가린 곳이 있으면 다른 각도를 안내합니다.",16,muted);
            float y=219;
            Card(new Rect(20,y,350,160),Color.white);
            Label(37,y+13,313,32,"검사 전 준비",17,ink,true);
            Label(37,y+52,310,90,"1. PC와 휴대폰을 USB로 연결해요.\n2. PC에서 Start-31146-USB.cmd를 열어요.\n3. 준비 완료가 뜨면 사진을 선택해요.",15,ink);
            Label(36,y+122,315,28,"PC에 설치된 모델이 필요해요.",13,teal,true);
            Label(20,height-295,350,74,failure81==""?"촬영 후 선택한 사진만 연결한 PC로 보내요. 검사 과정에서는 사진을 파일로 저장하지 않아요.":failure81,15,failure81==""?muted:coral);
            if(Btn(new Rect(20,height-209,350,48),"합성 사진 3장으로 연습  ·  트럭 14단계",pale,teal))Run(Prepare81(true));
            if(Btn(new Rect(20,height-145,350,48),"PC 없이 기기에서 비교",Color.white,ink)){
                var step=BookStep;Go(Page.TruckBook);Start86(step.id);return;
            }
            Primary("내 사진으로 검사",()=>Run(Prepare81(false)));
        }
        void Camera81(){
            Header(partTitle,Page.Link81,false);
            if(page!=Page.FindPhoto)return;
            string action=mode81=="again"?"고친 자리 다시 확인":mode81=="angle"?"조립은 그대로, 각도만 바꾸기":"전체 모습 찍기";
            Label(20,74,195,36,cloud96?(Repeat100?"고친 자리 다시 확인":"서버 검사"):action,20,ink,true);
            if(cloud96&&Btn(new Rect(216,68,154,42),"휴대폰 검사",pale,teal)){Phone97();return;}
            Picture(new Rect(20,119,113,91),mode81=="first"||next81==null?diagram:next81);
            Label(147,115,222,90,mode81=="first"?"단색 바닥에 놓고 조립체가 화면 안에 모두 들어오게 해 주세요.":"그림의 표시된 부위가 보이도록 맞춰 주세요. 손으로 가리지 마세요.",15,muted,false,TextAnchor.MiddleLeft);
            var box=new Rect(20,221,350,height-425);
            Picture(box,photoReady39?selected39:camera.Preview);
            if(!photoReady39&&camera.Preview==null)Label(36,box.center.y-33,318,72,"카메라가 열리지 않으면\n아래에서 사진을 선택해 주세요.",16,muted,false,TextAnchor.MiddleCenter);
            Label(20,height-196,350,51,failure81!=""?failure81:cloud96?"검사를 누르면 이 사진을 AWS와 학과 서버로 보내요.":"검사를 누르면 사진을 연결한 PC로 보냅니다.",14,failure81==""?muted:coral);
            if(Btn(new Rect(20,height-137,170,44),"사진 선택",Color.white,ink)){
                PickLocal81();
            }
            if(Btn(new Rect(200,height-137,170,44),photoReady39?"다시 찍기":"카메라 켜기",Color.white,teal,photoReady39||!camera.Ready)){
                Discard81(ref selected39);photoReady39=false;photoRevision39++;failure81="";StartCoroutine(camera.StartCamera());
            }
            Primary(photoReady39?(cloud96?(Repeat100?"같은 자리 재검사":"서버에 보내서 검사"):"선택한 사진을 PC로 검사"):"사진 찍기",()=>{
                if(photoReady39){if(cloud96)StartCoroutine(Send96());else Run(Submit81());return;}
                var shot=camera.Snapshot();
                if(shot==null)return;
                Discard81(ref selected39);selected39=shot;photoReady39=true;photoRevision39++;failure81="";camera.StopCamera();
            },photoReady39||camera.Ready);
        }
    }
}
