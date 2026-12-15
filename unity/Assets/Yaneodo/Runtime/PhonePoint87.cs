using System;
using System.Collections;
using System.Threading.Tasks;
using UnityEngine;
namespace Yaneodo {
    public sealed partial class GuideExperience {
        byte[] lastPixels87,siteBytes87;
        string source87="",siteSource87="";
        readonly CaptureGuard87 used87=new CaptureGuard87(),pointUsed87=new CaptureGuard87();
        Reading86 at87;
        Texture2D sitePhoto87,siteMask87,firstPhoto87,firstMask87;
        Rect firstRect87,siteRect87;
        bool compare87,show87,zoom87,siteMotion87;
        int pinned87;
        void CloseSite87(){
            Discard81(ref sitePhoto87);Discard81(ref siteMask87);
            Discard81(ref firstPhoto87);Discard81(ref firstMask87);
            at87=null;siteBytes87=null;siteSource87="";pinned87=0;
            practiceSite88=false;pointUsed87.Clear();compare87=siteMotion87=false;
        }
        // A user-selected part is an independent inquiry. The original assessment
        // and its suspected position remain intact. No success on this page can
        // confirm a step. Only a new full evaluation can do that.
        IEnumerator CompareSite87(byte[] rgb,bool repeat){
            int slot=lensSlot86,rev=photoRevision39;
            if(!local86||example86||mesh86==null||lastPixels87==null||modelSlot86==null||
               slot<1||!CanSee86(slot)||origins86.source[slot-1].Length==0||
               (repeat&&(slot!=pinned87||at87==null)))yield break;
            if(repeat&&(pointUsed87.Contains(source87,rgb)||used87.Contains(source87,rgb))){
                failure81="이미 본 사진이에요. 새로 찍은 사진을 골라 주세요.";yield break;
            }
            if(!repeat)CloseSite87();
            var m=mesh86;var model=phone86;
            task86="선택한 부품 한 곳을 비교하고 있어요.";
            var work=Task.Run(()=>model.CheckSite87(m,slot,rgb,repeat));
            while(!work.IsCompleted)yield return null;
            task86="";
            if(!local86||m!=mesh86||slot!=lensSlot86||rev!=photoRevision39)yield break;
            if(work.IsFaulted||work.IsCanceled){
                if(repeat)failure81="이 자리를 다시 비교할 수 없어요. 각도를 바꿔 보세요.";
                else notice="선택한 부위를 확인할 수 없어요.";
                yield break;
            }
            if(repeat&&firstPhoto87==null){
                firstPhoto87=sitePhoto87;sitePhoto87=null;
                firstMask87=siteMask87;siteMask87=null;firstRect87=siteRect87;
            }
            Discard81(ref sitePhoto87);Discard81(ref siteMask87);
            at87=work.Result;pinned87=slot;
            siteSource87=repeat?source87:"";practiceSite88|=practiceAlbum88||ReferenceNotes88.IsExample(siteSource87);siteBytes87=rgb;
            pointUsed87.Add(siteSource87,rgb);
            sitePhoto87=Frame86.FromRGB(rgb);
            siteMask87=Frame86.FromRGBA(at87.overlay);
            siteRect87=siteMask87==null?new Rect(0,0,1,1):Region81(siteMask87);
            compare87=firstPhoto87!=null&&firstMask87!=null&&siteMask87!=null;
            zoom87=false;show87=true;
            Discard81(ref selected39);photoReady39=false;failure81="";
            sheet86=Sheet86.Point;Go(Page.Link81);
        }
        void CompareWhole87(){
            if(siteBytes87==null||firstPhoto87==null||example86)return;
            var bytes=siteBytes87;source87=siteSource87;
            CloseSite87();ExitLens86();
            Run(Inspect86(bytes,false));
        }
        void PointPage87(){
            if(at87==null||sitePhoto87==null||pinned87!=lensSlot86||origins86==null)return;
            var r=at87;
            Color tone=r.Alert?amber86:r.Ready?good86:teal;
            string start=origins86.source[pinned87-1];
            Tag86(20,69,125,practiceSite88?"합성 연습 · 한 곳":"직접 선택한 자리",tone,r.Alert?peach86:r.Ready?mint86:pale);
            Label(151,68,220,31,(start.StartsWith("kit-")?"앱 "+(Index86(start)+1)+"단계":Name86(start))+"에서 추가",14,muted,false,TextAnchor.MiddleRight);
            string head=r.Alert?"이 자리에서 차이가 보여요":r.Ready?"뚜렷한 차이는 안 보여요":"다른 각도가 필요해요";
            Label(20,107,350,38,head,21,ink,true,left86);
            Label(21,146,350,32,LensName86(),16,tone,true,left86);
            float y=height-293;var area=new Rect(20,184,350,y-195);
            bool pair=firstPhoto87!=null&&firstMask87!=null&&siteMask87!=null;
            if(compare87&&pair){
                Card(area,Color.white);
                float size=Mathf.Min(area.height-36,162);
                for(int j=0;j<2;j++){
                    var box=new Rect((j==0?107:283)-size*.5f,area.center.y-size*.5f-15,size,size);
                    var uv=zoom87?new Rect(0,0,1,1):j==0?firstRect87:siteRect87;
                    Detail81(box,j==0?firstPhoto87:sitePhoto87,uv,show87?(j==0?firstMask87:siteMask87):null);
                    Label(box.center.x-80,box.yMax+2,160,29,j==0?"첫 사진":"지금 사진",14,j==0?ink:tone,true,mid86);
                }
            }else Detail81(area,sitePhoto87,zoom87?siteRect87:new Rect(0,0,1,1),show87?siteMask87:null);
            if(Btn(new Rect(20,y,pair?106:168,43),zoom87!=compare87?"전체 보기":"자리 확대",Color.white,teal,siteMask87!=null))zoom87=!zoom87;
            if(Btn(new Rect(pair?134:200,y,pair?113:170,43),show87?"표시 숨기기":"위치 표시",Color.white,ink,siteMask87!=null))show87=!show87;
            if(pair&&Btn(new Rect(256,y,114,43),compare87?"지금 사진":"전후 비교",Color.white,teal)){compare87=!compare87;zoom87=false;}
            var hint=r.Alert?"선택한 자리만 검사했어요. 부품이 있거나 가려져도 차이가 날 수 있어요. 3D로 비교하세요.":
                r.Ready?"선택한 한 곳의 결과예요. 이번 단계의 추가 부품을 확인하려면 단계 검사로 돌아가세요.":
                "모양을 알아보기 어렵거나 가려져 있어요. 손을 치우고 같은 부분이 보이게 다시 찍으세요.";
            Label(21,y+48,348,62,hint,15,ink,false,left86);
            if(Btn(new Rect(20,height-178,170,43),"3D 돌려보기",Color.white,teal)){LensPlace86();return;}
            if(Btn(new Rect(200,height-178,170,43),"사진 위 안내",pale,teal,siteMask87!=null)){
                siteMotion87=motionLens86=true;sheet86=Sheet86.Motion;StartMotion86(false);return;
            }
            if(Btn(new Rect(20,height-126,350,42),firstPhoto87==null?"기존 단계 검사 결과로":"지금 사진으로 이번 단계 검사",Color.white,teal)){
                if(firstPhoto87!=null)CompareWhole87();
                else {CloseSite87();ExitLens86();}
                return;
            }
            Primary("이 부위 다시 찍기",()=>Select86(false));
        }
    }
}
