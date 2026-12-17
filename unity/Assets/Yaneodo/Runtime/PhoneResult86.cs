using System;
using UnityEngine;
namespace Yaneodo {
    public sealed partial class GuideExperience {
        string Headline86(int state){
            switch(state){
                case 1:return "뚜렷한 차이는 안 보여요";
                case 2:return "이 자리를 확인해 주세요";
                case 3:return "같은 자리에 차이가 보여요";
                case 4:return "고친 자리를 확인했어요";
                case 5:return "이전 자리의 차이는 줄었어요";
                case 6:return "다른 자리도 확인해 주세요";
                case 7:return "이전 자리가 잘 안 보여요";
                default:return read86.report[5]==4?"설명서로 확인해 주세요":"다른 각도가 필요해요";
            }
        }
        string Explain86(int state){
            switch(state){
                case 1:return Group88?"이번에 배치한 위치만 비교했어요. 각 묶음이 맞는지 직접 대조한 뒤 넘어가세요.":"이번에 추가한 부품만 비교했어요. 설명서와 직접 대조한 뒤 다음으로 넘어가세요.";
                case 2:case 3:return "주황색은 부품이 있어야 할 곳이에요. 비었거나 방향이 다른지 3D와 비교하세요.";
                case 4:return "이전 위치의 경고가 사라졌어요. 사진과 설명서가 일치하는지 마지막으로 확인하세요.";
                case 5:return "다른 부품은 충분히 보이지 않아요. 조립체를 조금 돌려 전체가 보이게 찍으세요.";
                case 6:return "다른 곳에도 차이가 보여요. 이전 자리가 맞는지 확인한 다음 전체를 다시 찍으세요.";
                case 7:return "처음 표시한 부품이 보이도록 돌려 주세요. 아직 수정이 끝났다고 판단할 수 없어요.";
            }
            if(read86.report[5]==4)return "정확한 모양 자료가 없는 부품이 포함돼 있어요. 이 단계는 설명서로 직접 대조해 주세요.";
            if(read86.report[5]==1)return "조립체를 사진 가운데 두고 다른 물건은 치워 주세요. 단계를 다시 확인해도 좋아요.";
            return "손이나 다른 블록이 부품을 가릴 수 있어요. 3D 기준을 보고 다른 쪽에서 찍어 주세요.";
        }
        // Shared layout. Each photo has its own independently aligned crop and mask.
        bool PhotoComparison100(Color tone,out float y){
            bool marked=mask81!=null;
            bool paired=before81!=null&&marked;
            var area=new Rect(20,161,350,height-463);
            if(split81&&paired){
                Card(area,Color.white);
                float size=Mathf.Min(area.height-37,164);
                for(int i=0;i<2;i++){
                    float cx=i==0?107:283;
                    var box=new Rect(cx-size*.5f,area.center.y-size*.5f-15,size,size);
                    Detail81(box,i==0?before81:picture81,zoom81?new Rect(0,0,1,1):i==0?oldSpot81:spot81,
                             !showMask81?null:i==0?oldMask86:mask81);
                    Label(cx-80,box.yMax+1,160,30,i==0?"수정 전":"다시 찍은 사진",14,i==0?amber86:tone,true,mid86);
                }
            }else if(openGuide81&&next81!=null&&!marked)Picture(area,next81);
            else Detail81(area,picture81,zoom81&&marked?spot81:new Rect(0,0,1,1),marked&&showMask81?mask81:null);
            if(local86&&!split81&&!openGuide81)TapSlot86(area,zoom81&&marked?spot81:new Rect(0,0,1,1));
            y=height-292;
            if(marked){
                if(Btn(new Rect(20,y,paired?105:169,43),zoom81!=split81?"전체 보기":"자리 확대",Color.white,teal))zoom81=!zoom81;
                if(Btn(new Rect(paired?134:199,y,paired?114:171,43),showMask81?"표시 숨기기":"위치 표시",Color.white,ink))showMask81=!showMask81;
                if(paired&&Btn(new Rect(256,y,114,43),split81?"현재 사진":"전후 비교",Color.white,teal)){split81=!split81;zoom81=false;}
            }else if(next81!=null){
                if(Btn(new Rect(20,y,350,43),openGuide81?"내 사진 보기":"추천 촬영 각도 보기",Color.white,teal))openGuide81=!openGuide81;
            }else{
                if(Btn(new Rect(20,y,350,43),"부품 번호와 위치 보기",Color.white,teal,FirstSlot86()>0)){Lens86(FirstSlot86());return false;}
            }
            return true;
        }
        // Shared real-photo review. Keep the server verdict and the local model independent.
        void Review101(int state,int slot,int seen){
            bool fixedSite=state==4;
            Color tone=fixedSite?good86:amber86;
            Tag86(20,72,98,cloud96?"서버 검사":"휴대폰 검사",tone,fixedSite?mint86:peach86);
            string count=!fixedSite&&sites99!=null&&sites99.Count>0?"확인 위치 "+(selected99+1)+" / "+sites99.Count:
                seen+" / "+info81.parts.Length+"곳 비교";
            Label(120,71,249,30,(info81.manual>0?"설명서 "+info81.manual+"쪽   ·   ":"")+count,14,muted,false,TextAnchor.MiddleRight);
            Label(20,108,350,41,Headline86(state),23,ink,true,left86);
            if(!PhotoComparison100(tone,out float y))return;
            Label(21,y+49,251,32,PartName86(slot),16,tone,true,left86);
            if(!fixedSite&&sites99!=null&&sites99.Count>1){
                if(Btn(new Rect(273,y+47,97,36),"다음 위치",pale,teal)){Select99((selected99+1)%sites99.Count);return;}
            }else if(Btn(new Rect(273,y+47,97,36),"부품 보기",bg,teal)){
                if(local86&&!fixedSite)Lens86(FirstSlot86());else Run(Place81(slot));return;
            }
            if(local86&&!fixedSite){
                Label(21,y+81,224,56,"주황색 부분의 색과 방향을 확인해 주세요.",15,muted,false,left86);
                if(Btn(new Rect(253,y+88,117,38),"사진 위 안내",Color.white,teal)){OpenMotion86();return;}
            }else Label(21,y+82,349,58,fixedSite?Explain86(4):"주황색은 예상 위치예요. 부품의 색과 방향을 확인하고 고친 뒤 다시 찍어 주세요.",15,muted,false,TextAnchor.UpperLeft);
            if(Btn(new Rect(20,height-145,170,49),"설명서 보기",Color.white,teal)){
                if(cloud96)Go(Page.TruckBook);else GoToManual86(manualIndex86);return;
            }
            if(!fixedSite){
                if(Btn(new Rect(200,height-145,170,49),"고친 뒤 다시 찍기",pale,teal)){
                    if(cloud96)Again96();else Shoot86();return;
                }
                Primary("3D 수정 안내",()=>Run(Place81(slot)));
            }else{
                if(Btn(new Rect(200,height-145,170,49),"다시 찍기",Color.white,ink)){
                    if(cloud96)Again96();else Select86(false);return;
                }
                bool last=cloud96?bookIndex+1==arrivalIndex.steps.Length&&bookSheet+1==BookStep.pdf_pages.Length:
                    activeProduct!=null&&manualIndex86+1==activeProduct.count;
                Primary(last?"직접 확인했어요  ·  완성":"직접 확인했어요  ·  다음 단계",()=>{
                    if(cloud96)Next81();else Confirm86();
                });
            }
        }
        void Result86(){
            var r=read86;if(r==null||picture81==null)return;
            if(!Training88&&mask81!=null&&(r.Alert||r.State==4)&&r.Index>=0){
                Review101(r.State,r.Alert?prior86:r.Index,r.Seen);return;
            }
            Color tone=r.Ready?good86:r.Alert?amber86:teal;
            Tag86(20,72,Training88?90:79,Stamp86,tone,r.Ready?mint86:r.Alert?peach86:pale);
            string count=r.Seen+" / "+mesh86.slots.Length+"곳 비교";
            string top=info81.manual>0?"설명서 "+info81.manual+"쪽   ·   "+count:count;
            Label(119,71,249,30,top,14,muted,false,TextAnchor.MiddleRight);
            Label(20,108,350,41,Headline86(r.State),23,ink,true,left86);
            bool marked=mask81!=null;
            if(!PhotoComparison100(tone,out float y))return;
            Label(21,y+49,255,32,r.Index>=0?PartName86(r.Index):r.Ready?"직접 확인하기":"판정 보류",16,tone,true,left86);
            if((r.Index>=0||!r.Ready)&&Btn(new Rect(273,y+47,97,36),"부품 보기",bg,teal,FirstSlot86()>0)){
                Lens86(FirstSlot86());return;
            }
            Label(21,y+82,349,58,Explain86(r.State),15,muted,false,TextAnchor.UpperLeft);
            if(r.Alert){
                if(Btn(new Rect(20,height-145,170,50),"사진 위 안내",pale,teal,marked)){OpenMotion86();return;}
                if(Btn(new Rect(200,height-145,170,50),example86?"수정 사진 검사":"재촬영",Color.white,ink)){Shoot86();return;}
                Primary("3D로 고치는 방법",()=>Run(Place81(r.Index)));
            }else if(r.Ready){
                bool last=activeProduct!=null&&manualIndex86+1==activeProduct.count;
                if(Btn(new Rect(20,height-145,170,49),example86&&illustration86==0?"누락 사진 검사":"설명서 보기",Color.white,teal)){
                    if(example86&&illustration86==0){Run(PracticePhoto86(1));return;}
                    GoToManual86(manualIndex86);return;
                }
                if(Btn(new Rect(200,height-145,170,49),example86?"연습 다시 하기":"다시 찍기",Color.white,ink)){
                    if(example86){ResetReview86();sheet86=Sheet86.Practice;}else Select86(false);return;
                }
                Primary(Training88?(last?"연습 마치기":"다음 단계 미리보기"):last?"직접 확인했어요  ·  완성":"직접 확인했어요  ·  다음 단계",Confirm86);
            }else{
                if(Btn(new Rect(20,height-145,170,49),"설명서 보기",Color.white,ink)){GoToManual86(manualIndex86);return;}
                if(Btn(new Rect(200,height-145,170,49),"3D 부품 보기",pale,teal,inspectFocus81>=0)){
                    Lens86(FirstSlot86());return;
                }
                Primary(example86?"연습 목록으로":r.report[5]==4?"설명서로 비교하기":"각도 바꿔 다시 찍기",()=>{
                    if(example86){ResetReview86();sheet86=Sheet86.Practice;return;}
                    if(r.report[5]==4)GoToManual86(manualIndex86);else Shoot86();
                });
            }
        }
    }
}
