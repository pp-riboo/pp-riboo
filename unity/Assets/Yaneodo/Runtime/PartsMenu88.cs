using System;
using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        // Only the UI reads exercise provenance. The detector/search code has
        // no access to filenames, these fingerprints, or the expected answer.
        bool practiceAlbum88,practiceSite88;
        bool Training88 => example86 || practiceAlbum88;
        bool Group88 => info81!=null && (info81.joined || ReferenceNotes88.Reused(info81.stage)>0);
        bool listParts88;
        int firstPart88;
        const int PageSize88=8;

        static string GroupTitle88(KitStage s){
            int reused=ReferenceNotes88.Reused(s.id);
            if(reused>0){
                int count=s.count-reused;
                return count>0?"만든 묶음과 새 부품 "+count+"개 배치":"앞에서 만든 묶음을 배치하세요";
            }
            return s.joined?"만든 조립체를 연결해 주세요":"추가 부품 "+s.count+"개";
        }
        string FocusText88(){
            int earlier=ReferenceNotes88.Reused(info81.stage);
            if(earlier>0){
                int fresh=info81.slots.Length-earlier;
                return fresh>0?"묶음과 새 부품 "+fresh+"개 확인":"묶음 배치  ·  "+earlier+"곳 비교";
            }
            return info81.joined?"연결 위치 "+info81.slots.Length+"곳":"추가 위치 "+info81.slots.Length+"곳";
        }
        string Note88(){
            if(ReferenceNotes88.Reused(info81.stage)>0)
                return "앞에서 조립한 묶음과 주변이 함께 보이게 찍으세요. 부품 목록에서 처음 나온 단계를 찾을 수 있어요.";
            if(info81.joined)return "부품을 묶어 연결하는 단계예요. 조립체 전체와 이음새가 보이게 찍으세요.";
            return chapter86.StartsWith("kit-")?"앱 기준 단계로, 공식 설명서 번호와 다를 수 있어요. 추가한 부품과 조립체 전체를 찍으세요.":"추가한 부품이 보이게 놓고 조립체 전체를 찍으세요. 가려진 곳은 다른 각도가 필요해요.";
        }
        void List88(int i){
            firstPart88=Math.Max(i,0)/PageSize88*PageSize88;
            listParts88=true;
        }
        // Jump to one occurrence by placement rather than cycling through
        // dozens of occurrences. Keep the current inspection and retry target.
        void Parts88(){
            int n=mesh86.slots.Length;
            Label(21,72,230,42,Group88?"배치할 부품":"이번 단계 부품",21,ink,true,left86);
            if(Btn(new Rect(271,70,99,44),"닫기",pale,teal)){listParts88=false;return;}
            Label(21,122,349,51,"부품을 누르면 모양과 자리를 볼 수 있어요. 작은 글씨는 이 부품이 나온 단계예요.",14,muted,false,left86);
            float cell=Math.Min(90f,(height-318)/4);
            for(int j=0;j<PageSize88&&firstPart88+j<n;j++){
                int k=firstPart88+j, slot=mesh86.slots[k];
                int pos=Math.Abs(slot)-1;
                bool ok=slot>0&&pos<origins86.known.Length&&origins86.known[pos];
                bool selected=lensSlot86==slot;
                string origin=ok?origins86.source[pos]:"";
                int idx=origin!=""?Index86(origin):-1;
                string text=!ok?"모양 확인 필요":idx<0?"위치 보기":origin.StartsWith("kit-")?"앱 "+(idx+1)+"단계":Name86(origin);
                float x=j%2==0?20:200, y=181+cell*(j/2);
                var rect=new Rect(x,y,170,cell-8);
                Card(rect,selected?teal:Color.white);
                var tint=selected?Color.white:ink;
                if(ok){
                    var color=mesh86.scene.parts[pos].color;
                    GUI.DrawTexture(new Rect(x+12,y+13,18,18),Texture2D.whiteTexture,ScaleMode.StretchToFill,true,0,new Color(.73f,.78f,.83f),0,6);
                    GUI.DrawTexture(new Rect(x+13,y+14,16,16),Texture2D.whiteTexture,ScaleMode.StretchToFill,true,0,new Color(color[0],color[1],color[2]),0,5);
                }
                Label(x+37,y+5,126,30,info81.parts[k],16,tint,true,left86);
                Label(x+12,y+32,149,27,(k+1)+"번  ·  "+text,13,selected?Color.white:muted,false,left86);
                if(ok&&!busy&&GUI.Button(rect,GUIContent.none,GUIStyle.none)){
                    listParts88=false;
                    if(slot!=lensSlot86)Lens86(slot,lensPhoto86);
                    return;
                }
            }
            float bottom=height-140;
            if(Btn(new Rect(20,bottom,101,45),"이전",Color.white,ink,firstPart88>0))firstPart88-=PageSize88;
            Label(122,bottom,146,45,(firstPart88+1)+"–"+Math.Min(firstPart88+PageSize88,n)+" / "+n,16,muted,true,mid86);
            if(Btn(new Rect(270,bottom,100,45),"다음",Color.white,ink,firstPart88+PageSize88<n))firstPart88+=PageSize88;
            Primary("부품 보기로 돌아가기",()=>listParts88=false);
        }
    }
}
