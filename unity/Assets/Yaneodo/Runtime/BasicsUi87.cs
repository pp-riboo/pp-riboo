using System;
using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        Basics87 scripts87;
        Base87 lesson87;
        bool largeBase87,stepList87,finished93;
        bool Work91=>basicLesson!=null&&basicLesson.id.StartsWith("fold-");
        int first91;
        void LoadBasics87(){
            if(scripts87!=null)return;
            var data=PhoneModel86.ReadAsset("Fold87/Book");
            scripts87=JsonUtility.FromJson<Basics87>(System.Text.Encoding.UTF8.GetString(data));
            var extra=JsonUtility.FromJson<Basics87>(Resources.Load<TextAsset>("Fold91").text);
            var all=new System.Collections.Generic.List<Base87>(scripts87.items);
            all.AddRange(extra.items);scripts87.items=all.ToArray();
            // Resolve old bookmarks once, before catalog counts and resume controls read them.
            if(PlayerPrefs.GetInt("fold.schema")<94){
                foreach(var work in extra.items){
                    var id="paper.manual."+work.id;
                    if(!PlayerPrefs.HasKey(id)||work.legacy==null||work.legacy.Length==0)continue;
                    int old=Mathf.Clamp(PlayerPrefs.GetInt(id),0,work.legacy.Length-1);
                    bool done=PlayerPrefs.GetInt("paper.manual.complete."+work.id)==1;
                    PlayerPrefs.SetInt(id,done?work.steps.Length-1:work.legacy[old]);
                }
                PlayerPrefs.SetInt("fold.schema",94);PlayerPrefs.Save();
            }
        }
        int BasicCount87(string key){
            LoadBasics87();
            var tutorial=Array.Find(scripts87.items,t=>t.id==key);
            return tutorial==null?0:tutorial.steps.Length;
        }
        void OpenBasics87(){
            LoadBasics87();
            lesson87=Array.Find(scripts87.items,t=>t.id==basicLesson.id);
            largeBase87=stepList87=false;
            var done=Work91&&PlayerPrefs.GetInt("paper.manual.complete."+basicLesson.id)==1;
            PlayBasic87(Work91?PlayerPrefs.GetInt("paper.manual."+basicLesson.id,0):0);
            if(done){viewer.Lesson87.Scrub(1);finished93=largeBase87=true;}
        }
        void PlayBasic87(int i){
            finished93=false;
            basicStep=Mathf.Clamp(i,0,lesson87.steps.Length-1);
            viewer.OpenLesson87(lesson87.steps[basicStep],lesson87.color,guideSpeed);
            stepList87=false;
            if(Work91){
                RememberProject(basicLesson.id,"origami");
                PlayerPrefs.SetInt("paper.manual."+basicLesson.id,basicStep);
                if(basicStep<lesson87.steps.Length-1)PlayerPrefs.SetInt("paper.manual.complete."+basicLesson.id,0);
                PlayerPrefs.Save();
            }
            Go(Page.BasicLesson);
        }
        void PreviousBasic87(){
            if(stepList87)stepList87=false;
            else if(largeBase87&&!finished93)largeBase87=false;
            else Go(Work91?Page.Home:Page.BasicBook);
        }
        void BasicLessonPage(){
            if(BackIcon(new Rect(10,11,47,46))){PreviousBasic87();return;}
            Label(70,12,203,45,basicLesson.title,19,ink,true,left86);
            if(Btn(new Rect(274,11,97,46),stepList87?"접기 화면":"동작 선택",Color.white,teal)){
                CancelFold95();first91=basicStep/6*6;stepList87=!stepList87;return;
            }
            int count=lesson87.steps.Length;
            if(stepList87){
                bool mapped=lesson87.steps[0].description.StartsWith("도안 ");
                string heading=mapped?basicLesson.title+" · "+(first91+1)+"–"+Math.Min(count,first91+6)+" / "+count+"단계":lesson87.steps[0].description;
                Label(22,76,344,37,heading,16,muted,false,left86);
                int end=Math.Min(count,first91+6);
                float heightStep=Mathf.Min(74,(height-(count>6?275:218))/Math.Min(6,count));
                if(count>6){
                    if(Btn(new Rect(20,height-133,167,43),"이전 목록",Color.white,ink,first91>0)){first91-=6;return;}
                    if(Btn(new Rect(203,height-133,167,43),"다음 목록",Color.white,ink,end<count)){first91+=6;return;}
                }
                for(int i=first91;i<end;i++){
                    if(Btn(new Rect(20,123+(i-first91)*heightStep,350,heightStep-6),
                       (i+1)+"   "+lesson87.steps[i].title,i==basicStep?pale:Color.white,i==basicStep?teal:ink)){
                        PlayBasic87(i);return;
                    }
                }
                Primary("접기로 돌아가기",()=>stepList87=false);
                return;
            }
            var current=lesson87.steps[basicStep];
            var motion=viewer.Lesson87;
            bool last=basicStep==count-1;
            for(int i=0;i<count;i++){
                float w=355f/count;
                Card(new Rect(20+w*i,67,w-5,5),i<=basicStep?teal:pale);
            }
            Label(21,87,84,27,(basicStep+1)+" / "+count+"단계",15,teal,true,left86);
            bool scissors=current.title.Contains("가위")||current.tip.Contains("어른과 함께");
            Label(108,85,259,31,(scissors?"가위 · 어른과 함께    ":"")+current.description,14,
                  scissors?new Color(.72f,.25f,.05f):muted,scissors,TextAnchor.MiddleRight);
            Label(20,119,350,37,finished93&&motion.Progress>.999f?basicLesson.title+" 완성":current.title,21,ink,true,left86);
            if(!largeBase87)Label(21,162,349,78,current.tip,16,ink,false,TextAnchor.UpperLeft);
            float y=largeBase87?164:240;
            float controls=height-207;
            var area=new Rect(20,y,350,controls-y-15);
            ModelPanel(area);if(!settling95)ViewerGestures39(area);
            bool enabled95=GUI.enabled;if(settling95)GUI.enabled=false;
            if(!viewer.Changing95&&!settling95&&!current.cut && motion.Progress+.085f<motion.EndProgress)DirectionCue(area,viewer.Pin87(motion.Tip),viewer.Pin87(motion.End),false,true);
            Label(20,controls-5,350,27,settling95?"이 동작을 마무리해요":viewer.Changing95&&!current.cut?(string.IsNullOrEmpty(current.join)?"다음 동작의 각도를 맞춰요":current.join):current.cut?"빨간 점선을 따라가며 자를 부분을 확인하세요":"한 손으로 돌리고 두 손으로 확대하세요",13,muted,false,mid86);
            if(Btn(new Rect(20,controls+30,111,43),motion.Running?"일시 정지":motion.Progress>.99f?"다시 접기":"계속 재생",pale,teal))motion.Toggle();
            float u=PlaybackBar(controls+51,motion.Progress,145);
            if(Mathf.Abs(u-motion.Progress)>.001f)motion.Scrub(u);
            if(Btn(new Rect(20,height-129,109,41),"기본 각도",Color.white,ink)){viewer.EndJoin95();viewer.FitLesson87();}
            if(Btn(new Rect(140,height-129,110,41),largeBase87?"설명 보기":"크게 보기",Color.white,ink))largeBase87=!largeBase87;
            if(Btn(new Rect(261,height-129,109,41),motion.Speed<.8f?"기본 속도":"천천히",Color.white,ink))motion.Speed=motion.Speed<.8f?1:.55f;
            GUI.enabled=enabled95;
            if(settling95)return;
            if(finished93){
                if(Btn(new Rect(20,height-76,166,53),"처음부터 다시",Color.white,ink)){
                    largeBase87=false;PlayBasic87(0);return;
                }
                if(Btn(new Rect(198,height-76,172,53),Work91?"작품 목록":"기본형 목록"))Go(Work91?Page.Home:Page.BasicBook);
                return;
            }
            if(Btn(new Rect(20,height-76,113,53),"이전 동작",Color.white,ink,basicStep>0)){PlayBasic87(basicStep-1);return;}
            if(Btn(new Rect(144,height-76,226,53),last?(Work91?"작품 완성":"연습 마치기"):"다음 동작")){
                if(last){
                    PlayerPrefs.SetInt((Work91?"paper.manual.complete.":"fold.base.")+basicLesson.id,1);
                    PlayerPrefs.Save();resumeLabel=null;
                    motion.Scrub(1);viewer.FitLesson87();finished93=largeBase87=true;
                }
                else Continue95(true);
            }
        }
    }
}
