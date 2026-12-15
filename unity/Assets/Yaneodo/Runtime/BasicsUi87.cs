using System;
using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        Basics87 scripts87;
        Base87 lesson87;
        bool largeBase87,stepList87;
        void LoadBasics87(){
            if(scripts87!=null)return;
            var data=PhoneModel86.ReadAsset("Fold87/Book");
            scripts87=JsonUtility.FromJson<Basics87>(System.Text.Encoding.UTF8.GetString(data));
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
            PlayBasic87(0);
        }
        void PlayBasic87(int i){
            basicStep=Mathf.Clamp(i,0,lesson87.steps.Length-1);
            viewer.OpenLesson87(lesson87.steps[basicStep],lesson87.color,guideSpeed);
            stepList87=false;
            Go(Page.BasicLesson);
        }
        void PreviousBasic87(){
            if(stepList87)stepList87=false;
            else if(largeBase87)largeBase87=false;
            else Go(Page.BasicBook);
        }
        void BasicLessonPage(){
            if(BackIcon(new Rect(10,11,47,46))){PreviousBasic87();return;}
            Label(70,12,203,45,basicLesson.title,19,ink,true,left86);
            if(Btn(new Rect(274,11,97,46),stepList87?"접기 화면":"동작 선택",Color.white,teal)){
                stepList87=!stepList87;return;
            }
            int count=lesson87.steps.Length;
            if(stepList87){
                Label(22,76,344,37,lesson87.steps[0].description,16,muted,false,left86);
                float heightStep=Mathf.Min(74,(height-218)/count);
                for(int i=0;i<count;i++){
                    if(Btn(new Rect(20,123+i*heightStep,350,heightStep-6),
                       (i+1)+"    "+lesson87.steps[i].title,i==basicStep?pale:Color.white,i==basicStep?teal:ink)){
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
            Label(108,85,259,31,current.description,14,muted,false,TextAnchor.MiddleRight);
            Label(20,119,350,37,current.title,21,ink,true,left86);
            if(!largeBase87)Label(21,162,349,78,current.tip,16,ink,false,TextAnchor.UpperLeft);
            float y=largeBase87?164:240;
            float controls=height-207;
            var area=new Rect(20,y,350,controls-y-15);
            ModelPanel(area);ViewerGestures39(area);
            if(motion.Progress+.085f<motion.EndProgress)DirectionCue(area,viewer.Pin87(motion.Tip),viewer.Pin87(motion.End),false,true);
            Label(20,controls-5,350,27,"한 손으로 돌리고 두 손으로 확대하세요",13,muted,false,mid86);
            if(Btn(new Rect(20,controls+30,111,43),motion.Running?"일시 정지":motion.Progress>.99f?"다시 접기":"계속 재생",pale,teal))motion.Toggle();
            float u=PlaybackBar(controls+51,motion.Progress,145);
            if(Mathf.Abs(u-motion.Progress)>.001f)motion.Scrub(u);
            if(Btn(new Rect(20,height-129,109,41),"기본 각도",Color.white,ink))viewer.FitLesson87();
            if(Btn(new Rect(140,height-129,110,41),largeBase87?"설명 보기":"크게 보기",Color.white,ink))largeBase87=!largeBase87;
            if(Btn(new Rect(261,height-129,109,41),motion.Speed<.8f?"기본 속도":"천천히",Color.white,ink))motion.Speed=motion.Speed<.8f?1:.55f;
            if(Btn(new Rect(20,height-76,113,53),"이전 동작",Color.white,ink,basicStep>0)){PlayBasic87(basicStep-1);return;}
            if(Btn(new Rect(144,height-76,226,53),last?"연습 마치기":"다음 동작")){
                if(last){PlayerPrefs.SetInt("fold.base."+basicLesson.id,1);PlayerPrefs.Save();Go(Page.BasicBook);}
                else PlayBasic87(basicStep+1);
            }
        }
    }
}
