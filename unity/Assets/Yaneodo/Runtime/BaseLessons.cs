using System;
using UnityEngine;

namespace Yaneodo {
 [Serializable] public class BaseLesson {public string id,title;public int page;public string[] steps;}
 [Serializable] public class BaseBook {public BaseLesson[] items;}
 public sealed partial class GuideExperience {
    BaseBook basicBook;
    BaseLesson basicLesson;
    int basicStep;
    Vector2 basicScroll;
    const string BaseManual="https://educoree.fr/wp-content/uploads/2020/12/20150627-28-%ED%94%84%EB%9E%91%EC%8A%A4-%ED%95%9C%EA%B5%AD%EC%96%B4-%EA%B5%90%EC%9B%90%EC%97%B0%EC%88%98%EC%A7%91.pdf";
    void OpenBasicBook(){
        if(basicBook==null)basicBook=JsonUtility.FromJson<BaseBook>(Resources.Load<TextAsset>("PaperBasics/lessons").text);
        Go(Page.BasicBook);
    }
    void BasicBookPage(){
        Header("정사각형 색종이 · 기본형",Page.Home,false);
        Label(20,80,350,42,"기본형 10종",26,ink,true);
        Label(20,135,228,32,"한 장씩 따라 접으세요.",16,muted);
        if(Btn(new Rect(250,125,120,42),"급수 교재 ↗",Color.white,teal))
            Application.OpenURL("https://bnk.kpipa.or.kr/home/v3/addition/adiPromoMetaDataView/seq_20220923000000040707");
        var window=new Rect(20,181,350,height-211);
        basicScroll=GUI.BeginScrollView(window,basicScroll,new Rect(0,0,326,basicBook.items.Length*80));
        for(int i=0;i<basicBook.items.Length;i++){
            var item=basicBook.items[i];float y=i*80;var card=new Rect(0,y,325,72);
            Card(card,Color.white);Picture(new Rect(8,y+6,64,60),Cover("PaperBasics/"+item.id));
            Label(83,y+9,231,29,item.title,18,ink,true);
            Label(83,y+42,231,22,PlayerPrefs.GetInt("fold.base."+item.id)==1?"연습 완료":"접는 순서 · 그림 설명서",13,teal);
            if(GUI.Button(card,GUIContent.none,GUIStyle.none)&&Time.unscaledTime>stepsDragUntil){
                basicLesson=item;basicStep=0;Go(Page.BasicLesson);Debug.Log("BASIC_OPEN "+item.id);
            }
        }GUI.EndScrollView();
    }
    void BasicLessonPage(){
        Header(basicLesson.title,Page.BasicBook,false);
        Label(20,78,346,32,"완성 모양",17,teal,true);
        float h=Mathf.Clamp(height-420,70,230);
        Picture(new Rect(20,115,350,h),Cover("PaperBasics/"+basicLesson.id));
        Label(20,126+h,350,26,(basicStep+1)+" / "+basicLesson.steps.Length+" 단계",15,teal,true);
        Label(20,159+h,350,88,basicLesson.steps[basicStep],19,ink,true);
        if(Btn(new Rect(20,height-139,130,43),"이전 단계",Color.white,ink,basicStep>0))basicStep--;
        if(Btn(new Rect(159,height-139,211,43),"접는 순서 그림 보기",Color.white,teal))Application.OpenURL(BaseManual+"#page="+basicLesson.page);
        Primary(basicStep==basicLesson.steps.Length-1?"연습 완료":"다음 단계",()=>{
            if(basicStep<basicLesson.steps.Length-1){basicStep++;return;}
            PlayerPrefs.SetInt("fold.base."+basicLesson.id,1);PlayerPrefs.Save();Go(Page.BasicBook);
        });
    }
    readonly System.Collections.Generic.Dictionary<string,Texture2D> covers=new System.Collections.Generic.Dictionary<string,Texture2D>();
    Texture2D Cover(string path){
        if(string.IsNullOrEmpty(path))return null;
        if(!covers.TryGetValue(path,out var image)){image=Resources.Load<Texture2D>(path);covers.Add(path,image);}
        return image;
    }
    void QuitPage(){
        Header("앱 종료",Page.Home,false);
        Label(20,120,345,66,"가이드를 종료할까요?",25,ink,true);
        Secondary(height-134,"계속 보기",()=>Go(Page.Home));
        Primary("종료하기",()=>Application.Quit());
    }
    void PartLink(string id){Application.OpenURL("https://www.bricklink.com/v2/catalog/catalogitem.page?P="+Uri.EscapeDataString(id));}
 }
}
