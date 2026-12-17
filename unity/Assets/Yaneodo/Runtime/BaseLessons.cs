using System;
using UnityEngine;

namespace Yaneodo {
 [Serializable] public class BaseLesson {public string id,title;public int page;public string[] steps;}
 [Serializable] public class BaseBook {public BaseLesson[] items;}
 public sealed partial class GuideExperience {
    BaseBook basicBook;
    BaseLesson basicLesson;
    int basicStep;
    const string BaseManual="https://educoree.fr/wp-content/uploads/2020/12/20150627-28-%ED%94%84%EB%9E%91%EC%8A%A4-%ED%95%9C%EA%B5%AD%EC%96%B4-%EA%B5%90%EC%9B%90%EC%97%B0%EC%88%98%EC%A7%91.pdf";
    void OpenBasicBook(){
        if(basicBook==null)basicBook=JsonUtility.FromJson<BaseBook>(Resources.Load<TextAsset>("PaperBasics/lessons").text);
        Go(Page.BasicBook);
    }
    void BasicBookPage(){
        Header("정사각형 색종이 · 기본형",Page.Home,false);
        Label(20,75,216,44,"기본형 10종",23,ink,true);
        if(Btn(new Rect(240,71,130,44),"급수 교재 ↗",Color.white,teal))
            Application.OpenURL("https://bnk.kpipa.or.kr/home/v3/addition/adiPromoMetaDataView/seq_20220923000000040707");
        float pitch=Mathf.Min(142,(height-148)/5);
        for(int i=0;i<basicBook.items.Length;i++){
            var item=basicBook.items[i];
            var card=new Rect(20+180*(i%2),130+pitch*(i/2),170,pitch-9);
            Card(card,Color.white);
            var art=Cover("PaperCovers91/"+item.id);
            if(art!=null)GUI.DrawTexture(new Rect(card.x+10,card.y+6,150,card.height-40),art,ScaleMode.ScaleToFit);
            Label(card.x,card.yMax-34,170,29,item.title,16,ink,true,TextAnchor.MiddleCenter);
            if(PlayerPrefs.GetInt("fold.base."+item.id)==1){
                Card(new Rect(card.xMax-46,card.y+5,41,23),pale);
                Label(card.xMax-46,card.y+5,41,23,"완료",12,teal,true,TextAnchor.MiddleCenter);
            }
            if(!busy && GUI.Button(card,GUIContent.none,GUIStyle.none)){
                basicLesson=item;OpenBasics87();Debug.Log("BASIC_OPEN "+item.id);return;
            }
        }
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
