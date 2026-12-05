using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace Yaneodo {
 public sealed partial class GuideExperience {
    IEnumerator FindLegoBox(int revision) {
        string numbers="";
#if UNITY_ANDROID && !UNITY_EDITOR
        AndroidJavaClass reader=null;
        int ticket=0;
        try {
            reader=new AndroidJavaClass("org.ppriboo.yaneodo.BoxNumberReader");
            ticket=reader.CallStatic<int>("start",selected39.EncodeToJPG(92));
        } catch(AndroidJavaException){reader?.Dispose();reader=null;}
        if(reader!=null){
            using(reader){
                var deadline=Time.realtimeSinceStartup+15;
                while(Time.realtimeSinceStartup<deadline && revision==photoRevision39){
                    numbers=reader.CallStatic<string>("poll",ticket);
                    if(numbers!=null)break;
                    yield return null;
                }
            }
        }
#endif
        if(revision!=photoRevision39)yield break;
        LoadCatalog39();
        var read=new HashSet<string>((numbers??"").Split(new[]{' '},StringSplitOptions.RemoveEmptyEntries));
        var matches=new List<SearchMatch39>();
        foreach(var item in catalog39.items)
            if(item.category=="lego" && read.Contains(item.product_number))matches.Add(new SearchMatch39{id=item.id});
        search39=new SearchResults39{items=matches.ToArray()};
        query39="";filter39="lego";catalogScroll39=Vector2.zero;
        searchMessage39=matches.Count>0?"상자에서 읽은 제품번호 · 가이드를 선택하세요.":"등록된 제품번호가 보이지 않아요. 번호를 입력하거나 가까이 찍어 주세요.";
        Go(Page.Home);
        Debug.Log("BOX_NUMBER_MATCH "+matches.Count+(matches.Count==1?" "+matches[0].id:""));
    }
 }
}
