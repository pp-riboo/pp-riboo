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
        byte[] boxPhoto=selected39.EncodeToJPG(92);
        try {
            reader=new AndroidJavaClass("org.ppriboo.yaneodo.BoxNumberReader");
            ticket=reader.CallStatic<int>("start",boxPhoto);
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
        if(revision!=photoRevision39 || page!=Page.FindPhoto)yield break;
        LoadCatalog39();
        var read=new HashSet<string>((numbers??"").Split(new[]{' '},StringSplitOptions.RemoveEmptyEntries));
        var matches=new List<SearchMatch39>();
        foreach(var item in catalog39.items)
            if(item.category=="lego" && read.Contains(item.product_number))matches.Add(new SearchMatch39{id=item.id});
        bool numbered=false;
        foreach(var token in read)if(token.Length==5)numbered=true;
        bool visual=matches.Count==0 && !numbered && BoxFront31146.Suggest(selected39);
#if UNITY_ANDROID && !UNITY_EDITOR
        if(matches.Count==0 && !numbered && !visual){
            var task=BoxLayout31146.Check(boxPhoto);
            while(!task.IsCompleted){
                if(revision!=photoRevision39 || page!=Page.FindPhoto)yield break;
                yield return null;
            }
            if(revision!=photoRevision39 || page!=Page.FindPhoto)yield break;
            visual=task.Status==System.Threading.Tasks.TaskStatus.RanToCompletion && task.Result;
            if(visual)Debug.Log("BOX_LAYOUT_MATCH 31146");
        }
#endif
        if(visual)matches.Add(new SearchMatch39{id="lego-31146"});
        if(matches.Count==1 && !visual && read.Count==1 && matches[0].id=="lego-31146"){
            foreach(var item in catalog39.items)if(item.id==matches[0].id){
                Debug.Log("BOX_NUMBER_MATCH 1 lego-31146");
                Choose39(item);
                yield break;
            }
        }
        search39=new SearchResults39{items=matches.ToArray()};
        query39="";filter39="lego";catalogScroll39=Vector2.zero;
        searchMessage39=visual?"상자 앞면이 31146과 비슷해요. 제품을 확인해 주세요.":matches.Count>0?"상자에서 읽은 제품번호 · 가이드를 선택하세요.":"등록된 제품번호가 보이지 않아요. 번호를 입력하거나 가까이 찍어 주세요.";
        Go(Page.Home);
        Debug.Log((visual?"BOX_FRONT_CANDIDATE ":"BOX_NUMBER_MATCH ")+matches.Count+(matches.Count==1?" "+matches[0].id:""));
    }
 }
}
