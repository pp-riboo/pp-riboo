using UnityEngine;
using System.IO;
using System;
using System.Reflection;
using System.Collections.Generic;
namespace Yaneodo.Editor {
 public static class PaperRun95 {
  static ModelViewer v;
  static Camera cam;
  static Texture2D image;
  static int count,joins;
  static List<string> lines=new List<string>();
  static readonly BindingFlags flags=BindingFlags.Instance|BindingFlags.NonPublic;
  static void Sample(string key,int index,bool lesson,bool detail,bool last){
    if(index>0){
      v.BeginJoin95();
      if(!v.Changing95||v.Detail95!=detail)throw new Exception("join "+key);
      for(int i=0;i<=14;i++){
        typeof(ModelViewer).GetField("elapsed95",flags).SetValue(v,i/14f*(detail ? .58f : .46f));
        typeof(ModelViewer).GetMethod("Position95",flags).Invoke(v,null);
      }
      v.EndJoin95();joins++;
    }
    var mesh=(lesson?v.Lesson87.GetComponent<MeshFilter>():v.Paper.GetComponent<MeshFilter>()).sharedMesh;
    for(int j=0;j<=64;j++){
      if(lesson)v.Lesson87.Scrub(j/64f);else v.Paper.SetProgress(j/64f);
      if(mesh.vertexCount<3 || !float.IsFinite(mesh.bounds.size.sqrMagnitude))throw new Exception("mesh "+key);
      if(j%32!=0)continue;
      cam.Render();
      RenderTexture.active=v.Texture;
      image.ReadPixels(new Rect(0,0,1024,1024),0,0);image.Apply();
      RenderTexture.active=null;
      var px=image.GetRawTextureData<Color32>();
      int ink=0,bad=0;
      for(int z=0;z<px.Length;z+=17){
        var p=px[z];
        if(p.r<242||p.g<242||p.b<242)ink++;
        if(p.r>249&&p.b>249&&p.g<6)bad++;
      }
      lines.Add(key+","+index+","+j+","+ink+","+bad);
      if(ink<12||bad>50)Debug.Log("P95_WARN "+key+" "+index+" "+j+" "+ink+" "+bad);
      if(last&&j==64)File.WriteAllBytes("qa95/ends/"+key+".png",image.EncodeToPNG());
    }
    count++;
  }
  public static void Run(){
    Directory.CreateDirectory("qa95/ends");
    v=new GameObject("App QA").AddComponent<ModelViewer>();v.Initialize();v.ShowViewer(true);
    cam=v.GetComponentInChildren<Camera>();image=new Texture2D(1024,1024,TextureFormat.RGBA32,false);
    foreach(var id in new[]{"Fold91","Fold87/Book"}){
      foreach(var b in JsonUtility.FromJson<Basics87>(Resources.Load<TextAsset>(id).text).items){
       for(int i=0;i<b.steps.Length;i++){
        var s=b.steps[i];
        bool detail=i>0&&(s.cut||b.steps[i-1].cut||!string.IsNullOrEmpty(s.join));
        if(i>0)v.Remember95(detail);
        v.OpenLesson87(s,b.color,1);Sample(b.id,i,true,detail,i+1==b.steps.Length);
       }
      }
    }
    v.HideLesson87();
    foreach(var book in new[]{"catalog39","Workshop/folds"}){
     foreach(var e in JsonUtility.FromJson<Catalog39>(Resources.Load<TextAsset>(book).text).items){
      if(e.destination!="paper")continue;
      var b=JsonUtility.FromJson<PaperGuide39>((Resources.Load<TextAsset>("Fold93/"+e.id)??Resources.Load<TextAsset>("Origami39/"+e.id)).text);
      for(int i=0;i<b.steps.Length;i++){
       if(i>0)v.Remember95(false);
       if(!v.OpenPaper(b.steps[i].model_key))throw new Exception(e.id);
       Sample(e.id,i,false,false,i+1==b.steps.Length);
      }
     }
    }
    File.WriteAllLines("qa95/actual95.csv",lines);
    Debug.Log("P95_DONE "+count+" "+joins+" "+lines.Count);
    if(count!=309||joins!=267)throw new Exception("count");
  }
 }
}
