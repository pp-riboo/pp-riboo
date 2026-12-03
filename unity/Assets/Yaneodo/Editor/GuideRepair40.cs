using System;using System.IO;using System.Collections.Generic;using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class GuideRepair40 {
  [Serializable] class Row {public string id,split,image,normal,kind,model_key,guide_id;public string part_id;public float yaw,pitch;}
  [Serializable] class Rows {public Row[] records;}
  public static void Run(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;LegoCorrectionModel.ShowMotionCues=false;
   string root=Path.GetFullPath(".."),area=root+"/research/guide_v40";Directory.CreateDirectory(area+"/renders");Directory.CreateDirectory(root+"/docs/previews/guide40");var rows=new List<Row>();
   var cam=new GameObject("Guide training camera",typeof(Camera)).GetComponent<Camera>();cam.orthographic=true;cam.nearClipPlane=.001f;cam.farClipPlane=5;cam.clearFlags=CameraClearFlags.SolidColor;var rt=new RenderTexture(224,224,24){antiAliasing=2};cam.targetTexture=rt;var tex=new Texture2D(224,224,TextureFormat.RGB24,false);
   Action<string> save=path=>{cam.Render();RenderTexture.active=rt;tex.ReadPixels(new Rect(0,0,224,224),0,0);tex.Apply();File.WriteAllBytes(path,tex.EncodeToPNG());RenderTexture.active=null;};
   foreach(string guide in new[]{"paper-kite"}){
    bool paper=guide.StartsWith("paper-");var pack=paper?JsonUtility.FromJson<PaperGuide39>(Resources.Load<TextAsset>("Origami39/"+guide).text):null;
    string[] keys=paper?Array.ConvertAll(pack.steps,s=>s.model_key):(guide=="lego-31040-car"?new[]{"car-step-05","car-step-12","car-step-17","car-step-21"}:guide=="lego-21340-comet"?new[]{"comet-step-01","comet-step-03","comet-step-05"}:new[]{"truck31146-step-01","truck31146-step-02","truck31146-step-03"});
    foreach(string key in keys){
     foreach(string split in new[]{"train","dev","test"}){int count=split=="train"?40:split=="dev"?10:12;var rng=new System.Random((split=="train"?4001:split=="dev"?4002:4003)+Array.IndexOf(keys,key));
      for(int view=0;view<count;view++){
       var go=new GameObject("Specimen");PaperModel39 fold=null;LegoCorrectionModel lego=null;Bounds b;
       if(paper){fold=go.AddComponent<PaperModel39>();if(!fold.Load(key))throw new Exception(key);fold.Playing=false;fold.SetProgress(1);b=new Bounds(Vector3.zero,new Vector3(.17f,.23f,.1f));}
       else{lego=go.AddComponent<LegoCorrectionModel>();if(!lego.LoadPreview(key))throw new Exception(key);b=lego.ModelBounds;}
       float yaw=paper?-40+(float)rng.NextDouble()*80:-85+(float)rng.NextDouble()*170,pitch=paper?-30+(float)rng.NextDouble()*60:12+(float)rng.NextDouble()*45;
       cam.orthographic=view%3!=0;cam.fieldOfView=35;cam.transform.position=b.center+Quaternion.Euler(pitch,yaw,0)*Vector3.back*(paper?.65f:b.size.magnitude*2.5f);cam.transform.LookAt(b.center);cam.orthographicSize=paper?.14f:b.size.magnitude*(.48f+(float)rng.NextDouble()*.08f);float bg=.55f+(float)rng.NextDouble()*.4f;cam.backgroundColor=new Color(bg,Mathf.Min(1,bg+.025f),Mathf.Min(1,bg+.04f));
       string stem=key+"-"+split+"-"+view.ToString("D2"),normal="renders/"+stem+"-normal.png";save(area+"/"+normal);rows.Add(new Row{id=stem+"-normal",split=split,image=normal,normal=normal,kind="normal",model_key=key,guide_id=guide,yaw=yaw,pitch=pitch});
       
       if(paper){foreach(string kind in new[]{"underfold","wrong_crease","wrong_direction"}){
         if(kind=="wrong_direction"&&Mathf.Abs(fold.Asset.angle)>100)continue;
         if(kind=="wrong_crease"){fold.Load(key+"-crease-error");fold.Playing=false;}else{if(fold.Key!=key){fold.Load(key);fold.Playing=false;}fold.AngleScale=kind=="underfold"?.55f:1;fold.Reverse=kind=="wrong_direction";}
         fold.SetProgress(1);string file="renders/"+stem+"-"+kind+".png";save(area+"/"+file);rows.Add(new Row{id=stem+"-"+kind,split=split,image=file,normal=normal,kind=kind,model_key=key,guide_id=guide,yaw=yaw,pitch=pitch});
        }}else{
        var renderers=go.GetComponentsInChildren<MeshRenderer>();int n=Mathf.Min(6,renderers.Length);var chosen=new HashSet<int>();while(chosen.Count<n)chosen.Add(rng.Next(renderers.Length));
        foreach(int part in chosen)foreach(string kind in new[]{"missing","wrong_position","wrong_orientation"}){var r=renderers[part];var pos=r.transform.localPosition;var rot=r.transform.localRotation;var center=r.bounds.center;
         if(kind=="missing")r.enabled=false;else if(kind=="wrong_position")r.transform.localPosition+=new Vector3(.008f,.006f,0);else r.transform.RotateAround(center,Vector3.up,90);
         string id=stem+"-"+kind+"-"+part,file="renders/"+id+".png";save(area+"/"+file);rows.Add(new Row{id=id,split=split,image=file,normal=normal,kind=kind,model_key=key,guide_id=guide,part_id=r.name,yaw=yaw,pitch=pitch});r.enabled=true;r.transform.localPosition=pos;r.transform.localRotation=rot;
        }
       }
       if(split=="train"&&view==0&&guide!="paper-plane"&&guide!="paper-house"){if(paper){fold.Load(key);fold.Playing=false;fold.SetProgress(1);cam.orthographic=true;cam.orthographicSize=guide=="paper-plane"?.13f:.10f;cam.transform.position=Quaternion.Euler(10,guide=="paper-plane"?70:0,0)*Vector3.back;cam.transform.LookAt(Vector3.zero);save(root+"/unity/Assets/Yaneodo/Resources/Origami39/"+key+"-normal.png");}save(root+"/docs/previews/guide40/"+key+".png");}
       go.SetActive(false);UnityEngine.Object.DestroyImmediate(go);
      }
     }
     Debug.Log("GUIDE40_RENDERED "+key);
    }
   }
   rows.AddRange(Array.FindAll(JsonUtility.FromJson<Rows>(File.ReadAllText(area+"/records.json")).records,r=>r.guide_id!="paper-kite"));File.WriteAllText(area+"/records.json",JsonUtility.ToJson(new Rows{records=rows.ToArray()},true));rt.Release();AssetDatabase.Refresh();Debug.Log("GUIDE40_RENDER_OK "+rows.Count);
  }
 }
}
