using System;using System.IO;using System.Linq;using System.Collections.Generic;
using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class CarRender34 {
  [Serializable] class Record {public string id,split,image,normal,kind,step_id;public string[] missing_ids;public float yaw,pitch;}
  [Serializable] class Records {public Record[] records;}
  public static void Render(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;LegoCorrectionModel.ShowMotionCues=false;
   string area=Path.GetFullPath("..")+"/research/car_v34";Directory.CreateDirectory(area+"/renders");var rows=new List<Record>();
   var go=new GameObject("Car34 camera",typeof(Camera));var cam=go.GetComponent<Camera>();cam.orthographic=true;cam.clearFlags=CameraClearFlags.SolidColor;cam.nearClipPlane=.001f;cam.farClipPlane=3;
   var rt=new RenderTexture(320,320,24){antiAliasing=4};cam.targetTexture=rt;var tex=new Texture2D(320,320,TextureFormat.RGB24,false);
   var asset=JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/car-step-21").text);
   foreach(string split in new[]{"train","dev","test"}){
    int count=split=="train"?24:split=="dev"?10:14;
    var rng=new System.Random(split=="train"?3401:split=="dev"?3402:3403);
    for(int view=0;view<count;view++){
     var obj=new GameObject("Car34 specimen");var model=obj.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview("car-step-21"))throw new Exception("Missing car asset");model.ManualPlayback=true;
     var b=model.ModelBounds;float yaw=-75+(float)rng.NextDouble()*90,pitch=12+(float)rng.NextDouble()*36;
     cam.transform.position=b.center+Quaternion.Euler(pitch,yaw,0)*Vector3.back;cam.transform.LookAt(b.center);
     float bg=.64f+(float)rng.NextDouble()*.34f;cam.backgroundColor=new Color(bg,Mathf.Min(1,bg+.02f),Mathf.Min(1,bg+.03f));
     float radius=0;for(int k=0;k<8;k++){var p=new Vector3((k&1)==0?b.min.x:b.max.x,(k&2)==0?b.min.y:b.max.y,(k&4)==0?b.min.z:b.max.z)-b.center;radius=Mathf.Max(radius,Mathf.Abs(Vector3.Dot(p,cam.transform.up)),Mathf.Abs(Vector3.Dot(p,cam.transform.right)));}cam.orthographicSize=radius*(1.15f+(float)rng.NextDouble()*.18f);
     string stem=split+"-v"+view.ToString("D2"),normal="renders/"+stem+"-normal.png";
     for(int variant=-1;variant<asset.parts.Length;variant++){
      string[] hidden=variant<0?Array.Empty<string>():new[]{asset.parts[variant].id};string kind=variant<0?"normal":"single_missing";
      foreach(var r in obj.GetComponentsInChildren<MeshRenderer>(true))r.gameObject.SetActive(!hidden.Contains(r.name));
      string name="renders/"+stem+"-"+(variant<0?"normal":"part"+variant.ToString("D2"))+".png";
      cam.Render();RenderTexture.active=rt;tex.ReadPixels(new Rect(0,0,320,320),0,0);tex.Apply();File.WriteAllBytes(area+"/"+name,tex.EncodeToPNG());RenderTexture.active=null;
      rows.Add(new Record{id=stem+"-"+variant,split=split,image=name,normal=normal,kind=kind,step_id="car-21",missing_ids=hidden,yaw=yaw,pitch=pitch});
     }
     UnityEngine.Object.DestroyImmediate(obj);Debug.Log("CAR34_VIEW "+split+" "+view);
    }
   }
   File.WriteAllText(area+"/render-records.json",JsonUtility.ToJson(new Records{records=rows.ToArray()},true));rt.Release();Debug.Log("CAR34_RENDER_OK "+rows.Count);
  }
 }
}
