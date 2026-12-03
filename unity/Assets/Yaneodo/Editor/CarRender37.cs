using System;using System.IO;using System.Linq;using System.Collections.Generic;
using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class CarRender37 {
  [Serializable] class Record {public string id,split,image,normal,kind,step_id;public string[] missing_ids;public float yaw,pitch;public string projection;}
  [Serializable] class Records {public Record[] records;}
  public static void Render(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;LegoCorrectionModel.ShowMotionCues=false;
   string area=Path.GetFullPath("..")+"/research/car_v37";Directory.CreateDirectory(area+"/renders");var rows=new List<Record>();
   var go=new GameObject("Car34 camera",typeof(Camera));var cam=go.GetComponent<Camera>();cam.orthographic=true;cam.clearFlags=CameraClearFlags.SolidColor;cam.nearClipPlane=.001f;cam.farClipPlane=3;
   var rt=new RenderTexture(320,320,24){antiAliasing=4};cam.targetTexture=rt;var tex=new Texture2D(320,320,TextureFormat.RGB24,false);
   var asset=JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/car-step-21").text);
   foreach(string split in new[]{"bank","test"}){
    int count=split=="bank"?154:24;
    var rng=new System.Random(split=="bank"?3701:3703);
    for(int view=0;view<count;view++){
     var obj=new GameObject("Car34 specimen");var model=obj.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview("car-step-21"))throw new Exception("Missing car asset");model.ManualPlayback=true;
     var b=model.ModelBounds;float yaw=split=="bank"?-80+(view/2)%11*10:-75+(float)rng.NextDouble()*90,pitch=split=="bank"?12+(view/22)*6:12+(float)rng.NextDouble()*36;
     cam.orthographic=view%2==0;cam.fieldOfView=35;float distance=cam.orthographic?1:b.size.magnitude*2.1f;cam.transform.position=b.center+Quaternion.Euler(pitch,yaw,0)*Vector3.back*distance;cam.transform.LookAt(b.center);
     float bg=.64f+(float)rng.NextDouble()*.34f;cam.backgroundColor=new Color(bg,Mathf.Min(1,bg+.02f),Mathf.Min(1,bg+.03f));
     float radius=0;for(int k=0;k<8;k++){var p=new Vector3((k&1)==0?b.min.x:b.max.x,(k&2)==0?b.min.y:b.max.y,(k&4)==0?b.min.z:b.max.z)-b.center;radius=Mathf.Max(radius,Mathf.Abs(Vector3.Dot(p,cam.transform.up)),Mathf.Abs(Vector3.Dot(p,cam.transform.right)));}cam.orthographicSize=radius*(1.15f+(float)rng.NextDouble()*.18f);
     string stem=split+"-v"+view.ToString("D2"),normal="renders/"+stem+"-normal.png";
     for(int variant=-1;variant<(split=="bank"?0:asset.parts.Length);variant++){
      int selected=variant<asset.parts.Length?variant:new int[]{42,43,44,48,55,56}[(variant-asset.parts.Length)%6];string[] hidden=variant<0?Array.Empty<string>():new[]{asset.parts[selected].id};string kind=variant<0?"normal":variant<asset.parts.Length?"single_missing":variant<asset.parts.Length+6?"wrong_position":"wrong_orientation";
      foreach(var r in obj.GetComponentsInChildren<MeshRenderer>(true)){r.transform.localPosition=Vector3.zero;r.transform.localRotation=Quaternion.identity;r.gameObject.SetActive(kind!="single_missing"||!hidden.Contains(r.name));if(hidden.Contains(r.name)){if(kind=="wrong_position")r.transform.position+=new Vector3(.008f,.006f,0);if(kind=="wrong_orientation")r.transform.RotateAround(r.bounds.center,Vector3.up,90);}}
      string name="renders/"+stem+"-"+(variant<0?"normal":"part"+variant.ToString("D2"))+".png";
      cam.Render();RenderTexture.active=rt;tex.ReadPixels(new Rect(0,0,320,320),0,0);tex.Apply();File.WriteAllBytes(area+"/"+name,tex.EncodeToPNG());RenderTexture.active=null;
      rows.Add(new Record{id=stem+"-"+variant,split=split,image=name,normal=normal,kind=kind,step_id="car-21",missing_ids=hidden,yaw=yaw,pitch=pitch,projection=cam.orthographic?"orthographic":"perspective"});
     }
     UnityEngine.Object.DestroyImmediate(obj);Debug.Log("CAR37_VIEW "+split+" "+view);
    }
   }
   File.WriteAllText(area+"/render-records.json",JsonUtility.ToJson(new Records{records=rows.ToArray()},true));rt.Release();Debug.Log("CAR37_RENDER_OK "+rows.Count);
  }
 }
}
