using System;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEditor;
namespace Yaneodo.Editor {
 public static class CometRender31 {
  [Serializable] class Record {public string id,split,image,normal,kind,step_id;public string[] missing_ids;public float yaw,pitch;}
  [Serializable] class Records {public Record[] records;}
  static Texture2D tex;static RenderTexture rt;
  static void Save(Camera c,string path){c.Render();RenderTexture.active=rt;tex.ReadPixels(new Rect(0,0,320,320),0,0);tex.Apply();File.WriteAllBytes(path,tex.EncodeToPNG());RenderTexture.active=null;}
  public static void Render(){
   var root=Path.GetFullPath("../research/comet_v31");Directory.CreateDirectory(root+"/renders");var records=new System.Collections.Generic.List<Record>();
   var obj=new GameObject("Comet research camera",typeof(Camera));var cam=obj.GetComponent<Camera>();cam.orthographic=true;cam.clearFlags=CameraClearFlags.SolidColor;cam.nearClipPlane=.001f;cam.farClipPlane=4;
   rt=new RenderTexture(320,320,24);cam.targetTexture=rt;tex=new Texture2D(320,320,TextureFormat.RGB24,false);
   try{foreach(string split in new[]{"train","dev","test"}){
    float[] ys=split=="train"?new float[]{-35,-20,-5,10,25,40}:split=="dev"?new float[]{-27,-12,3,18,33}:new float[]{-30,-15,0,15,30,45};
    float[] ps=split=="train"?new float[]{-25,-10,5,20}:split=="dev"?new float[]{-18,-3,12}:new float[]{-30,-15,0,15,30};
    int view=0;foreach(float yaw in ys)foreach(float pitch in ps){view++;
     for(int step=1;step<=6;step++){
      string key="comet-step-"+step.ToString("D2");var asset=JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/"+key).text);
      var target=asset.motions.Single(m=>m.key=="repair").part_ids;
      var alternatives=asset.parts.Where(p=>p.id.StartsWith("root/6/177/")&&!target.Contains(p.id)).Select(p=>p.id).ToArray();
      if(alternatives.Length==0)alternatives=asset.parts.Where(p=>!target.Contains(p.id)).Select(p=>p.id).ToArray();
      var go=new GameObject("Comet training specimen");var model=go.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview(key))throw new Exception("Invalid geometry");var b=model.ModelBounds;
      var random=new System.Random(31000+view*71+step*13+(split=="train"?0:split=="dev"?10000:20000));
      float bg=(float)(.72+random.NextDouble()*.26);cam.backgroundColor=new Color(bg,Mathf.Min(1,bg+.015f),Mathf.Min(1,bg+.025f));
      cam.transform.position=b.center+Quaternion.Euler(pitch,yaw,0)*Vector3.back;cam.transform.LookAt(b.center);
      cam.orthographicSize=Mathf.Max(b.size.x,b.size.y)*(.65f+(float)random.NextDouble()*.12f);
      string stem=split+"-s"+step+"-v"+view.ToString("D2");string normal=stem+"-normal.png";
      for(int variant=0;variant<(step==1?2:4);variant++){
       string kind=variant==0?"normal":variant==1?"target":"other"+variant;
       string[] hidden=variant==0?new string[0]:variant==1?target:new[]{alternatives[(view+variant*3)%alternatives.Length]};
       foreach(var r in go.GetComponentsInChildren<MeshRenderer>(true))r.gameObject.SetActive(!hidden.Contains(r.name));
       string name=stem+"-"+kind+".png";Save(cam,root+"/renders/"+name);
       records.Add(new Record{id=stem+"-"+kind,split=split,image="renders/"+name,normal="renders/"+normal,kind=kind,step_id="comet-"+step.ToString("D2"),missing_ids=hidden,yaw=yaw,pitch=pitch});
      }
      UnityEngine.Object.DestroyImmediate(go);
     }
    }
    Debug.Log("COMET31_RENDER "+split+" "+view+" views");
   }
   File.WriteAllText(root+"/render-records.json",JsonUtility.ToJson(new Records{records=records.ToArray()},true));
   }finally{UnityEngine.Object.DestroyImmediate(tex);rt.Release();UnityEngine.Object.DestroyImmediate(rt);UnityEngine.Object.DestroyImmediate(obj);}
   Debug.Log("COMET31_RENDER_DONE "+records.Count+" synthetic images; not real photographs");
  }
 }
}
