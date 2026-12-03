using System;using System.IO;using System.Linq;using System.Collections.Generic;
using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class CarRender33 {
  [Serializable] class Record{public string id,split,image,normal,kind,step_id;public string[] missing_ids;public float yaw,pitch;}
  [Serializable] class Records{public Record[] records;}
  public static void Render(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;LegoCorrectionModel.ShowMotionCues=false;
   string root=Path.GetFullPath(".."),area=root+"/research/car_v33";Directory.CreateDirectory(area+"/renders");Directory.CreateDirectory(root+"/unity/Assets/Yaneodo/Resources/Car33");
   var records=new List<Record>();var go=new GameObject("Car image camera",typeof(Camera));var cam=go.GetComponent<Camera>();cam.orthographic=true;cam.clearFlags=CameraClearFlags.SolidColor;cam.nearClipPlane=.001f;cam.farClipPlane=3;
   var rt=new RenderTexture(320,320,24){antiAliasing=4};cam.targetTexture=rt;var tex=new Texture2D(320,320,TextureFormat.RGB24,false);
   Action<string> save=path=>{cam.Render();RenderTexture.active=rt;tex.ReadPixels(new Rect(0,0,320,320),0,0);tex.Apply();File.WriteAllBytes(path,tex.EncodeToPNG());RenderTexture.active=null;};
   foreach(string split in new[]{"train","dev","test"}){
    float[] ys=split=="train"?new float[]{-20,-10,0,10,20,30}:split=="dev"?new float[]{-15,-5,5,15}:new float[]{-18,-8,2,12,22,28};
    float[] ps=split=="train"?new float[]{-12,-4,4,12}:split=="dev"?new float[]{-8,0,8}:new float[]{-10,2,10};
    int view=0;foreach(float dy in ys)foreach(float dp in ps){view++;for(int n=1;n<=21;n++){
     string key="car-step-"+n.ToString("D2");var asset=JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/"+key).text);var target=asset.motions.Single(m=>m.key=="repair").part_ids;
     var others=asset.parts.Where(p=>!target.Contains(p.id)).Select(p=>p.id).ToArray();
     var obj=new GameObject("Car specimen");var model=obj.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview(key))throw new Exception("Invalid car stage");model.ManualPlayback=true;
     var b=model.ModelBounds;float yaw=-35+dy,pitch=(n<=3?-28:28)+dp;cam.transform.position=b.center+Quaternion.Euler(pitch,yaw,0)*Vector3.back;cam.transform.LookAt(b.center);
     var random=new System.Random(33000+n*89+view*43+(split=="train"?0:split=="dev"?10000:20000));float bg=.76f+(float)random.NextDouble()*.2f;cam.backgroundColor=new Color(bg,Mathf.Min(1,bg+.02f),Mathf.Min(1,bg+.03f));
     float radius=0;for(int k=0;k<8;k++){var p=new Vector3((k&1)==0?b.min.x:b.max.x,(k&2)==0?b.min.y:b.max.y,(k&4)==0?b.min.z:b.max.z)-b.center;radius=Mathf.Max(radius,Mathf.Abs(Vector3.Dot(p,cam.transform.up)),Mathf.Abs(Vector3.Dot(p,cam.transform.right)));}cam.orthographicSize=Mathf.Max(.012f,radius*(1.18f+(float)random.NextDouble()*.18f));
     string stem=split+"-s"+n+"-v"+view.ToString("D2"),normal=stem+"-normal.png";
     for(int variant=0;variant<(others.Length>0?3:2);variant++){
      string kind=variant==0?"normal":variant==1?"target":"other";string[] hidden=variant==0?Array.Empty<string>():variant==1?target:new[]{others[(view*7)%others.Length]};
      foreach(var r in obj.GetComponentsInChildren<MeshRenderer>(true))r.gameObject.SetActive(!hidden.Contains(r.name));
      string name=stem+"-"+kind+".png";save(area+"/renders/"+name);records.Add(new Record{id=stem+"-"+kind,split=split,image="renders/"+name,normal="renders/"+normal,kind=kind,step_id="car-"+n.ToString("D2"),missing_ids=hidden,yaw=yaw,pitch=pitch});
      if(split=="dev"&&view==5&&variant<2)File.Copy(area+"/renders/"+name,root+"/unity/Assets/Yaneodo/Resources/Car33/step-"+n.ToString("D2")+(variant==0?"-normal":"-missing")+".png",true);
     }UnityEngine.Object.DestroyImmediate(obj);
    }}Debug.Log("CAR33_RENDER "+split+" views="+view);
   }
   File.WriteAllText(area+"/render-records.json",JsonUtility.ToJson(new Records{records=records.ToArray()},true));rt.Release();UnityEngine.Object.DestroyImmediate(tex);UnityEngine.Object.DestroyImmediate(rt);UnityEngine.Object.DestroyImmediate(go);AssetDatabase.Refresh();Debug.Log("CAR33_RENDER_OK "+records.Count);
  }
 }
}
