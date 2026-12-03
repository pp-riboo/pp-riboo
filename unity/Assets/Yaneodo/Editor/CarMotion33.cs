using System;using System.IO;using System.Linq;using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class CarMotion33 {
  public static void Render(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;LegoCorrectionModel.ShowMotionCues=true;
   string root=Path.GetFullPath("..");var go=new GameObject("Car correction camera",typeof(Camera));var cam=go.GetComponent<Camera>();cam.orthographic=true;cam.clearFlags=CameraClearFlags.SolidColor;cam.backgroundColor=new Color(.945f,.953f,.96f);cam.nearClipPlane=.001f;cam.farClipPlane=3;
   var rt=new RenderTexture(640,640,24){antiAliasing=4};cam.targetTexture=rt;var tex=new Texture2D(640,640,TextureFormat.RGB24,false);
   Action<string> save=path=>{cam.Render();RenderTexture.active=rt;tex.ReadPixels(new Rect(0,0,640,640),0,0);tex.Apply();File.WriteAllBytes(path,tex.EncodeToPNG());RenderTexture.active=null;};
   for(int n=1;n<=21;n++){
    string key="car-step-"+n.ToString("D2");var asset=JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/"+key).text);var obj=new GameObject("Car correction");var m=obj.AddComponent<LegoCorrectionModel>();if(!m.LoadCorrection(key,"repair",asset.motions.Single(x=>x.key=="repair").part_ids))throw new Exception("Car motion binding");m.ManualPlayback=true;
    var b=m.PresentationBounds;cam.transform.position=b.center+Quaternion.Euler(n<=3?-28:28,-35,0)*Vector3.back;cam.transform.LookAt(b.center);float radius=0;for(int k=0;k<8;k++){var p=new Vector3((k&1)==0?b.min.x:b.max.x,(k&2)==0?b.min.y:b.max.y,(k&4)==0?b.min.z:b.max.z)-b.center;radius=Mathf.Max(radius,Mathf.Abs(Vector3.Dot(p,cam.transform.up)),Mathf.Abs(Vector3.Dot(p,cam.transform.right)));}cam.orthographicSize=Mathf.Max(.014f,radius*1.18f);
    m.SetProgress(1);save(root+"/unity/Assets/Yaneodo/Resources/Car33/step-"+n.ToString("D2")+"-normal.png");
    string dir=root+"/tmp/car33-motion/"+n.ToString("D2");Directory.CreateDirectory(dir);
    for(int f=0;f<96;f++){m.SetProgress(Mathf.SmoothStep(0,1,Mathf.Clamp01((f/95f-.15f)/.65f)));save(dir+"/"+f.ToString("D4")+".png");}
    UnityEngine.Object.DestroyImmediate(obj);Debug.Log("CAR33_MOTION "+n);
   }rt.Release();UnityEngine.Object.DestroyImmediate(tex);UnityEngine.Object.DestroyImmediate(rt);UnityEngine.Object.DestroyImmediate(go);AssetDatabase.Refresh();
  }
 }
}
