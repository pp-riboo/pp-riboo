using System;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEditor;
namespace Yaneodo.Editor {
 public static class GuideRender30 {
  static void Save(Camera camera,RenderTexture rt,string path) {
   camera.Render();var old=RenderTexture.active;RenderTexture.active=rt;var tex=new Texture2D(640,640,TextureFormat.RGB24,false);tex.ReadPixels(new Rect(0,0,640,640),0,0);tex.Apply();RenderTexture.active=old;File.WriteAllBytes(path,tex.EncodeToPNG());UnityEngine.Object.DestroyImmediate(tex);
  }
  public static void Render() {
   string output=Path.GetFullPath("../assets/guides/comet");string frames=Path.GetFullPath("../tmp/guide30-frames");Directory.CreateDirectory(output);Directory.CreateDirectory(frames);AssetDatabase.Refresh();
   var rt=new RenderTexture(640,640,24);var cg=new GameObject("Guide renderer",typeof(Camera));var camera=cg.GetComponent<Camera>();camera.targetTexture=rt;camera.orthographic=true;camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=new Color(.94f,.96f,.97f);camera.nearClipPlane=.001f;camera.farClipPlane=4;
   try {for(int step=1;step<=6;step++) {
    string key="comet-step-"+step.ToString("D2");var text=Resources.Load<TextAsset>("Lego/"+key);var asset=JsonUtility.FromJson<LegoAsset>(text.text);var repair=asset.motions.Single(m=>m.key=="repair");
    var go=new GameObject("Guide specimen");var model=go.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview(key))throw new Exception("Missing lesson geometry");
    var bounds=model.ModelBounds;camera.orthographicSize=Mathf.Max(bounds.size.y*.68f,bounds.size.x*.62f);camera.transform.position=bounds.center+Quaternion.Euler(-8,12,0)*new Vector3(0,0,-1);camera.transform.LookAt(bounds.center);
    Save(camera,rt,Path.Combine(output,"step-"+step.ToString("D2")+"-normal.png"));
    foreach(var r in go.GetComponentsInChildren<MeshRenderer>())if(Array.IndexOf(repair.part_ids,r.name)>=0)r.gameObject.SetActive(false);
    Save(camera,rt,Path.Combine(output,"step-"+step.ToString("D2")+"-missing.png"));UnityEngine.Object.DestroyImmediate(go);
    go=new GameObject("Correction animation");model=go.AddComponent<LegoCorrectionModel>();if(!model.LoadCorrection(key,"repair",repair.part_ids))throw new Exception("Correction binding failed");model.ManualPlayback=true;
    string folder=Path.Combine(frames,"step-"+step.ToString("D2"));Directory.CreateDirectory(folder);
    // Oblique view exposes insertion depth in the generated tutorial clip.
    var motionBounds=bounds;motionBounds.Encapsulate(bounds.min+repair.start_offset);motionBounds.Encapsulate(bounds.max+repair.start_offset);
    camera.transform.position=motionBounds.center+Quaternion.Euler(-12,28,0)*new Vector3(0,0,-1);camera.transform.LookAt(motionBounds.center);
    float radius=0;for(int corner=0;corner<8;corner++) {var v=new Vector3((corner&1)==0?motionBounds.min.x:motionBounds.max.x,(corner&2)==0?motionBounds.min.y:motionBounds.max.y,(corner&4)==0?motionBounds.min.z:motionBounds.max.z)-motionBounds.center;radius=Mathf.Max(radius,Mathf.Abs(Vector3.Dot(v,camera.transform.right)),Mathf.Abs(Vector3.Dot(v,camera.transform.up)));}
    camera.orthographicSize=radius*1.12f;
    for(int frame=0;frame<60;frame++){float t=Mathf.SmoothStep(0,1,Mathf.Clamp01((frame/59f-.15f)/.65f));model.SetProgress(t);Save(camera,rt,Path.Combine(folder,frame.ToString("D3")+".png"));}
    UnityEngine.Object.DestroyImmediate(go);Debug.Log("GUIDE30_RENDER_STEP "+step);
   }}finally{UnityEngine.Object.DestroyImmediate(cg);rt.Release();UnityEngine.Object.DestroyImmediate(rt);}
   AssetDatabase.Refresh();Debug.Log("GUIDE30_RENDER_OK 12 images and 360 tutorial frames; synthetic fixtures, not real AI predictions");
  }
 }
}
