using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;
namespace Yaneodo.Editor
{
 public static class ManualTestRender
 {
  [Serializable] class Row {public string image,reference,source="synthetic_manual_omr",part_instance_id;public int label;public string manual="21340 book2 PDF page31, completed step35";}
  public static void Run()
  {
   string output=Path.GetFullPath("../research/pair_local_v28/manual-test");Directory.CreateDirectory(output);
   if(File.Exists(Path.Combine(output,"records.jsonl")))throw new Exception("Preserve manual test");
   var root=new GameObject("Manual OMR test");var cameraObject=new GameObject("Test camera");var target=new RenderTexture(512,512,24);var rows=new List<string>();
   try {
    var model=root.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview("candidate-21340"))throw new Exception("OMR absent");
    var all=root.GetComponentsInChildren<MeshRenderer>();var panel=all.Where(r=>r.name.StartsWith("root/6/",StringComparison.Ordinal)).ToArray();foreach(var r in all)r.gameObject.SetActive(panel.Contains(r));
    var disc=panel.Single(r=>r.name=="root/6/177/22");var bounds=panel[0].bounds;foreach(var r in panel)bounds.Encapsulate(r.bounds);
    var camera=cameraObject.AddComponent<Camera>();camera.targetTexture=target;camera.orthographic=true;camera.orthographicSize=bounds.size.y*.64f;camera.nearClipPlane=.001f;camera.farClipPlane=4;camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=new Color(.86f,.87f,.89f);
    float[] yaw={0,12,-14,20,-20,8};
    for(int i=0;i<yaw.Length;i++) {
     camera.transform.position=bounds.center+Quaternion.Euler(i%2==0?-5:6,yaw[i],0)*new Vector3(0,0,-1);camera.transform.LookAt(bounds.center);
     foreach(int label in new[]{0,1}) {
      disc.gameObject.SetActive(label==0);string name=(label==0?"normal-":"missing-")+i.ToString("D2")+".png";camera.Render();var old=RenderTexture.active;RenderTexture.active=target;var tex=new Texture2D(512,512,TextureFormat.RGB24,false);tex.ReadPixels(new Rect(0,0,512,512),0,0);tex.Apply();RenderTexture.active=old;File.WriteAllBytes(Path.Combine(output,name),tex.EncodeToPNG());UnityEngine.Object.DestroyImmediate(tex);
      rows.Add(JsonUtility.ToJson(new Row{image=name,reference="normal-00.png",label=label,part_instance_id=label==1?disc.name:""}));
     }
    }
    File.WriteAllLines(Path.Combine(output,"records.jsonl"),rows);Debug.Log("YANEODO_MANUAL_RENDER_OK 12 images; synthetic only; white disc omission; no training use");
   } finally {UnityEngine.Object.DestroyImmediate(root);UnityEngine.Object.DestroyImmediate(cameraObject);target.Release();UnityEngine.Object.DestroyImmediate(target);}
  }
 }
}
