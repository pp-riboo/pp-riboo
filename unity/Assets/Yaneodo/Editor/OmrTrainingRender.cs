using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;
namespace Yaneodo.Editor
{
 public static class OmrTrainingRender
 {
  [Serializable] class Row {public string image,reference,mask,source="synthetic_omr",split,part_instance_id;public int label;}
  public static void Run()
  {
   string output=Path.GetFullPath("../research/omr_error_v27/synthetic");
   if(File.Exists(Path.Combine(output,"records.jsonl"))) throw new Exception("Existing synthetic run preserved");
   Directory.CreateDirectory(output);var root=new GameObject("OMR training renderer");var camObj=new GameObject("Training camera");
   var target=new RenderTexture(256,256,24);var rng=new System.Random(2701);var rows=new List<string>();
   try {
    var model=root.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview("candidate-21340"))throw new Exception("Missing OMR");
    var all=root.GetComponentsInChildren<MeshRenderer>();var camera=camObj.AddComponent<Camera>();camera.targetTexture=target;camera.orthographic=true;camera.nearClipPlane=.001f;camera.farClipPlane=4;camera.clearFlags=CameraClearFlags.SolidColor;
    string[] panels={"root/6/","root/8/","root/10/","root/12/"};
    for(int panel=0;panel<4;panel++) {
     var parts=all.Where(r=>r.name.StartsWith(panels[panel],StringComparison.Ordinal)).ToArray();
     foreach(var r in all)r.gameObject.SetActive(parts.Contains(r));
     var bounds=parts[0].bounds;foreach(var r in parts)bounds.Encapsulate(r.bounds);
     string split=panel<2?"train":panel==2?"dev":"test";int required=panel<2?80:40,accepted=0;
     for(int trial=0;trial<3000 && accepted<required;trial++) {
      var part=parts[rng.Next(parts.Length)];float yaw=(float)(rng.NextDouble()*50-25),pitch=(float)(rng.NextDouble()*30-15);
      camera.orthographicSize=bounds.size.y*(.57f+(float)rng.NextDouble()*.14f);
      camera.backgroundColor=new Color(.65f+(float)rng.NextDouble()*.3f,.65f+(float)rng.NextDouble()*.3f,.65f+(float)rng.NextDouble()*.3f);
      camera.transform.position=bounds.center+Quaternion.Euler(pitch,yaw,0)*new Vector3(0,0,-1);camera.transform.LookAt(bounds.center);
      var reference=Capture(camera,target);
      camera.transform.position=bounds.center+Quaternion.Euler(pitch+(float)rng.NextDouble()*4-2,yaw+(float)rng.NextDouble()*4-2,0)*new Vector3(0,0,-1);camera.transform.LookAt(bounds.center);
      var normal=Capture(camera,target);part.gameObject.SetActive(false);var error=Capture(camera,target);part.gameObject.SetActive(true);
      var before=normal.GetPixels32();var after=error.GetPixels32();var mask=new Texture2D(256,256,TextureFormat.RGB24,false);var pixels=new Color32[before.Length];int visible=0;
      for(int i=0;i<pixels.Length;i++){bool changed=before[i].r!=after[i].r||before[i].g!=after[i].g||before[i].b!=after[i].b;pixels[i]=changed?new Color32(255,255,255,255):new Color32(0,0,0,255);if(changed)visible++;}
      if(visible>=12) {
       string id="p"+panel+"-"+accepted.ToString("D3");mask.SetPixels32(pixels);mask.Apply();
       File.WriteAllBytes(Path.Combine(output,id+"-ref.png"),reference.EncodeToPNG());File.WriteAllBytes(Path.Combine(output,id+"-normal.png"),normal.EncodeToPNG());File.WriteAllBytes(Path.Combine(output,id+"-missing.png"),error.EncodeToPNG());File.WriteAllBytes(Path.Combine(output,id+"-mask.png"),mask.EncodeToPNG());
       foreach(int label in new[]{0,1})rows.Add(JsonUtility.ToJson(new Row{image=id+(label==0?"-normal.png":"-missing.png"),reference=id+"-ref.png",mask=label==1?id+"-mask.png":"",split=split,label=label,part_instance_id=label==1?part.name:""}));accepted++;
      }
      foreach(var tex in new[]{reference,normal,error,mask})UnityEngine.Object.DestroyImmediate(tex);
     }
     if(accepted!=required)throw new Exception("Insufficient visible missing examples");Debug.Log("YANEODO_SYNTHETIC_PANEL_COMPLETE "+panel+" pairs="+accepted);
    }
    File.WriteAllLines(Path.Combine(output,"records.jsonl"),rows);Debug.Log("YANEODO_SYNTHETIC_COMPLETE rows="+rows.Count);
   } finally {UnityEngine.Object.DestroyImmediate(root);UnityEngine.Object.DestroyImmediate(camObj);target.Release();UnityEngine.Object.DestroyImmediate(target);}
  }
  static Texture2D Capture(Camera camera,RenderTexture target){camera.Render();var prev=RenderTexture.active;RenderTexture.active=target;var image=new Texture2D(256,256,TextureFormat.RGB24,false);image.ReadPixels(new Rect(0,0,256,256),0,0);image.Apply();RenderTexture.active=prev;return image;}
 }
}
