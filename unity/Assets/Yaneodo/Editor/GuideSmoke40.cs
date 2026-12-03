using System;using System.IO;using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class GuideSmoke40 {
  static void Require(bool value,string message){if(!value)throw new Exception(message);}
  public static void Run(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();
   var root=new GameObject("Guide39 validation");var viewer=root.AddComponent<ModelViewer>();viewer.Initialize();int count=0;
   string output=Path.GetFullPath("../docs/previews/guide40");Directory.CreateDirectory(output);
   foreach(var name in new[]{"paper-plane","paper-house","paper-kite","paper-letter"}){
    var guide=JsonUtility.FromJson<PaperGuide39>(Resources.Load<TextAsset>("Origami39/"+name).text);
    foreach(var step in guide.steps){Require(viewer.OpenPaper(step.model_key),"Missing paper geometry");var paper=viewer.Paper;paper.Playing=false;bool moving=false,stationary=false;float area=0;
     foreach(var face in paper.Asset.faces){moving|=face.moving;stationary|=!face.moving;var v=face.vertices;var a=new Vector3(v[0],v[1],v[2]);for(int i=3;i<v.Length-3;i+=3)area+=Vector3.Cross(new Vector3(v[i],v[i+1],v[i+2])-a,new Vector3(v[i+3],v[i+4],v[i+5])-a).magnitude*.5f;}
     Require(moving&&stationary,"Fold lacks moving/fixed regions");Require(Mathf.Abs(area-(name=="paper-plane"?.15f*.21f:name=="paper-kite"?.01125f:.15f*.15f))<.00001f,"Paper area not conserved");
     foreach(float t in new[]{0f,.5f,1f}){paper.SetProgress(t);foreach(var mesh in paper.GetComponentsInChildren<MeshFilter>())foreach(var v in mesh.sharedMesh.vertices)Require(float.IsFinite(v.x)&&float.IsFinite(v.y)&&float.IsFinite(v.z),"Nonfinite fold vertex");}
     if(step==guide.steps[0]||step==guide.steps[guide.steps.Length-1]){var cam=root.GetComponentInChildren<Camera>();cam.Render();RenderTexture.active=viewer.Texture;var tex=new Texture2D(1024,1024,TextureFormat.RGB24,false);tex.ReadPixels(new Rect(0,0,1024,1024),0,0);tex.Apply();RenderTexture.active=null;File.WriteAllBytes(output+"/"+step.model_key+".png",tex.EncodeToPNG());UnityEngine.Object.DestroyImmediate(tex);}
     count++;
    }
   }
   var camera=root.GetComponentInChildren<Camera>();var before=camera.transform.position;viewer.Orbit(75,35);Require(Vector3.Distance(before,camera.transform.position)>.02f,"Orbit does not move camera");before=camera.transform.position;viewer.Dolly(.7f);Require(Vector3.Distance(before,camera.transform.position)>.02f,"Zoom does not move camera");
   var ar=root.AddComponent<ArGuideController>();Require(ar.ConfigurePaper("paper-house-03"),"AR paper load failed");ar.Orbit(45,25);Require(ar.UserYaw==45&&ar.UserPitch==25,"AR rotation lost");ar.ResetView();Require(ar.UserYaw==0&&ar.UserScale==1,"AR reset failed");
   File.WriteAllText(Path.GetFullPath("../docs/guide40-unity-smoke.json"),"{\"paper_steps\":"+count+",\"paper_area_preserved\":true,\"finite_animations\":true,\"camera_orbit_and_zoom\":true,\"ar_rotation_controls\":true,\"physical_ar_verified\":false}");Debug.Log("GUIDE40_SMOKE_OK");UnityEngine.Object.DestroyImmediate(root);
  }
 }
}
