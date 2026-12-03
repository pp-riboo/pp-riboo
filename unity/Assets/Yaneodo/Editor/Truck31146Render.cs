using System;using System.IO;using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class Truck31146Render {
  public static void Render(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;LegoCorrectionModel.ShowMotionCues=false;
   string output=Path.GetFullPath("..")+"/docs/previews/truck31146-3d";Directory.CreateDirectory(output);
   var go=new GameObject("31146 review camera",typeof(Camera));var cam=go.GetComponent<Camera>();cam.orthographic=true;cam.clearFlags=CameraClearFlags.SolidColor;cam.backgroundColor=new Color(.91f,.94f,.96f);cam.nearClipPlane=.001f;cam.farClipPlane=3;
   var rt=new RenderTexture(800,600,24){antiAliasing=4};cam.targetTexture=rt;var tex=new Texture2D(800,600,TextureFormat.RGB24,false);
   for(int n=1;n<=3;n++)foreach(bool bottom in new[]{false,true}){
    var obj=new GameObject("Partial truck step");var model=obj.AddComponent<LegoCorrectionModel>();if(!model.LoadPreview("truck31146-step-"+n.ToString("D2")))throw new Exception("Invalid truck partial asset");var b=model.ModelBounds;
    cam.transform.position=b.center+Quaternion.Euler(bottom?-32:32,-48,0)*Vector3.back;cam.transform.LookAt(b.center);cam.orthographicSize=b.size.magnitude*.48f;
    cam.Render();RenderTexture.active=rt;tex.ReadPixels(new Rect(0,0,800,600),0,0);tex.Apply();File.WriteAllBytes(output+"/step-"+n+(bottom?"-bottom":"-top")+".png",tex.EncodeToPNG());RenderTexture.active=null;UnityEngine.Object.DestroyImmediate(obj);
   }
   rt.Release();Debug.Log("TRUCK31146_PARTIAL_RENDER_OK");
  }
 }
}
