using System;using System.IO;using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class PhotoOverlaySmoke38 {
  static void Require(bool ok,string message){if(!ok)throw new Exception(message);}
  public static void Run(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();PhotoTexture38.Configure();LegoCorrectionModel.StudioMaterials=true;
   // Numerical camera convention test: OpenCV pixel projection == Unity clip projection.
   var p=new PhotoPose38{schema_version=1,width=640,height=480,diameter=.2f,center=new[]{.1f,-.2f,.3f},rotation=new[]{0f,0,-1,0,1,0,1,0,0},translation=new[]{.1f,.2f,2f},intrinsic=new[]{550f,3,291,0,580,217,0,0,1}};
   Require(PhotoOverlay38.Valid(p),"Rigid candidate rejected");float maxError=0;
   foreach(var point in new[]{new Vector3(.1f,-.2f,.3f),new Vector3(.16f,-.24f,.32f),new Vector3(.08f,-.13f,.27f)}){
    var n=(point-new Vector3(p.center[0],p.center[1],p.center[2]))/p.diameter;var cv=new Vector3(-n.z+.1f,n.y+.2f,n.x+2);
    var expected=new Vector2((550*cv.x+3*cv.y)/cv.z+291,580*cv.y/cv.z+217);
    var clip=PhotoOverlay38.Projection(p)*PhotoOverlay38.View(p)*new Vector4(point.x,point.y,point.z,1);
    var pixel=new Vector2((clip.x/clip.w+1)*320,(1-clip.y/clip.w)*240);maxError=Mathf.Max(maxError,Vector2.Distance(expected,pixel));
   }
   Require(maxError<.001f,"Camera pixel convention mismatch");p.rotation[0]=float.NaN;Require(!PhotoOverlay38.Valid(p),"Invalid rotation accepted");
   string output=Path.GetFullPath("../docs/previews/guide38");Directory.CreateDirectory(output);
   var probes=JsonUtility.FromJson<PhotoProbes38>(Resources.Load<TextAsset>("Photo38/probes").text);
   int rendered=0;var counts=new int[probes.items.Length];
   foreach(var probe in probes.items){
    var go=new GameObject("Static-photo smoke");var overlay=go.AddComponent<PhotoOverlay38>();Require(overlay.Open(probe.model_key,probe.motion,probe.part_ids),"Cannot load registered model");
    var background=Resources.Load<Texture2D>(probe.image);Require(background!=null&&background.isReadable&&background.EncodeToJPG(95).Length>100,"Probe cannot be uploaded");Require(background.width==(probe.model_key=="car-step-21"?1536:1254),"Photograph width resampled");overlay.SetImageSize(background.width,background.height);
    Require(!overlay.Apply(p),"Invalid/unbound pose accepted");
    var b=overlay.Model.ModelBounds;var fixture=new PhotoPose38{schema_version=1,status="candidate",model_key=overlay.Key,asset_sha256=overlay.AssetHash,width=background.width,height=background.height,center=new[]{b.center.x,b.center.y,b.center.z},diameter=b.size.magnitude,rotation=new[]{1f,0,0,0,1,0,0,0,1},translation=new[]{0f,0,2},intrinsic=new[]{800f,0,background.width/2f,0,800,background.height/2f,0,0,1}};
    Require(overlay.Apply(fixture),"Valid bound camera contract rejected");fixture.width++;Require(!overlay.Apply(fixture),"Wrong photo dimensions accepted");overlay.ResetPose();
    // No successful AI pose is substituted. These are explicitly manual/default overlays.
    overlay.CaptureFrame(.4f);var rt=overlay.Texture;RenderTexture.active=rt;var fg=new Texture2D(rt.width,rt.height,TextureFormat.RGBA32,false);fg.ReadPixels(new Rect(0,0,rt.width,rt.height),0,0);fg.Apply();RenderTexture.active=null;
    var pixels=fg.GetPixels32();int visible=0,empty=0;foreach(var c in pixels){if(c.a>10)visible++;else empty++;}
    Require(visible>100&&empty>100,"Overlay is empty or lacks transparent background");counts[rendered]=visible;
    File.WriteAllBytes(output+"/"+probe.model_key+"-foreground.png",fg.EncodeToPNG());
    // Unity-rendered composite, no generated annotation or invented AI pose.
    var bgRt=RenderTexture.GetTemporary(rt.width,rt.height,0);Graphics.Blit(background,bgRt);RenderTexture.active=bgRt;var composite=new Texture2D(rt.width,rt.height,TextureFormat.RGB24,false);composite.ReadPixels(new Rect(0,0,rt.width,rt.height),0,0);RenderTexture.active=null;var bg=composite.GetPixels32();
    for(int i=0;i<pixels.Length;i++){float a=pixels[i].a/255f*.62f;bg[i]=Color.Lerp(bg[i],pixels[i],a);}composite.SetPixels32(bg);composite.Apply();File.WriteAllBytes(output+"/"+probe.model_key+"-manual-overlay.png",composite.EncodeToPNG());
    RenderTexture.ReleaseTemporary(bgRt);UnityEngine.Object.DestroyImmediate(fg);UnityEngine.Object.DestroyImmediate(composite);overlay.SetVisible(false);UnityEngine.Object.DestroyImmediate(go);rendered++;
   }
   var t=new GameObject("Third product compatibility");var target=t.AddComponent<PhotoOverlay38>();var asset=JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/truck31146-step-03").text);Require(target.Open(asset.model_key,"assemble",Array.Find(asset.motions,m=>m.key=="assemble").part_ids),"Generic third product failed");UnityEngine.Object.DestroyImmediate(t);
   File.WriteAllText(Path.GetFullPath("../docs/guide38-photo-smoke.json"),"{\"projection_max_error_pixels\":"+maxError.ToString(System.Globalization.CultureInfo.InvariantCulture)+",\"rendered_probes\":"+rendered+",\"visible_pixels\":["+string.Join(",",counts)+"],\"third_product_load\":true,\"auto_alignment_verified\":false,\"physical_ar_verified\":false}");Debug.Log("GUIDE38_PHOTO_SMOKE_OK");
  }
 }
}
