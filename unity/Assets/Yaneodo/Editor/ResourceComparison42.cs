using System;using System.IO;using UnityEngine;using UnityEditor;using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 public static class ResourceComparison42 {
  static void Require(bool ok,string message){if(!ok)throw new Exception(message);}
  public static void Run(){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;
   string output=Path.GetFullPath("../research/resources_v42/unity");Directory.CreateDirectory(output);int count=0;float maxError=0;
   foreach(string key in new[]{"car-step-21","comet-step-04","truck31146-step-03"}){
    var resource=Resources.Load<TextAsset>("Lego/"+key);
    Require(resource!=null,"Missing registered LEGO asset "+key);var asset=JsonUtility.FromJson<LegoAsset>(resource.text);Require(asset.motions.Length>0,"Missing correction motion");var motion=asset.motions[0];
    var root=new GameObject("Existing guide regression");var overlay=root.AddComponent<PhotoOverlay38>();Require(overlay.Open(key,motion.key,motion.part_ids),"Cannot open correction");overlay.SetImageSize(640,480);
    var b=overlay.Model.ModelBounds;var p=new PhotoPose38{schema_version=1,status="candidate",model_key=key,asset_sha256=overlay.AssetHash,width=640,height=480,center=new[]{b.center.x,b.center.y,b.center.z},diameter=b.size.magnitude,rotation=new[]{1f,0,0,0,1,0,0,0,1},translation=new[]{0f,0f,2f},intrinsic=new[]{600f,0,320,0,600,240,0,0,1}};
    Require(overlay.Apply(p),"Bound camera rejected");p.can_advance=true;Require(!overlay.Apply(p),"Pose wrongly permits step approval");p.can_advance=false;
    p.asset_sha256="wrong";Require(!overlay.Apply(p),"Wrong mesh identity accepted");p.asset_sha256=overlay.AssetHash;
    overlay.Model.ManualPlayback=true;overlay.Model.SetProgress(0);var pieces=overlay.Model.GetComponentsInChildren<MeshFilter>();var positions=new Vector3[pieces.Length];for(int i=0;i<pieces.Length;i++)positions[i]=pieces[i].transform.localPosition;
    overlay.Model.SetProgress(1);bool moved=false;for(int i=0;i<pieces.Length;i++)moved|=Vector3.Distance(positions[i],pieces[i].transform.localPosition)>.0001f;Require(moved,"Correction animation moves no part");
    overlay.ResetPose();overlay.Yaw=30;overlay.Pitch=20;overlay.Zoom=1.2f;overlay.CaptureFrame(.4f);
    var rt=overlay.Texture;RenderTexture.active=rt;var tex=new Texture2D(rt.width,rt.height,TextureFormat.RGBA32,false);tex.ReadPixels(new Rect(0,0,rt.width,rt.height),0,0);tex.Apply();RenderTexture.active=null;
    int visible=0,empty=0;foreach(var pixel in tex.GetPixels32()){if(pixel.a>10)visible++;else empty++;}Require(visible>100&&empty>100,"Broken transparent guide render");File.WriteAllBytes(output+"/"+key+"-existing-guide.png",tex.EncodeToPNG());UnityEngine.Object.DestroyImmediate(tex);
    var ar=root.AddComponent<ArGuideController>();Require(ar.ConfigureLego(key,motion.key,motion.part_ids),"AR guide model load failed");ar.Orbit(45,25);Require(ar.UserYaw==45&&ar.UserPitch==25,"AR orbit broken");ar.ResetView();Require(ar.UserYaw==0&&ar.UserScale==1,"AR reset broken");
    overlay.SetVisible(false);UnityEngine.Object.DestroyImmediate(root);count++;
   }
   Require(count==3,"Incomplete registered model comparison");
   // Known metric pose conversion to the existing normalized photo overlay contract.
   var center=new Vector3(.04f,-.02f,.03f);float diameter=.2f;var rot=Matrix4x4.Rotate(Quaternion.Euler(12,33,-7));var t=new Vector3(.01f,.02f,.6f);var tn=(rot.MultiplyVector(center)+t)/diameter;
   var pose=new PhotoPose38{schema_version=1,width=640,height=480,center=new[]{center.x,center.y,center.z},diameter=diameter,rotation=new float[9],translation=new[]{tn.x,tn.y,tn.z},intrinsic=new[]{600f,0,320,0,610,240,0,0,1}};
   for(int y=0;y<3;y++)for(int x=0;x<3;x++)pose.rotation[y*3+x]=rot[y,x];Require(PhotoOverlay38.Valid(pose),"Metric pose conversion invalid");
   foreach(var point in new[]{Vector3.zero,center,new Vector3(.08f,.02f,.05f)}){var camera=rot.MultiplyPoint3x4(point)+t;var expected=new Vector2(600*camera.x/camera.z+320,610*camera.y/camera.z+240);var clip=PhotoOverlay38.Projection(pose)*PhotoOverlay38.View(pose)*new Vector4(point.x,point.y,point.z,1);var pixel=new Vector2((clip.x/clip.w+1)*320,(1-clip.y/clip.w)*240);maxError=Mathf.Max(maxError,Vector2.Distance(expected,pixel));}
   Require(maxError<.001f,"Metric to normalized pose projection mismatch");
   File.WriteAllText(output+"/result.json","{\"registered_lego_models\":"+count+",\"transparent_3d_render\":true,\"manual_photo_rotation_zoom\":true,\"ar_model_rotation_reset\":true,\"wrong_asset_and_approval_rejected\":true,\"metric_pose_projection_error_pixels\":"+maxError.ToString(System.Globalization.CultureInfo.InvariantCulture)+",\"physical_ar_verified\":false,\"app_runtime_changed\":false}");Debug.Log("RESOURCE_COMPARISON42_OK");
  }
 }
}
