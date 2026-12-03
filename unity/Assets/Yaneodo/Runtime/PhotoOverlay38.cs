using System;using System.Security.Cryptography;using System.Text;using UnityEngine;
namespace Yaneodo {
 [Serializable] public sealed class PhotoPose38 {public int schema_version,width,height;public string model_key,asset_sha256,status,source,reason;public float[] center,rotation,translation,intrinsic;public float diameter;public bool can_advance;}
 [Serializable] public sealed class PhotoJob38 {public string id,state,model_key;public PhotoPose38 pose;}
 [Serializable] public sealed class PhotoProbe38 {public string title,model_key,image,motion;public string[] part_ids;}
 [Serializable] public sealed class PhotoProbes38 {public PhotoProbe38[] items;}
 // Static-photo registration only. Never modifies guide approval or live AR tracking.
 public sealed class PhotoOverlay38:MonoBehaviour {
  public RenderTexture Texture {get;private set;}public LegoCorrectionModel Model {get;private set;}
  public string Key {get;private set;}public string AssetHash {get;private set;}public bool HasAiCandidate {get;private set;}
  public float X,Y,Zoom=1,Yaw,Pitch,Roll;public bool Animate;
  Camera cam;PhotoPose38 pose;int width=640,height=480;
  public bool Open(string key,string motion,string[] ids){
   var go=new GameObject("Photo-space guide");go.transform.position=new Vector3(2000,0,0);var m=go.AddComponent<LegoCorrectionModel>();
   if(!m.LoadCorrection(key,motion,ids)){Destroy(go);return false;}
   if(Model!=null){Model.gameObject.SetActive(false);Destroy(Model.gameObject);}Model=m;Key=key;
   foreach(Transform t in go.GetComponentsInChildren<Transform>(true))t.gameObject.layer=30;
   if(cam==null){var cameraGo=new GameObject("Static photo overlay camera",typeof(Camera));cameraGo.transform.SetParent(transform,false);cam=cameraGo.GetComponent<Camera>();cam.clearFlags=CameraClearFlags.SolidColor;cam.backgroundColor=Color.clear;cam.cullingMask=1<<30;cam.nearClipPlane=.01f;cam.farClipPlane=100;cam.allowHDR=false;}
   using(var hash=SHA256.Create())AssetHash=BitConverter.ToString(hash.ComputeHash(Resources.Load<TextAsset>("Lego/"+key).bytes)).Replace("-","").ToLowerInvariant();
   ResetPose();SetImageSize(width,height);return true;
  }
  public void SetImageSize(int w,int h){
   width=Mathf.Max(32,w);height=Mathf.Max(32,h);if(Texture!=null){Texture.Release();Destroy(Texture);}
   float ratio=Mathf.Min(1,1024f/Mathf.Max(width,height));Texture=new RenderTexture(Mathf.RoundToInt(width*ratio),Mathf.RoundToInt(height*ratio),24,RenderTextureFormat.ARGB32){antiAliasing=4};Texture.Create();if(cam!=null)cam.targetTexture=Texture;
   ResetPose();
  }
  public void ResetPose(){
   HasAiCandidate=false;X=Y=Yaw=Pitch=Roll=0;Zoom=1;Animate=false;if(Model==null)return;
   // Include the displaced tile in the initial manual view of local truck repairs.
   // Apply() still uses the supplied calibrated pose and full asset hash unchanged.
   var b=Key!=null && Key.StartsWith("truck31146-repair-",StringComparison.Ordinal)
       ? Model.PresentationBounds : Model.ModelBounds;
   Vector3 direction=Quaternion.Euler(28,-35,0)*Vector3.back,forward=-direction,right=Vector3.Cross(forward,Vector3.up).normalized,down=Vector3.Cross(forward,right);
   pose=new PhotoPose38{schema_version=1,model_key=Key,asset_sha256=AssetHash,width=width,height=height,center=new[]{b.center.x,b.center.y,b.center.z},diameter=b.size.magnitude,rotation=new[]{right.x,right.y,right.z,down.x,down.y,down.z,forward.x,forward.y,forward.z},translation=new[]{0f,0f,1.6f},intrinsic=new[]{(float)Mathf.Max(width,height),0,width*.5f,0,(float)Mathf.Max(width,height),height*.5f,0,0,1}};
  }
  public bool Apply(PhotoPose38 value){
   if(value==null||value.status!="candidate"||value.can_advance||value.model_key!=Key||value.asset_sha256!=AssetHash||value.width!=width||value.height!=height||!Valid(value))return false;
   pose=value;HasAiCandidate=true;X=Y=Yaw=Pitch=Roll=0;Zoom=1;return true;
  }
  public static bool Valid(PhotoPose38 p){
   if(p==null||p.schema_version!=1||p.width<32||p.height<32||p.diameter<=0||float.IsInfinity(p.diameter)||float.IsNaN(p.diameter))return false;
   if(p.center==null||p.center.Length!=3||p.rotation==null||p.rotation.Length!=9||p.translation==null||p.translation.Length!=3||p.intrinsic==null||p.intrinsic.Length!=9)return false;
   foreach(var a in new[]{p.center,p.rotation,p.translation,p.intrinsic})foreach(float f in a)if(float.IsInfinity(f)||float.IsNaN(f))return false;
   if(p.intrinsic[0]<=0||p.intrinsic[4]<=0||Mathf.Abs(p.intrinsic[8]-1)>.0001f||p.translation[2]<=0)return false;
   foreach(int i in new[]{3,6,7})if(Mathf.Abs(p.intrinsic[i])>.0001f)return false;
   var r=Matrix4x4.identity;for(int y=0;y<3;y++)for(int x=0;x<3;x++)r[y,x]=p.rotation[y*3+x];var gram=r.transpose*r;
   for(int y=0;y<3;y++)for(int x=0;x<3;x++)if(Mathf.Abs(gram[y,x]-(x==y?1:0))>.01f)return false;
   return Mathf.Abs(r.determinant-1)<.01f;
  }
  public static Matrix4x4 Projection(PhotoPose38 p,float near=.01f,float far=100){
   var m=Matrix4x4.zero;m[0,0]=2*p.intrinsic[0]/p.width;m[0,1]=-2*p.intrinsic[1]/p.width;m[0,2]=1-2*p.intrinsic[2]/p.width;
   m[1,1]=2*p.intrinsic[4]/p.height;m[1,2]=2*p.intrinsic[5]/p.height-1;m[2,2]=-(far+near)/(far-near);m[2,3]=-2*far*near/(far-near);m[3,2]=-1;return m;
  }
  public static Matrix4x4 View(PhotoPose38 p){
   var r=Matrix4x4.identity;for(int y=0;y<3;y++){for(int x=0;x<3;x++)r[y,x]=p.rotation[y*3+x];r[y,3]=p.translation[y];}
   var center=new Vector3(p.center[0],p.center[1],p.center[2]);return Matrix4x4.Scale(new Vector3(1,-1,-1))*r*Matrix4x4.Scale(Vector3.one/p.diameter)*Matrix4x4.Translate(-center);
  }
  public void Replay(){Animate=true;if(Model!=null)Model.Replay();}
  public void SetVisible(bool visible){if(cam!=null)cam.enabled=visible;if(Model!=null)Model.gameObject.SetActive(visible);}
  public void CaptureFrame(float progress){RenderNow();Model.ManualPlayback=true;Model.SetProgress(progress);cam.Render();}
  void LateUpdate(){RenderNow();}
  public void RenderNow(){
   if(cam==null||Model==null||pose==null)return;
   Model.ManualPlayback=!Animate;if(!Animate)Model.SetProgress(1);
   var adjusted=new PhotoPose38{center=pose.center,diameter=pose.diameter,rotation=(float[])pose.rotation.Clone(),translation=pose.translation,intrinsic=pose.intrinsic,width=width,height=height};
   var r=Matrix4x4.identity;for(int y=0;y<3;y++)for(int x=0;x<3;x++)r[y,x]=pose.rotation[y*3+x];r=r*Matrix4x4.Rotate(Quaternion.Euler(Pitch,Yaw,Roll));for(int y=0;y<3;y++)for(int x=0;x<3;x++)adjusted.rotation[y*3+x]=r[y,x];
   var projection=Projection(adjusted);projection[0,0]*=Zoom;projection[1,1]*=Zoom;projection[0,2]-=X*2;projection[1,2]+=Y*2;
   cam.worldToCameraMatrix=View(adjusted)*Model.transform.worldToLocalMatrix;cam.projectionMatrix=projection;
  }
  void OnDestroy(){SetVisible(false);if(Model!=null)Destroy(Model.gameObject);if(Texture!=null){Texture.Release();Destroy(Texture);}if(cam!=null)Destroy(cam.gameObject);}
 }
}
