using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
namespace Yaneodo.Editor {
 [Serializable] public class CarStep32 {public int index,manual_page;public string title,instruction;public string[] part_ids;public Vector3[] offsets;}
 [Serializable] public class CarGuide32 {public string product,title,model_key;public CarStep32[] steps;}
 public static class GuideRender32 {
  static Camera camera;static RenderTexture rt;static Texture2D readback;static GameObject floor;static bool refineOnly;
  static string root=>Path.GetFullPath("..");
  static void Setup(int w,int h){
   EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);AssetDatabase.Refresh();LegoCorrectionModel.StudioMaterials=true;LegoCorrectionModel.ShowMotionCues=true;
   QualitySettings.antiAliasing=4;rt=new RenderTexture(w,h,24){antiAliasing=4};rt.Create();readback=new Texture2D(w,h,TextureFormat.RGB24,false);
   camera=new GameObject("Authored studio camera",typeof(Camera)).GetComponent<Camera>();camera.targetTexture=rt;camera.orthographic=true;camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=new Color(.945f,.953f,.96f);camera.nearClipPlane=.001f;camera.farClipPlane=5;
  }
  static void Save(string path){Directory.CreateDirectory(Path.GetDirectoryName(path));camera.Render();var old=RenderTexture.active;RenderTexture.active=rt;readback.ReadPixels(new Rect(0,0,rt.width,rt.height),0,0);readback.Apply();RenderTexture.active=old;File.WriteAllBytes(path,readback.EncodeToPNG());}
  static void Frame(Bounds b,float yaw=-30,float pitch=27,float extra=1.22f){camera.transform.position=b.center+Quaternion.Euler(pitch,yaw,0)*Vector3.back;camera.transform.LookAt(b.center);float radius=0;for(int i=0;i<8;i++){var p=new Vector3((i&1)==0?b.min.x:b.max.x,(i&2)==0?b.min.y:b.max.y,(i&4)==0?b.min.z:b.max.z)-b.center;radius=Mathf.Max(radius,Mathf.Abs(Vector3.Dot(p,camera.transform.up)),Mathf.Abs(Vector3.Dot(p,camera.transform.right))/camera.aspect);}camera.orthographicSize=Mathf.Max(.012f,radius*extra);}
  static LegoCorrectionModel Load(string key){var go=new GameObject(key);var m=go.AddComponent<LegoCorrectionModel>();if(!m.LoadPreview(key))throw new Exception("Missing geometry "+key);m.ManualPlayback=true;return m;}
  static void Ground(Bounds b){floor=GameObject.CreatePrimitive(PrimitiveType.Plane);floor.name="Studio contact stage (illustration)";floor.transform.position=new Vector3(b.center.x,b.min.y-.0002f,b.center.z);floor.transform.localScale=new Vector3(.04f,1,.04f);floor.GetComponent<Renderer>().sharedMaterial=new Material(Resources.Load<Shader>("GuideGround32"));}
  static void Cleanup(){UnityEngine.Object.DestroyImmediate(camera.gameObject);UnityEngine.Object.DestroyImmediate(readback);rt.Release();UnityEngine.Object.DestroyImmediate(rt);if(floor!=null)UnityEngine.Object.DestroyImmediate(floor);}
  public static void Preview(){
   Setup(1280,960);var m=Load("car-31040");Ground(m.ModelBounds);Frame(m.ModelBounds,-32,23,1.3f);Save(root+"/docs/previews/guide32/car-studio.png");UnityEngine.Object.DestroyImmediate(m.gameObject);Cleanup();
   Setup(960,960);m=Load("comet-step-05");Frame(m.ModelBounds,25,-15,1.25f);Save(root+"/docs/previews/guide32/comet-studio.png");UnityEngine.Object.DestroyImmediate(m.gameObject);Cleanup();
   Debug.Log("GUIDE32_PREVIEW_OK");
  }
  public static void Render(){RenderCar();RenderComet();AssetDatabase.Refresh();Debug.Log("GUIDE32_RENDER_OK");}
  public static void Refine(){refineOnly=true;RenderCar();Debug.Log("GUIDE32_SUBASSEMBLIES_OK");}
  static void RenderCar(){
   Setup(1280,900);var guide=JsonUtility.FromJson<CarGuide32>(Resources.Load<TextAsset>("Guide32/car-guide").text);var m=Load(guide.model_key);Ground(m.ModelBounds);var bounds=m.ModelBounds;
   var renderers=m.GetComponentsInChildren<MeshRenderer>().Where(x=>x.transform.parent==m.transform).ToDictionary(x=>x.name);var colors=renderers.ToDictionary(x=>x.Key,x=>x.Value.sharedMaterial.color);
   string dir=root+"/tmp/guide32/car";int frame=0;Action save=()=>{int step=(frame-96)/108+1;if(!refineOnly||(frame>=96&&frame<2364&&new[]{7,14,18,21}.Contains(step)))Save(Path.Combine(dir,frame.ToString("D5")+".png"));frame++;};
   // Four seconds of an assembled product, followed by every official step.
   for(int f=0;f<96;f++){Frame(bounds,-40+f*.17f,23,1.35f);save();}
   var visible=new HashSet<string>();
   foreach(var step in guide.steps){
    var added=new HashSet<string>(step.part_ids);
    foreach(var r in renderers){r.Value.gameObject.SetActive(visible.Contains(r.Key)||added.Contains(r.Key));r.Value.transform.localPosition=Vector3.zero;r.Value.sharedMaterial.color=colors[r.Key];}
    floor.SetActive(step.index>3);
    for(int f=0;f<108;f++){
     bool subassembly=new[]{7,14,18,21}.Contains(step.index);float u=f/107f;
     float phase=Mathf.Clamp01((u-(subassembly ? .42f : .2f))/(subassembly ? .38f : .53f));float t=Mathf.SmoothStep(0,1,phase);
     for(int j=0;j<step.part_ids.Length;j++){var r=renderers[step.part_ids[j]];var sub=Vector3.zero;
      if(step.index==7&&j>0)sub=new Vector3(0,0,-.014f);
      if(step.index==14&&j>1)sub=new Vector3(0,0,-.014f);
      if(step.index==18&&j>0)sub=new Vector3(0,0,.014f);
      if(step.index==21&&j%2==0)sub=new Vector3(j<4 ? .014f : -.014f,0,0);
      r.transform.localPosition=step.offsets[j]*(1-t)+sub*(1-Mathf.SmoothStep(0,1,Mathf.Clamp01((u-.08f)/.25f)));r.sharedMaterial.color=Color.Lerp(Color.Lerp(colors[r.name],new Color(.1f,.8f,.6f),.16f),colors[r.name],t);}
     float yaw=step.index>=18?145:step.index>=11?-34:-28;
     float pitch=step.index<=3?-28:step.index>=11?24:36;
     // Additional space for airborne parts; end poses remain visible for inspection.
     Frame(bounds,yaw,pitch,1.55f);save();
    }
    visible.UnionWith(added);Debug.Log("GUIDE32_CAR_STEP "+step.index+" parts="+visible.Count);
   }
   if(visible.Count!=65)throw new Exception("Incomplete car assembly");
   // Authored missing-wheel example, not AI inference.
   foreach(var r in renderers.Values){r.gameObject.SetActive(true);r.transform.localPosition=Vector3.zero;r.sharedMaterial.color=colors[r.name];}
   for(int f=0;f<72;f++){renderers["root/76"].gameObject.SetActive(false);renderers["root/77"].gameObject.SetActive(false);Frame(bounds,-35,23,1.3f);save();}
   UnityEngine.Object.DestroyImmediate(m.gameObject);
   var go=new GameObject("Authored wheel repair");m=go.AddComponent<LegoCorrectionModel>();if(!m.LoadCorrection("car-31040","repair",new[]{"root/76","root/77"}))throw new Exception("Wheel binding");m.ManualPlayback=true;
   for(int f=0;f<168;f++){m.SetProgress(Mathf.SmoothStep(0,1,Mathf.Clamp01((f/167f-.18f)/.62f)));Frame(bounds,-38,24,1.65f);save();}
   // Virtual desk presentation: explicitly labelled in the final composite.
   UnityEngine.Object.DestroyImmediate(m.gameObject);go=new GameObject("Virtual marker-relative repair");m=go.AddComponent<LegoCorrectionModel>();m.LoadCorrection("car-31040","repair",new[]{"root/76","root/77"});m.ManualPlayback=true;
   var marker=GameObject.CreatePrimitive(PrimitiveType.Quad);marker.name="Virtual 15cm marker - NOT a device capture";marker.transform.position=new Vector3(-.18f,bounds.min.y,0);marker.transform.rotation=Quaternion.Euler(90,0,0);marker.transform.localScale=new Vector3(.15f,.15f,1);marker.GetComponent<Renderer>().sharedMaterial=new Material(Resources.Load<Shader>("GuideTexture32")){mainTexture=Resources.Load<Texture2D>("marker-v1")};
   var desk=bounds;desk.Encapsulate(new Vector3(-.255f,bounds.min.y,-.075f));desk.Encapsulate(new Vector3(-.105f,bounds.min.y,.075f));
   for(int f=0;f<192;f++){m.SetProgress(Mathf.SmoothStep(0,1,Mathf.Clamp01((f/191f-.2f)/.6f)));Frame(desk,-15+Mathf.Sin(f/191f*Mathf.PI*2)*7,55,1.25f);save();}
   UnityEngine.Object.DestroyImmediate(marker);UnityEngine.Object.DestroyImmediate(m.gameObject);m=Load("car-31040");
   for(int f=0;f<120;f++){Frame(bounds,-35+f*.55f,24,1.35f);save();}
   File.WriteAllText(root+"/assets/guides/car32/render.json","{\"fps\":24,\"width\":1280,\"height\":900,\"frames\":"+frame+",\"intro_frames\":96,\"step_frames\":108,\"steps\":21,\"missing_frames\":72,\"repair_frames\":168,\"ar_preview_frames\":192,\"outro_frames\":120}");
   UnityEngine.Object.DestroyImmediate(m.gameObject);Cleanup();
  }
  static void RenderComet(){
   Setup(960,960);
   for(int step=1;step<=6;step++){
    string key="comet-step-"+step.ToString("D2");var asset=JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/"+key).text);var motion=asset.motions.Single(x=>x.key=="repair");var m=Load(key);var b=m.ModelBounds;
    Frame(b,18,-12,1.25f);Save(root+"/unity/Assets/Yaneodo/Resources/Guide32/step-"+step.ToString("D2")+"-normal.png");UnityEngine.Object.DestroyImmediate(m.gameObject);
    var go=new GameObject("Comet correction");m=go.AddComponent<LegoCorrectionModel>();if(!m.LoadCorrection(key,"repair",motion.part_ids))throw new Exception("Comet repair");m.ManualPlayback=true;
    var mb=b;foreach(var p in asset.parts.Where(x=>motion.part_ids.Contains(x.id))){for(int i=0;i<p.vertices.Length;i+=3)mb.Encapsulate(new Vector3(p.vertices[i],p.vertices[i+1],p.vertices[i+2])+motion.start_offset);}
    for(int f=0;f<144;f++){m.SetProgress(Mathf.SmoothStep(0,1,Mathf.Clamp01((f/143f-.2f)/.6f)));Frame(mb,26+Mathf.Sin(f/143f*Mathf.PI)*5,-14,1.25f);Save(root+"/tmp/guide32/comet-"+step.ToString("D2")+"/"+f.ToString("D4")+".png");}
    UnityEngine.Object.DestroyImmediate(go);Debug.Log("GUIDE32_COMET_STEP "+step);
   }Cleanup();
  }
 }
}
