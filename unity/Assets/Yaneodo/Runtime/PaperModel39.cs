using System;using System.Collections.Generic;using UnityEngine;
namespace Yaneodo {
 [Serializable] public class PaperFace39 {public float[] vertices;public bool moving,ink;}
 [Serializable] public class PaperAsset39 {public int schema_version;public string model_key,units;public float[] axis_from,axis_to,color;public float angle;public PaperFace39[] faces;}
 [Serializable] public class PaperStep39 {public string id,title,instruction,model_key,normal;public int index;}
 [Serializable] public class PaperGuide39 {public string id,title;public PaperStep39[] steps;}
 public sealed class PaperModel39:MonoBehaviour {
  public Bounds Bounds {get;private set;}public bool Playing=true;public float Progress=1;public string Key{get;private set;}
  public float AngleScale=1,CreaseShift;public bool Reverse;public PaperAsset39 Asset{get;private set;}
  readonly List<Mesh> meshes=new List<Mesh>();readonly List<LineRenderer> borders=new List<LineRenderer>();float started;readonly List<Vector3[]> frames=new List<Vector3[]>();
  public bool Load(string key){var text=Resources.Load<TextAsset>("Origami39/"+key);if(text==null)return false;var a=JsonUtility.FromJson<PaperAsset39>(text.text);if(a==null||a.units!="metres"||a.schema_version!=1||a.model_key!=key)return false;Clear();AngleScale=1;Reverse=false;CreaseShift=0;Asset=a;Key=key;bool first=true;
   foreach(var f in a.faces){var go=new GameObject("Paper face",typeof(MeshFilter),typeof(MeshRenderer));go.transform.SetParent(transform,false);var mesh=new Mesh();var v=new Vector3[f.vertices.Length/3];for(int i=0;i<v.Length;i++){v[i]=new Vector3(f.vertices[i*3],f.vertices[i*3+1],f.vertices[i*3+2]);if(first){Bounds=new Bounds(v[i],Vector3.zero);first=false;}else{var b=Bounds;b.Encapsulate(v[i]);Bounds=b;}}var triangles=new List<int>();for(int i=1;i<v.Length-1;i++){triangles.Add(0);triangles.Add(i);triangles.Add(i+1);}mesh.vertices=v;mesh.triangles=triangles.ToArray();mesh.RecalculateNormals();go.GetComponent<MeshFilter>().sharedMesh=mesh;var material=new Material(Resources.Load<Shader>("GuidePaper39"));material.color=new Color(a.color[0],a.color[1],a.color[2]);go.GetComponent<MeshRenderer>().sharedMaterial=material;mesh.MarkDynamic();meshes.Add(mesh);frames.Add(v);
    var edge=new GameObject("Paper edge",typeof(LineRenderer));edge.transform.SetParent(transform,false);var line=edge.GetComponent<LineRenderer>();line.useWorldSpace=false;line.loop=true;line.positionCount=v.Length;line.startWidth=line.endWidth=.0004f;line.sharedMaterial=new Material(Resources.Load<Shader>("YaneodoUnlit")){color=new Color(.25f,.25f,.23f)};borders.Add(line);
   }Replay();SetProgress(1);return true;}
  public void Replay(){Playing=true;started=Time.unscaledTime;}
  void Update(){if(Playing)SetProgress(Mathf.SmoothStep(0,1,Mathf.Clamp01((Mathf.Repeat(Time.unscaledTime-started,5)-.5f)/3.5f)));}
  public void SetProgress(float t){if(Asset==null)return;Progress=Mathf.Clamp01(t);var from=new Vector3(Asset.axis_from[0]+CreaseShift,Asset.axis_from[1],Asset.axis_from[2]);var axis=new Vector3(Asset.axis_to[0],Asset.axis_to[1],Asset.axis_to[2])-new Vector3(Asset.axis_from[0],Asset.axis_from[1],Asset.axis_from[2]);var q=Quaternion.AngleAxis(Asset.angle*Progress*AngleScale*(Reverse?-1:1),axis);
   for(int f=0;f<Asset.faces.Length;f++){var face=Asset.faces[f];var v=frames[f];for(int i=0;i<v.Length;i++){var p=new Vector3(face.vertices[i*3],face.vertices[i*3+1],face.vertices[i*3+2]);v[i]=(face.moving?from+q*(p-from):p)+new Vector3(0,0,f*.00010f);}meshes[f].vertices=v;meshes[f].RecalculateNormals();meshes[f].RecalculateBounds();borders[f].SetPositions(v);}
  }
  void Clear(){foreach(var r in GetComponentsInChildren<Renderer>(true))Destroy(r.sharedMaterial);foreach(Transform t in transform){t.gameObject.SetActive(false);Destroy(t.gameObject);}foreach(var m in meshes)Destroy(m);meshes.Clear();borders.Clear();frames.Clear();}
  void OnDestroy(){foreach(var r in GetComponentsInChildren<Renderer>())Destroy(r.sharedMaterial);foreach(var m in meshes)Destroy(m);}
 }
}
