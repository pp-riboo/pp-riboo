using System.Collections.Generic;
using UnityEngine;

namespace Yaneodo
{
    // Dedicated viewer mesh. AR retains its independent tracker and material.
    [RequireComponent(typeof(MeshFilter),typeof(MeshRenderer))]
    public sealed class FoldPreview : MonoBehaviour
    {
        public PaperAsset39 Asset {get;private set;}
        public string Key => Asset.model_key;
        public Bounds Bounds {get;private set;}
        public bool Playing {get;set;}
        public float Speed {get;set;}=1f;
        public float Progress {get;private set;}
        public Vector3 Pivot {get;private set;}
        public Vector3 Axis {get;private set;}
        public float Angle {get;private set;}
        Vector3 tip;
        public Vector3 MovingTip(float progress){
            return Pivot+Quaternion.AngleAxis(Angle*progress,Axis)*(tip-Pivot);
        }
        const float Duration=3.8f;
        float elapsed;
        Mesh mesh;
        Material stock;
        struct Corner {
            public Vector3 position,normal,stackAxis;
            public float rank;
            public bool moving,ink;
        }
        Corner[] corners;
        Vector3[] vertices,normals;
        List<Vector3> folds;
        float separation;

        public bool Load(string key){
            var data=Resources.Load<TextAsset>("Fold93/"+key) ?? Resources.Load<TextAsset>("Origami39/"+key);
            if(data==null)return false;
            var paper=JsonUtility.FromJson<PaperAsset39>(data.text);
            if(paper==null||paper.model_key!=key||paper.units!="metres"||paper.schema_version!=1)return false;
            if(mesh==null){
                mesh=new Mesh{name="Folded paper"};
                mesh.MarkDynamic();
                GetComponent<MeshFilter>().sharedMesh=mesh;
                stock=new Material(Resources.Load<Shader>("FoldPreview"));
                GetComponent<MeshRenderer>().sharedMaterial=stock;
            }
            Asset=paper;
            stock.color=new Color(paper.color[0],paper.color[1],paper.color[2]);
            Pivot=Point(paper.axis_from,0);
            Axis=(Point(paper.axis_to,0)-Pivot).normalized;
            Angle=paper.angle;
            var points=new List<Corner>();
            var edges=new List<Vector3>();
            folds=new List<Vector3>();
            var bounds=new Bounds();
            float widest=0,reach=0;
            separation=paper.faces.Length*.5f;
            for(int f=0;f<paper.faces.Length;f++){
                var face=paper.faces[f];
                int size=face.vertices.Length/3;
                var a=Point(face.vertices,0);
                for(int i=1;i<size-1;i++){
                    var b=Point(face.vertices,3*i);
                    var c=Point(face.vertices,3*i+3);
                    var normal=Vector3.Cross(b-a,c-a);
                    if(normal.sqrMagnitude<1e-18f)continue;
                    normal/=normal.magnitude;
                    // Handle the first wing, already perpendicular to the original sheet.
                    var stack=Mathf.Abs(normal.x)>.9f?Vector3.right:Vector3.forward;
                    for(int j=0;j<3;j++){
                        var p=j==0?a:j==1?b:c;
                        if(points.Count==0)bounds=new Bounds(p,Vector3.zero);else bounds.Encapsulate(p);
                        points.Add(new Corner{position=p,normal=normal,stackAxis=stack,
                            moving=face.moving,ink=face.ink,rank=separation-f-.5f});
                        // Mask internal diagonals of this convex polygon's triangle fan.
                        edges.Add(new Vector3(j==0?1:0,i<size-2||j==1?1:0,i>1||j==2?1:0));
                        var delta=p-Pivot;
                        float side=Vector3.Cross(Axis,delta).z;
                        float span=Vector3.Cross(Axis,delta).sqrMagnitude;
                        if(face.moving&&span>reach){reach=span;tip=p;}
                        if(face.moving&&Mathf.Abs(side)>Mathf.Abs(widest))widest=side;
                        folds.Add(new Vector3(Vector3.Cross(Axis,delta).magnitude,Vector3.Dot(Axis,delta),0));
                    }
                }
            }
            if(points.Count==0)return false;
            // A flat 180-degree fold has two possible paths. Swing towards the viewer.
            if(Mathf.Abs(Angle)==180&&widest!=0)Angle=-Mathf.Sign(widest)*180f;
            Bounds=bounds;
            corners=points.ToArray();
            vertices=new Vector3[corners.Length];
            normals=new Vector3[corners.Length];
            var triangles=new int[corners.Length];
            for(int i=0;i<triangles.Length;i++)triangles[i]=i;
            mesh.Clear();
            mesh.vertices=vertices;
            mesh.SetUVs(0,edges);
            mesh.triangles=triangles;
            Replay();
            return true;
        }
        static Vector3 Point(float[] v,int i)=>new Vector3(v[i],v[i+1],v[i+2]);
        public void Replay(){
            hold95=0;elapsed=-.45f;
            Playing=true;
            SetProgress(0);
        }
        public void Pause(){Playing=false;}
        public void Resume(){
            if(Progress>=.999f){Replay();return;}
            elapsed=Duration*Mathf.Acos(1-2*Progress)/Mathf.PI;
            Playing=true;
        }
        float hold95;
        public void Hold95(float time){hold95=time+.08f;elapsed=0;}
        void Update(){
            if(hold95>0){hold95-=Mathf.Min(.06f,Time.unscaledDeltaTime);return;}
            if(!Playing)return;
            elapsed+=Mathf.Min(.08f,Time.unscaledDeltaTime)*Speed;
            if(elapsed<0)return;
            SetProgress(.5f-.5f*Mathf.Cos(Mathf.PI*Mathf.Clamp01(elapsed/Duration)));
            if(elapsed>=Duration)Playing=false;
        }
        public void SetProgress(float t){
            Progress=Mathf.Clamp01(t);
            stock.SetFloat("_Settled",Mathf.SmoothStep(0,1,Mathf.InverseLerp(.94f,1f,Progress)));
            var rotation=Quaternion.AngleAxis(Angle*Progress,Axis);
            for(int i=0;i<corners.Length;i++){
                var p=corners[i];
                vertices[i]=p.ink && Progress<.999f?Vector3.zero:p.moving?Pivot+rotation*(p.position-Pivot):p.position;
                normals[i]=p.moving?rotation*p.normal:p.normal;
            }
            mesh.vertices=vertices;
            mesh.normals=normals;
            mesh.RecalculateBounds();
            cachedView=Vector3.zero;
            UpdateDepth(lastView);
        }
        Vector3 cachedView,lastView=Vector3.forward;
        public void UpdateDepth(Vector3 view){
            if(corners==null||cachedView==view)return;
            cachedView=lastView=view;
            var rotation=Quaternion.AngleAxis(Angle*Progress,Axis);
            for(int i=0;i<corners.Length;i++){
                var p=corners[i];
                var stack=p.moving?rotation*p.stackAxis:p.stackAxis;
                float order=p.rank*Mathf.Sign(Vector3.Dot(view,stack));
                if(p.moving&&Progress>.5f&&Mathf.Abs(Angle)>150)
                    order+=(2*separation+1)*Mathf.Sign(view.z);
                var uv=folds[i];
                uv.z=order; if(p.ink)uv.x=-1f;
                folds[i]=uv;
            }
            mesh.SetUVs(1,folds);
        }
        void OnDestroy(){
            if(mesh!=null)Destroy(mesh);
            if(stock!=null)Destroy(stock);
        }
    }
}
