using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using UnityEngine;

namespace Yaneodo {
    [Serializable] public sealed class Basics87 {public Base87[] items;}
    [Serializable] public sealed class Base87 {public string id,title,color,keywords;public Motion87[] steps;public int[] legacy;}
    [Serializable] public sealed class Motion87 {public string title,tip,body,description,join;public int pitch,yaw;public float[] tones;public bool cut;}
    [RequireComponent(typeof(MeshFilter),typeof(MeshRenderer))]
    public sealed class PaperHinges87:MonoBehaviour {
        public const string Location="Fold87/";
        const int Frames=65;
        const float Length=4.15f;
        Vector3[] data,vertices;
        Vector3[] normals;
        int tip,best;
        Mesh model;
        Material stock;
        float elapsed;
        public float Rotation,Elevation;
        public float Speed=1;
        public bool Running{get;private set;}
        public float Progress{get;private set;}
        public Bounds Envelope{get;private set;}
        public float TurnRadius{get;private set;}
        public Vector3 End=>data[best*vertices.Length+tip];
        public Vector3 Tip=>vertices[tip];
        public float EndProgress=>best/(Frames-1f);
        static Vector3 Point(BinaryReader reader){
            var v=new Vector3(reader.ReadSingle(),reader.ReadSingle(),reader.ReadSingle());
            if(!(v.sqrMagnitude<.1f))throw new InvalidDataException();
            return v;
        }
        public void Load(Motion87 step,Color color){
            var raw=PhoneModel86.ReadAsset(Location+step.body);
            Rotation=step.yaw;Elevation=step.pitch;
            var edge=new List<Vector3>();
            var sequence=new List<Vector3[]>();
            var labels=new List<Vector3>();
            var bounds=new Bounds();
            int first=-1;
            using(var packed=new MemoryStream(raw,false))
            using(var stream=new GZipStream(packed,CompressionMode.Decompress))
            using(var reader=new BinaryReader(stream)){
                if(reader.ReadInt32()!=0x41373846)throw new InvalidDataException();
                int panels=reader.ReadInt32();
                if(panels<1||panels>64||reader.ReadInt32()!=Frames)throw new InvalidDataException();
                for(int j=0;j<panels;j++){
                    int count=reader.ReadInt32();
                    if(count<3||count>8)throw new InvalidDataException();
                    var points=new Vector3[count][];
                    for(int i=0;i<count;i++)points[i]=new Vector3[Frames];
                    float delta=0f;
                    for(int t=0;t<Frames;t++)for(int i=0;i<count;i++){
                        var p=points[i][t]=Point(reader);
                        if(first<0){bounds=new Bounds(p,Vector3.zero);first=0;}else bounds.Encapsulate(p);
                        delta=Mathf.Max(delta,(p-points[i][0]).sqrMagnitude);
                    }
                    for(int k=1;k<count-1;k++)for(int i=0;i<3;i++){
                        int v=i==0?0:i==1?k:k+1;
                        // Triangulation is only for drawing. Hide interior fan diagonals.
                        edge.Add(new Vector3(i==0?1:0,k<count-2||i==1?1:0,k>1||i==2?1:0));
                        labels.Add(new Vector3(delta>.000001f?1:0,j-panels*.5f,step.tones!=null&&j<step.tones.Length?step.tones[j]:0));
                        sequence.Add(points[v]);
                    }
                }
                if(stream.ReadByte()!=-1)throw new InvalidDataException();
            }
            Envelope=bounds;
            var n=sequence.Count;
            var indices=new int[n];
            data=new Vector3[n*Frames];vertices=new Vector3[n];normals=new Vector3[n];
            float max=-1;
            for(int i=0;i<n;i++){
                indices[i]=i;
                for(int t=0;t<Frames;t++){
                    var p=data[t*n+i]=sequence[i][t];
                    float travel=(p-sequence[i][0]).sqrMagnitude;
                    if(travel>max){max=travel;tip=i;best=t;}
                }
            }
            if(max<=0)throw new InvalidDataException();
            // Include the full swept volume of authored folds at any orbit angle.
            TurnRadius=0;
            {
                var center=Envelope.center;
                foreach(var v in data)TurnRadius=Mathf.Max(TurnRadius,(v-center).sqrMagnitude);
                TurnRadius=Mathf.Sqrt(TurnRadius);
            }
            if(model==null){
                model=new Mesh{name="Square fold tutorial"};model.MarkDynamic();
                GetComponent<MeshFilter>().sharedMesh=model;
                stock=new Material(Resources.Load<Shader>("Fold87/Sheet87"));
                GetComponent<MeshRenderer>().sharedMaterial=stock;
            }
            stock.color=color;
            model.Clear();model.vertices=vertices;
            model.SetUVs(0,edge);model.SetUVs(1,labels);model.triangles=indices;
            Restart();
        }
        public void Restart(){hold95=0;elapsed=-.32f;UpdatePose(0);Running=true;}
        public void Scrub(float value){
            UpdatePose(value);Running=false;
            elapsed=Length*Mathf.Acos(1-2*Progress)/Mathf.PI;
        }
        public void Toggle(){
            if(Running)Running=false;
            else if(Progress>.998f)Restart();
            else Running=true;
        }
        float hold95;
        public void Hold95(float time){hold95=time+.08f;elapsed=0;}
        void Update(){
            if(hold95>0){hold95-=Mathf.Min(.06f,Time.unscaledDeltaTime);return;}
            if(!Running||data==null)return;
            elapsed+=Mathf.Min(.08f,Time.unscaledDeltaTime)*Speed;
            if(elapsed<0)return;
            UpdatePose(.5f-.5f*Mathf.Cos(Mathf.PI*Mathf.Clamp01(elapsed/Length)));
            if(elapsed>=Length)Running=false;
        }
        public void UpdatePose(float u){
            Progress=Mathf.Clamp01(u);
            float q=Progress*(Frames-1);
            int a=Math.Min((int)q,Frames-2),n=vertices.Length;
            float f=q-a;
            for(int i=0;i<n;i++)vertices[i]=Vector3.LerpUnclamped(data[a*n+i],data[(a+1)*n+i],f);
            for(int i=0;i<n;i+=3){
                var normal=Vector3.Cross(vertices[i+1]-vertices[i],vertices[i+2]-vertices[i]);
                if(normal.sqrMagnitude>1e-16f)normal/=normal.magnitude;
                normals[i]=normals[i+1]=normals[i+2]=normal;
            }
            model.vertices=vertices;model.normals=normals;model.bounds=Envelope;
        }
        public void Viewpoint(Vector3 forward){
            if(stock!=null)stock.SetFloat("_Facing",forward.z<0?-1:1);
        }
        void OnDestroy(){if(model!=null)Destroy(model);if(stock!=null)Destroy(stock);}
    }
    public sealed partial class ModelViewer {
        public PaperHinges87 Lesson87 {get;private set;}
        public bool LessonVisible87=>Lesson87!=null&&Lesson87.gameObject.activeSelf;
        public Vector3 Pin87(Vector3 v)=>viewCamera.WorldToViewportPoint(Lesson87.transform.TransformPoint(v));
        public void OpenLesson87(Motion87 step,string color,float rate){
            if(Paper!=null)Paper.gameObject.SetActive(false);
            if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);Lego=null;}
            Model.gameObject.SetActive(false);viewCamera.orthographic=false;
            if(Lesson87==null){
                var go=new GameObject("Paper tutorial");
                go.transform.SetParent(transform,false);
                go.transform.localPosition=new Vector3(8,0,0);
                Lesson87=go.AddComponent<PaperHinges87>();
            }
            Lesson87.gameObject.SetActive(true);
            if(!ColorUtility.TryParseHtmlString("#"+color,out Color tone))tone=new Color(.2f,.44f,.84f);
            Lesson87.Load(step,tone);Lesson87.Speed=rate;FitLesson87();
        }
        public void FitLesson87(){
            ResetLens();yaw=Lesson87.Rotation;pitch=Lesson87.Elevation;
            distance=FitSphere(Lesson87.TurnRadius);
            MoveCamera();
        }
        public void HideLesson87(){if(Lesson87!=null)Lesson87.gameObject.SetActive(false);}
    }
}
