using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.Rendering;

namespace Yaneodo
{
    [Serializable] public sealed class LegoPartAsset { public string id, part_file, material_kind; public float[] vertices, base_color; public int[] triangles; }
    [Serializable] public sealed class LegoMotionAsset { public string key; public string[] part_ids; public Vector3 start_offset; }
    [Serializable] public sealed class LegoAsset
    { public int schema_version; public string model_key, units; public bool instruction_mapping_reviewed; public LegoPartAsset[] parts; public LegoMotionAsset[] motions; }

    // Reviewed offline assets only. Rendering never approves a photograph.
    public sealed class LegoCorrectionModel : MonoBehaviour
    {
        readonly Dictionary<string, Transform> parts = new Dictionary<string, Transform>();
        readonly Dictionary<string, Color> colors = new Dictionary<string, Color>();
        readonly List<GameObject> cues = new List<GameObject>();
        // Legacy batch training renderers retain their original appearance.
        static bool? studioMaterials;
        // Query Unity only while loading, never from a MonoBehaviour initializer.
        public static bool StudioMaterials { get => studioMaterials ?? Application.isPlaying; set => studioMaterials=value; }
        public static bool ShowMotionCues = true;
        LegoMotionAsset motion; float start;
        public bool ManualPlayback;
        public Bounds ModelBounds { get; private set; }
        public Bounds PresentationBounds { get; private set; }
        public bool LoadCorrection(string key, string motionKey, string[] ids)
        { return Load(key,motionKey,ids,true); }
        public bool LoadPreview(string key) { return Load(key,null,null,false); }
        bool Load(string key, string motionKey, string[] ids, bool correction)
        {
            if(parts.Count>0) return false;
            if (key == null || !Regex.IsMatch(key,@"^[a-zA-Z0-9_-]{1,80}$")) return false;
            var text=Resources.Load<TextAsset>("Lego/"+key); if (text==null) return false;
            LegoAsset asset;
            try { asset=JsonUtility.FromJson<LegoAsset>(text.text); } catch (ArgumentException) { return false; }
            if (asset==null || asset.schema_version!=1 || asset.units!="metres" || asset.model_key!=key || asset.parts==null || asset.parts.Length==0) return false;
            if(correction && (!asset.instruction_mapping_reviewed || asset.motions==null || ids==null || ids.Length==0)) return false;
            var known=new HashSet<string>();
            foreach (var p in asset.parts)
            {
                if (p==null || string.IsNullOrEmpty(p.id) || !known.Add(p.id) || p.vertices==null || p.vertices.Length==0 || p.vertices.Length%3!=0 || p.triangles==null || p.triangles.Length==0 || p.triangles.Length%3!=0) return false;
                foreach (float f in p.vertices) if (float.IsNaN(f)||float.IsInfinity(f)) return false;
                foreach (int i in p.triangles) if(i<0||i>=p.vertices.Length/3) return false;
            }
            foreach(var m in correction ? asset.motions : new LegoMotionAsset[0]) if(m!=null && m.key==motionKey)
            {
                if(motion!=null || m.part_ids==null || !new HashSet<string>(ids).SetEquals(m.part_ids)) return false;
                foreach(var id in m.part_ids) if(!known.Contains(id)) return false;
                float length=m.start_offset.magnitude;
                if(float.IsNaN(length)||float.IsInfinity(length)||length>1) return false;
                motion=m;
            }
            if(correction && motion==null) return false;
            return Build(asset,correction);
        }

        public Bounds TargetBounds {get;private set;}
        public Vector3 GoalCenter {get;private set;}
        public Vector3 MovingCenter {get;private set;}
        public float Progress {get;private set;}
        bool placement;
        int poseError;
        Vector3 errorPivot, errorOffset;
        Quaternion errorRotation;
        public bool LoadPlacement(AssemblyScene scene,int target,int variant)
        {
            if(parts.Count!=0 || scene==null || target<0 || target>=scene.added.Length)return false;
            var mapped=new LegoPartAsset[scene.parts.Length];
            int[] selection=scene.Members(target);
            for(int i=0;i<mapped.Length;i++){
                var p=scene.parts[i];
                int[] t=new int[p.t.Length*2];
                for(int j=0;j<p.t.Length;j+=3)for(int k=0;k<3;k++)
                    t[2*j+k]=t[2*j+5-k]=p.t[j+k];
                mapped[i]=new LegoPartAsset{id=i.ToString(),part_file=p.name,base_color=p.color,vertices=p.v,triangles=t};
            }
            // Stage browsing uses the fully seated pieces in their real colours.
            if(variant<0)return Build(new LegoAsset{parts=mapped},false);
            placement=true;
            poseError=variant;
            if(variant>=2){
                foreach(int index in selection){
                    var c=scene.parts[index].center;
                    errorPivot+=new Vector3(c[0],c[1],c[2])/selection.Length;
                }
                errorOffset=variant==2?Vector3.right*.008f:variant==3?Vector3.left*.008f:
                    variant==4?Vector3.forward*.008f:variant==5?Vector3.back*.008f:Vector3.zero;
                errorRotation=variant==6?Quaternion.Euler(0,90,0):variant==7?Quaternion.Euler(0,180,0):
                    variant==8?Quaternion.Euler(180,0,0):Quaternion.identity;
            }
            // An exploded view, not a mechanically validated insertion trajectory.
            Vector3 offset=Quaternion.Euler(scene.pitch,scene.yaw,0)*new Vector3(0,.014f,-.012f);
            motion=new LegoMotionAsset{key="place",part_ids=Array.ConvertAll(selection,i=>i.ToString()),start_offset=offset};
            bool ok=Build(new LegoAsset{parts=mapped},true);
            var frame=parts[motion.part_ids[0]].GetComponent<MeshFilter>().sharedMesh.bounds;
            foreach(string id in motion.part_ids)frame.Encapsulate(parts[id].GetComponent<MeshFilter>().sharedMesh.bounds);
            GoalCenter=frame.center;
            // Fit the start, lifted and seated positions even when the misplaced
            // piece extends beyond the assembled model's bounds.
            var full=PresentationBounds;
            var corners=frame.extents;
            var motionFrame=frame;
            for(int k=0;k<8;k++){
                var point=frame.center+Vector3.Scale(corners,new Vector3((k&1)==0?-1:1,(k&2)==0?-1:1,(k&4)==0?-1:1));
                for(int j=0;j<=8;j++){
                    Pose(j/8f,out var r,out var p);
                    motionFrame.Encapsulate(r*point+p);
                }
            }
            full.Encapsulate(motionFrame);
            PresentationBounds=full;
            TargetBounds=motionFrame;
            ManualPlayback=true;
            SetProgress(0);
            return ok;
        }
        bool Build(LegoAsset asset,bool correction)
        {
            bool first=true;
            foreach(var p in asset.parts)
            {
                var vertices=new Vector3[p.vertices.Length/3];
                for(int i=0;i<vertices.Length;i++)
                {
                    vertices[i]=new Vector3(p.vertices[i*3],p.vertices[i*3+1],p.vertices[i*3+2]);
                    if(first) {ModelBounds=new Bounds(vertices[i],Vector3.zero); first=false;}
                    else {var b=ModelBounds;b.Encapsulate(vertices[i]);ModelBounds=b;}
                }
                var go=new GameObject(p.id,typeof(MeshFilter),typeof(MeshRenderer));go.transform.SetParent(transform,false);
                var mesh=new Mesh {name="OMR instance",indexFormat=IndexFormat.UInt32,vertices=vertices,triangles=p.triangles};
                if(StudioMaterials)LegoSurface32.Normals(mesh);else mesh.RecalculateNormals();mesh.RecalculateBounds();go.GetComponent<MeshFilter>().sharedMesh=mesh;
                var shader=(StudioMaterials?Resources.Load<Shader>(p.material_kind=="glass"?"GuideGlass32":"GuidePlastic32"):null) ?? Resources.Load<Shader>("GuideLit") ?? Resources.Load<Shader>("YaneodoUnlit") ?? Shader.Find("Unlit/Color");
                Color color=p.base_color!=null && p.base_color.Length==3 ? new Color(p.base_color[0],p.base_color[1],p.base_color[2]) : Color.gray;
                go.GetComponent<MeshRenderer>().sharedMaterial=new Material(shader) {color=color};parts.Add(p.id,go.transform);colors.Add(p.id,color);
                if(StudioMaterials){var material=go.GetComponent<Renderer>().sharedMaterial;material.SetFloat("_Gloss",p.part_file!=null&&p.part_file.Contains("92409") ? .12f : .72f);}
            }
            var frame=ModelBounds;
            if(correction)foreach(string id in motion.part_ids){var b=parts[id].GetComponent<MeshFilter>().sharedMesh.bounds;frame.Encapsulate(b.min+motion.start_offset);frame.Encapsulate(b.max+motion.start_offset);}
            PresentationBounds=frame;
            if(correction&&StudioMaterials&&ShowMotionCues)CreateCues();
            Replay();return true;
        }
        public void Replay() {start=Time.unscaledTime;}
        void Update()
        {
            if(motion==null || ManualPlayback) return;
            float cycle=Mathf.Repeat((Time.unscaledTime-start)/4f,1);
            SetProgress(Mathf.SmoothStep(0,1,Mathf.Clamp01((cycle-.15f)/.6f)));
        }
        void Pose(float t,out Quaternion rotation,out Vector3 position)
        {
            if(poseError<2){
                rotation=Quaternion.identity;
                position=motion.start_offset*(1-(placement?Mathf.SmoothStep(0,1,t):t));
                return;
            }
            float wrong=1-Mathf.SmoothStep(0,1,Mathf.InverseLerp(.27f,.72f,t));
            float lift=Mathf.SmoothStep(0,1,Mathf.Clamp01(Mathf.Min(t,1-t)/.27f));
            rotation=Quaternion.Slerp(Quaternion.identity,errorRotation,wrong);
            position=errorPivot-rotation*errorPivot+errorOffset*wrong+motion.start_offset*lift;
        }
        public void SetProgress(float t)
        {
            if(motion==null)return;
            Progress=t=Mathf.Clamp01(t);
            Pose(t,out var rotation,out var position);
            MovingCenter=rotation*GoalCenter+position;
            foreach(string id in motion.part_ids)
            {
                var part=parts[id];
                if(placement)part.GetComponent<Renderer>().enabled=true;
                part.localPosition=position;
                if(poseError>=2)part.localRotation=rotation;
                var accent=poseError>=2?Color.Lerp(new Color(.98f,.35f,.06f),new Color(.02f,.68f,.49f),Mathf.SmoothStep(0,1,Mathf.InverseLerp(.2f,.47f,t))):new Color(.02f,.68f,.49f);
                part.GetComponent<Renderer>().sharedMaterial.color=placement?
                    Color.Lerp(accent,colors[id],Mathf.SmoothStep(0,1,Mathf.InverseLerp(.85f,1,t))):StudioMaterials?
                    Color.Lerp(new Color(.04f,.65f,.49f),colors[id],Mathf.SmoothStep(0,1,(t-.85f)/.15f)):new Color(.05f,.68f,.55f);
            }
            foreach(var cue in cues)cue.SetActive(t<.96f);
        }
        public void RevealLocation(bool empty){
            if(!placement)return;
            SetProgress(empty?0:1);
            foreach(string id in motion.part_ids){
                var renderer=parts[id].GetComponent<Renderer>();
                renderer.enabled=!empty;
                if(!empty)renderer.sharedMaterial.color=new Color(.02f,.7f,.47f);
            }
            foreach(var cue in cues)cue.SetActive(empty);
        }
        void CreateCues() {
            Bounds selected=new Bounds();bool first=true;
            foreach(string id in motion.part_ids){var target=parts[id];var mesh=target.GetComponent<MeshFilter>().sharedMesh;
                var ghost=new GameObject("Target silhouette",typeof(MeshFilter),typeof(MeshRenderer));ghost.transform.SetParent(transform,false);ghost.GetComponent<MeshFilter>().sharedMesh=UnityEngine.Object.Instantiate(mesh);ghost.GetComponent<Renderer>().sharedMaterial=new Material(Resources.Load<Shader>("GuideGhost32")){color=new Color(.05f,.7f,.52f,.48f)};cues.Add(ghost);
                if(first){selected=mesh.bounds;first=false;}else selected.Encapsulate(mesh.bounds);
            }
            GoalCenter=selected.center;
            if(placement)return;
            var endpoint=selected.center;var startpoint=endpoint+motion.start_offset;
            // Dashed insertion path stays offset from the part, so it does not hide studs.
            var side=Vector3.Cross(motion.start_offset.normalized,Vector3.up);if(side.sqrMagnitude<.1f)side=Vector3.right;
            var offset=side*(Mathf.Max(selected.extents.x,selected.extents.y)+.006f);
            for(int i=0;i<7;i++){var cue=new GameObject("Insertion path",typeof(LineRenderer));cue.transform.SetParent(transform,false);var line=cue.GetComponent<LineRenderer>();line.useWorldSpace=false;line.positionCount=2;line.SetPosition(0,Vector3.Lerp(startpoint,endpoint,i/7f)+offset);line.SetPosition(1,Vector3.Lerp(startpoint,endpoint,(i+.55f)/7f)+offset);line.startWidth=line.endWidth=.00065f;line.sharedMaterial=new Material(Resources.Load<Shader>("YaneodoUnlit")){color=new Color(.04f,.55f,.43f)};cues.Add(cue);}
        }
        void OnDestroy()
        {
            foreach(var f in GetComponentsInChildren<MeshFilter>(true)) Destroy(f.sharedMesh);
            foreach(var r in GetComponentsInChildren<Renderer>(true)) Destroy(r.sharedMaterial);
        }
    }
}
