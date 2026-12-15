using UnityEngine;

namespace Yaneodo
{
    public sealed partial class ModelViewer : MonoBehaviour
    {
        public RenderTexture Texture { get; private set; }
        public FoldModel Model { get; private set; }
        public FoldPreview Paper {get;private set;}
        public bool OpenPaper(string key){if(Paper==null){var p=new GameObject("Paper guide");p.transform.SetParent(transform,false);p.transform.localPosition=new Vector3(8,0,0);Paper=p.AddComponent<FoldPreview>();}if(!Paper.Load(key))return false;if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);Lego=null;}Model.gameObject.SetActive(false);Paper.gameObject.SetActive(true);FramePaper();return true;}
        public LegoCorrectionModel Lego { get; private set; }
        public bool LegoPreview { get; private set; }
        public bool OpenLegoPreview(string key)
        {
            var go=new GameObject("OMR candidate preview");go.transform.SetParent(transform,false);go.transform.localPosition=new Vector3(1000,0,0);
            var candidate=go.AddComponent<LegoCorrectionModel>();
            if(!candidate.LoadPreview(key)) {Destroy(go);return false;}
            if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);}
            if(Paper!=null)Paper.gameObject.SetActive(false);Lego=candidate;LegoPreview=true;Model.gameObject.SetActive(false);
            yaw=15;pitch=10;distance=Mathf.Clamp(candidate.ModelBounds.size.magnitude*1.6f,.25f,1.5f);MoveCamera();return true;
        }
        public bool OpenLego(string key, string motion, string[] ids)
        {
            if(Paper!=null)Paper.gameObject.SetActive(false);
            var go=new GameObject("OMR correction"); go.transform.SetParent(transform,false);
            go.transform.localPosition=new Vector3(1000,0,0);
            var candidate=go.AddComponent<LegoCorrectionModel>();
            if(!candidate.LoadCorrection(key,motion,ids)) {Destroy(go);return false;}
            if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);}
            Lego=candidate;LegoPreview=false;Model.gameObject.SetActive(false);
            distance=Mathf.Clamp(candidate.ModelBounds.size.magnitude*1.6f,.25f,1.5f);
            MoveCamera();return true;
        }
        bool closeUp;
        public void Place(AssemblyScene scene,int target,int variant){
            if(Paper!=null)Paper.gameObject.SetActive(false);
            ReleasePlacement();
            var go=new GameObject("Step placement");
            go.transform.SetParent(transform,false);
            go.transform.localPosition=new Vector3(1000,0,0);
            Lego=go.AddComponent<LegoCorrectionModel>();
            Lego.LoadPlacement(scene,target,variant);
            Model.gameObject.SetActive(false);
            LegoPreview=false;
            if(variant<0){
                viewCamera.orthographic=true;
                distance=.85f;
                SetStudyAngle(scene.yaw,scene.pitch,1);
            }else FocusPlacement(scene,false);
        }
        public void SetStudyAngle(float horizontal,float vertical,float factor){
            yaw=horizontal;pitch=vertical;
            viewCamera.orthographicSize=Mathf.Max(.005f,Lego.ModelBounds.extents.magnitude*1.06f/factor);
            MoveCamera();
        }
        public void FocusPlacement(AssemblyScene scene,bool zoom){
            closeUp=zoom;
            yaw=scene.yaw; pitch=scene.pitch;
            var frame=zoom?Lego.TargetBounds:Lego.PresentationBounds;
            distance=Mathf.Max(.068f,frame.size.magnitude*1.18f);
            MoveCamera();
        }
        public Vector3 ProjectTip(float progress){
            return viewCamera.WorldToViewportPoint(Paper.transform.TransformPoint(Paper.MovingTip(progress)));
        }
        public Vector3 ProjectPart(Vector3 local){
            return viewCamera.WorldToViewportPoint(Lego.transform.TransformPoint(local));
        }
        public void ReleasePlacement(){
            viewCamera.orthographic=false;
            closeUp=false;
            if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);Lego=null;}
        }
        public void OpenFold() {if(Paper!=null)Paper.gameObject.SetActive(false);if(Lego!=null) {Destroy(Lego.gameObject);Lego=null;} LegoPreview=false;Model.gameObject.SetActive(true);MoveCamera();}
        Camera viewCamera;
        float yaw = 25, pitch = 40, distance = .45f;
        public void Initialize()
        {
            if (Texture != null) return;
            Texture = new RenderTexture(1024, 1024, 24) { name = "3D guide preview", antiAliasing=4 };
            var modelObject = new GameObject("Authored folding technical specimen");
            modelObject.transform.SetParent(transform, false); modelObject.transform.localPosition = new Vector3(1000, 0, 0);
            Model = modelObject.AddComponent<FoldModel>();
            var cameraObject = new GameObject("3D viewer camera", typeof(Camera));
            cameraObject.transform.SetParent(transform, false); viewCamera = cameraObject.GetComponent<Camera>();
            viewCamera.targetTexture = Texture; viewCamera.clearFlags = CameraClearFlags.SolidColor;
            viewCamera.backgroundColor = new Color(.91f, .94f, .96f); viewCamera.nearClipPlane = .01f; viewCamera.farClipPlane = 2;
            MoveCamera();
        }
        public void ShowViewer(bool visible) {
            if(viewCamera!=null)viewCamera.enabled=visible;
            if(Paper!=null)Paper.enabled=visible;
            if(Lego!=null)Lego.enabled=visible;
            if(Model!=null)Model.enabled=visible;
            if(!visible && Texture!=null && Texture.IsCreated())Texture.Release();
        }
        public void Rotate(float degrees) { yaw += degrees; MoveCamera(); }
        public void Orbit(float horizontal,float vertical){yaw+=horizontal;pitch=Mathf.Clamp(pitch+vertical,-175,175);MoveCamera();}
        public void Dolly(float ratio){float closest=LessonVisible87?Lesson87.Envelope.extents.magnitude+.02f:Paper!=null&&Paper.gameObject.activeSelf?Paper.Bounds.extents.magnitude+.025f:.04f;distance=Mathf.Clamp(distance*ratio,closest,1.5f);MoveCamera();}
        Vector3 paperCenter;
        // Fit the entire motion, not just the flat sheet at the start of a fold.
        void FramePaper(){
            yaw=Paper.Key=="paper-plane-06"||Paper.Key=="paper-plane-07"?70:0;
            pitch=10;
            var asset=Paper.Asset;
            var from=new Vector3(asset.axis_from[0],asset.axis_from[1],asset.axis_from[2]);
            var axis=new Vector3(asset.axis_to[0],asset.axis_to[1],asset.axis_to[2])-from;
            var rotation=Quaternion.Euler(pitch,yaw,0);
            var local=Quaternion.Inverse(rotation);
            var bounds=new Bounds();
            bool initial=true;
            var path=new System.Collections.Generic.List<Vector3>();
            for(int k=0;k<=12;k++){
                var fold=Quaternion.AngleAxis(Paper.Angle*k/12f,axis);
                foreach(var face in asset.faces){
                    if(!face.moving&&k>0)continue;
                    var v=face.vertices;
                    for(int i=0;i<v.Length;i+=3){
                        var p=new Vector3(v[i],v[i+1],v[i+2]);
                        var point=local*(face.moving?from+fold*(p-from):p);
                        if(initial){bounds=new Bounds(point,Vector3.zero);initial=false;}
                        else bounds.Encapsulate(point);
                        path.Add(point);
                    }
                }
            }
            paperCenter=rotation*bounds.center;
            float slope=.86f*Mathf.Tan(viewCamera.fieldOfView*Mathf.Deg2Rad*.5f);
            distance=.06f;
            foreach(var point in path){
                var v=point-bounds.center;
                distance=Mathf.Max(distance,Mathf.Max(.025f,Mathf.Max(Mathf.Abs(v.x),Mathf.Abs(v.y))/slope)-v.z);
            }
            MoveCamera();
        }
        public void ResetView(){if(Paper!=null&&Paper.gameObject.activeSelf){FramePaper();return;}yaw=15;pitch=25;distance=Lego!=null?Mathf.Max(.07f,Lego.PresentationBounds.size.magnitude*1.3f):.45f;MoveCamera();}
        public void FrameGuide(float horizontal=12,float vertical=-8)
        {yaw=horizontal;pitch=vertical;if(Lego!=null)distance=Mathf.Max(.07f,Lego.PresentationBounds.size.magnitude*1.3f);MoveCamera();}
        public void Zoom(float change) { distance = Mathf.Clamp(distance + change, .25f, .7f); MoveCamera(); }
        void MoveCamera()
        {
            if (viewCamera == null) return;
            var center = Model.transform.position + new Vector3(-.025f, .015f, 0);
            if(Lego!=null) center=Lego.transform.TransformPoint(closeUp?Lego.TargetBounds.center:Lego.PresentationBounds.center);
            if(Paper!=null&&Paper.gameObject.activeSelf)center=Paper.transform.TransformPoint(paperCenter);
            if(LessonVisible87)center=Lesson87.transform.TransformPoint(Lesson87.Envelope.center);
            viewCamera.transform.position = center + Quaternion.Euler(pitch, yaw, 0) * new Vector3(0, 0, -distance);
            viewCamera.transform.rotation=Quaternion.Euler(pitch,yaw,0);
            bool folding=Paper!=null&&Paper.gameObject.activeSelf;
            viewCamera.backgroundColor=(folding||LessonVisible87)?Color.white:new Color(.91f,.94f,.96f);
            if(folding)Paper.UpdateDepth(viewCamera.transform.forward);
            if(LessonVisible87)Lesson87.Viewpoint(viewCamera.transform.forward);
        }
        void OnDestroy() { if (Texture != null) { Texture.Release(); Destroy(Texture); } }
    }
}
