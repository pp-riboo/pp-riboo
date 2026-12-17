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
            var go=new GameObject("OMR candidate preview");go.transform.SetParent(transform,false);go.transform.localPosition=new Vector3(4,0,0);
            var candidate=go.AddComponent<LegoCorrectionModel>();
            if(!candidate.LoadPreview(key)) {Destroy(go);return false;}
            if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);}
            if(Paper!=null)Paper.gameObject.SetActive(false);ResetLens();closeUp=false;Lego=candidate;LegoPreview=true;Model.gameObject.SetActive(false);
            yaw=15;pitch=10;distance=Mathf.Clamp(candidate.PresentationBounds.size.magnitude*1.2f,.25f,1.5f);MoveCamera();return true;
        }
        public bool OpenLego(string key, string motion, string[] ids)
        {
            if(Paper!=null)Paper.gameObject.SetActive(false);
            var go=new GameObject("OMR correction"); go.transform.SetParent(transform,false);
            go.transform.localPosition=new Vector3(4,0,0);
            var candidate=go.AddComponent<LegoCorrectionModel>();
            if(!candidate.LoadCorrection(key,motion,ids)) {Destroy(go);return false;}
            if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);}
            ResetLens();closeUp=false;Lego=candidate;LegoPreview=false;Model.gameObject.SetActive(false);
            distance=Mathf.Clamp(candidate.PresentationBounds.size.magnitude*1.2f,.25f,1.5f);
            MoveCamera();return true;
        }
        bool closeUp;
        public void Place(AssemblyScene scene,int target,int variant){
            if(Paper!=null)Paper.gameObject.SetActive(false);
            ReleasePlacement();
            var go=new GameObject("Step placement");
            go.transform.SetParent(transform,false);
            go.transform.localPosition=new Vector3(4,0,0);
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
            ResetLens();closeUp=zoom;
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
            viewCamera.targetTexture = Texture;viewCamera.aspect=1f; viewCamera.clearFlags = CameraClearFlags.SolidColor;
            viewCamera.backgroundColor = new Color(.91f, .94f, .96f); viewCamera.nearClipPlane = .01f; viewCamera.farClipPlane = 2;
            MoveCamera();
        }
        public void ShowViewer(bool visible) {
            if(viewCamera!=null){
                if(visible && !Texture.IsCreated())Texture.Create();
                viewCamera.enabled=visible;
            }
            if(Paper!=null)Paper.enabled=visible;
            if(Lego!=null)Lego.enabled=visible;
            if(Model!=null)Model.enabled=visible;
            if(!visible && Texture!=null && Texture.IsCreated())Texture.Release();
        }
        public void Rotate(float degrees) { yaw += degrees; MoveCamera(); }
        public void Orbit(float horizontal,float vertical){EndJoin95();yaw=Mathf.Repeat(yaw+horizontal+180,360)-180;pitch=Mathf.Clamp(pitch+vertical,-175,175);MoveCamera();}
        public void Dolly(float ratio){EndJoin95();
            if(!(ratio>0f)||float.IsInfinity(ratio))return;
            // Optical zoom. Never push the camera through the turning part.
            var half=Mathf.Tan(viewCamera.fieldOfView*Mathf.Deg2Rad*.5f)*ratio;
            viewCamera.fieldOfView=Mathf.Clamp(2f*Mathf.Atan(half)*Mathf.Rad2Deg,16f,85f);
            MoveCamera();
        }
        void ResetLens(){viewCamera.orthographic=false;viewCamera.fieldOfView=60f;}
        float FitSphere(float radius){
            return Mathf.Max(.06f,1.055f*radius/Mathf.Sin(viewCamera.fieldOfView*Mathf.Deg2Rad*.5f));
        }
        Vector3 paperCenter;
        // Fit the entire motion, not just the flat sheet at the start of a fold.
        void FramePaper(){
            ResetLens();
            yaw=Paper.Key=="paper-plane-06"||Paper.Key=="paper-plane-07"?70:0;
            pitch=10;
            if(Paper.Key=="paper-stand-03"){yaw=60;pitch=32;}
            var asset=Paper.Asset;
            var from=new Vector3(asset.axis_from[0],asset.axis_from[1],asset.axis_from[2]);
            var axis=new Vector3(asset.axis_to[0],asset.axis_to[1],asset.axis_to[2])-from;
            var rotation=Quaternion.Euler(pitch,yaw,0);
            var local=Quaternion.Inverse(rotation);
            var bounds=new Bounds();
            bool initial=true;
            var path=new System.Collections.Generic.List<Vector3>();
            for(int k=0;k<=48;k++){
                var fold=Quaternion.AngleAxis(Paper.Angle*k/48f,axis);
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
            float radius=0;
            distance=.06f;
            foreach(var point in path){
                var v=point-bounds.center;
                radius=Mathf.Max(radius,v.magnitude);
            }
            distance=FitSphere(radius);
            MoveCamera();
        }
        public void ResetView(){ResetLens();if(Paper!=null&&Paper.gameObject.activeSelf){FramePaper();return;}yaw=15;pitch=25;distance=Lego!=null?Mathf.Max(.07f,Lego.PresentationBounds.size.magnitude*1.3f):.45f;MoveCamera();}
        public void FrameGuide(float horizontal=12,float vertical=-8)
        {ResetLens();yaw=horizontal;pitch=vertical;if(Lego!=null)distance=Mathf.Max(.07f,Lego.PresentationBounds.size.magnitude*1.3f);MoveCamera();}
        public void Zoom(float change) { distance = Mathf.Clamp(distance + change, .25f, .7f); MoveCamera(); }
        void MoveCamera()
        {
            if (viewCamera == null) return;
            var center = Model.transform.position + new Vector3(-.025f, .015f, 0);
            if(Lego!=null) center=Lego.transform.TransformPoint(closeUp?Lego.TargetBounds.center:Lego.PresentationBounds.center);
            if(Paper!=null&&Paper.gameObject.activeSelf)center=Paper.transform.TransformPoint(paperCenter);
            if(LessonVisible87)center=Lesson87.transform.TransformPoint(Lesson87.Envelope.center);
            viewCamera.nearClipPlane=Mathf.Clamp(distance*.03f,.001f,.01f);
            viewCamera.transform.position = center + Quaternion.Euler(pitch, yaw, 0) * new Vector3(0, 0, -distance);
            viewCamera.transform.rotation=Quaternion.Euler(pitch,yaw,0);
            bool folding=Paper!=null&&Paper.gameObject.activeSelf;
            viewCamera.backgroundColor=(folding||LessonVisible87)?Color.white:new Color(.91f,.94f,.96f);
            if(folding)Paper.UpdateDepth(viewCamera.transform.forward);
            if(LessonVisible87)Lesson87.Viewpoint(viewCamera.transform.forward);
        }

        // Same paper, new bounds: move the camera around the stationary start pose.
        // A cut detail or a new set of layers uses a short dissolve between two renders.
        Vector3 priorFocus95;
        Quaternion priorView95;
        float priorRange95, elapsed95, duration95;
        RenderTexture outgoing95;
        bool prepared95;
        public bool Changing95 => duration95>0;
        public bool Detail95 => outgoing95!=null;
        public void EndJoin95(){
            prepared95=false;
            if(outgoing95!=null){RenderTexture.ReleaseTemporary(outgoing95);outgoing95=null;}
            if(duration95>0){duration95=0;MoveCamera();}
        }
        public void Remember95(bool redraw){
            EndJoin95();
            if(!Texture.IsCreated()||!viewCamera.enabled)return;
            priorView95=viewCamera.transform.rotation;
            priorRange95=distance;
            priorFocus95=viewCamera.transform.position+viewCamera.transform.forward*distance;
            if(redraw || Mathf.Abs(viewCamera.fieldOfView-60)>1f){
                outgoing95=RenderTexture.GetTemporary(Texture.width,Texture.height,0,Texture.format);
                var old=RenderTexture.active;
                try {Graphics.Blit(Texture,outgoing95);}
                finally {RenderTexture.active=old;}
            }
            prepared95=true;
        }
        public void BeginJoin95(){
            if(!prepared95)return;
            prepared95=false;elapsed95=0;
            duration95=Detail95 ? .58f : .46f;
            if(LessonVisible87)Lesson87.Hold95(duration95);
            else Paper.Hold95(duration95);
            Position95();
        }
        void Position95(){
            if(Detail95)return;
            float u=Mathf.SmoothStep(0,1,elapsed95/duration95);
            var focus=LessonVisible87?Lesson87.transform.TransformPoint(Lesson87.Envelope.center):Paper.transform.TransformPoint(paperCenter);
            var q=Quaternion.Slerp(priorView95,Quaternion.Euler(pitch,yaw,0),u);
            float range=Mathf.Lerp(priorRange95,distance,u);
            viewCamera.nearClipPlane=Mathf.Clamp(range*.03f,.001f,.01f);
            viewCamera.transform.SetPositionAndRotation(Vector3.Lerp(priorFocus95,focus,u)-q*Vector3.forward*range,q);
            if(LessonVisible87)Lesson87.Viewpoint(viewCamera.transform.forward);
            else Paper.UpdateDepth(viewCamera.transform.forward);
        }
        void LateUpdate(){
            if(!Changing95)return;
            elapsed95+=Mathf.Min(.06f,Time.unscaledDeltaTime);
            if(elapsed95>=duration95)EndJoin95();
            else Position95();
        }
        public void DrawJoin95(Rect area){
            if(!Changing95||!Detail95)return;
            var color=GUI.color;var overlay=color;
            overlay.a*=1-Mathf.SmoothStep(0,1,elapsed95/duration95);
            GUI.color=overlay;
            GUI.DrawTexture(area,outgoing95,ScaleMode.ScaleToFit);
            GUI.color=color;
        }
        void OnDestroy() { EndJoin95(); if (Texture != null) { Texture.Release(); Destroy(Texture); } }
    }
}
