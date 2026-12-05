using UnityEngine;

namespace Yaneodo
{
    public sealed class ModelViewer : MonoBehaviour
    {
        public RenderTexture Texture { get; private set; }
        public FoldModel Model { get; private set; }
        public PaperModel39 Paper {get;private set;}
        public bool OpenPaper(string key){if(Paper==null){var p=new GameObject("Paper guide");p.transform.SetParent(transform,false);p.transform.localPosition=new Vector3(1000,0,0);Paper=p.AddComponent<PaperModel39>();}if(!Paper.Load(key))return false;if(Lego!=null){Lego.gameObject.SetActive(false);Destroy(Lego.gameObject);Lego=null;}Model.gameObject.SetActive(false);Paper.gameObject.SetActive(true);yaw=(key=="paper-plane-06"||key=="paper-plane-07")?70:0;pitch=10;distance=.34f;MoveCamera();return true;}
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
        }
        public void Rotate(float degrees) { yaw += degrees; MoveCamera(); }
        public void Orbit(float horizontal,float vertical){yaw+=horizontal;pitch=Mathf.Clamp(pitch+vertical,-175,175);MoveCamera();}
        public void Dolly(float ratio){float closest=Paper!=null&&Paper.gameObject.activeSelf?Paper.Bounds.extents.magnitude+.025f:.04f;distance=Mathf.Clamp(distance*ratio,closest,1.5f);MoveCamera();}
        public void ResetView(){yaw=15;pitch=25;distance=Paper!=null&&Paper.gameObject.activeSelf?.34f:Lego!=null?Mathf.Max(.07f,Lego.PresentationBounds.size.magnitude*1.3f):.45f;MoveCamera();}
        public void FrameGuide(float horizontal=12,float vertical=-8)
        {yaw=horizontal;pitch=vertical;if(Lego!=null)distance=Mathf.Max(.07f,Lego.PresentationBounds.size.magnitude*1.3f);MoveCamera();}
        public void Zoom(float change) { distance = Mathf.Clamp(distance + change, .25f, .7f); MoveCamera(); }
        void MoveCamera()
        {
            if (viewCamera == null) return;
            var center = Model.transform.position + new Vector3(-.025f, .015f, 0);
            if(Lego!=null) center=Lego.transform.TransformPoint(Lego.PresentationBounds.center);
            if(Paper!=null&&Paper.gameObject.activeSelf)center=Paper.transform.position;
            viewCamera.transform.position = center + Quaternion.Euler(pitch, yaw, 0) * new Vector3(0, 0, -distance);
            viewCamera.transform.rotation=Quaternion.Euler(pitch,yaw,0);
        }
        void OnDestroy() { if (Texture != null) { Texture.Release(); Destroy(Texture); } }
    }
}
