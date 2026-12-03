using System.Collections;
using UnityEngine;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.Management;

namespace Yaneodo
{
    public sealed class ArGuideController : MonoBehaviour
    {
        public GameObject sessionRoot;
        public ARTrackedImageManager imageManager;
        public Camera ordinaryCamera;
        public string markerName = "yaneodo-board-v1";
        public string MotionKey { get; set; } = "fold";
        public string Status { get; private set; } = "AR is off";
        public bool Active { get; private set; }
        public bool Starting { get; private set; }
        public FoldModel Model { get; private set; }
        public LegoCorrectionModel Lego { get; private set; }
        public PaperModel39 Paper {get;private set;}public float UserYaw,UserPitch,UserScale=1;
        public void Orbit(float x,float y){UserYaw+=x;UserPitch=Mathf.Clamp(UserPitch+y,-170,170);}
        public void ResetView(){UserYaw=UserPitch=0;UserScale=1;}
        public bool ConfigurePaper(string key){if(Paper!=null)Destroy(Paper.gameObject);var go=new GameObject("Paper AR guide");go.SetActive(false);Paper=go.AddComponent<PaperModel39>();if(!Paper.Load(key))return false;if(Lego!=null){Destroy(Lego.gameObject);Lego=null;}if(Model!=null)Model.gameObject.SetActive(false);ResetView();return true;}
        public bool ConfigureLego(string key, string motion, string[] parts)
        {
            if(Paper!=null){Destroy(Paper.gameObject);Paper=null;}ResetView();
            var go=new GameObject("Marker-relative OMR correction");
            go.SetActive(false);
            var candidate=go.AddComponent<LegoCorrectionModel>();
            if(!candidate.LoadCorrection(key,motion,parts)) {Destroy(go);return false;}
            if(Lego!=null) Destroy(Lego.gameObject);
            Lego=candidate;
            if(Model!=null) Model.gameObject.SetActive(false);
            return true;
        }
        public void ConfigureFold() {if(Lego!=null) {Destroy(Lego.gameObject);Lego=null;}}
        bool ownsLoader;
        int generation;
        ARCameraManager arCamera;
        bool cameraFrameReceived;
        void OnCameraFrame(ARCameraFrameEventArgs args) { if(args.textures!=null && args.textures.Count>0) cameraFrameReceived=true; }

        public IEnumerator Enter()
        {
            if (Active || Starting) yield break;
#if !UNITY_ANDROID || UNITY_EDITOR
            Status = "AR requires an ARCore Android device. Editor is not a device test.";
            yield break;
#else
            // The ARM64 ARCore native library crashes under Android's x86 emulator
            // translation before CheckAvailability can report an unsupported device.
            using (var build = new AndroidJavaClass("android.os.Build"))
            {
                string hardware = build.GetStatic<string>("HARDWARE");
                string[] abis = build.GetStatic<string[]>("SUPPORTED_ABIS");
                if ((hardware == "ranchu" || hardware == "goldfish") && abis != null && abis.Length > 0 &&
                    abis[0].StartsWith("x86", System.StringComparison.OrdinalIgnoreCase))
                {
                    Fail("ARCore unsupported in this ARM64 app on an x86 emulator. Use photo or 3D guidance.");
                    yield break;
                }
            }
            Starting = true;
            int request = ++generation;
            Status = "Starting ARCore...";
            if (sessionRoot == null || imageManager == null) { Fail("AR scene references missing."); yield break; }
            var settings = XRGeneralSettings.Instance;
            if (settings == null || settings.Manager == null) { Fail("AR loader settings missing. Run Yaneodo/Prepare Project."); yield break; }
            if (settings.Manager.activeLoader == null)
            {
                yield return settings.Manager.InitializeLoader();
                ownsLoader = settings.Manager.activeLoader != null;
                if (request != generation) { Exit(); yield break; }
            }
            if (settings.Manager.activeLoader == null) { Fail("ARCore could not initialize on this device."); yield break; }
            settings.Manager.StartSubsystems();
            yield return ARSession.CheckAvailability();
            if (request != generation) yield break;
            if (ARSession.state == ARSessionState.NeedsInstall) yield return ARSession.Install();
            if (request != generation) yield break;
            if (ARSession.state == ARSessionState.Unsupported || ARSession.state == ARSessionState.NeedsInstall)
            { Fail("ARCore unsupported or installation not completed."); Exit(); yield break; }
            arCamera=sessionRoot.GetComponentInChildren<ARCameraManager>(true);
            cameraFrameReceived=false;
            if(arCamera!=null)arCamera.frameReceived+=OnCameraFrame;
            sessionRoot.SetActive(true);
            float deadline=Time.realtimeSinceStartup+18;
            while(request==generation && Time.realtimeSinceStartup<deadline && (!cameraFrameReceived || ARSession.state!=ARSessionState.SessionTracking)) yield return null;
            if(request!=generation)yield break;
            if(!cameraFrameReceived || ARSession.state!=ARSessionState.SessionTracking){
                Debug.Log("GUIDE34_AR_NOT_READY camera="+cameraFrameReceived+" state="+ARSession.state);
                Exit();Status="AR camera/tracking unavailable. Use 3D guidance.";yield break;
            }
            if (ordinaryCamera != null) ordinaryCamera.enabled = false;
            Active = true; Starting = false;
            Status = "Find the printed 15 cm marker. Place work on its right.";
#endif
        }
        void Fail(string message) { Starting = false; Status = message; }
        void Update()
        {
            if (!Active || imageManager == null) return;
            ARTrackedImage found = null;
            foreach (var tracked in imageManager.trackables)
            {
                if (tracked.referenceImage.name == markerName && tracked.trackingState == TrackingState.Tracking)
                { found = tracked; break; }
            }
            if (found == null)
            {
                if(Paper!=null)Paper.gameObject.SetActive(false);
                if(Lego!=null) Lego.gameObject.SetActive(false);
                if (Model != null) Model.gameObject.SetActive(false);
                Status = "Marker not tracked / 마커를 비춰 주세요. Overlay hidden.";
                return;
            }
            if(Lego!=null)
            {
                Lego.gameObject.SetActive(true);
                Lego.transform.SetPositionAndRotation(found.transform.TransformPoint(new Vector3(.18f,.002f,0)),found.transform.rotation*Quaternion.Euler(90,0,0)*Quaternion.Euler(UserPitch,UserYaw,0));Lego.transform.localScale=Vector3.one*UserScale;
                Status="OMR marker-relative correction / 실제 부품 위치 정렬 아님";
                return;
            }
            if(Paper!=null){Paper.gameObject.SetActive(true);Paper.transform.SetPositionAndRotation(found.transform.TransformPoint(new Vector3(.18f,.002f,0)),found.transform.rotation*Quaternion.Euler(90,0,0)*Quaternion.Euler(UserPitch,UserYaw,0));Paper.transform.localScale=Vector3.one*UserScale;Status="접기 안내 · 손가락으로 방향을 바꿀 수 있어요";return;}
            if (Model == null)
            {
                var go = new GameObject("Marker-relative authored fold guide");
                Model = go.AddComponent<FoldModel>();
                go.transform.localScale = Vector3.one * .75f;
                Model.SetMotion(MotionKey);
            }
            Model.gameObject.SetActive(true);
            // Physical board coordinates, metres: +X is the work area to the right of the marker.
            Model.transform.SetPositionAndRotation(found.transform.TransformPoint(new Vector3(.18f, .002f, 0)), found.transform.rotation);
            Status = "Marker tracking / 마커 추적 중 · 15 cm technical fold guide";
        }
        public void Exit()
        {
            generation++;
            if(arCamera!=null)arCamera.frameReceived-=OnCameraFrame;
            arCamera=null;cameraFrameReceived=false;
            if (sessionRoot != null) sessionRoot.SetActive(false);
            if (Model != null) Model.gameObject.SetActive(false);
            if (Lego != null) Lego.gameObject.SetActive(false);
            if(Paper!=null)Paper.gameObject.SetActive(false);
            if (ordinaryCamera != null) ordinaryCamera.enabled = true;
            var manager = XRGeneralSettings.Instance != null ? XRGeneralSettings.Instance.Manager : null;
            if (manager != null && manager.activeLoader != null)
            {
                manager.StopSubsystems();
                if (ownsLoader) manager.DeinitializeLoader();
            }
            ownsLoader = false; Active = false; Starting = false;
        }
        void OnApplicationPause(bool paused) { if (paused && (Active || Starting)) { Exit(); Status = "AR paused / 돌아가서 AR을 다시 시작해 주세요."; } }
        void OnDestroy() { Exit(); if (Model != null) Destroy(Model.gameObject); if(Lego!=null) Destroy(Lego.gameObject);if(Paper!=null)Destroy(Paper.gameObject); }
    }
}
