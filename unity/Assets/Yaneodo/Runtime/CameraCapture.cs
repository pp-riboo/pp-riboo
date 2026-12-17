using System.Collections;
using UnityEngine;
#if UNITY_ANDROID
using UnityEngine.Android;
#endif

namespace Yaneodo
{
    public sealed class CameraCapture : MonoBehaviour
    {
        WebCamTexture cameraTexture;
        RenderTexture preview;
        Texture2D fallbackPreview;
        Material orient;
        bool useCpu;
        bool frameArrived;
        public bool Streaming => cameraTexture != null && cameraTexture.isPlaying;
        static readonly int TransformX = Shader.PropertyToID("_TransformX");
        static readonly int TransformY = Shader.PropertyToID("_TransformY");
        public int Revision86 {get;private set;}
        Color32[] cameraPixels;
        int requestGeneration;
        public string Status { get; private set; } = "Camera is off / 카메라 꺼짐";
        public Texture Preview => useCpu ? (Texture)fallbackPreview : preview;
        public bool Ready => Streaming && frameArrived && cameraTexture.width > 16 && cameraTexture.height > 16;
        int Angle => ((cameraTexture.videoRotationAngle % 360) + 360) % 360;
        bool Swapped => Angle == 90 || Angle == 270;

        public IEnumerator StartCamera()
        {
            StopCamera();
            int generation = requestGeneration;
#if UNITY_ANDROID && !UNITY_EDITOR
            if (!Permission.HasUserAuthorizedPermission(Permission.Camera))
            {
                Permission.RequestUserPermission(Permission.Camera);
                float deadline = Time.realtimeSinceStartup + 15;
                while (generation == requestGeneration && !Permission.HasUserAuthorizedPermission(Permission.Camera) && Time.realtimeSinceStartup < deadline)
                    yield return null;
                if (generation != requestGeneration) yield break;
                if (!Permission.HasUserAuthorizedPermission(Permission.Camera))
                { Status = "Camera permission denied / 설정에서 카메라 권한을 허용해 주세요."; yield break; }
            }
#else
            yield return Application.RequestUserAuthorization(UserAuthorization.WebCam);
            if (generation != requestGeneration) yield break;
            if (!Application.HasUserAuthorization(UserAuthorization.WebCam))
            { Status = "Camera permission denied"; yield break; }
#endif
            var cameras = WebCamTexture.devices;
            if (cameras.Length == 0) { Status = "No camera connected / 연결된 카메라 없음"; yield break; }
            var selected = cameras[0];
            foreach (var device in cameras) if (!device.isFrontFacing) { selected = device; break; }
            Status = "Starting camera / 카메라 준비 중";
            // A request, not a promise: Android chooses the closest supported mode.
            for (int attempt = 0; attempt < 2; attempt++)
            {
                cameraTexture = new WebCamTexture(selected.name, 1280, 720, attempt == 0 ? 60 : 30);
                cameraTexture.Play();
                float deadline = Time.realtimeSinceStartup + (attempt == 0 ? 4f : 6f);
                while (generation == requestGeneration && !Ready && Time.realtimeSinceStartup < deadline)
                    yield return null;
                if (generation != requestGeneration) yield break;
                if (Ready) { Status = "Frame the work only / 작품만 촬영해 주세요."; yield break; }
                ReleaseStream();
            }
            Status = "Camera timed out / 카메라를 다시 시작해 주세요.";
        }

        void Update()
        {
            if (!Streaming || !cameraTexture.didUpdateThisFrame || cameraTexture.width <= 16 || cameraTexture.height <= 16) return;
            frameArrived = true;
            if (!useCpu && orient == null)
            {
                var shader = Resources.Load<Shader>("CameraOrientation90");
                if (shader != null && shader.isSupported) orient = new Material(shader);
                else useCpu = true;
            }
            int w = Swapped ? cameraTexture.height : cameraTexture.width;
            int h = Swapped ? cameraTexture.width : cameraTexture.height;
            if (!useCpu && (preview == null || preview.width != w || preview.height != h || !preview.IsCreated()))
            {
                ReleasePreview();
                preview = new RenderTexture(w,h,0,RenderTextureFormat.ARGB32) {
                    useMipMap=false, autoGenerateMips=false, wrapMode=TextureWrapMode.Clamp
                };
                if (!preview.Create()) { ReleasePreview(); useCpu = true; }
            }
            if (useCpu) fallbackPreview = SnapshotInto(fallbackPreview);
            else
            {
                // Inverse of ReadOriented: rotate output UV back to sensor UV, then undo vertical mirroring.
                UvRows(Angle, cameraTexture.videoVerticallyMirrored, out Vector4 u, out Vector4 v);
                orient.SetVector(TransformX,u);
                orient.SetVector(TransformY,v);
                var previous = RenderTexture.active;
                try { Graphics.Blit(cameraTexture,preview,orient); }
                finally { RenderTexture.active = previous; }
            }
            Revision86++;
        }

        public static void UvRows(int angle,bool mirror,out Vector4 u,out Vector4 v)
        {
            switch (angle)
            {
                case 90: u=new Vector4(0,-1,1,0); v=new Vector4(1,0,0,0); break;
                case 180: u=new Vector4(-1,0,1,0); v=new Vector4(0,-1,1,0); break;
                case 270: u=new Vector4(0,1,0,0); v=new Vector4(-1,0,1,0); break;
                default: u=new Vector4(1,0,0,0); v=new Vector4(0,1,0,0); break;
            }
            if(mirror)v=new Vector4(-v.x,-v.y,1-v.z,0);
        }

        // Only the shutter and the AR worker need CPU pixels. Never recycle a buffer while its job runs.
        public Color32[] CopyPreview87(Color32[] copy)
        {
            if (!Ready || Preview == null) return null;
            return ReadOriented(copy);
        }

        Color32[] ReadOriented(Color32[] output)
        {
            int width = cameraTexture.width, height = cameraTexture.height;
            int angle = Angle;
            int outWidth = Swapped ? height : width;
            int size = width * height;
            if(cameraPixels==null || cameraPixels.Length!=size) cameraPixels=new Color32[size];
            var source=cameraTexture.GetPixels32(cameraPixels);
            if(output==null || output.Length!=size) output=new Color32[size];
            bool mirror=cameraTexture.videoVerticallyMirrored;
            for (int y = 0; y < height; y++) for (int x = 0; x < width; x++)
            {
                int sy = mirror ? height - 1 - y : y;
                int ox = x, oy = y;
                // Image is made upright before upload; the same pixels back the result overlay.
                if (angle == 90) { ox = y; oy = width - 1 - x; }
                else if (angle == 180) { ox = width - 1 - x; oy = height - 1 - y; }
                else if (angle == 270) { ox = height - 1 - y; oy = x; }
                output[oy * outWidth + ox] = source[sy * width + x];
            }
            return output;
        }

        public Texture2D Snapshot() => Ready ? SnapshotInto(null) : null;
        Color32[] still;
        Texture2D SnapshotInto(Texture2D target)
        {
            int outWidth = Swapped ? cameraTexture.height : cameraTexture.width;
            int outHeight = Swapped ? cameraTexture.width : cameraTexture.height;
            still = ReadOriented(still);
            if(target==null || target.width!=outWidth || target.height!=outHeight)
            {
                if(target!=null)Destroy(target);
                target=new Texture2D(outWidth,outHeight,TextureFormat.RGBA32,false);
            }
            target.SetPixels32(still);
            target.Apply(false,false);
            return target;
        }

        void ReleasePreview()
        {
            if(preview!=null){preview.Release();Destroy(preview);preview=null;}
            if(fallbackPreview!=null){Destroy(fallbackPreview);fallbackPreview=null;}
        }
        void ReleaseStream()
        {
            frameArrived=false;
            if(cameraTexture!=null){cameraTexture.Stop();Destroy(cameraTexture);cameraTexture=null;}
            ReleasePreview();
            if(orient!=null){Destroy(orient);orient=null;}
            cameraPixels=still=null;
            useCpu=false;
        }
        public void StopCamera()
        {
            requestGeneration++;
            ReleaseStream();
            Status="Camera is off / 카메라 꺼짐";
        }
        void OnApplicationPause(bool paused) { if(paused) StopCamera(); }
        void OnDestroy() { StopCamera(); }
    }
}
