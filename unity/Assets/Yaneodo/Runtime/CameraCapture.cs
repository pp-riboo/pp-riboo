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
        Texture2D preview;
        float nextPreview;
        public int Revision86 {get;private set;}
        Color32[] cameraPixels, orientedPixels;
        int requestGeneration;
        public string Status { get; private set; } = "Camera is off / 카메라 꺼짐";
        public Texture2D Preview => preview;
        public bool Ready => cameraTexture != null && cameraTexture.isPlaying && cameraTexture.width > 16;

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
            cameraTexture = new WebCamTexture(selected.name, 1280, 720, 15);
            cameraTexture.Play();
            Status = "Starting camera / 카메라 준비 중";
            var start = Time.realtimeSinceStartup;
            while (generation == requestGeneration && !Ready && Time.realtimeSinceStartup - start < 10) yield return null;
            if (generation != requestGeneration) yield break;
            Status = Ready ? "Frame the work only / 작품만 촬영해 주세요." : "Camera timed out / 카메라를 다시 시작해 주세요.";
        }
        void Update()
        {
            if (!Ready || !cameraTexture.didUpdateThisFrame || Time.unscaledTime < nextPreview) return;
            nextPreview = Time.unscaledTime + .095f;
            preview=Normalize(preview);Revision86++;
        }
        // Store an oriented copy for the worker. Reuse its buffer across camera frames.
        public Color32[] CopyPreview87(Color32[] copy){
            if(preview==null||orientedPixels==null||preview.width*preview.height!=orientedPixels.Length)return null;
            if(copy==null||copy.Length!=orientedPixels.Length)copy=new Color32[orientedPixels.Length];
            System.Array.Copy(orientedPixels,copy,copy.Length);
            return copy;
        }
        public Texture2D Snapshot()
        {
            if (!Ready) return null;
            return Normalize(null);
        }
        Texture2D Normalize(Texture2D target)
        {
            int width = cameraTexture.width, height = cameraTexture.height;
            int angle = ((cameraTexture.videoRotationAngle % 360) + 360) % 360;
            bool transpose = angle == 90 || angle == 270;
            int outWidth = transpose ? height : width, outHeight = transpose ? width : height;
            int size=width*height;
            if(cameraPixels==null || cameraPixels.Length!=size){cameraPixels=new Color32[size];orientedPixels=new Color32[size];}
            var source=cameraTexture.GetPixels32(cameraPixels);
            var output = orientedPixels;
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
            var result=target;
            if(result==null || result.width!=outWidth || result.height!=outHeight){if(result!=null)Destroy(result);result=new Texture2D(outWidth,outHeight,TextureFormat.RGB24,false);}
            result.SetPixels32(output); result.Apply();
            return result;
        }
        void ReplacePreview(Texture2D texture) { if (preview != null) Destroy(preview); preview = texture; }
        public void StopCamera()
        {
            requestGeneration++;
            if (cameraTexture != null) { cameraTexture.Stop(); Destroy(cameraTexture); cameraTexture = null; }
            ReplacePreview(null);cameraPixels=null;orientedPixels=null; Status = "Camera is off / 카메라 꺼짐";
        }
        void OnApplicationPause(bool paused) { if (paused) StopCamera(); }
        void OnDestroy() { StopCamera(); }
    }
}
