using System;
using System.IO;
using UnityEditor;
using UnityEngine;

namespace Yaneodo.Editor
{
    public static class LegoRenderSmoke
    {
        public static void Run()
        {
            var root=new GameObject("OMR render test");
            var cameraObject=new GameObject("OMR test camera");
            var texture=new RenderTexture(1200,700,24);
            try
            {
                var model=root.AddComponent<LegoCorrectionModel>();
                if(model.LoadCorrection("candidate-21340","unreviewed",new[]{"invented"})) throw new Exception("Unreviewed correction accepted");
                if(!model.LoadPreview("candidate-21340")) throw new Exception("OMR preview failed");
                var meshes=root.GetComponentsInChildren<MeshFilter>();
                if(meshes.Length<100) throw new Exception("Incomplete model");
                var camera=cameraObject.AddComponent<Camera>();
                camera.targetTexture=texture;camera.clearFlags=CameraClearFlags.SolidColor;camera.backgroundColor=new Color(.91f,.94f,.96f);
                camera.nearClipPlane=.001f;camera.farClipPlane=5;camera.orthographic=true;
                var bounds=model.ModelBounds;
                camera.orthographicSize=Mathf.Max(bounds.size.y*.65f,bounds.size.x*.65f/(1200f/700f));
                camera.transform.position=bounds.center+new Vector3(.04f,.035f,-1);
                camera.transform.LookAt(bounds.center);
                string folder=Path.GetFullPath("../docs/previews/lego-21340");Directory.CreateDirectory(folder);
                int pixels=Capture(camera,texture,Path.Combine(folder,"normal.png"));
                if(pixels<1000) throw new Exception("Blank LEGO render");
                camera.transform.position=bounds.center+new Vector3(.35f,.15f,-.65f);camera.transform.LookAt(bounds.center);
                Capture(camera,texture,Path.Combine(folder,"angled.png"));
                camera.transform.position=bounds.center+new Vector3(.04f,.035f,-1);camera.transform.LookAt(bounds.center);
                // Geometry/visualization test only, NOT a reviewed insertion instruction.
                var selected=meshes[0].transform;
                selected.localPosition=new Vector3(0,.06f,-.06f);
                selected.GetComponent<Renderer>().sharedMaterial.color=Color.yellow;
                Capture(camera,texture,Path.Combine(folder,"technical-exploded.png"));
                selected.localPosition=Vector3.zero;
                File.WriteAllText(Path.Combine(folder,"result.json"),"{\"passed\":true,\"parts\":"+meshes.Length+",\"foreground_pixels\":"+pixels+",\"source\":\"actual_OMR_geometry_Unity_camera\",\"unreviewed_correction_rejected\":true,\"motion\":\"technical_exploded_view_only\",\"actual_error_inference\":false,\"physical_device_test\":false}");
                Debug.Log("YANEODO_LEGO_RENDER_OK parts="+meshes.Length+" pixels="+pixels);
            }
            finally {UnityEngine.Object.DestroyImmediate(root);UnityEngine.Object.DestroyImmediate(cameraObject);texture.Release();UnityEngine.Object.DestroyImmediate(texture);}
        }
        static int Capture(Camera camera,RenderTexture target,string path)
        {
            camera.Render();var previous=RenderTexture.active;RenderTexture.active=target;
            var image=new Texture2D(target.width,target.height,TextureFormat.RGB24,false);
            try
            {
                image.ReadPixels(new Rect(0,0,target.width,target.height),0,0);image.Apply();int pixels=0;
                foreach(var c in image.GetPixels32()) if(c.r<210||c.g<210||c.b<210)pixels++;
                File.WriteAllBytes(path,image.EncodeToPNG());return pixels;
            }
            finally {RenderTexture.active=previous;UnityEngine.Object.DestroyImmediate(image);}
        }
    }
}
