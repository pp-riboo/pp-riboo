using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
namespace Yaneodo.Editor
{
    public static class CheckFoldPreview
    {
        // Use a graphics-enabled batch editor so this checks actual pixels as well as vertices.
        public static void Run(){
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            var root=new GameObject("Fold image regression");
            var viewer=root.AddComponent<ModelViewer>();
            viewer.Initialize();
            var camera=viewer.GetComponentInChildren<Camera>();
            var folder=Path.GetFullPath("Library/FoldChecks");
            Directory.CreateDirectory(folder);
            var target=RenderTexture.GetTemporary(240,240);
            var texture=new Texture2D(240,240,TextureFormat.RGB24,false);
            int count=0,images=0;
            foreach(var file in new[]{"catalog39","Workshop/folds"}){
                var catalog=JsonUtility.FromJson<Catalog39>(Resources.Load<TextAsset>(file).text);
                foreach(var item in catalog.items){
                    if(item.destination!="paper")continue;
                    var guide=JsonUtility.FromJson<PaperGuide39>(Resources.Load<TextAsset>("Origami39/"+item.id).text);
                    foreach(var step in guide.steps){
                        string id=step.model_key;
                        if(!viewer.OpenPaper(id))throw new Exception("Load "+id);
                        var paper=viewer.Paper;
                        var mesh=paper.GetComponent<MeshFilter>().sharedMesh;
                        var triangles=mesh.triangles;
                        if(triangles.Length==0)throw new Exception("Mesh "+id);
                        paper.Pause();
                        float area=0;
                        for(int i=0;i<=8;i++){
                            paper.SetProgress(i/8f);
                            var v=mesh.vertices;
                            float current=0;
                            foreach(var p in v){
                                var q=camera.WorldToViewportPoint(paper.transform.TransformPoint(p));
                                if(!float.IsFinite(q.sqrMagnitude)||q.z<=camera.nearClipPlane||q.x<0||q.x>1||q.y<0||q.y>1)
                                    throw new Exception("Clipping "+id+" "+q);
                            }
                            for(int j=0;j<triangles.Length;j+=3){
                                var a=v[triangles[j]];
                                current+=Vector3.Cross(v[triangles[j+1]]-a,v[triangles[j+2]]-a).magnitude;
                            }
                            if(i==0)area=current;
                            if(area<=0||Mathf.Abs(area-current)>area*.0001f)throw new Exception("Area "+id);
                            if(i!=0&&i!=4&&i!=8)continue;
                            camera.Render();
                            Graphics.Blit(viewer.Texture,target);
                            var old=RenderTexture.active;
                            RenderTexture.active=target;
                            texture.ReadPixels(new Rect(0,0,240,240),0,0);
                            texture.Apply();
                            RenderTexture.active=old;
                            int pixels=0;
                            foreach(var c in texture.GetPixels32()){
                                if(c.r>240&&c.g<15&&c.b>240)throw new Exception("Shader "+id);
                                if(c.r<240||c.g<240||c.b<240)pixels++;
                            }
                            if(pixels<160)throw new Exception("Blank "+id+" "+i);
                            File.WriteAllBytes(Path.Combine(folder,id+"-"+i+".png"),texture.EncodeToPNG());
                            images++;
                        }
                        count++;
                    }
                }
            }
            RenderTexture.ReleaseTemporary(target);
            UnityEngine.Object.DestroyImmediate(texture);
            if(count!=77)throw new Exception("Missing steps");
            Debug.Log("FOLD_CHECK_OK "+count+" steps, "+images+" images");
        }
    }
}
