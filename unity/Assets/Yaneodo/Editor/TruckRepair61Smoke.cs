using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Yaneodo.Editor
{
    public static class TruckRepair61Smoke
    {
        public static void Run()
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            AssetDatabase.Refresh();
            LegoCorrectionModel.StudioMaterials = true;
            LegoCorrectionModel.ShowMotionCues = true;
            var output = Path.GetFullPath("../docs/previews/truck31146-repairs");
            Directory.CreateDirectory(output);
            Check(output, "truck31146-repair-11", "assemble", "s11-gray-left", "s11-gray-right");
            Check(output, "truck31146-repair-11", "seat-long-plate", "s11-long-plate");
            Check(output, "truck31146-repair-40", "assemble", "s40-side-cover");
            Debug.Log("TRUCK_REPAIR61_OK motions=3 ar_configuration=true physical_tracking_verified=false");
        }

        static void Check(string output, string key, string motion, params string[] ids)
        {
            var asset = JsonUtility.FromJson<LegoAsset>(Resources.Load<TextAsset>("Lego/" + key).text);
            var selected = new HashSet<string>(ids);
            var root = new GameObject(key + "-" + motion);
            var overlay = root.AddComponent<PhotoOverlay38>();
            Require(overlay.Open(key, motion, ids), "photo overlay");
            overlay.SetImageSize(720, 480);
            // Preserve the app's actual photo overlay view and camera projection.
            foreach (var progress in new float[] { 0, 1 })
            {
                overlay.CaptureFrame(progress);
                foreach (var part in asset.parts)
                {
                    var child = overlay.Model.transform.Find(part.id);
                    var expectedMotion = selected.Contains(part.id) && progress == 0;
                    Require((child.localPosition.sqrMagnitude > .000001f) == expectedMotion,
                        part.id + " motion target");
                }
                SaveFrame(overlay.Texture, Path.Combine(output,
                    key + "-" + motion + (progress == 0 ? "-start.png" : "-seated.png")));
            }
            var ar = root.AddComponent<ArGuideController>();
            Require(ar.ConfigureLego(key, motion, ids), "AR asset binding");
            ar.Orbit(30, 18);
            Require(ar.UserYaw == 30 && ar.UserPitch == 18, "AR orbit");
            ar.ResetView();
            overlay.SetVisible(false);
            UnityEngine.Object.DestroyImmediate(root);
        }

        static void SaveFrame(RenderTexture target, string path)
        {
            var prev = RenderTexture.active;
            RenderTexture.active = target;
            var image = new Texture2D(target.width, target.height, TextureFormat.RGBA32, false);
            image.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0);
            image.Apply();
            RenderTexture.active = prev;
            int visible = 0;
            var pixels = image.GetPixels32();
            for (int i = 0; i < pixels.Length; ++i)
            {
                if (pixels[i].a <= 32) continue;
                ++visible;
                int x = i % image.width, y = i / image.width;
                Require(x > 1 && y > 1 && x < image.width - 2 && y < image.height - 2,
                    "correction clipped at viewport edge");
            }
            Require(visible > 500 && visible < image.width * image.height - 500, "visible 3D frame");
            File.WriteAllBytes(path, image.EncodeToPNG());
            UnityEngine.Object.DestroyImmediate(image);
        }

        static void Require(bool condition, string operation)
        {
            if (!condition) throw new InvalidOperationException("31146 correction failed: " + operation);
        }
    }
}
