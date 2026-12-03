using System;
using System.Globalization;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Yaneodo.Editor
{
    /// <summary>Real Editor play-mode / graphics smoke, explicitly not an AR device test.</summary>
    [InitializeOnLoad]
    public static class RuntimeSmoke
    {
        const string Prefix = "Yaneodo.RuntimeSmoke.";
        static RuntimeSmoke()
        {
            EditorApplication.update -= Tick;
            EditorApplication.update += Tick;
            Application.logMessageReceived -= CaptureLog;
            Application.logMessageReceived += CaptureLog;
        }

        // Invoke with -batchmode -executeMethod Yaneodo.Editor.RuntimeSmoke.Run
        // Do not pass -nographics or -quit: this method owns play-mode lifecycle and exit.
        public static void Run()
        {
            if (Application.isPlaying) throw new InvalidOperationException("Start RuntimeSmoke outside play mode.");
            SessionState.SetInt(Prefix + "stage", -1);
            SessionState.SetString(Prefix + "error", "");
            SessionState.SetString(Prefix + "editorWarnings", "");
            SessionState.SetInt(Prefix + "editorWarningCount", 0);
            SessionState.SetString(Prefix + "started", DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture));
            SessionState.SetFloat(Prefix + "enterAfter", (float)EditorApplication.timeSinceStartup + 3);
            EditorSceneManager.OpenScene("Assets/Yaneodo/Scenes/Main.unity", OpenSceneMode.Single);
        }

        static void CaptureLog(string message, string stack, LogType type)
        {
            if (SessionState.GetInt(Prefix + "stage", 0) == 0) return;
            if (type != LogType.Error && type != LogType.Exception && type != LogType.Assert) return;
            bool appFrame = stack.Contains("Yaneodo.");
            // Unity 6000.3 Search indexing may throw while entering play mode. Retain the
            // full evidence separately; never suppress app exceptions or other runtime errors.
            bool knownEditorStartupIndexing = !appFrame
                && stack.Contains("UnityEditor.Search.SearchDatabase")
                && stack.Contains("UnityEditor.Search.SearchInit.IndexationOnStartup");
            if ((!Application.isPlaying && !appFrame) || knownEditorStartupIndexing)
            {
                int count = SessionState.GetInt(Prefix + "editorWarningCount", 0) + 1;
                SessionState.SetInt(Prefix + "editorWarningCount", count);
                SessionState.SetString(Prefix + "editorWarnings", SessionState.GetString(Prefix + "editorWarnings", "")
                    + "\n--- EDITOR STARTUP ERROR " + count + " (retained; outside app runtime result) ---\n" + message + "\n" + stack + "\n");
                return;
            }
            SessionState.SetString(Prefix + "error", message + "\n" + stack);
        }

        static void Tick()
        {
            int stage = SessionState.GetInt(Prefix + "stage", 0);
            if (stage == 0) return;
            string error = SessionState.GetString(Prefix + "error", "");
            if (!string.IsNullOrEmpty(error)) { Finish(false, error); return; }
            if (DateTime.TryParse(SessionState.GetString(Prefix + "started", ""), CultureInfo.InvariantCulture, DateTimeStyles.RoundtripKind, out var start)
                && (DateTime.UtcNow - start).TotalSeconds > 75)
            { Finish(false, "Timed out entering play mode or rendering a frame."); return; }
            if (stage == -1)
            {
                if (EditorApplication.isCompiling || EditorApplication.isUpdating || EditorApplication.timeSinceStartup < SessionState.GetFloat(Prefix + "enterAfter", 0)) return;
                SessionState.SetInt(Prefix + "stage", 1);
                EditorApplication.EnterPlaymode();
                return;
            }
            if (!EditorApplication.isPlaying || EditorApplication.isPaused || Time.frameCount < 12) return;
            try
            {
                var viewer = UnityEngine.Object.FindFirstObjectByType<ModelViewer>();
                if (viewer == null || viewer.Model == null || viewer.Texture == null) throw new InvalidOperationException("Runtime ModelViewer was not initialized.");
                if (stage == 1)
                {
                    if (Resources.Load<Font>("Fonts/NotoSansCJKkr-Regular") == null) throw new InvalidOperationException("Bundled Korean font missing.");
                    if (Resources.Load<Shader>("YaneodoUnlit") == null) throw new InvalidOperationException("Fold shader resource missing.");
                    int panels = 0;
                    foreach (var meshFilter in viewer.Model.GetComponentsInChildren<MeshFilter>())
                        if (meshFilter.sharedMesh != null && meshFilter.sharedMesh.vertexCount == 4) panels++;
                    if (panels != 2) throw new InvalidOperationException("Expected two authored paper panel meshes.");
                    viewer.Model.SetMotion("fold"); viewer.Model.SetAngle(95);
                    SessionState.SetInt(Prefix + "renderAfterFrame", Time.frameCount + 4);
                    SessionState.SetInt(Prefix + "stage", 2);
                    return;
                }
                if (Time.frameCount < SessionState.GetInt(Prefix + "renderAfterFrame", int.MaxValue)) return;
                Camera renderingCamera = null;
                foreach (var candidate in viewer.GetComponentsInChildren<Camera>())
                    if (candidate.targetTexture == viewer.Texture) { renderingCamera = candidate; break; }
                if (renderingCamera == null) throw new InvalidOperationException("No actual camera targets the 3D RenderTexture.");
                renderingCamera.Render();
                if (!viewer.Texture.IsCreated()) throw new InvalidOperationException("RenderTexture graphics allocation failed.");
                var previous = RenderTexture.active;
                var image = new Texture2D(viewer.Texture.width, viewer.Texture.height, TextureFormat.RGB24, false);
                try
                {
                    RenderTexture.active = viewer.Texture;
                    image.ReadPixels(new Rect(0, 0, viewer.Texture.width, viewer.Texture.height), 0, 0); image.Apply();
                    int teal = 0, gold = 0;
                    foreach (var pixel in image.GetPixels32())
                    {
                        if (pixel.g > 140 && pixel.b > 120 && pixel.r < 100) teal++;
                        if (pixel.r > 200 && pixel.g > 110 && pixel.g < 230 && pixel.b < 100) gold++;
                    }
                    if (teal < 100 || gold < 100) throw new InvalidOperationException("Fold render is blank or missing a panel: teal=" + teal + ", gold=" + gold);
                    string output = Path.GetFullPath(Path.Combine(Application.dataPath, "../../docs/previews"));
                    Directory.CreateDirectory(output);
                    File.WriteAllBytes(Path.Combine(output, "fold-3d.png"), image.EncodeToPNG());
                    File.WriteAllText(Path.Combine(output, "runtime-smoke.txt"),
                        "result=passed\nunity=" + Application.unityVersion + "\nrender=actual_editor_playmode_camera\nangle_degrees=95\nauthored_panel_meshes=2\nteal_pixels=" + teal + "\ngold_pixels=" + gold + "\nphysical_AR_device_test=not_run\n" + EditorWarningMetadata());
                    WriteEditorWarningDetails(output);
                }
                finally { RenderTexture.active = previous; UnityEngine.Object.Destroy(image); }
                Finish(true, "Actual Editor play-mode 3D render saved; AR physical device test not run.");
            }
            catch (Exception exception) { Finish(false, exception.ToString()); }
        }

        static void Finish(bool success, string message)
        {
            SessionState.SetInt(Prefix + "stage", 0);
            if (!success)
            {
                string output = Path.GetFullPath(Path.Combine(Application.dataPath, "../../docs/previews"));
                Directory.CreateDirectory(output);
                File.WriteAllText(Path.Combine(output, "runtime-smoke.txt"), "result=failed\nreason=" + message + "\nphysical_AR_device_test=not_run\n" + EditorWarningMetadata());
                WriteEditorWarningDetails(output);
            }
            if (success) Debug.Log("YANEODO_RUNTIME_SMOKE_OK: " + message);
            else Debug.LogError("YANEODO_RUNTIME_SMOKE_FAILED: " + message);
            EditorApplication.Exit(success ? 0 : 1);
        }
        static string EditorWarningMetadata() => "editor_startup_warning_count=" + SessionState.GetInt(Prefix + "editorWarningCount", 0)
            + "\neditor_startup_warning_details=runtime-editor-startup-warnings.txt\nchecked_at_utc=" + DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture) + "\n";
        static void WriteEditorWarningDetails(string output) => File.WriteAllText(Path.Combine(output, "runtime-editor-startup-warnings.txt"),
            SessionState.GetInt(Prefix + "editorWarningCount", 0) == 0 ? "none\n" : SessionState.GetString(Prefix + "editorWarnings", ""));
    }
}
