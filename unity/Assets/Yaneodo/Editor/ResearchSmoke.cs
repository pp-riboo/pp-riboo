using System;
using System.Collections;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Yaneodo.Editor
{
    /// <summary>Actual local API + play-mode IMGUI check. Does not start a camera or infer a photo.</summary>
    [InitializeOnLoad]
    public static class ResearchSmoke
    {
        const string Prefix = "Yaneodo.ResearchSmoke.";
        const BindingFlags InstanceMembers = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        const int Width = 720, Height = 1600;
        static EditorWindow gameView;
        static ResearchSmokeRenderWindow renderWindow;

        static ResearchSmoke()
        {
            EditorApplication.update -= Tick;
            EditorApplication.update += Tick;
            Application.logMessageReceived -= CaptureLog;
            Application.logMessageReceived += CaptureLog;
        }

        // Start the real server on 127.0.0.1:8001 with ENABLE_RESEARCH_MODELS=true first.
        // -batchmode -executeMethod Yaneodo.Editor.ResearchSmoke.Run
        // Omit -nographics and -quit. This method owns play mode and Editor exit.
        public static void Run()
        {
            if (Application.isPlaying) throw new InvalidOperationException("Start ResearchSmoke outside play mode.");
            SessionState.SetInt(Prefix + "stage", -1);
            SessionState.SetString(Prefix + "error", "");
            SessionState.SetString(Prefix + "editorWarnings", "");
            SessionState.SetInt(Prefix + "editorWarningCount", 0);
            SessionState.SetString(Prefix + "started", DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture));
            SessionState.SetFloat(Prefix + "enterAfter", (float)EditorApplication.timeSinceStartup + 3);
            SessionState.SetString(Prefix + "details", "");
            EditorSceneManager.OpenScene("Assets/Yaneodo/Scenes/Main.unity", OpenSceneMode.Single);
        }

        static void CaptureLog(string message, string stack, LogType type)
        {
            if (SessionState.GetInt(Prefix + "stage", 0) == 0) return;
            if (type != LogType.Error && type != LogType.Exception && type != LogType.Assert) return;
            stack = stack ?? "";
            bool appFrame = stack.Contains("Yaneodo.");
            bool knownEditorIndexing = !appFrame && stack.Contains("UnityEditor.Search.SearchDatabase")
                && stack.Contains("UnityEditor.Search.SearchInit.IndexationOnStartup");
            if ((!Application.isPlaying && !appFrame) || knownEditorIndexing)
            {
                int count = SessionState.GetInt(Prefix + "editorWarningCount", 0) + 1;
                SessionState.SetInt(Prefix + "editorWarningCount", count);
                SessionState.SetString(Prefix + "editorWarnings", SessionState.GetString(Prefix + "editorWarnings", "")
                    + "\n--- EDITOR STARTUP ERROR " + count + " ---\n" + message + "\n" + stack + "\n");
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
            if (DateTime.TryParse(SessionState.GetString(Prefix + "started", ""), CultureInfo.InvariantCulture,
                DateTimeStyles.RoundtripKind, out var start) && (DateTime.UtcNow - start).TotalSeconds > 120)
            { Finish(false, "Timed out loading the real research catalog or rendering its UI."); return; }
            try
            {
                if (stage == -1)
                {
                    if (EditorApplication.isCompiling || EditorApplication.isUpdating
                        || EditorApplication.timeSinceStartup < SessionState.GetFloat(Prefix + "enterAfter", 0)) return;
                    EnsureGameView();
                    SessionState.SetInt(Prefix + "stage", 1);
                    EditorApplication.EnterPlaymode();
                    return;
                }
                if (!EditorApplication.isPlaying || EditorApplication.isPaused || Time.frameCount < 12) return;
                var app = UnityEngine.Object.FindFirstObjectByType<YaneodoApp>();
                if (app == null) throw new InvalidOperationException("Main scene did not create YaneodoApp.");
                if (stage == 1)
                {
                    if (Resources.Load<Font>("Fonts/NotoSansCJKkr-Regular") == null)
                        throw new InvalidOperationException("Bundled Korean font missing.");
                    var api = GetField<ApiClient>(app, "api");
                    string baseUrl = Environment.GetEnvironmentVariable("YANEODO_RESEARCH_SMOKE_URL") ?? "http://127.0.0.1:8001";
                    if (!Uri.TryCreate(baseUrl, UriKind.Absolute, out var endpoint) || !endpoint.IsLoopback
                        || (endpoint.Scheme != "http" && endpoint.Scheme != "https"))
                        throw new InvalidOperationException("Research smoke requires a loopback HTTP(S) server.");
                    api.BaseUrl = baseUrl.TrimEnd('/');
                    api.Token = Environment.GetEnvironmentVariable("YANEODO_SMOKE_API_KEY") ?? "";
                    // Invoke the production client coroutine, with no supplied or mocked catalog.
                    var load = (IEnumerator)RequiredMethod(typeof(YaneodoApp), "LoadResearch").Invoke(app, null);
                    RequiredMethod(typeof(YaneodoApp), "Run").Invoke(app, new object[] { load });
                    SessionState.SetString(Prefix + "endpoint", api.BaseUrl + "/v1/research/models");
                    SessionState.SetInt(Prefix + "stage", 2);
                    return;
                }
                if (stage == 2)
                {
                    if (GetField<bool>(app, "busy")) return;
                    var catalog = GetField<ResearchCatalog>(app, "researchCatalog");
                    if (catalog == null || !catalog.enabled || catalog.items == null || catalog.items.Length == 0)
                        throw new InvalidOperationException("Real model catalog unavailable or empty: " + GetField<string>(app, "message"));
                    if (RequiredField(typeof(YaneodoApp), "page").GetValue(app).ToString() != "Research")
                        throw new InvalidOperationException("LoadResearch did not navigate to the Research page.");
                    var details = new StringBuilder();
                    details.AppendLine("model_count=" + catalog.items.Length);
                    foreach (var model in catalog.items)
                    {
                        if (model == null || string.IsNullOrEmpty(model.id) || string.IsNullOrEmpty(model.model_version)
                            || string.IsNullOrEmpty(model.domain) || model.can_advance
                            || model.evaluation_scope != "public_dataset_research_only")
                            throw new InvalidOperationException("Server returned a model without the expected research identity/policy.");
                        details.AppendLine("model=" + model.id + " | " + model.title + " | " + model.model_version);
                    }
                    string requestedModel = Environment.GetEnvironmentVariable("YANEODO_RESEARCH_SMOKE_MODEL");
                    var selected = string.IsNullOrEmpty(requestedModel) ? catalog.items[0]
                        : Array.Find(catalog.items, model => model.id == requestedModel);
                    if (selected == null) throw new InvalidOperationException("Requested smoke model is absent from the real catalog: " + requestedModel);
                    RequiredField(typeof(YaneodoApp), "researchModel").SetValue(app, selected);
                    RequiredField(typeof(YaneodoApp), "scroll").SetValue(app, Vector2.zero);
                    if (GetField<bool>(app, "researchDomainConfirmed"))
                        throw new InvalidOperationException("Target-domain confirmation must remain unchecked in this smoke.");
                    details.AppendLine("selected_model=" + selected.id);
                    details.AppendLine("context_label=" + selected.context_label);
                    SessionState.SetString(Prefix + "details", details.ToString());
                    Directory.CreateDirectory(OutputDirectory());
                    File.WriteAllText(Path.Combine(OutputDirectory(), "research-catalog.json"), JsonUtility.ToJson(catalog, true));
                    SessionState.SetInt(Prefix + "renderAfterFrame", Time.frameCount + 4);
                    SessionState.SetInt(Prefix + "stage", 3);
                    return;
                }
                if (stage == 3)
                {
                    if (Time.frameCount < SessionState.GetInt(Prefix + "renderAfterFrame", int.MaxValue)) return;
                    EnsureGameView();
                    if (renderWindow == null)
                    {
                        renderWindow = EditorWindow.GetWindow<ResearchSmokeRenderWindow>(true, "Yaneodo Research Smoke", false);
                        renderWindow.position = new Rect(20, 20, 320, 160);
                    }
                    renderWindow.Repaint();
                    return;
                }
                if (stage == 4 && Time.frameCount >= SessionState.GetInt(Prefix + "finishAfterFrame", int.MaxValue))
                    Finish(true, "Real server catalog loaded and research IMGUI rendered; camera and physical AR were not run.");
            }
            catch (Exception exception) { Finish(false, exception.ToString()); }
        }

        static void EnsureGameView()
        {
            if (gameView != null) return;
            var gameViewType = typeof(EditorWindow).Assembly.GetType("UnityEditor.GameView", true);
            gameView = EditorWindow.GetWindow(gameViewType, false, "Game", false);
        }

        // Called only inside a real EditorWindow Repaint event. The internal method is
        // verified against UnityCsReference 6000.3 PlayModeView/PlayModeView.cs. It runs
        // the scene cameras and the app's actual OnGUI; this is not an illustration.
        internal static void RenderResearchUi()
        {
            if (SessionState.GetInt(Prefix + "stage", 0) != 3 || Event.current.type != EventType.Repaint) return;
            try
            {
                EnsureGameView();
                var playModeView = typeof(EditorWindow).Assembly.GetType("UnityEditor.PlayModeView", true);
                var size = playModeView.GetProperty("targetSize", InstanceMembers);
                var imgui = playModeView.GetProperty("renderIMGUI", InstanceMembers);
                if (size == null || imgui == null) throw new MissingMemberException("Unity PlayModeView rendering properties changed.");
                size.SetValue(gameView, new Vector2(Width, Height));
                imgui.SetValue(gameView, true);
                var texture = (RenderTexture)RequiredMethod(playModeView, "RenderView")
                    .Invoke(gameView, new object[] { Vector2.zero, false });
                if (texture == null || !texture.IsCreated() || texture.width != Width || texture.height != Height)
                    throw new InvalidOperationException("Actual GameView render target was not created at the requested size.");
                var previous = RenderTexture.active;
                var screenshot = new Texture2D(Width, Height, TextureFormat.RGB24, false);
                try
                {
                    RenderTexture.active = texture;
                    screenshot.ReadPixels(new Rect(0, 0, Width, Height), 0, 0);
                    screenshot.Apply();
                    var pixels = screenshot.GetPixels32();
                    // Match GameView.deviceFlippedTargetInView in Unity 6000.3:
                    // D3D-style render targets use a top-origin UV convention, while
                    // ReadPixels/PNG texture rows use the opposite orientation here.
                    bool flipRows = SystemInfo.graphicsUVStartsAtTop;
                    if (flipRows)
                    {
                        for (int y = 0; y < Height / 2; y++)
                        {
                            int opposite = Height - 1 - y;
                            for (int x = 0; x < Width; x++)
                            {
                                int first = y * Width + x, second = opposite * Width + x;
                                var temporary = pixels[first]; pixels[first] = pixels[second]; pixels[second] = temporary;
                            }
                        }
                        screenshot.SetPixels32(pixels);
                        screenshot.Apply();
                    }
                    int light = 0, dark = 0;
                    foreach (var pixel in pixels)
                    {
                        if (pixel.r > 220 && pixel.g > 220 && pixel.b > 220) light++;
                        if (pixel.r < 110 && pixel.g < 130 && pixel.b < 150) dark++;
                    }
                    if (light < Width * Height / 4 || dark < 1500)
                        throw new InvalidOperationException("Research UI capture is blank or missing rendered controls/text: light=" + light + ", dark=" + dark);
                    File.WriteAllBytes(Path.Combine(OutputDirectory(), "research-ui.png"), screenshot.EncodeToPNG());
                    SessionState.SetString(Prefix + "details", SessionState.GetString(Prefix + "details", "")
                        + "screenshot=research-ui.png\nrender=actual_editor_playmode_imgui\nwidth=" + Width + "\nheight=" + Height
                        + "\ngraphics_device=" + SystemInfo.graphicsDeviceType
                        + "\ngraphics_uv_starts_at_top=" + flipRows.ToString().ToLowerInvariant()
                        + "\nscreenshot_orientation_correction=" + (flipRows ? "vertical_row_flip_before_png" : "none_required")
                        + "\nlight_pixels=" + light + "\ndark_pixels=" + dark + "\n");
                }
                finally { RenderTexture.active = previous; UnityEngine.Object.Destroy(screenshot); }
                SessionState.SetInt(Prefix + "finishAfterFrame", Time.frameCount + 2);
                SessionState.SetInt(Prefix + "stage", 4);
            }
            catch (Exception exception) { SessionState.SetString(Prefix + "error", exception.ToString()); }
        }

        static FieldInfo RequiredField(Type type, string name) => type.GetField(name, InstanceMembers)
            ?? throw new MissingFieldException(type.FullName, name);
        static MethodInfo RequiredMethod(Type type, string name) => type.GetMethod(name, InstanceMembers)
            ?? throw new MissingMethodException(type.FullName, name);
        static T GetField<T>(object instance, string name) => (T)RequiredField(instance.GetType(), name).GetValue(instance);
        static string OutputDirectory() => Path.GetFullPath(Path.Combine(Application.dataPath, "../../docs/previews"));

        static void Finish(bool success, string message)
        {
            SessionState.SetInt(Prefix + "stage", 0);
            string output = OutputDirectory();
            Directory.CreateDirectory(output);
            int startupWarnings = SessionState.GetInt(Prefix + "editorWarningCount", 0);
            File.WriteAllText(Path.Combine(output, "research-smoke.txt"),
                "result=" + (success ? "passed" : "failed") + "\nreason=" + message + "\nunity=" + Application.unityVersion
                + "\nendpoint=" + SessionState.GetString(Prefix + "endpoint", "not_requested")
                + "\nmock_catalog=false\nphoto_analysis_test=not_run\ncamera_device_test=not_run\nphysical_AR_device_test=not_run\n"
                + "app_runtime_error_count=" + (success ? "0" : "see_failure_reason")
                + "\neditor_startup_warning_count=" + startupWarnings
                + "\neditor_startup_warning_details=research-editor-startup-warnings.txt\nchecked_at_utc="
                + DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture) + "\n" + SessionState.GetString(Prefix + "details", ""));
            File.WriteAllText(Path.Combine(output, "research-editor-startup-warnings.txt"), startupWarnings == 0
                ? "none\n" : SessionState.GetString(Prefix + "editorWarnings", ""));
            if (success) Debug.Log("YANEODO_RESEARCH_SMOKE_OK: " + message);
            else Debug.LogError("YANEODO_RESEARCH_SMOKE_FAILED: " + message);
            EditorApplication.Exit(success ? 0 : 1);
        }
    }

    /// <summary>Supplies the real GUI repaint context needed by PlayModeView.RenderView.</summary>
    public sealed class ResearchSmokeRenderWindow : EditorWindow
    {
        void OnGUI() => ResearchSmoke.RenderResearchUi();
    }
}
