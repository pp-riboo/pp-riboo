using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEditor.XR.ARSubsystems;
using UnityEditor.XR.ARCore;
using UnityEditor.XR.Management;
using UnityEditor.XR.Management.Metadata;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;
using UnityEngine.XR.Management;
using Unity.XR.CoreUtils;

namespace Yaneodo.Editor
{
    public static class BuildTools
    {
        const string Root = "Assets/Yaneodo";
        const string ScenePath = Root + "/Scenes/Main.unity";
        const string LibraryPath = Root + "/Resources/MarkerLibrary.asset";

        [MenuItem("Yaneodo/1 Prepare Project and Scene")]
        public static void CreateProject()
        {
            Directory.CreateDirectory(Root + "/Scenes");
            Directory.CreateDirectory(Root + "/Generated");
            AssetDatabase.Refresh();
            PhotoTexture38.Configure();
            ConfigurePlayer(); ConfigureXR();
            var markerLibrary = CreateMarkerLibrary();
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var mainCameraObject = new GameObject("Main Camera", typeof(Camera));
            mainCameraObject.tag = "MainCamera";
            var mainCamera = mainCameraObject.GetComponent<Camera>();
            mainCamera.clearFlags = CameraClearFlags.SolidColor; mainCamera.backgroundColor = new Color(.96f, .97f, .98f);
            mainCamera.transform.position = new Vector3(0, 0, -10);
            mainCamera.nearClipPlane = .01f; mainCamera.farClipPlane = 10;

            var arRoot = new GameObject("AR Session Root - enabled only in AR mode");
            arRoot.SetActive(false);
            var session = new GameObject("AR Session", typeof(ARSession)); session.transform.SetParent(arRoot.transform, false);
            var originObject = new GameObject("XR Origin", typeof(XROrigin)); originObject.transform.SetParent(arRoot.transform, false);
            var origin = originObject.GetComponent<XROrigin>();
            var cameraOffset = new GameObject("Camera Offset"); cameraOffset.transform.SetParent(originObject.transform, false);
            var arCameraObject = new GameObject("AR Camera", typeof(Camera)); arCameraObject.transform.SetParent(cameraOffset.transform, false);
            var arCamera = arCameraObject.GetComponent<Camera>(); arCamera.nearClipPlane = .01f; arCamera.farClipPlane = 20;
            arCamera.clearFlags = CameraClearFlags.SolidColor;
            arCameraObject.AddComponent<ARCameraManager>(); arCameraObject.AddComponent<ARCameraBackground>();
#pragma warning disable CS0618
            // Supported by pinned AR Foundation 6.3.5; uses XR device pose without an InputAction asset.
            arCameraObject.AddComponent<ARPoseDriver>();
#pragma warning restore CS0618
            origin.Camera = arCamera; origin.CameraFloorOffsetObject = cameraOffset;
            origin.CameraYOffset = 0; origin.RequestedTrackingOriginMode = XROrigin.TrackingOriginMode.Device;
            var images = originObject.AddComponent<ARTrackedImageManager>();
            images.referenceLibrary = markerLibrary; images.requestedMaxNumberOfMovingImages = 1;
            var controller = new GameObject("AR Guide Controller", typeof(ArGuideController)).GetComponent<ArGuideController>();
            controller.sessionRoot = arRoot; controller.imageManager = images; controller.ordinaryCamera = mainCamera;
            new GameObject("Yaneodo Application", typeof(GuideExperience));
            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            AssetDatabase.SaveAssets(); AssetDatabase.Refresh();
            ValidateProject();
            Debug.Log("YANEODO_PREPARE_OK: generated Main scene, marker library, Android ARCore loader and player settings.");
        }

        static void ConfigurePlayer()
        {
            PlayerSettings.companyName = "pp-riboo";
            var output = Environment.GetEnvironmentVariable("YANEODO_BUILD_OUTPUT") ?? "";
            bool preview = string.Equals(Path.GetFileName(output.TrimEnd('/', '\\')), "guide-preview", StringComparison.OrdinalIgnoreCase);
            bool rehearsal = string.Equals(Path.GetFileName(output.TrimEnd('/', '\\')), "guide-rehearsal", StringComparison.OrdinalIgnoreCase);
            PlayerSettings.productName = "RIBOO";
            PlayerSettings.SplashScreen.showUnityLogo = false;
            PlayerSettings.SplashScreen.show = false;
            if(!AssetDatabase.LoadAssetAtPath<Texture2D>("Assets/Yaneodo/Resources/RibooLaunch101.png"))
                throw new BuildFailedException("RIBOO launch image missing");
            var icon = AssetDatabase.LoadAssetAtPath<Texture2D>("Assets/Yaneodo/RibooIcon.png");
            if(icon==null)throw new BuildFailedException("RIBOO icon missing");
            PlayerSettings.SetIconsForTargetGroup(BuildTargetGroup.Unknown, new Texture2D[] {icon});
            PlayerSettings.bundleVersion = preview ? "0.2.101-preview" : "0.1.0";
            if (preview) PlayerSettings.Android.bundleVersionCode = 101;
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android, preview ? "org.ppriboo.yaneodo.lab87" : "org.ppriboo.yaneodo.dev");
            if(rehearsal) {
                PlayerSettings.productName = "리부 조립 가이드 · 시연";
                PlayerSettings.bundleVersion = "0.2.1";
                PlayerSettings.Android.bundleVersionCode = 3;
                PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Android,"org.ppriboo.yaneodo.rehearsal");
            }
            PlayerSettings.defaultInterfaceOrientation = UIOrientation.Portrait;
            PlayerSettings.Android.minSdkVersion = AndroidSdkVersions.AndroidApiLevel26;
            PlayerSettings.Android.targetSdkVersion = (AndroidSdkVersions)36;
            PlayerSettings.Android.targetArchitectures = AndroidArchitecture.ARM64;
            PlayerSettings.Android.forceInternetPermission = true;
            // Standard UnityPlayerActivity supports this AR prototype and avoids the
            // GameActivity native prefab batch generation failure on this Windows host.
            PlayerSettings.Android.applicationEntry = AndroidApplicationEntry.Activity;
            PlayerSettings.Android.optimizedFramePacing = false;
            PlayerSettings.SetScriptingBackend(NamedBuildTarget.Android, ScriptingImplementation.IL2CPP);
            PlayerSettings.SetUseDefaultGraphicsAPIs(BuildTarget.Android, false);
            PlayerSettings.SetGraphicsAPIs(BuildTarget.Android, new[] { GraphicsDeviceType.OpenGLES3 });
            PlayerSettings.colorSpace = ColorSpace.Gamma;
            // USB forwarding uses HTTP on the device loopback. ApiClient requires HTTPS for remote hosts.
            PlayerSettings.insecureHttpOption = InsecureHttpOption.AlwaysAllowed;
            PlayerSettings.defaultScreenWidth = 720; PlayerSettings.defaultScreenHeight = 1280;
            PlayerSettings.runInBackground = false;
        }

        static void ConfigureXR()
        {
            const string path = Root + "/Generated/XRGeneralSettingsPerBuildTarget.asset";
            var perTarget = AssetDatabase.LoadAssetAtPath<XRGeneralSettingsPerBuildTarget>(path);
            if (perTarget == null)
            {
                perTarget = ScriptableObject.CreateInstance<XRGeneralSettingsPerBuildTarget>();
                AssetDatabase.CreateAsset(perTarget, path);
            }
            EditorBuildSettings.AddConfigObject(XRGeneralSettings.k_SettingsKey, perTarget, true);
            if (!perTarget.HasSettingsForBuildTarget(BuildTargetGroup.Android)) perTarget.CreateDefaultSettingsForBuildTarget(BuildTargetGroup.Android);
            if (!perTarget.HasManagerSettingsForBuildTarget(BuildTargetGroup.Android)) perTarget.CreateDefaultManagerSettingsForBuildTarget(BuildTargetGroup.Android);
            var settings = perTarget.SettingsForBuildTarget(BuildTargetGroup.Android);
            settings.InitManagerOnStart = false; // Webcam and AR deliberately own the camera in separate modes.
            settings.Manager.automaticLoading = false; settings.Manager.automaticRunning = false;
            if (!XRPackageMetadataStore.AssignLoader(settings.Manager, "UnityEngine.XR.ARCore.ARCoreLoader", BuildTargetGroup.Android))
                throw new BuildFailedException("Could not assign the ARCore loader. Resolve pinned Unity packages first.");
            EditorUtility.SetDirty(settings); EditorUtility.SetDirty(settings.Manager); EditorUtility.SetDirty(perTarget);
            const string arcorePath = Root + "/Generated/ARCoreSettings.asset";
            var arcoreSettings = AssetDatabase.LoadAssetAtPath<ARCoreSettings>(arcorePath);
            if (arcoreSettings == null)
            {
                arcoreSettings = ScriptableObject.CreateInstance<ARCoreSettings>();
                AssetDatabase.CreateAsset(arcoreSettings, arcorePath);
            }
            arcoreSettings.requirement = ARCoreSettings.Requirement.Optional;
            // Marker tracking needs ARCore, but not the optional depth API.
            arcoreSettings.depth = ARCoreSettings.Requirement.Optional;
            ARCoreSettings.currentSettings = arcoreSettings;
            EditorUtility.SetDirty(arcoreSettings);
            AssetDatabase.SaveAssets();
        }

        static XRReferenceImageLibrary CreateMarkerLibrary()
        {
            const string texturePath = Root + "/Resources/marker-v1.png";
            var importer = AssetImporter.GetAtPath(texturePath) as TextureImporter;
            if (importer == null) throw new BuildFailedException("Missing marker texture: " + texturePath);
            importer.textureType = TextureImporterType.Default; importer.isReadable = true;
            importer.mipmapEnabled = false; importer.textureCompression = TextureImporterCompression.Uncompressed;
            importer.SaveAndReimport();
            var texture = AssetDatabase.LoadAssetAtPath<Texture2D>(texturePath);
            var library = AssetDatabase.LoadAssetAtPath<XRReferenceImageLibrary>(LibraryPath);
            if (library == null) { library = ScriptableObject.CreateInstance<XRReferenceImageLibrary>(); AssetDatabase.CreateAsset(library, LibraryPath); }
            while (library.count > 0) library.RemoveAt(library.count - 1);
            library.Add(); library.SetName(0, "yaneodo-board-v1"); library.SetTexture(0, texture, true);
            library.SetSpecifySize(0, true); library.SetSize(0, new Vector2(.15f, .15f));
            EditorUtility.SetDirty(library); return library;
        }

        [MenuItem("Yaneodo/2 Validate Project")]
        public static void ValidateProject()
        {
            if (!File.Exists(ScenePath)) throw new BuildFailedException("Generated scene missing.");
            var library = AssetDatabase.LoadAssetAtPath<XRReferenceImageLibrary>(LibraryPath);
            if (library == null || library.count != 1 || library[0].name != "yaneodo-board-v1" || !library[0].specifySize)
                throw new BuildFailedException("Marker reference library missing/invalid.");
            if (Mathf.Abs(library[0].size.x - .15f) > .0001f) throw new BuildFailedException("Marker width must be 0.15m.");
            var settings = XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(BuildTargetGroup.Android);
            bool arcore = false;
            if (settings?.Manager != null) foreach (var loader in settings.Manager.activeLoaders) if (loader != null && loader.GetType().FullName == "UnityEngine.XR.ARCore.ARCoreLoader") arcore = true;
            if (!arcore) throw new BuildFailedException("Android ARCore loader is not assigned.");
            if (ARCoreSettings.currentSettings == null || ARCoreSettings.currentSettings.depth != ARCoreSettings.Requirement.Optional)
                throw new BuildFailedException("Image marker AR must not require a depth-capable device.");
            if (PlayerSettings.Android.targetArchitectures != AndroidArchitecture.ARM64) throw new BuildFailedException("Use ARM64 Android target.");
            Debug.Log("YANEODO_STATIC_CONFIG_VALID: this is not a physical device test.");
        }

        [MenuItem("Yaneodo/3 Build Android Development APK")]
        public static void BuildEmulator()
        {
            string output = Environment.GetEnvironmentVariable("YANEODO_BUILD_OUTPUT");
            if (!string.IsNullOrWhiteSpace(output) &&
                string.Equals(Path.GetFileName(output.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)),
                    "truck31146-step61", StringComparison.OrdinalIgnoreCase))
            {
                if (SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Null)
                    Debug.Log("TRUCK_REPAIR61_RENDER_PENDING graphics device unavailable");
                else
                    TruckRepair61Smoke.Run();
            }
            // API35 Google image exposes ARM64 via native translation; retain actual app ABI.
            Debug.Log("YANEODO_EMULATOR_BUILD: ARM64 development APK; emulator native bridge required; AR not verified.");
            BuildAndroid();
        }

        public static void BuildAndroid()
        {
            ProcessToolchain.ConfigureOrReport();
            CreateProject();
            string buildsRoot = Path.GetFullPath("Builds");
            string outputDirectory = Path.GetFullPath(Environment.GetEnvironmentVariable("YANEODO_BUILD_OUTPUT") ?? "Builds");
            if (outputDirectory != buildsRoot && !outputDirectory.StartsWith(buildsRoot + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                throw new BuildFailedException("APK output must remain inside the project Builds directory.");
            Directory.CreateDirectory(outputDirectory);
            string apk = Path.Combine(outputDirectory, "yaneodo-dev.apk");
            // The Windows arcoreimg executable cannot open UTF-8 paths from an image list.
            if (Application.platform == RuntimePlatform.WindowsEditor && Array.Exists(Path.GetTempPath().ToCharArray(), c => c > 127))
                throw new BuildFailedException("Set TEMP and TMP to an ASCII-only build directory before starting Unity.");
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
                scenes = new[] { ScenePath }, locationPathName = apk, target = BuildTarget.Android,
                options = BuildOptions.None
            });
            File.WriteAllText(Path.Combine(outputDirectory, "build-report.txt"),
                "result=" + report.summary.result + "\nerrors=" + report.summary.totalErrors + "\nwarnings=" + report.summary.totalWarnings + "\nsize=" + report.summary.totalSize + "\nphysical_device_test=not_run\n");
            foreach (var step in report.steps)
                foreach (var msg in step.messages)
                    if (msg.type == LogType.Error || msg.type == LogType.Exception) {
                        var line=System.Text.RegularExpressions.Regex.Replace(msg.content, @"[a-zA-Z]:[\\/]\S+", "[file]");
                        Debug.Log("LAB81 BUILDERR "+line.Substring(0, Math.Min(line.Length,154)));
                    }
            if (report.summary.result != BuildResult.Succeeded || report.summary.totalErrors > 0) throw new BuildFailedException("Android build failed. See Editor log and Builds/build-report.txt.");
            Debug.Log("YANEODO_APK_BUILT: " + apk + "; device verification remains required.");
        }
    }
}
