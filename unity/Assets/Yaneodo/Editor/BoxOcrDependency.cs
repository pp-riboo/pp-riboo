using System.IO;
using UnityEditor.Android;

namespace Yaneodo.Editor {
    public sealed class BoxOcrDependency : IPostGenerateGradleAndroidProject {
        public int callbackOrder => 100;
        public void OnPostGenerateGradleAndroidProject(string path) {
            var file = Path.Combine(path, "build.gradle");
            const string library = "com.google.mlkit:text-recognition:16.0.1";
            if (!File.ReadAllText(file).Contains(library))
                File.AppendAllText(file, "\ndependencies { implementation '" + library + "' }\n");
            // A separate Gradle source set prevents local calibration leaking into another APK.
            string gradle = File.ReadAllText(file);
            const string localSource = "\nandroid.sourceSets.main.jniLibs.srcDirs += ['ribooRehearsal']\n";
            gradle = gradle.Replace(localSource, "");
            const string deviceSource = "\nandroid.sourceSets.main.jniLibs.srcDirs += ['ribooPartsLibs']\nandroid.sourceSets.main.assets.srcDirs += ['ribooPartsAssets']\n";
            gradle = gradle.Replace(deviceSource, "");
            bool rehearsal = UnityEditor.PlayerSettings.GetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android) == "org.ppriboo.yaneodo.rehearsal";
            const string poseDependency = "\ndependencies { implementation 'org.opencv:opencv:4.12.0' }\n";
            const string poseSource = "\nandroid.sourceSets.main.jniLibs.srcDirs += ['ribooBoxLibs']\n";
            gradle = gradle.Replace(poseDependency, "").Replace(poseSource, "");
            var poseDir = Path.Combine(path,"ribooBoxLibs","arm64-v8a");
            Directory.CreateDirectory(poseDir);
            File.Copy(Path.Combine(UnityEngine.Application.dataPath,"Yaneodo","Editor","AndroidBox~","arm64-v8a","libriboo_box.so"),
                Path.Combine(poseDir,"libriboo_box.so"),true);
            gradle += poseSource;
            if (!rehearsal) gradle += poseDependency;
            if (rehearsal) {
                string input = System.Environment.GetEnvironmentVariable("RIBOO_NATIVE_DIR");
                if (string.IsNullOrEmpty(input)) throw new System.InvalidOperationException("Local rehearsal libraries are required.");
                var target = Path.Combine(path, "ribooRehearsal", "arm64-v8a");
                Directory.CreateDirectory(target);
                foreach (var name in new[]{"libriboo_site.so","libopencv_java4.so","libc++_shared.so"})
                    File.Copy(Path.Combine(input,name), Path.Combine(target,name), true);
                gradle += localSource;
                string bundle = System.Environment.GetEnvironmentVariable("RIBOO_DEVICE_PARTS");
                if (!string.IsNullOrEmpty(bundle)) {
                    var libs = Path.Combine(path,"ribooPartsLibs","arm64-v8a");
                    var assets = Path.Combine(path,"ribooPartsAssets");
                    Directory.CreateDirectory(libs);
                    Directory.CreateDirectory(assets);
                    foreach (var name in new[]{"libonnxruntime.so","libriboo_parts.so"})
                        File.Copy(Path.Combine(bundle,name), Path.Combine(libs,name),true);
                    foreach (var name in new[]{"parts31146.onnx","parts31146-notices.txt"})
                        File.Copy(Path.Combine(bundle,name), Path.Combine(assets,name),true);
                    gradle += deviceSource;
                }
            }
            File.WriteAllText(file,gradle);
        }
    }
}
