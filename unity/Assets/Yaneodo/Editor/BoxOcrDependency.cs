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
            bool rehearsal = UnityEditor.PlayerSettings.GetApplicationIdentifier(UnityEditor.Build.NamedBuildTarget.Android) == "org.ppriboo.yaneodo.rehearsal";
            if (rehearsal) {
                string input = System.Environment.GetEnvironmentVariable("RIBOO_NATIVE_DIR");
                if (string.IsNullOrEmpty(input)) throw new System.InvalidOperationException("Local rehearsal libraries are required.");
                var target = Path.Combine(path, "ribooRehearsal", "arm64-v8a");
                Directory.CreateDirectory(target);
                foreach (var name in new[]{"libriboo_site.so","libopencv_java4.so","libc++_shared.so"})
                    File.Copy(Path.Combine(input,name), Path.Combine(target,name), true);
                gradle += localSource;
            }
            File.WriteAllText(file,gradle);
        }
    }
}
