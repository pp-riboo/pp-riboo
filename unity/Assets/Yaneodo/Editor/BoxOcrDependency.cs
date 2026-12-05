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
        }
    }
}
