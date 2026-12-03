using System.IO;
using System.Xml;
using UnityEditor.Android;
using UnityEditor.Build;
using UnityEditor.XR.ARCore;
using UnityEngine;

namespace Yaneodo.Editor
{
    // ARCore 6.3.5 adds required features but does not remove an old depth
    // requirement from an incremental Gradle project when settings change.
    // This project uses image tracking, so remove that stale declaration.
    public sealed class MarkerArManifest : IPostGenerateGradleAndroidProject
    {
        public int callbackOrder => 100;

        public void OnPostGenerateGradleAndroidProject(string path)
        {
            if (ARCoreSettings.currentSettings == null ||
                ARCoreSettings.currentSettings.depth != ARCoreSettings.Requirement.Optional) return;
            string project = Path.GetFullPath(Path.Combine(Application.dataPath, "..")) + Path.DirectorySeparatorChar;
            string manifest = Path.GetFullPath(Path.Combine(path, "src/main/AndroidManifest.xml"));
            if (!manifest.StartsWith(project, System.StringComparison.OrdinalIgnoreCase))
                throw new BuildFailedException("Refusing to update a manifest outside this project: " + manifest);
            var document = new XmlDocument();
            document.Load(manifest);
            const string android = "http://schemas.android.com/apk/res/android";
            var features = document.SelectNodes("/manifest/uses-feature");
            if (features != null)
                foreach (XmlNode feature in features)
                    if (feature.Attributes?["name", android]?.Value == "com.google.ar.core.depth")
                        feature.ParentNode.RemoveChild(feature);
            document.Save(manifest);
            Debug.Log("YANEODO_MARKER_AR_DEPTH_NOT_REQUIRED: image tracking requires ARCore but not Depth API.");
        }
    }
}
