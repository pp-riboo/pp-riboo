using System;
using UnityEditor.Android;
using UnityEditor.Build;
using UnityEngine;

namespace Yaneodo.Editor
{
    /// <summary>
    /// Reports Unity-selected tools without changing preferences or internal caches.
    /// Unity 6000.3.18f1 calls AndroidRoot.SyncPreferences during its build checks;
    /// environment variables or pre-build cache changes cannot guarantee isolation.
    /// </summary>
    public static class ProcessToolchain
    {
        public static void ConfigureOrReport()
        {
            Debug.Log("YANEODO_TOOLCHAIN_UNITY_SELECTED: JDK=" + AndroidExternalToolsSettings.jdkRootPath +
                "; SDK=" + AndroidExternalToolsSettings.sdkRootPath +
                "; NDK=" + AndroidExternalToolsSettings.ndkRootPath +
                "; isolation=not_enforced; preference_setters_called=false");

            if (string.Equals(Environment.GetEnvironmentVariable("YANEODO_REQUIRE_TOOLCHAIN"),
                    "true", StringComparison.OrdinalIgnoreCase))
                throw new BuildFailedException(
                    "Isolated Android toolchain build is not supported by this helper. Unity 6000.3.18f1 " +
                    "reloads global Android preferences during build checks (AndroidRoot.SyncPreferences), " +
                    "overriding environment variables and pre-build caches. No preferences were changed. " +
                    "The project-local tools are prepared but are not guaranteed to be used. " +
                    "Unset YANEODO_REQUIRE_TOOLCHAIN only when using the reported Unity-selected tools is intended.");
        }
    }
}
