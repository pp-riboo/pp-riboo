#if UNITY_EDITOR && UNITY_IOS
using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.iOS.Xcode;
public static class Export98 {
    public static void Run(){
        string output=Environment.GetEnvironmentVariable("RIBOO_XCODE");
        string id=Environment.GetEnvironmentVariable("RIBOO_BUNDLE");
        string team=Environment.GetEnvironmentVariable("RIBOO_TEAM");
        if(string.IsNullOrEmpty(output)||string.IsNullOrEmpty(id)||Directory.Exists(output))
            throw new BuildFailedException("Use ios/build.py with a fresh destination.");
        PlayerSettings.productName="RIBOO";
        PlayerSettings.bundleVersion="0.2.101";
        PlayerSettings.iOS.buildNumber="101";
        PlayerSettings.iOS.targetOSVersionString="15.0";
        PlayerSettings.iOS.cameraUsageDescription="조립 상태를 촬영하고 선택한 사진을 검사합니다.";
        PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.iOS,id);
        PlayerSettings.SetScriptingBackend(NamedBuildTarget.iOS,ScriptingImplementation.IL2CPP);
        if(!string.IsNullOrEmpty(team)){
            PlayerSettings.iOS.appleEnableAutomaticSigning=true;
            PlayerSettings.iOS.appleDeveloperTeamID=team;
        }
        var report=BuildPipeline.BuildPlayer(new BuildPlayerOptions{
            scenes=new[]{"Assets/Yaneodo/Scenes/Main.unity"},target=BuildTarget.iOS,
            locationPathName=output,options=BuildOptions.None});
        if(report.summary.result!=BuildResult.Succeeded)throw new BuildFailedException("iOS export failed");
        string path=PBXProject.GetPBXProjectPath(output);
        var pbx=new PBXProject();
        pbx.ReadFromFile(path);
        foreach(string f in new[]{"Security.framework","UIKit.framework","CoreGraphics.framework","PhotosUI.framework","UniformTypeIdentifiers.framework","Vision.framework"})
            pbx.AddFrameworkToProject(pbx.GetUnityFrameworkTargetGuid(),f,false);
        pbx.WriteToFile(path);
    }
}
#endif
