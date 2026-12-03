using UnityEditor;
namespace Yaneodo.Editor {
 // Preserve photograph pixel geometry and permit JPEG upload from Resources probes.
 public sealed class PhotoTexture38:AssetPostprocessor {
  void OnPreprocessTexture(){if(assetPath.StartsWith("Assets/Yaneodo/Resources/Photo38/"))ConfigureImporter((TextureImporter)assetImporter);}
  static void ConfigureImporter(TextureImporter t){t.isReadable=true;t.mipmapEnabled=false;t.npotScale=TextureImporterNPOTScale.None;t.maxTextureSize=2048;t.textureCompression=TextureImporterCompression.Uncompressed;}
  public static void Configure(){
   foreach(string guid in AssetDatabase.FindAssets("t:Texture2D",new[]{"Assets/Yaneodo/Resources/Photo38"})){
    var t=(TextureImporter)AssetImporter.GetAtPath(AssetDatabase.GUIDToAssetPath(guid));
    if(t.isReadable&&!t.mipmapEnabled&&t.npotScale==TextureImporterNPOTScale.None&&t.textureCompression==TextureImporterCompression.Uncompressed)continue;
    ConfigureImporter(t);t.SaveAndReimport();
   }
  }
 }
}
