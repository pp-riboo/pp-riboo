using System;
using System.Collections.Generic;
using UnityEngine;
namespace Yaneodo {
 // The importer retains both triangle windings. RecalculateNormals cancels them;
 // average one side only, joining curved faces while preserving 35-degree creases.
 public static class LegoSurface32 {
  public static void Normals(Mesh mesh) {
   var vertices=mesh.vertices;var triangles=mesh.triangles;var normals=new Vector3[vertices.Length];
   for(int i=0;i<triangles.Length;i+=6){int a=triangles[i],b=triangles[i+1],c=triangles[i+2];var n=Vector3.Cross(vertices[b]-vertices[a],vertices[c]-vertices[a]).normalized;normals[a]+=n;normals[b]+=n;normals[c]+=n;}
   var groups=new Dictionary<Vector3Int,List<int>>();
   for(int i=0;i<vertices.Length;i++){normals[i]=normals[i].normalized;var v=vertices[i];var k=new Vector3Int(Mathf.RoundToInt(v.x*1000000),Mathf.RoundToInt(v.y*1000000),Mathf.RoundToInt(v.z*1000000));if(!groups.TryGetValue(k,out var list)){list=new List<int>();groups[k]=list;}list.Add(i);}
   var smooth=(Vector3[])normals.Clone();
   foreach(var list in groups.Values)foreach(int i in list){var n=normals[i];var sum=n;foreach(int j in list){float d=Vector3.Dot(n,normals[j]);if(i!=j&&Mathf.Abs(d)>.82f)sum+=normals[j]*Mathf.Sign(d);}smooth[i]=sum.normalized;}
   mesh.normals=smooth;
  }
 }
}
