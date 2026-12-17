using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using UnityEngine;

namespace Yaneodo {
    // Volatile per-review memory. Normalised RGB and full-frame RGB have separate
    // hashes so changing the crop button cannot turn one photo into a recheck.
    public sealed class CaptureGuard87 {
        readonly HashSet<string> seen=new HashSet<string>(StringComparer.Ordinal);
        static string Digest(byte[] data){
            using(var sha=SHA256.Create())return Convert.ToBase64String(sha.ComputeHash(data));
        }
        public static string Source(Color32[] data,int width,int height){
            if(width<1||height<1||data==null||data.Length!=width*height)throw new InvalidDataException();
            byte[] stripe=new byte[12288];
            using(var sha=SHA256.Create()){
                for(int i=0;i<data.Length;){
                    int filled=0;
                    while(i<data.Length&&filled<stripe.Length){
                        var q=data[i++];stripe[filled++]=q.r;stripe[filled++]=q.g;stripe[filled++]=q.b;
                    }
                    sha.TransformBlock(stripe,0,filled,stripe,0);
                }
                sha.TransformFinalBlock(Array.Empty<byte>(),0,0);
                return width+"x"+height+"."+Convert.ToBase64String(sha.Hash);
            }
        }
        public bool Contains(string source,byte[] rgb)=>!string.IsNullOrEmpty(source)&&seen.Contains(source)||seen.Contains(Digest(rgb));
        public void Add(string source,byte[] rgb){
            if(!string.IsNullOrEmpty(source))seen.Add(source);
            seen.Add(Digest(rgb));
        }
        public void Clear()=>seen.Clear();
    }
}
