#if UNITY_IOS && !UNITY_EDITOR
using System;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;
namespace Yaneodo {
    public sealed partial class GuideExperience {
        [DllImport("__Internal")] static extern int R98Load(string origin,[Out]byte[] dst,int cap);
        [DllImport("__Internal")] static extern int R98Save(string origin,string value);
        [DllImport("__Internal")] static extern IntPtr R98Page(byte[] data,int len,int page,out int size);
        [DllImport("__Internal")] static extern void R98Free(IntPtr ptr);
        [DllImport("__Internal")] static extern int R98PickStart(string obj,string method);
        [DllImport("__Internal")] static extern IntPtr R98PickTake(int ticket,out int size);
        [DllImport("__Internal")] static extern void R98PickClear(int ticket);
        [DllImport("__Internal")] static extern int R98PickFile(string obj,string method,string dest);
        [DllImport("__Internal")] static extern int R98OcrDigits(byte[] jpg,int len,[Out]byte[] dst,int cap);
        void AppleKey98(string op){
            if(op=="restore"){
                var buf=new byte[512];
                int count=R98Load(DefaultLibrary,buf,buf.Length);
                string k=Encoding.ASCII.GetString(buf,0,count);
                Array.Clear(buf,0,buf.Length);
                device96=CloudProtocol96.Key(k)&&k.StartsWith("r98_",StringComparison.Ordinal)?k:"";
            }else if(R98Save(DefaultLibrary,op=="clear"?"":device96)==0)
                message96="기기 인증 정보를 저장하지 못했어요.";
        }
        void ApplePage98(int number){
            var asset=Resources.Load<TextAsset>("Guided81/Manual");
            if(asset==null)return;
            var data=asset.bytes;
            Resources.UnloadAsset(asset);
            IntPtr ptr=R98Page(data,data.Length,number,out int n);
            if(ptr==IntPtr.Zero)return;
            try{
                var png=new byte[n];Marshal.Copy(ptr,png,0,n);
                var t=new Texture2D(2,2,TextureFormat.RGB24,false);
                if(t.LoadImage(png,true))truckPageImage=t;else Destroy(t);
            }finally{R98Free(ptr);}
        }
        static string AppleOcr99(byte[] jpg){
            if(jpg==null||jpg.Length<16)return "";
            var buf=new byte[1024];
            int count=R98OcrDigits(jpg,jpg.Length,buf,buf.Length);
            return count>0?Encoding.UTF8.GetString(buf,0,count):"";
        }
    }
}
#endif
