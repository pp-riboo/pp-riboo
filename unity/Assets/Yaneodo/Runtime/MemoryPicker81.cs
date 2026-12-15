using System;
using UnityEngine;
using UnityEngine.Scripting;
namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        const string PickClass81="org.ppriboo.yaneodo.MemoryPhoto81";
        int pickTicket81;
        void ClearTicket81(){
#if UNITY_ANDROID && !UNITY_EDITOR
            if(pickTicket81!=0){
                try{using(var picker=new AndroidJavaClass(PickClass81))picker.CallStatic("invalidate",pickTicket81);}
                catch(Exception){}
            }
#endif
            pickTicket81=0;
        }
        void PickLocal81(){
            if(pickTicket81!=0)return;
            failure81="";
            camera.StopCamera();
            picking39=true;
#if UNITY_ANDROID && !UNITY_EDITOR
            try{
                using(var player=new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using(var current=player.GetStatic<AndroidJavaObject>("currentActivity"))
                using(var bridge=new AndroidJavaClass(PickClass81))
                    pickTicket81=bridge.CallStatic<int>("pick",current,gameObject.name);
                return;
            }catch(Exception){}
#endif
            picking39=false;
            failure81="사진 선택기를 열 수 없어요. 카메라를 이용해 주세요.";
        }
        [Preserve]
        public void PhotoResult81(string packet){
            if(pickTicket81==0||packet==null||!packet.StartsWith(pickTicket81+"/",StringComparison.Ordinal))return;
            var info=packet.Substring(packet.IndexOf('/')+1);
            Texture2D tex=null;
            sbyte[] raw=null;
            byte[] png=null;
            try{
                if(!linked81||!picking39||page!=Page.FindPhoto||photoPurpose39!=Purpose81)return;
                if(info=="cancel")return;
                if(info!="ready")throw new InvalidOperationException();
#if UNITY_ANDROID && !UNITY_EDITOR
                using(var bridge=new AndroidJavaClass(PickClass81))raw=bridge.CallStatic<sbyte[]>("take",pickTicket81);
#endif
                if(raw==null||raw.Length<16||raw.Length>6000000)throw new InvalidOperationException();
                png=new byte[raw.Length];Buffer.BlockCopy(raw,0,png,0,raw.Length);
                tex=new Texture2D(2,2,TextureFormat.RGB24,false);
                if(!tex.LoadImage(png)||tex.width>1081||tex.height>1081)throw new InvalidOperationException();
                if(!RoutePhoto39(tex))throw new InvalidOperationException();if(local86)square86=false;
                tex=null;
            }catch(Exception){
                failure81="사진을 열지 못했어요. 16MB 이하의 기기 사진을 선택해 주세요.";
            }finally{
                if(raw!=null)Array.Clear(raw,0,raw.Length);
                if(png!=null)Array.Clear(png,0,png.Length);
                if(tex!=null)Destroy(tex);
                ClearTicket81();picking39=false;
                if(linked81&&!local86&&page==Page.FindPhoto&&!photoReady39)StartCoroutine(camera.StartCamera());
            }
        }
    }
}
