using System;
using System.Collections;
using System.IO;
using System.IO.Compression;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    [Serializable] public sealed class GuideMap81 {
        public string binding;
        public int count;
        public GuideRow81[] items;
    }
    [Serializable] public sealed class GuideRow81 {
        public string stage;
        public int[] slots;
        public string[] ids,parts;
        public bool[] uncertain;
        public int total,manual;
        public bool joined;
    }
    [Serializable] public sealed class Ticket81 { public int version; public string ticket; }
    [Serializable] public sealed class Check81 {
        public int version,slot,index,support,expected,page,matched,proposals,near,tilt,yaw;
        public int[] which;
        public bool automatic,confidence;
        public float x,y;
        public string stage,mode,state,part,design,guide,overlay,basis,bindings;
    }
    public static class Reference81
    {
        public const string Folder="Guided81/";
        public static AssemblyLibrary Load(byte[] data) {
            using(var input=new MemoryStream(data))
            using(var stream=new GZipStream(input,CompressionMode.Decompress))
            using(var output=new MemoryStream()){
                stream.CopyTo(output);
                if(output.Length>30000000)throw new InvalidDataException();
                return new AssemblyLibrary(output.ToArray());
            }
        }
        public static bool Aligned(GuideRow81 item,AssemblyScene step) {
            if(item==null||step==null||step.key!=item.stage||step.parts.Length!=item.total||
               item.ids==null||item.parts==null||item.slots==null||item.uncertain==null||
               step.added.Length!=item.slots.Length||item.parts.Length!=item.slots.Length||
               item.uncertain.Length!=item.slots.Length||item.ids.Length!=item.slots.Length)return false;
            for(int i=0;i<item.slots.Length;++i)
                if(item.slots[i]!=step.added[i]+1||step.Number(i)!=item.parts[i])return false;
            return true;
        }
        public static bool Valid(Check81 a,GuideMap81 book,GuideRow81 d,string view,string previous) {
            if(a==null||d==null||book==null||a.automatic||a.version!=81||a.mode!=view||a.stage!=d.stage||
               a.bindings!=book.binding||a.expected!=d.slots.Length||a.page!=d.manual||a.support<0||
               a.support>a.expected||a.matched<0||a.matched>d.total||a.matched>a.proposals||a.proposals>48||
               a.which==null||a.which.Length>d.slots.Length||a.guide==null||a.guide.Length>800000||
               a.overlay==null||a.overlay.Length>550000)return false;
            foreach(int n in a.which)if(n<0||n>=d.slots.Length||d.uncertain[n])return false;
            bool site=a.index>=0;
            if(site){
                if(a.index>=d.slots.Length||d.uncertain[a.index]||d.ids[a.index]!=a.part||
                   d.parts[a.index]!=a.design||d.slots[a.index]!=a.slot)return false;
            } else if(a.index!=-1||a.slot!=0||!string.IsNullOrEmpty(a.part)||!string.IsNullOrEmpty(a.design))return false;
            if(view=="again"&&(!site||a.part!=previous))return false;
            switch(a.state){
                case "REVIEW":return site&&view!="again"&&a.confidence&&a.overlay.Length>0;
                case "PERSISTS":case "CLEARED":return view=="again"&&site&&a.confidence&&a.overlay.Length>0;
                case "CONFLICT":return view=="again"&&site;
                case "UNCERTAIN":return true;
                case "ANGLE":return view=="first"&&!site;
                case "LIMIT":return view!="again"&&!site;
                case "QUIET":return !site&&a.support==a.expected&&a.confidence&&a.matched>0;
                default:return false;
            }
        }
    }
    public sealed partial class GuideExperience
    {
        const string Endpoint81="http://127.0.0.1:47181/v81/";
        const string Purpose81="usb-31146-v81";
        bool linked81,demo81,openGuide81,showMask81=true;
        int step81,inspectFocus81;
        string mode81="first",failure81="",last81="",key81="";
        AssemblyLibrary library81;
        GuideMap81 book81;
        GuideRow81 info81;
        Check81 result81;
        Texture2D picture81,next81,mask81,before81;
        Rect spot81,oldSpot81;
        bool zoom81,split81,referenceCheck81;
        byte[] signature81,firstSignature81;
        static void Discard81(ref Texture2D t){if(t!=null)Destroy(t);t=null;}
        static Texture2D Decode81(byte[] bytes){
            var tex=new Texture2D(2,2,TextureFormat.RGBA32,false);
            if(!tex.LoadImage(bytes)||tex.width>1024||tex.height>1024){Destroy(tex);throw new InvalidDataException();}
            return tex;
        }
        static Texture2D Decode81(string s) => string.IsNullOrEmpty(s)?null:Decode81(Convert.FromBase64String(s));
        static byte[] Png81(Texture2D tex){
            float r=Mathf.Min(1f,1080f/Mathf.Max(tex.width,tex.height));
            if(r>=1&&tex.isReadable)return tex.EncodeToPNG();
            int w=Mathf.Max(1,Mathf.RoundToInt(tex.width*r)),h=Mathf.Max(1,Mathf.RoundToInt(tex.height*r));
            var before=RenderTexture.active;
            var target=RenderTexture.GetTemporary(w,h,0,RenderTextureFormat.ARGB32);
            var copy=new Texture2D(w,h,TextureFormat.RGB24,false);
            try{
                Graphics.Blit(tex,target);RenderTexture.active=target;
                copy.ReadPixels(new Rect(0,0,w,h),0,0);copy.Apply();
                return copy.EncodeToPNG();
            }finally{RenderTexture.active=before;RenderTexture.ReleaseTemporary(target);Destroy(copy);}
        }
        bool Retain81(Page x) => x==Page.Link81||x==Page.Placement||x==Page.FindPhoto&&photoPurpose39==Purpose81;
        void Release81(){
            if(!linked81)return;
            Release96();Release86();ClearTicket81();
            linked81=demo81=openGuide81=false;
            signature81=firstSignature81=null;
            failure81=last81=key81="";mode81="first";
            Discard81(ref picture81);Discard81(ref next81);Discard81(ref mask81);Discard81(ref before81);
            split81=zoom81=referenceCheck81=false;
            result81=null;info81=null;library81=null;
            if(photoPurpose39==Purpose81){picking39=false;photoPurpose39="";Discard81(ref selected39);photoReady39=false;}
        }
        void Start81(ArrivalStep step) {
            step81=bookIndex;linked81=true;partOrigin=Page.TruckBook;
            partTitle=ManualStepTitle(step);key81=step.id;
            result81=null;failure81="";demo81=false;showMask81=true;
            Go(Page.Link81);
        }
        IEnumerator Prepare81(bool sample){
            failure81="";yield return null;
            string key=sample?"truck-14":BookStep.id;
            if(book81==null){
                var index=Resources.Load<TextAsset>(Reference81.Folder+"Bindings");
                if(index==null){failure81="단계 자료가 없어요.";yield break;}
                book81=JsonUtility.FromJson<GuideMap81>(index.text);Resources.UnloadAsset(index);
            }
            var row=Array.Find(book81.items,x=>x.stage==key);
            var lib=library81;byte[] data=null;
            if(lib==null){
                var asset=Resources.Load<TextAsset>(Reference81.Folder+"Reference");
                if(asset==null){failure81="3D 자료가 없어요.";yield break;}
                data=asset.bytes;Resources.UnloadAsset(asset);
            }
            var job=Task.Run(()=>{
                if(lib==null)lib=Reference81.Load(data);
                var a=lib.Read(key,false);
                if(!Reference81.Aligned(row,a))throw new InvalidDataException();
                a.Prepare(-1);return a;
            });
            while(!job.IsCompleted)yield return null;
            if(!linked81||page!=Page.Link81)yield break;
            if(job.IsFaulted||job.IsCanceled){failure81="단계와 부품이 일치하지 않아 안내를 멈췄어요.";yield break;}
            info81=row;library81=lib;scene=job.Result;
            partTitle=sample?"트럭 14단계":ManualStepTitle(BookStep);key81=key;
            Discard81(ref diagram);diagram=PartTexture(scene.Preview(0,true));
            partAnswer=null;defaultYaw=scene.yaw;defaultPitch=scene.pitch;
            demo81=sample;mode81="first";signature81=firstSignature81=null;last81="";referenceCheck81=false;
            if(sample)yield return Sample81();else OpenPhoto39(Purpose81,key,Page.Link81);
        }
        IEnumerator Sample81(){
            int i=mode81=="first"?0:mode81=="angle"?1:2;
            var res=Resources.Load<TextAsset>(Reference81.Folder+"Demo"+i);
            if(res==null){failure81="연습용 그림을 열 수 없어요.";yield break;}
            Discard81(ref selected39);selected39=Decode81(res.bytes);
            Resources.UnloadAsset(res);
            yield return Submit81();
        }
        void Again81(){
            if(cloud96){Again96();return;}
            if(local86){Shoot86();return;}
            if(!linked81||result81==null)return;
            openGuide81=false;failure81="";
            mode81=!string.IsNullOrEmpty(last81)?"again":result81.state=="ANGLE"||result81.state=="QUIET"?"angle":"first";
            if(demo81){
                if(result81.state=="CLEARED"||result81.state=="LIMIT"){Go(Page.TruckBook);return;}
                if(page==Page.Placement)Go(Page.Link81);
                Run(Sample81());
            }else OpenPhoto39(Purpose81,key81,Page.Link81);
        }
        const string Connect81="USB 연결을 확인하고 PC에서 31146 검사를 시작해 주세요.";
        IEnumerator Submit81(){
            failure81="";
            if(selected39==null||!linked81)yield break;
            int revision=photoRevision39;
            byte[] png=Png81(selected39);
            if(png==null||png.Length>6000000){failure81="더 작은 사진을 선택해 주세요.";yield break;}
            byte[] hash;
            using(var digest=System.Security.Cryptography.SHA256.Create())hash=digest.ComputeHash(png);
            if(Same81(hash,signature81)||Same81(hash,firstSignature81)){
                failure81="같은 사진이에요. 지금 모습을 다시 찍어 주세요.";yield break;
            }
            string token;
            // Check the USB loopback protocol before transferring any pixels. Never follow redirects.
            using(var ping=UnityWebRequest.Get(Endpoint81+"ready")){
                ping.redirectLimit=0;ping.timeout=5;ping.SetRequestHeader("X-Riboo","guide-81");
                yield return ping.SendWebRequest();
                if(ping.result!=UnityWebRequest.Result.Success||ping.downloadedBytes>300){failure81=Connect81;yield break;}
                Ticket81 ticket=null;
                try{ticket=JsonUtility.FromJson<Ticket81>(ping.downloadHandler.text);}catch(Exception){}
                if(ticket==null||ticket.version!=81||ticket.ticket==null||ticket.ticket.Length!=32||
                   !System.Text.RegularExpressions.Regex.IsMatch(ticket.ticket,"^[a-f0-9]+$")){failure81=Connect81;yield break;}
                token=ticket.ticket;
            }
            if(!linked81||revision!=photoRevision39)yield break;
            Check81 answer=null;
            using(var req=new UnityWebRequest(Endpoint81+"inspect","POST")){
                req.uploadHandler=new UploadHandlerRaw(png);req.downloadHandler=new DownloadHandlerBuffer();
                req.timeout=60;req.redirectLimit=0;req.useHttpContinue=false;
                req.SetRequestHeader("Content-Type","image/png");
                req.SetRequestHeader("X-Riboo","guide-81");req.SetRequestHeader("X-Photo-Ticket",token);
                req.SetRequestHeader("X-Stage",key81);req.SetRequestHeader("X-View",mode81);
                if(mode81=="again"){
                    req.SetRequestHeader("X-Location",last81);
                    if(referenceCheck81)req.SetRequestHeader("X-Needs-Reference","1");
                }
                yield return req.SendWebRequest();
                if(req.result!=UnityWebRequest.Result.Success||req.downloadedBytes>1500000){
                    failure81=req.responseCode==422?"밝은 곳에서 조립체가 보이게 다시 찍어 주세요.":"검사를 마치지 못했어요. USB와 PC를 확인해 주세요.";yield break;
                }
                try{answer=JsonUtility.FromJson<Check81>(req.downloadHandler.text);}catch(Exception){}
            }
            if(!linked81||revision!=photoRevision39)yield break;
            if(!Reference81.Valid(answer,book81,info81,mode81,last81)){failure81="사진과 안내가 맞지 않아 검사를 중단했어요.";yield break;}
            Texture2D guide=null,mask=null;bool failed=false;
            try{guide=Decode81(answer.guide);mask=Decode81(answer.overlay);}catch(Exception){failed=true;}
            if(failed){Discard81(ref guide);Discard81(ref mask);failure81="기준 그림을 열 수 없어요. 다시 시도해 주세요.";yield break;}
            if(answer.index>=0&&answer.state!="CONFLICT"){
                last81=answer.part;
                referenceCheck81|=answer.basis=="reference";
            }
            signature81=hash;if(mode81=="first")firstSignature81=hash;
            if(mode81=="again"&&before81==null&&mask81!=null&&picture81!=null){
                before81=picture81;oldSpot81=spot81;picture81=null;
            }
            spot81=Region81(mask);zoom81=false;
            split81=before81!=null&&mask!=null&&answer.state=="CLEARED";
            Discard81(ref next81);Discard81(ref mask81);Discard81(ref picture81);
            next81=guide;mask81=mask;picture81=selected39;selected39=null;
            answer.guide=answer.overlay="";
            result81=answer;showMask81=true;
            openGuide81=answer.state=="ANGLE"||answer.state=="UNCERTAIN"||answer.state=="LIMIT";
            inspectFocus81=0;photoReady39=false;Go(Page.Link81);
        }
        static bool Same81(byte[] a,byte[] b){
            if(a==null||b==null||a.Length!=b.Length)return false;
            for(int i=0;i<a.Length;i++)if(a[i]!=b[i])return false;
            return true;
        }
        IEnumerator Place81(int i){
            var current=scene;
            if(current==null||i<0||i>=current.added.Length)yield break;
            var job=Task.Run(()=>current.Prepare(i));
            while(!job.IsCompleted)yield return null;
            if(!linked81||current!=scene||page!=Page.Link81)yield break;
            if(job.IsFaulted||job.IsCanceled){failure81="이 부품의 위치를 열 수 없어요.";yield break;}
            defaultYaw=scene.yaw;defaultPitch=scene.pitch;
            partAnswer=null;
            OpenPlacement(i,Page.Link81);
            partZoom=viewer.Lego.TargetBounds.size.magnitude<viewer.Lego.PresentationBounds.size.magnitude*.68f;
            if(partZoom)viewer.FocusPlacement(scene,true);
        }
    }
}
