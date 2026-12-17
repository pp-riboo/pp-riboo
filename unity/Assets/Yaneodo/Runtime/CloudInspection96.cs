using System;
using System.Collections;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        // Only the encrypted device credential can persist, bound to the configured origin.
        bool cloud96,waiting96,legacy98;
        string session98="";
        double expires98;
        [Serializable] sealed class Login98 { public string access="",refresh=""; public int ttl=0; }
        IEnumerator LoginAuto98(string origin,int gen){
            legacy98=false;session98="";
            message96="검사 서비스를 연결하고 있어요.";
            for(int attempt=0;attempt<2;attempt++){
                bool renew=device96.StartsWith("r98_",StringComparison.Ordinal);
                using(var r=Request96(origin+"/v1/inspections/session",renew?device96:null)){
                    r.method="POST";r.SetRequestHeader("X-Riboo-Client","android-98");
                    pending96=r;yield return r.SendWebRequest();
                    if(gen!=generation96)yield break;
                    pending96=null;
                    if(r.responseCode==404||r.responseCode==405){
                        legacy98=true;
                        if(!renew&&CloudProtocol96.Key(device96))session98=device96;
                        message96="현재 서버는 기존 기기 등록 방식만 지원해요.";
                        yield break;
                    }
                    if(r.responseCode==401&&renew&&attempt==0){KeyStore97("clear");continue;}
                    var login=Read96<Login98>(r);
                    if(r.responseCode!=200||login==null||login.ttl<1800||!CloudProtocol96.Key(login.access)
                        ||!login.access.StartsWith("a98_",StringComparison.Ordinal)
                        ||(!renew&&(!CloudProtocol96.Key(login.refresh)||!login.refresh.StartsWith("r98_",StringComparison.Ordinal)))){
                        verified96="";
                        message96=r.responseCode==403?"검사 서비스 이용이 제한됐어요.":r.responseCode==200?"인증 응답을 확인할 수 없어요.":Fault96(r.responseCode);
                        yield break;
                    }
                    if(!renew){device96=login.refresh;KeyStore97("remember");}
                    session98=login.access;expires98=Time.realtimeSinceStartupAsDouble+login.ttl-1200;
                    message96="검사 준비가 끝났어요.";yield break;
                }
            }
        }
        int generation96,part96;
        string address96="",verified96="",device96="",message96="",state96="";
        UnityWebRequest pending96;
        void Stop96(){
            generation96++;
            if(pending96!=null){pending96.Abort();pending96=null;}
            waiting96=false;
        }
        void Release96(){
            Stop96();pickOrigin96="";cloud96=false;state96=message96="";part96=0;
        }
        void StartCloud96(){
            if(origin94!=Page.TruckBook)OpenBookStep(which94);
            Start81(BookStep);
            cloud96=true;part96=0;state96=message96="";
            address96=DefaultLibrary;verified96=session98="";legacy98=false;
            if(device96=="")KeyStore97("restore");
            if(Application.internetReachability==NetworkReachability.NotReachable)
                message96="인터넷 없이 휴대폰 검사를 쓸 수 있어요.";
            else StartCoroutine(Connect96());
        }
        static string Fault96(long status){
            switch(status){
                case 401:case 403:return "검사 인증이 만료되었거나 제한됐어요. 다시 연결하세요.";
                case 404:case 410:return "작업 또는 검사 주소를 찾지 못했어요.";
                case 413:case 415:case 422:return "사진 크기나 단계 번호를 확인해 주세요.";
                case 429:return "요청이 많아요. 잠시 후 다시 시도해 주세요.";
                case 0:return "인터넷과 HTTPS 인증서를 확인해 주세요.";
                default:return "서버에서 검사를 마치지 못했어요. 잠시 후 다시 시도하세요.";
            }
        }
        static T Read96<T>(UnityWebRequest req) where T:class {
            if(req.result!=UnityWebRequest.Result.Success||req.downloadedBytes>16384)return null;
            try{return JsonUtility.FromJson<T>(req.downloadHandler.text);}catch(Exception){return null;}
        }
        static UnityWebRequest Request96(string url,string key=null,byte[] photo=null){
            var req=new UnityWebRequest(url,photo==null?"GET":"POST");
            req.downloadHandler=new DownloadHandlerBuffer();req.redirectLimit=0;req.timeout=photo==null?12:28;
            if(key!=null)req.SetRequestHeader("Authorization","Bearer "+key);
            if(photo!=null){
                req.uploadHandler=new UploadHandlerRaw(photo);req.useHttpContinue=false;
                req.SetRequestHeader("Content-Type","image/png");
            }
            return req;
        }
        IEnumerator Connect96(){
            var origin=CloudProtocol96.Origin(address96);
            if(origin==""){message96="https://로 시작하는 실제 서버 기본 주소를 입력하세요.";yield break;}
            int gen=++generation96;
            session98="";legacy98=false;verified96="";waiting96=true;message96="검사 서버를 확인하고 있어요.";
            try{
                using(var req=Request96(origin+"/healthz")){
                    pending96=req;yield return req.SendWebRequest();
                    if(gen!=generation96)yield break;
                    pending96=null;
                    var h=Read96<QueueHealth96>(req);
                    if(h==null||h.status!="ok"||h.mode!="guides-and-inspection-queue"){
                        message96=req.responseCode==200?"사진 검사 기능이 켜진 서버가 아니에요.":Fault96(req.responseCode);yield break;
                    }
                    address96=verified96=origin;
                    
                    libraryInput=origin;StartCoroutine(RefreshLibrary(origin,true));
                    yield return LoginAuto98(origin,gen);
                }
            }finally{if(gen==generation96){waiting96=false;pending96=null;}}
            if(gen==generation96&&verified96!=""&&CloudProtocol96.Key(session98)&&page==Page.Link81&&cloud96)
                Run(Prepare81(false));
        }
        void Phone97(){
            var key=key81;
            var prepared=scene!=null&&scene.key==key&&!scene.Joined?scene:null;
            Go(Page.TruckBook);
            if(Has86(key)&&Enter86(Sheet86.Start))Run(Setup86(key,null,prepared));
        }
        void KeyStore97(string op){
            if(op=="clear"){session98=device96="";}
#if UNITY_ANDROID && !UNITY_EDITOR
            try{
                using(var player=new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using(var activity=player.GetStatic<AndroidJavaObject>("currentActivity"))
                using(var vault=new AndroidJavaClass(Picker96)){
                    if(op=="restore"){
                        var k=vault.CallStatic<string>("restore",activity,DefaultLibrary);
                        device96=CloudProtocol96.Key(k)?k:"";
                    }else if(op=="clear")vault.CallStatic("clear",activity);
                    else if(!vault.CallStatic<bool>("remember",activity,DefaultLibrary,device96))message96="이번 실행에서만 키를 사용해요.";
                }
            }catch(Exception){message96="이 기기에 키를 저장할 수 없어요.";}
#endif
        }
        void Fail96(string text){message96=text;state96="failed";}
        IEnumerator Send96(){
            if(waiting96||!cloud96||selected39==null||info81==null)yield break;
            if(verified96==""){failure81="검사 화면으로 돌아가 다시 연결하세요.";yield break;}
            if(!legacy98&&Time.realtimeSinceStartupAsDouble>=expires98){
                int g=++generation96;waiting96=true;
                try{yield return LoginAuto98(verified96,g);}
                finally{if(g==generation96)waiting96=false;}
                if(g!=generation96)yield break;
                if(session98==""){failure81=message96;yield break;}
            }
            string key=session98,origin=verified96,stage=key81;
            if(!CloudProtocol96.Stage(stage)||stage!=info81.stage||BookStep.id!=stage||!CloudProtocol96.Key(key)||
               origin==""||CloudProtocol96.Origin(address96)!=origin){failure81="서버 연결과 기기 키를 확인해 주세요.";yield break;}
            byte[] png=Png81(selected39);
            if(png==null||png.Length>8388608||Math.Min(selected39.width,selected39.height)<128||
               Math.Max(selected39.width,selected39.height)>6*Math.Min(selected39.width,selected39.height)){
                failure81="작거나 긴 사진이에요. 조립체 전체가 보이도록 다시 찍어 주세요.";yield break;
            }
            byte[] hash;
            using(var digest=System.Security.Cryptography.SHA256.Create())hash=digest.ComputeHash(png);
            if(Same81(signature81,hash)){failure81="이전과 같은 사진이에요. 새로 촬영해 주세요.";yield break;}
            int gen=++generation96;
            waiting96=true;state96="sending";message96="선택한 한 장을 전송하고 있어요.";
            Discard81(ref picture81);picture81=selected39;selected39=null;photoReady39=false;failure81="";
            Go(Page.Link81);
            string url=origin+"/v1/inspections";
            try{
                QueueReply96 job;
                using(var req=Request96(url+"?product=31146&step="+stage,key,png)){
                    pending96=req;yield return req.SendWebRequest();
                    if(gen!=generation96)yield break;pending96=null;
                    job=Read96<QueueReply96>(req);
                    if(req.responseCode!=202||!CloudProtocol96.Created(job)){
                        if(req.responseCode==401||req.responseCode==403){session98=verified96="";if(legacy98)KeyStore97("clear");}
                        Fail96(req.responseCode==202?"검사 접수 번호를 확인할 수 없어요.":Fault96(req.responseCode));yield break;
                    }
                }
                png=null;state96="queued";message96="접수 완료 · 학과 서버의 처리 순서를 기다려요.";
                double until=Time.realtimeSinceStartupAsDouble+900;
                int failures=0;
                while(Time.realtimeSinceStartupAsDouble<until){
                    yield return new WaitForSecondsRealtime(5);
                    if(gen!=generation96)yield break;
                    using(var req=Request96(url+"/"+job.id,key)){
                        pending96=req;yield return req.SendWebRequest();
                        if(gen!=generation96)yield break;pending96=null;
                        if(req.result!=UnityWebRequest.Result.Success){
                            if((req.responseCode==0||req.responseCode==429||req.responseCode>=500)&&++failures<=3){
                                message96="결과 조회를 다시 시도해요. 사진은 다시 보내지 않아요.";continue;
                            }
                            Fail96(Fault96(req.responseCode));yield break;
                        }
                        failures=0;
                        state96=CloudProtocol96.State(Read96<QueueReply96>(req),job.id,stage);
                        if(BookStep.id!=stage||step81!=bookIndex){Fail96("단계가 달라 결과를 표시할 수 없어요.");yield break;}
                        switch(state96){
                            case "queued":continue;
                            case "running":message96="학과 서버가 사진과 정상 모형을 비교하고 있어요.";continue;
                            case "normal":signature81=hash;message96="사진에 보이는 조립 상태를 설명서와 한 번 더 확인하세요.";yield break;
                            case "error":signature81=hash;message96="이 단계의 부품을 하나씩 돌려 보세요. 오류 위치는 직접 비교해 주세요.";yield break;
                            case "retake":message96="손을 치우고 조립체 전체가 보이도록 각도를 바꿔 찍으세요.";yield break;
                            case "expired":Fail96("검사 시간이 지났어요. 다시 접수해 주세요.");yield break;
                            case "unavailable":Fail96("서버가 판정하지 못했어요. 조립 오류로 처리하지 않았어요.");yield break;
                            default:Fail96("다른 작업이거나 확인할 수 없는 결과예요.");yield break;
                        }
                    }
                }
                Fail96("결과 대기 시간이 지났어요. 접수 상태를 확인하세요.");
            }finally{
                if(gen==generation96){
                    waiting96=false;pending96=null;
                    if(state96=="sending"||state96=="queued"||state96=="running")Fail96("검사가 중단됐어요.");
                }
            }
        }
        void Again96(){
            failure81="";OpenPhoto39(Purpose81,key81,Page.Link81);
        }
        string pickOrigin96="";
        const string Picker96="org.ppriboo.yaneodo.DeviceKey96";
        void PickKey96(){
#if UNITY_ANDROID && !UNITY_EDITOR
            pickOrigin96=verified96;
            device96="";
            try{
                using(var player=new AndroidJavaClass("com.unity3d.player.UnityPlayer"))
                using(var activity=player.GetStatic<AndroidJavaObject>("currentActivity"))
                using(var picker=new AndroidJavaClass(Picker96))
                    picker.CallStatic("pick",activity,gameObject.name);
            }catch(Exception){message96="파일을 열 수 없어요. 기기 키를 직접 입력하세요.";}
#endif
        }
        [UnityEngine.Scripting.Preserve]
        public void KeyReceived96(string ticket){
#if UNITY_ANDROID && !UNITY_EDITOR
            if(!int.TryParse(ticket,out int id))return;
            string key=null;
            try{using(var picker=new AndroidJavaClass(Picker96))key=picker.CallStatic<string>("take",id);}catch(Exception){}
            if(!cloud96||page!=Page.Link81||state96!=""||pickOrigin96==""||pickOrigin96!=verified96)return;
            pickOrigin96="";
            device96=CloudProtocol96.Key(key)?key:"";
            message96=device96==""?"기기 키 파일을 다시 선택해 주세요.":"기기 등록을 마쳤어요.";
            if(device96!=""){session98=device96;KeyStore97("remember");Run(Prepare81(false));}
#endif
        }
        void CloudPage96(){
            Header(partTitle,Page.TruckBook,false);
            if(page!=Page.Link81)return;
            Label(20,72,350,27,"31146    /    통합 모델 V5",15,teal,true);
            if(state96==""){
                bool online=verified96!=""&&!waiting96&&(legacy98||session98!="");
                bool enrolled=CloudProtocol96.Key(session98);
                Label(20,108,350,45,"부품 사진 검사",26,ink,true);
                Card(new Rect(20,178,350,201),Color.white);
                Label(38,191,315,35,"서버 검사",21,ink,true);
                Label(38,232,315,63,online?(enrolled?"조립 사진을 정상 모형과 비교해요.":"처음 한 번만 기기 키 파일을 선택하세요. 이 기기에 암호화해 저장해요."):message96,15,muted);
                if(Btn(new Rect(35,305,320,54),waiting96?"연결 중…":!online?"다시 연결":enrolled?"서버로 검사":"기기 키 파일 선택",null,null,!waiting96)){
                    if(!waiting96){if(!online)StartCoroutine(Connect96());else if(!enrolled)PickKey96();else Run(Prepare81(false));}
                    return;
                }
                if(Btn(new Rect(20,401,350,56),"휴대폰 검사",pale,teal)){Phone97();return;}
                Label(25,465,340,52,"인터넷 없이 검사해요. 사진은 휴대폰에만 남아요.",15,muted);
                Label(22,530,346,63,failure81!=""?failure81:online?message96:"",14,muted);
                if(enrolled&&Btn(new Rect(20,height-75,350,43),"이 기기에서 인증 정보 지우기",Color.white,muted,!waiting96)){
                    KeyStore97("clear");message96="인증 정보를 지웠어요.";
                }
                return;
            }
            bool ok=state96=="normal",error=state96=="error";
            Label(20,106,350,42,waiting96?"사진 검사 중":ok?"정상으로 판정했어요":error?"조립 오류가 의심돼요":state96=="retake"?"다른 각도가 필요해요":"판정을 받지 못했어요",22,error?coral:ink,true);
            Picture(new Rect(20,157,350,height-504),picture81);
            Label(20,height-335,350,74,message96,16,muted);
            if(waiting96){
                Label(20,height-247,350,75,"확인을 중단해도 이미 접수한 사진은 서버에서 처리될 수 있어요.",14,muted);
                Primary("결과 확인 중단",()=>{Stop96();Fail96("결과 확인을 중단했어요.");});return;
            }
            if((error||ok)&&info81.parts.Length>0){
                int count=info81.parts.Length;
                part96%=count;
                Label(20,height-254,350,31,"설명서 부품  "+info81.parts[part96]+"    ·    "+(part96+1)+" / "+count,16,ink,true);
                if(Btn(new Rect(20,height-215,162,46),"다른 부품",Color.white,teal,count>1))part96=(part96+1)%count;
                if(Btn(new Rect(192,height-215,178,46),"3D 조립 방법",pale,teal))Run(Place81(part96));
            }
            if(Btn(new Rect(20,height-145,170,44),"검사 방법",Color.white,ink)){
                state96=message96=failure81="";Discard81(ref picture81);return;
            }
            if(Btn(new Rect(200,height-145,170,44),"설명서 보기",Color.white,teal)){Go(Page.TruckBook);return;}
            if(ok)Primary("직접 확인했어요  ·  다음 단계",Next81);
            else Primary(error?"수정 후 다시 검사":"다시 촬영하거나 선택",Again96);
        }
    }
}
