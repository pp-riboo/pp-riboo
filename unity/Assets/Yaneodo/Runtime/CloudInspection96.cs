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
        // The cloud verdict is authoritative. A position is a second, on-device estimate.
        sealed class Site99 {
            public int index;
            public byte[] overlay;
        }
        System.Collections.Generic.List<Site99> sites99;
        int selected99;
        // A part number can occur twice. Retain the selected stage slot, not just the number.
        int tracked100=-1,seen100;
        string stage100;
        bool Tracking100=>cloud96&&tracked100>=0&&key81==stage100&&before81!=null&&oldMask86!=null;
        bool Located100=>cloud96&&state96=="error"&&sites99!=null&&mask81!=null&&picture81!=null;
        bool Repeat100=>Located100||Tracking100;
        void ClearTrack100(){
            if(tracked100<0)return;
            tracked100=-1;stage100=null;firstSignature81=null;split81=false;
            Discard81(ref before81);Discard81(ref oldMask86);
        }
        void BeginPhoto100(){
            if(Located100){
                ClearTrack100();
                tracked100=part96;stage100=key81;firstSignature81=signature81;
                before81=picture81;picture81=null;
                oldMask86=mask81;mask81=null;oldSpot81=spot81;
            }
            split81=false;Reset99();
        }
        void Reset99(){
            sites99=null;selected99=part96=0;
            Discard81(ref mask81);
            showMask81=true;zoom81=false;
        }
        static int Level99(Reading86 reading,byte[] image,int slot,int quantile){
            int n=0;var hist=new int[256];
            for(int j=385;j<Frame86.Pixels-385;j++){
                var a=reading.owners;
                if(a[j]!=slot||a[j-1]!=slot||a[j+1]!=slot||a[j-384]!=slot||a[j+384]!=slot)continue;
                hist[(image[3*j]+image[3*j+1]+image[3*j+2])/3]++;n++;
            }
            if(n<40)return -1;
            int sum=0;
            for(int i=0;i<256;i++){sum+=hist[i];if(sum*100>=quantile*n)return i;}
            return -1;
        }
        static System.Collections.Generic.List<Site99> Locate99(PhoneModel86 model,PhoneMesh86 mesh,byte[] pixels,Reading86 read){
            var result=new System.Collections.Generic.List<Site99>();
            if(!read.Alert&&!read.Ready)return result;
            var slots=mesh.slots;
            if(read.Alert&&read.Index>=0&&read.Index<slots.Length&&slots[read.Index]>0&&read.overlay!=null)
                result.Add(new Site99{index=read.Index,overlay=read.overlay});
            for(int i=0;i<slots.Length&&result.Count<6;i++){
                int slot=slots[i];
                if(slot<1||read.Alert&&i==read.Index)continue;
                var color=mesh.scene.parts[slot-1].color;
                if(color.Length<3||Math.Min(color[0],Math.Min(color[1],color[2]))<.39f||
                  Math.Abs(color[0]-color[1])>.04f||Math.Abs(color[0]-color[2])>.04f)continue;
                int upper=Level99(read,pixels,slot,75);
                if(upper<0)continue;
                int area=read.Visible(slot);
                for(int j=0;j<slots.Length;j++){
                    int other=slots[j];
                    if(other<1||i==j||read.Visible(other)<2*area)continue;
                    var b=mesh.scene.parts[other-1].color;
                    if(b.Length<3||Math.Abs(b[0]-color[0])+Math.Abs(b[1]-color[1])+Math.Abs(b[2]-color[2])>.03f)continue;
                    int anchor=Level99(read,pixels,other,50);
                    if(anchor<90||2*upper>=anchor)continue;
                    var overlay=model.Draw(mesh.Subject(i),read,-1);
                    if(overlay!=null)result.Add(new Site99{index=i,overlay=overlay});
                    break;
                }
            }
            result.Sort((a,b)=>a.index.CompareTo(b.index));
            return result;
        }
        void Select99(int n){
            selected99=n;var site=sites99[n];
            part96=site.index;
            Discard81(ref mask81);
            mask81=Frame86.FromRGBA(site.overlay);
            spot81=Region81(mask81);showMask81=true;
        }
        IEnumerator Find99(int gen,string stage){
            int prior=Tracking100?tracked100:-1;
            bool verify=state96=="normal"&&prior>=0;
            // Until both checks succeed, never expose a confirmed correction or Next.
            if(verify)state96="retake";
            message96=verify?"서버 판정은 정상이에요. 고친 자리를 다시 찾고 있어요.":"서버에서 차이를 찾았어요. 사진에 부품 위치를 맞추고 있어요.";
            yield return null;
            if(gen!=generation96||picture81==null||page!=Page.Link81)yield break;
            PhoneModel86 model=null;Color32[] colors=null;
            int w=picture81.width,h=picture81.height;
            string unclear=verify?"서버 판정은 정상이지만 고친 자리를 확인하기 어려워요. 해당 부품과 조립체 전체가 보이게 다시 찍어 주세요.":"위치를 특정하기 어려워요. 다른 각도에서 찍거나 부품별로 비교해 주세요.";
            message96=unclear;
            try{
                if(index86==null)index86=PhoneModel86.Index();
                model=new PhoneModel86(stage.Split('-')[0],index86);
                colors=picture81.GetPixels32();
            }catch(Exception){yield break;}
            var reference=scene;
            message96="사진에서 부품 위치를 찾고 있어요.";
            var task=System.Threading.Tasks.Task.Run(()=>{
                var rgb=Frame86.Fit(colors,w,h);
                var mesh=model.FromReference(stage,reference);
                var read=model.Check(mesh,rgb,verify?prior:-1);
                var sites=Locate99(model,mesh,rgb,read);
                bool cleared=verify&&prior<mesh.slots.Length&&mesh.slots[prior]>0&&read.State==4&&
                    read.Index==prior&&read.overlay!=null&&sites.Count==0;
                return new {rgb,sites,cleared,read};
            });
            while(!task.IsCompleted)yield return null;
            if(gen!=generation96||!cloud96||key81!=stage||page!=Page.Link81||reference!=scene)yield break;
            if(task.IsFaulted||task.IsCanceled){message96=unclear;yield break;}
            var result=task.Result;
            if(verify){
                if(!Tracking100||tracked100!=prior||!result.cleared){message96=unclear;yield break;}
                Discard81(ref picture81);picture81=Frame86.FromRGB(result.rgb);
                mask81=Frame86.FromRGBA(result.read.overlay);spot81=Region81(mask81);
                part96=prior;seen100=result.read.Seen;split81=showMask81=true;zoom81=false;
                state96="normal";yield break;
            }
            if(result.sites.Count==0){message96=unclear;yield break;}
            ClearTrack100();
            sites99=result.sites;
            Discard81(ref picture81);picture81=Frame86.FromRGB(result.rgb);
            Select99(Math.Max(0,sites99.FindIndex(site=>site.index==prior)));
        }
        void Cleared100(){
            Tag86(20,72,90,"서버 검사",good86,mint86);
            string count=seen100+" / "+info81.parts.Length+"곳 비교";
            Label(119,71,249,30,info81.manual>0?"설명서 "+info81.manual+"쪽   ·   "+count:count,14,muted,false,TextAnchor.MiddleRight);
            Label(20,108,350,41,Headline86(4),23,ink,true,left86);
            if(!PhotoComparison100(good86,out float y))return;
            Label(21,y+49,255,32,PartName86(part96),16,good86,true,left86);
            if(Btn(new Rect(273,y+47,97,36),"부품 보기",bg,teal)){Run(Place81(part96));return;}
            Label(21,y+82,349,58,Explain86(4),15,muted,false,TextAnchor.UpperLeft);
            if(Btn(new Rect(20,height-145,170,49),"설명서 보기",Color.white,teal)){Go(Page.TruckBook);return;}
            if(Btn(new Rect(200,height-145,170,49),"다시 찍기",Color.white,ink)){Again96();return;}
            Primary("직접 확인했어요  ·  다음 단계",Next81);
        }
        void Show99(){
            var area=new Rect(20,154,350,height-465);
            Detail81(area,picture81,zoom81?new Rect(0,0,1,1):spot81,showMask81?mask81:null);
            if(Btn(new Rect(20,height-303,169,38),zoom81?"위치 확대":"전체 사진",Color.white,teal))zoom81=!zoom81;
            if(Btn(new Rect(201,height-303,169,38),showMask81?"표시 숨기기":"표시 보기",Color.white,ink))showMask81=!showMask81;
            int count=sites99.Count;
            Label(20,height-262,350,34,"부품 "+info81.parts[part96]+"   ·   확인할 위치 "+(selected99+1)+" / "+count,17,coral,true);
            Label(20,height-229,350,36,"주황색은 예상 위치예요. 색과 방향을 확인하세요.",14,muted);
            if(Btn(new Rect(20,height-190,140,43),"다음 위치",pale,teal,count>1))Select99((selected99+1)%count);
            if(Btn(new Rect(170,height-190,200,43),"3D 수정 안내",teal,Color.white))Run(Place81(part96));
            if(Btn(new Rect(20,height-138,350,42),"설명서로 돌아가기",Color.white,ink)){Go(Page.TruckBook);return;}
            Primary("같은 자리 재검사",Again96);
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
            ClearTrack100();Reset99();Stop96();pickOrigin96="";cloud96=false;state96=message96="";part96=0;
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
            if(Same81(signature81,hash)||Same81(firstSignature81,hash)){failure81="이전과 같은 사진이에요. 새로 촬영해 주세요.";yield break;}
            BeginPhoto100();int gen=++generation96;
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
                            case "normal":
                                signature81=hash;
                                if(Tracking100)yield return Find99(gen,stage);
                                else message96="사진에 보이는 조립 상태를 설명서와 한 번 더 확인하세요.";
                                yield break;
                            case "error":signature81=hash;yield return Find99(gen,stage);yield break;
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
            if(!waiting96&&state96=="normal"&&Tracking100&&mask81!=null){Cleared100();return;}
            Label(20,72,350,27,"31146    /    서버 검사",15,teal,true);
            if(state96==""){
                bool online=verified96!=""&&!waiting96&&(legacy98||session98!="");
                bool enrolled=CloudProtocol96.Key(session98);
                Label(20,108,350,45,"부품 사진 검사",26,ink,true);
                Card(new Rect(20,178,350,201),Color.white);
                Label(38,191,315,35,"서버 검사",21,ink,true);
                Label(38,232,315,63,online?(enrolled?"서버가 오류를 판정하면 휴대폰에서 부품 위치를 찾아요.":"처음 한 번만 기기 키 파일을 선택하세요. 이 기기에 암호화해 저장해요."):message96,15,muted);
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
            if(error&&!waiting96&&sites99!=null){Show99();return;}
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
                ClearTrack100();Reset99();state96=message96=failure81="";Discard81(ref picture81);return;
            }
            if(Btn(new Rect(200,height-145,170,44),"설명서 보기",Color.white,teal)){Go(Page.TruckBook);return;}
            if(ok)Primary("직접 확인했어요  ·  다음 단계",Next81);
            else Primary(error?"수정 후 다시 검사":"다시 촬영하거나 선택",Again96);
        }
    }
}
