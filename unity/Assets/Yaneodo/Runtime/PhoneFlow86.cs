using System;
using System.Collections;
using System.IO;
using System.Threading.Tasks;
using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        enum Sheet86 { Start, Practice, Result, Search, Choices, Motion, Part, Point }
        Sheet86 sheet86;
        Page back86;
        PhoneIndex86 index86;
        PhoneModel86 phone86;
        PhoneMesh86 mesh86;
        Reading86 read86;
        Suggest86[] guesses86;
        readonly Texture2D[] thumb86=new Texture2D[3];
        Texture2D oldMask86;
        bool square86=true;
        bool local86,selecting86,example86,primarySample86,search86;
        int prior86=-1,manualIndex86,illustration86=-1,attempt86,chapterTab86;
        volatile int progress86,progressTotal86;
        byte[] held86;
        string chapter86="",task86="";
        string Busy86 => task86==""?"기기에서 사진을 비교하고 있어요.":task86;
        bool Supports86=>activeProduct!=null&&(activeProduct.destination=="kit"||activeProduct.product_number=="31146"||
            activeProduct.product_number=="31040"||activeProduct.product_number=="21340");
        static bool Has86(string k)=>k!=null&&(k.StartsWith("kit-")||k.StartsWith("truck-")||k.StartsWith("helicopter-")||
            k.StartsWith("car-")||k.StartsWith("comet-"));
        string Family86=>IsKit?"kit-"+activeProduct.product_number:activeProduct.product_number=="31146"?(chapterTab86==0?"truck":"helicopter"):
            activeProduct.product_number=="31040"?"car":"comet";
        static string Type86(string prefix)=>prefix.StartsWith("kit-")?"조립체":prefix=="truck"?"트럭":prefix=="helicopter"?"헬리콥터":prefix=="car"?"자동차":"혜성";
        static string Name86(string key){
            string[] fields=key.Split('-');
            if(fields[0]=="kit"&&fields.Length==3)return fields[1]+"  ·  앱 "+int.Parse(fields[2])+"단계";
            return Type86(fields[0])+" "+int.Parse(fields[1])+"단계";
        }
        bool HasPractice86(string key)=>index86!=null&&Array.IndexOf(index86.practice,key)>=0;
        int Index86(string key){
            if(activeProduct!=null){
                for(int i=0;i<activeProduct.count;i++)if(ProductStepKey(i)==key)return i;
                return -1;
            }
            if(key.StartsWith("truck-")||key.StartsWith("helicopter-"))
                return Array.FindIndex(arrivalIndex.steps,z=>z.id==key);
            return Array.FindIndex(pack.steps,s=>s.id==key);
        }
        void ClearOptions86(){
            guesses86=null;
            for(int i=0;i<thumb86.Length;i++)Discard81(ref thumb86[i]);
        }
        void ResetReview86(){
            EndLive86();CloseLens86();CloseSite87();lastPixels87=null;used87.Clear();openGuide81=false;
            sites99=null;selected99=0;practiceAlbum88=false;read86=null;result81=null;prior86=-1;attempt86=0;illustration86=-1;
            held86=signature81=firstSignature81=null;
            zoom81=split81=false;showMask81=true;failure81="";example86=false;
            Discard81(ref picture81);Discard81(ref mask81);Discard81(ref next81);
            Discard81(ref before81);Discard81(ref oldMask86);
        }
        void Release86(){
            if(!local86)return;
            ResetReview86();ClearOptions86();
            phone86=null;mesh86=null;selecting86=search86=primarySample86=false;
            chapter86=task86="";progress86=progressTotal86=0;
            source87="";local86=false;
        }
        bool Enter86(Sheet86 target){
            if(index86==null){
                try{index86=PhoneModel86.Index();}catch(Exception){notice="사진 검사 자료를 열 수 없어요.";return false;}
            }
            if(linked81)Release81();
            back86=page;partOrigin=page;local86=linked81=true;demo81=false;
            sheet86=target;chapterTab86=0;task86=failure81="";
            primarySample86=target==Sheet86.Practice;search86=target==Sheet86.Search;
            Go(Page.Link81);return true;
        }
        void Start86(string key){
            if(!Has86(key)||!Enter86(Sheet86.Start))return;
            Run(Setup86(key));
        }
        void Practice86(){
            if(!Enter86(Sheet86.Practice))return;
            string first=IsKit?Array.Find(index86.practice,k=>k.StartsWith(Family86+"-",StringComparison.Ordinal)):Family86=="truck"?"truck-14":Family86=="car"?"car-08":"comet-04";
            if(first==null){Go(back86);notice="이 작품의 연습 사진은 아직 없어요.";return;}
            Run(Setup86(first));
        }
        void Finder86(){
            int chapter=page==Page.KitGrid?gridOffset:0;
            if(!Enter86(Sheet86.Search))return;
            if(IsTruck&&chapter>=truckCount)chapterTab86=1;
            partTitle="사진으로 단계 찾기";
        }
        bool NeedPhone86(string prefix){
            if(phone86!=null&&phone86.chapter==prefix)return true;
            try{phone86=new PhoneModel86(prefix,index86);}
            catch(Exception){failure81="검사 자료가 없어 사진을 비교할 수 없어요.";return false;}
            return true;
        }
        IEnumerator Setup86(string key,byte[] reuse=null,AssemblyScene ready=null,bool openCamera=false){
            ResetReview86();ClearOptions86();
            Discard81(ref diagram);scene=null;mesh86=null;
            key81=key;partTitle=Name86(key);manualIndex86=Index86(key);
            if(manualIndex86<0){failure81="설명서 단계를 찾을 수 없어요.";yield break;}
            chapter86=key.Substring(0,key.LastIndexOf('-'));task86="설명서와 3D 부품을 준비하고 있어요.";
            yield return null;
            if(!NeedPhone86(chapter86))yield break;
            var model=phone86;
            var work=Task.Run(()=>{
                if(ready!=null){
                    try{return model.FromReference(key,ready);}
                    catch(System.IO.InvalidDataException){/* Rebuild from original geometry below. */}
                }
                return model.Load(key);
            });
            while(!work.IsCompleted)yield return null;
            if(!local86||page!=Page.Link81||key81!=key)yield break;
            if(work.IsFaulted||work.IsCanceled){failure81="이 단계의 3D 자료를 열지 못했어요.";yield break;}
            mesh86=work.Result;scene=mesh86.scene;info81=mesh86.entry;
            partAnswer=null;defaultYaw=scene.yaw;defaultPitch=scene.pitch;
            diagram=PartTexture(scene.Preview(0,true));
            LoadOrigins86(key);
            mode81="first";last81="";failure81="";search86=false;task86="";
            if(reuse!=null)yield return Inspect86(reuse,false);
            else if(openCamera)Select86(false);
        }
        void Select86(bool album){
            failure81="";ClearTicket81();selecting86=album;square86=!album;
            OpenPhoto39(Purpose81,search86?"":key81,Page.Link81);
            selecting86=false;
            if(album)PickLocal81();
        }
        void Shoot86(){
            if(!linked81||!local86)return;
            if(example86){
                int which=prior86>=0?2:illustration86==0?1:0;
                if(page!=Page.Link81)Go(Page.Link81);
                Run(PracticePhoto86(which));return;
            }
            Select86(false);
        }
        IEnumerator PracticePhoto86(int image){
            if(mesh86==null||!HasPractice86(key81)||image<0||image>2)yield break;
            if(image!=2){ResetReview86();example86=true;}
            if(image==2&&(!example86||prior86<0))yield break;
            task86="합성 사진을 기기에서 읽고 있어요.";yield return null;
            var texture=Decode81(PhoneModel86.ReadAsset((key81.StartsWith("kit-")?"Kit88/":"Phone86/")+"Examples/"+key81+"_"+image));
            var rgb=Frame86.Fit(texture.GetPixels32(),texture.width,texture.height);
            Destroy(texture);illustration86=image;
            yield return Inspect86(rgb,true);
        }
        IEnumerator ReadPhoto86(){
            if(selected39==null||!photoReady39){failure81="먼저 사진을 선택해 주세요.";yield break;}
            int rev=photoRevision39;
            failure81="";task86="사진의 방향과 크기를 맞추고 있어요.";
            yield return null;
            var colors=selected39.GetPixels32();int w=selected39.width,h=selected39.height;
            bool crop=square86;
            string fingerprint="";
            var job=Task.Run(()=>{
                fingerprint=CaptureGuard87.Source(colors,w,h);
                return Frame86.Fit(colors,w,h,crop);
            });
            while(!job.IsCompleted)yield return null;
            if(!local86||rev!=photoRevision39)yield break;
            if(job.IsCanceled||job.IsFaulted){failure81="이미지가 너무 작아요. 다시 선택해 주세요.";yield break;}
            source87=fingerprint;
            if(sheet86==Sheet86.Point)yield return CompareSite87(job.Result,true);
            else if(search86)yield return FindStep86(job.Result);
            else yield return Inspect86(job.Result,false);
        }
        IEnumerator FindStep86(byte[] rgb){
            if(!NeedPhone86(Family86))yield break;
            int rev=photoRevision39;var model=phone86;
            progress86=progressTotal86=0;task86="비슷한 단계를 찾고 있어요.";
            stopFind88=false;
            var find=Task.Run(()=>model.Search(rgb,(n,total)=>{if(n>progress86)progress86=n;progressTotal86=total;},()=>stopFind88));
            while(!find.IsCompleted)yield return null;
            progress86=progressTotal86=0;
            if(!local86||rev!=photoRevision39||!search86)yield break;
            if(stopFind88){task86="";failure81="검색을 멈췄어요. 다시 찾거나 사진을 바꿔 보세요.";yield break;}
            if(find.IsFaulted||find.IsCanceled){failure81="사진을 비교하지 못했어요. 각도를 바꿔 주세요.";yield break;}
            ClearOptions86();guesses86=find.Result;
            for(int i=0;i<guesses86.Length;i++)thumb86[i]=PartTexture(guesses86[i].thumbnail);
            Discard81(ref picture81);picture81=Frame86.FromRGB(rgb);held86=rgb;
            Discard81(ref selected39);photoReady39=false;
            task86="";sheet86=Sheet86.Choices;Go(Page.Link81);
        }
        IEnumerator Inspect86(byte[] pixels,bool example){
            if(!local86||mesh86==null||phone86==null||pixels==null||example!=example86)yield break;
            var m=mesh86;var model=phone86;int rev=photoRevision39,prior=prior86;
            byte[] digest;
            using(var calc=System.Security.Cryptography.SHA256.Create())digest=calc.ComputeHash(pixels);
            if(Same81(digest,signature81)||Same81(digest,firstSignature81)||(!example&&used87.Contains(source87,pixels))){
                failure81="같은 사진이에요. 지금 모습을 다시 찍어 주세요.";yield break;
            }
            task86=prior>=0?"앞에서 표시한 자리를 다시 보고 있어요.":"사진과 이 단계의 3D를 맞추고 있어요.";
            bool candidates=!example&&!practiceAlbum88&&!ReferenceNotes88.IsExample(source87)&&prior<0;
            System.Collections.Generic.List<Site99> found=null;
            var check=Task.Run(()=>{
                var reading=model.Check(m,pixels,prior);
                if(candidates&&reading.State==2&&reading.overlay!=null){
                    try{found=Locate99(model,m,pixels,reading);}
                    catch(Exception){found=null;} // A missing alternative never invalidates the primary reading.
                }
                return reading;
            });
            while(!check.IsCompleted)yield return null;
            if(!local86||rev!=photoRevision39||m!=mesh86)yield break;
            if(check.IsFaulted||check.IsCanceled){failure81="사진 분석을 마치지 못했어요. 밝은 곳에서 다시 찍어 주세요.";yield break;}
            var r=check.Result;
            if(prior>=0&&r.Index!=prior){failure81="이전 위치를 확인할 수 없어요.";yield break;}
            sites99=found;selected99=0;
            if(r.State==2){
                prior86=r.Index;firstSignature81=digest;last81=info81.ids[r.Index];
            }
            if(prior>=0&&before81==null&&mask81!=null&&picture81!=null){
                before81=picture81;picture81=null;
                oldMask86=mask81;mask81=null;oldSpot81=spot81;
            }
            if(!example){used87.Add(source87,pixels);practiceAlbum88|=ReferenceNotes88.IsExample(source87);}
            lastPixels87=pixels;
            read86=r;signature81=digest;attempt86++;
            Discard81(ref mask81);Discard81(ref picture81);Discard81(ref next81);
            mask81=Frame86.FromRGBA(r.overlay);
            picture81=Frame86.FromRGB(pixels);held86=null;
            spot81=Region81(mask81);zoom81=r.Alert;showMask81=true;split81=before81!=null&&r.State==4;
            int focus=r.Index>=0?r.Index:r.Prompt;
            if(focus<0||focus>=m.slots.Length||m.slots[focus]<1)focus=Array.FindIndex(m.slots,n=>n>0);
            inspectFocus81=focus;
            if(!r.Ready&&focus>=0){
                var guide=Task.Run(()=>{m.scene.Prepare(focus);return m.scene.Preview(0,true);});
                while(!guide.IsCompleted)yield return null;
                if(!local86||rev!=photoRevision39||m!=mesh86)yield break;
                if(!guide.IsFaulted&&!guide.IsCanceled)next81=PartTexture(guide.Result);
            }
            result81=new Check81{index=r.Index,state=r.Alert?"REVIEW":r.Ready?"QUIET":"UNCERTAIN",part=last81,automatic=false};
            Discard81(ref selected39);photoReady39=false;failure81="";task86="";
            if(sites99!=null&&sites99.Count>1)Select99(0);
            sheet86=Sheet86.Result;Go(Page.Link81);
        }
        void Choose86(string key){
            var rgb=held86;if(rgb==null)return;
            sheet86=Sheet86.Start;search86=false;
            Run(Setup86(key,rgb));
        }
        void Return86(){
            if(sheet86==Sheet86.Motion){CloseMotion86();return;}
            if(sheet86==Sheet86.Point){CloseSite87();sheet86=Sheet86.Part;return;}
            if(sheet86==Sheet86.Part){if(listParts88){listParts88=false;return;}ExitLens86();return;}
            if(sheet86==Sheet86.Choices){
                ClearOptions86();held86=null;Discard81(ref picture81);sheet86=Sheet86.Search;return;
            }
            if(sheet86==Sheet86.Result){
                bool practice=example86;ResetReview86();sheet86=practice||primarySample86?Sheet86.Practice:Sheet86.Start;return;
            }
            if(sheet86==Sheet86.Practice&&!primarySample86){sheet86=Sheet86.Start;return;}
            Go(back86);
        }
        void Confirm86(){
            if(read86==null||!read86.Ready||mesh86==null||manualIndex86<0||Index86(key81)!=manualIndex86)return;
            if(Training88&&activeProduct!=null)previewId=activeProduct.id;
            bool truck=chapter86=="truck"||chapter86=="helicopter";
            int total=truck?arrivalIndex.steps.Length:chapter86.StartsWith("kit-")?activeProduct.count:pack.steps.Length;
            if(manualIndex86+1>=total){
                if(Training88||activeProduct==null)Go(ProductBack);else FinishManual();return;
            }
            if(chapter86.StartsWith("kit-"))OpenProductStep(manualIndex86+1);
            else if(truck)OpenBookStep(manualIndex86+1);
            else OpenOfflineStep(manualIndex86+1);
        }
        void GoToManual86(int index){
            if(index<0)return;
            if(activeProduct!=null){previewId=activeProduct.id;OpenProductStep(index);}
            else if(chapter86=="truck"||chapter86=="helicopter")OpenBookStep(index);
            else OpenOfflineStep(index);
        }
    }
}
