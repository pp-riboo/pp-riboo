using System;
using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    [Serializable] public class KitStage
    {
        public string id;
        public int index,count,total;
        public bool joined;
    }

    public sealed partial class GuideExperience
    {
        const string ManualLink="https://www.lego.com/ko-kr/service/building-instructions/";
        CatalogEntry39 activeProduct;
        int kitIndex,gridOffset;
        bool pickingCheck;
        Texture2D kitImage;
        Page gridOrigin;
        Page ProductBack => activeProduct==null?Page.Home:Page.Product;
        bool IsKit => activeProduct.destination=="kit";
        bool IsTruck => activeProduct.destination=="truck";

        string previewId;
        bool Previewing => activeProduct!=null && previewId==activeProduct.id;
        void SaveTab(string category){
            PlayerPrefs.SetString("workshop.tab",category);
            PlayerPrefs.Save();
        }
        void RememberProject(string id,string category){
            if(PlayerPrefs.GetString("guide39.last")!=id||!PlayerPrefs.HasKey("workshop.order."+id)){
                int order=PlayerPrefs.GetInt("workshop.sequence")+1;
                PlayerPrefs.SetInt("workshop.sequence",order);
                PlayerPrefs.SetInt("workshop.order."+id,order);
            }
            PlayerPrefs.SetString("guide39.last",id);
            PlayerPrefs.SetString("workshop.last."+category,id);
            PlayerPrefs.SetString("workshop.tab",category);
            filter39=category;
            resumeLabel=null;
        }
        void FinishManual(){
            if(!Previewing){
                PlayerPrefs.SetInt("workshop.complete."+activeProduct.id,1);
                PlayerPrefs.Save();
            }
            Go(Page.Home);
        }
        void FirstPage(){
            if(SavedIndex(activeProduct)>0||Finished(activeProduct)||HasSession(activeProduct)&&SavedIndex(activeProduct)<0
               ||(IsTruck&&PlayerPrefs.GetInt(BookPosition+".page")>0))previewId=activeProduct.id;
            OpenProductStep(0);
        }
        void PreviewBar(){
            int saved=SavedIndex(activeProduct);
            bool complete=Finished(activeProduct);
            float y=height-62;
            Card(new Rect(10,y,370,56),pale);
            string back=complete?"완성 목록으로":saved<0?"이어서 만들기":StageLabel(saved)+" 복귀";
            if(Btn(new Rect(14,y+4,182,48),back,pale,teal)){
                previewId=null;
                if(complete)Go(Page.Home);else ResumeProduct();
                return;
            }
            if(Btn(new Rect(199,y+4,166,48),"여기부터 저장",Color.white,ink)){
                previewId=null;
                PlayerPrefs.SetInt("workshop.complete."+activeProduct.id,0);
                if(IsTruck)RememberBookStep(bookIndex,bookSheet);
                else OpenProductStep(IsKit?kitIndex:current);
            }
        }

        void ResumeProduct(){
            if(IsTruck){ResumeTruckBook();return;}
            int index=SavedIndex(activeProduct);
            if(!IsKit&&index<0&&!string.IsNullOrEmpty(savedSession))Run(Resume());
            else OpenProductStep(Math.Max(0,index));
        }

        string StageLabel(int index){
            return IsTruck?ManualStepTitle(arrivalIndex.steps[index]):(index+1)+"단계";
        }

        void ProductPage(){
            Header("레고  "+activeProduct.product_number,Page.Home,false);
            if(page!=Page.Product)return;
            var product=activeProduct;
            int saved=SavedIndex(product);
            bool complete=Finished(product),resume=saved>=0||HasSession(product);
            float y=height-341;
            Card(new Rect(20,73,350,y-92),Color.white);
            GUI.DrawTexture(new Rect(40,88,310,y-122),Artwork(product),ScaleMode.ScaleToFit);
            LikeButton(product,new Rect(319,77,46,46));
            Label(21,y,350,38,product.title,24,ink,true);
            Label(21,y+41,350,29,IsTruck?"트럭 63단계   ·   헬리콥터 33단계":
                IsKit?"앱 기준 "+product.count+"단계   ·   공식 설명서와 번호가 다를 수 있어요":
                product.count+"단계   ·   부품 검사와 3D 조립 안내",IsKit?13:14,muted);
            string action=complete?"완성한 작품 다시 보기":saved>=0?StageLabel(saved)+" 이어서":resume?"이어서 만들기":"1단계부터 조립";
            if(Btn(new Rect(20,y+85,350,56),action)){
                if(resume&&!complete)ResumeProduct();else FirstPage();
                return;
            }
            if(Btn(new Rect(20,y+154,170,51),"단계 찾기",Color.white,ink)){OpenKitGrid(false);return;}
            if(Btn(new Rect(200,y+154,170,51),"단계별 사진 검사",pale,teal)){if(Supports86)Choose94(-1);else OpenKitGrid(true);return;}
            if(Btn(new Rect(20,y+215,170,51),"조립 영상",Color.white,ink)){Run(OpenFilm());return;}
            if(Btn(new Rect(200,y+215,170,51),"자료와 도구",Color.white,ink)){Go(Page.ResourcesMenu);return;}
            if(!complete&&(saved>0||saved<0&&resume||IsTruck&&PlayerPrefs.GetInt(BookPosition+".page")>0)){
                if(Btn(new Rect(20,y+273,350,47),"1단계부터 보기  ·  저장 위치 유지",bg,teal))FirstPage();
            }else Label(20,y+274,350,43,complete?"다시 볼 때도 완성 기록을 유지해요.":"단계마다 설명서와 3D 안내를 볼 수 있어요.",14,muted,false,TextAnchor.MiddleCenter);
        }
        void ResourcesMenu(){
            Header("자료와 도구",Page.Product,false);
            if(page!=Page.ResourcesMenu)return;
            Label(20,85,350,40,activeProduct.title,21,ink,true);
            if(Btn(new Rect(20,144,350,52),"공식 설명서 열기 ↗",Color.white,teal))
                Application.OpenURL(ManualLink+activeProduct.product_number);
            if(IsKit){
                if(Btn(new Rect(20,208,350,52),"3D 모델 출처 ↗",Color.white,ink))Application.OpenURL(activeProduct.source);
                Label(20,278,350,75,"LDraw  ·  "+activeProduct.author+"  ·  CC BY 2.0",14,muted);
            }else if(Btn(new Rect(20,208,350,52),IsTruck?"부품 찾기와 전용 검사":"추가 검사 옵션",Color.white,ink))Go(IsTruck?Page.Arrival:Page.Detail);
            Primary("작품으로 돌아가기",()=>Go(Page.Product));
        }

        void OpenProductStep(int index){
            if(Finished(activeProduct))previewId=activeProduct.id;
            if(IsTruck){OpenBookStep(index);return;}
            if(!IsKit){OpenOfflineStep(index);return;}
            kitIndex=Mathf.Clamp(index,0,activeProduct.stages.Length-1);
            ReleaseKitImage();
            if(!Previewing){
                RememberProject(activeProduct.id,"lego");
                PlayerPrefs.SetInt("kit.step."+activeProduct.id,kitIndex);
                PlayerPrefs.Save();
            }
            Go(Page.KitGuide);
        }

        void ReleaseKitImage(){
            if(kitImage==null)return;
            Resources.UnloadAsset(kitImage);
            kitImage=null;
        }

        string ProductStepKey(int index)=>IsTruck?arrivalIndex.steps[index].id:IsKit?activeProduct.stages[index].id:pack.steps[index].id;
        void CheckProduct(int index){
            if(IsTruck){Choose94(index);return;}
            if(Supports86&&Has86(ProductStepKey(index))){Start86(ProductStepKey(index));return;}
            if(IsTruck){OpenBookStep(index);Start81(BookStep);return;}
            BeginParts(ProductStepKey(index),activeProduct.product_number+" · "+StageLabel(index));
        }
        void SelectGridStep(int index){
            if(pickOrbitNumber){StartStepOrbit(index);return;}
            if(pickingCheck)CheckProduct(index);
            else if(index==0)FirstPage();
            else OpenProductStep(index);
        }
        string stepInput="";
        bool numberPad;
        void OpenKitGrid(bool check){
            gridOrigin=page;pickingCheck=check;numberPad=false;pickOrbitNumber=false;
            int saved=page==Page.TruckBook?bookIndex:page==Page.KitGuide?kitIndex:Math.Max(0,SavedIndex(activeProduct));
            gridOffset=IsTruck?(saved>=truckCount?truckCount:0):saved/63*63;
            Go(Page.KitGrid);
        }
        void NumberPad(){
            int limit=IsTruck?(gridOffset==0?truckCount:activeProduct.count-truckCount):activeProduct.count;
            string caption=IsTruck?(gridOffset==0?"트럭":"헬리콥터"):activeProduct.title;
            Label(20,88,350,30,caption+"   ·   1 ~ "+limit+"단계",17,ink,true);
            Card(new Rect(20,139,350,75),Color.white);
            int.TryParse(stepInput,out int number);
            bool valid=number>0&&number<=limit;
            Label(25,139,340,75,stepInput==""?"단계 번호 입력":stepInput+"단계",24,valid?teal:muted,true,TextAnchor.MiddleCenter);
            Label(20,221,350,39,valid||stepInput==""?"":limit+" 이하의 숫자를 입력해 주세요.",15,coral,false,TextAnchor.MiddleCenter);
            float pitch=Mathf.Min((height-365)/4,86);
            for(int i=0;i<12;i++){
                string key=i==9?"목록":i==10?"0":i==11?"지우기":(i+1).ToString();
                if(!Btn(new Rect(20+i%3*120,262+i/3*pitch,110,pitch-9),key,i==9||i==11?pale:Color.white,ink))continue;
                if(i==9)numberPad=false;
                else if(i==11){if(stepInput.Length>0)stepInput=stepInput.Substring(0,stepInput.Length-1);}
                else if(stepInput.Length<3)stepInput+=key;
                return;
            }
            Primary(pickOrbitNumber?"3D로 보기":pickingCheck?"이 단계 사진 검사":"이 단계 열기",()=>{
                numberPad=false;SelectGridStep((IsTruck?gridOffset:0)+number-1);
            },valid);
        }
        void KitGridPage(){
            Header(pickOrbitNumber?"3D로 볼 단계":pickingCheck?"단계별 사진 검사":"단계 찾기",numberPad?Page.KitGrid:gridOrigin,false);
            if(page!=Page.KitGrid)return;
            if(numberPad){NumberPad();return;}
            int count=activeProduct.count;
            bool paged=count>63;
            int pivot=IsTruck?truckCount:63;
            int saved=SavedIndex(activeProduct);
            Label(20,71,218,45,activeProduct.title,17,ink,true,TextAnchor.MiddleLeft);
            if(Btn(new Rect(239,71,131,45),"번호 입력",pale,teal)){stepInput="";numberPad=true;return;}
            if(paged){
                for(int i=0;i<2;i++){
                    int start=i==0?0:pivot;
                    bool selected=gridOffset==start;
                    string label=IsTruck?(i==0?"트럭":"헬리콥터"):(i==0?"1 ~ 63단계":"64 ~ "+count+"단계");
                    if(Btn(new Rect(20+180*i,126,170,44),label,selected?teal:Color.white,selected?Color.white:ink))gridOffset=start;
                }
            }
            float top=paged?181:132;
            int n=Math.Min(pivot,count-gridOffset);
            int columns=n>42?7:n>20?6:5;
            bool shortcut=saved>=gridOffset&&saved<gridOffset+n&&!Finished(activeProduct);
            float step=Mathf.Min(68,(height-top-86)/((n+columns-1)/columns));
            float width=356f/columns;
            for(int i=0;i<n;i++){
                int index=gridOffset+i;
                var rect=new Rect(20+i%columns*width,top+i/columns*step,width-6,step-6);
                int number=IsTruck?arrivalIndex.steps[index].manual_step:index+1;
                if(Btn(rect,number.ToString(),saved==index?ink:Color.white,saved==index?Color.white:ink)){
                    SelectGridStep(index);return;
                }
            }
            if(pickOrbitNumber){
                Primary("일반 단계 목록으로",()=>pickOrbitNumber=false);return;
            }
            if(Supports86){
                if(Btn(new Rect(20,height-78,169,52),"사진으로 찾기")){Finder86();return;}
                shortcut=false;
            }
            if(Btn(new Rect(Supports86?199:20,height-78,Supports86?171:shortcut?159:350,52),"3D로 찾기",pale,teal)){
                int index=gridOrigin==Page.TruckBook?bookIndex:gridOrigin==Page.KitGuide?kitIndex:gridOrigin==Page.Guide?current:saved;
                StartStepOrbit(index>=gridOffset&&index<gridOffset+n?index:gridOffset);
                return;
            }
            if(shortcut&&Btn(new Rect(188,height-78,182,52),StageLabel(saved)+(pickingCheck?" 검사":" 이어서"))){
                if(pickingCheck)CheckProduct(saved);else {previewId=null;ResumeProduct();}
            }
        }

        void KitPage(){
            var stage=activeProduct.stages[kitIndex];
            if(kitImage==null)kitImage=Resources.Load<Texture2D>("Workshop/"+stage.id);
            if(readingLarge){
                ReadLarge(kitImage,kitIndex,activeProduct.count,activeProduct.product_number+"   ·   "+stage.index+" / "+activeProduct.count+"단계",new Rect(0,0,1,1));return;
            }
            Header(activeProduct.title,Page.Product,false);
            if(page!=Page.KitGuide)return;
            Label(20,77,135,39,stage.index+" / "+activeProduct.count+"단계",17,ink,true);
            if(Btn(new Rect(147,70,116,44),"단계 영상",bg,teal)){Run(OpenFilm(kitIndex));return;}
            if(Btn(new Rect(265,70,105,44),"단계 찾기",bg,teal)){OpenKitGrid(false);return;}
            Card(new Rect(20,121,350,5),pale);
            Card(new Rect(20,121,350f*stage.index/activeProduct.count,5),teal);
            GuideImage(new Rect(20,144,350,height-385),kitImage);
            Label(20,height-230,350,33,GroupTitle88(stage),18,ink,true);
            Label(20,height-196,350,38,"현재 조립체 "+stage.total+"개 부품   ·   3D로 위치와 방향 확인",13,muted);
            string title=activeProduct.product_number+" · "+stage.index+"단계";
            if(Btn(new Rect(20,height-145,170,49),"3D 조립 보기",Color.white,ink))BeginParts(stage.id,title,true);
            if(Btn(new Rect(200,height-145,170,49),"사진 검사",pale,teal)){Start86(stage.id);return;}
            if(Btn(new Rect(20,height-78,108,52),"이전",Color.white,ink,kitIndex>0))OpenProductStep(kitIndex-1);
            bool last=kitIndex==activeProduct.count-1;
            if(Btn(new Rect(138,height-78,232,52),last?(Previewing?"목록으로":"완성 · 작품 목록"):"다음 단계")){
                if(last)FinishManual();else OpenProductStep(kitIndex+1);
            }
        }

        Page filmOrigin;
        bool filmFailed93;
        IEnumerator OpenFilm(int index=0){
            if(activeProduct==null||activeProduct.count<1){notice="목록에서 작품을 선택해 주세요.";yield break;}
            filmOrigin=page;filmFailed93=false;
            index=Mathf.Clamp(index,0,activeProduct.count-1);
            Go(Page.AssemblyFilm);
            VideoSize(512,512);
            string name=activeProduct.product_number+".mp4";
            string path=Application.streamingAssetsPath+"/Assembly/"+name;
            if(!path.Contains("://"))path="file://"+path;
            using(var request=UnityWebRequest.Get(path)){
                yield return request.SendWebRequest();
                if(request.result!=UnityWebRequest.Result.Success){filmFailed93=true;notice="영상을 열지 못했어요.";yield break;}
                string cache=Path.Combine(Application.temporaryCachePath,"workshop-"+name);
                File.WriteAllBytes(cache,request.downloadHandler.data);
                player.url=cache;
            }
            player.Prepare();
            float end=Time.realtimeSinceStartup+15;
            while(!filmFailed93&&!player.isPrepared&&Time.realtimeSinceStartup<end)yield return null;
            if(filmFailed93)yield break;
            if(player.isPrepared){
                if(index>0&&player.canSetTime)player.time=player.length*index/activeProduct.count;
                if(player.canSetPlaybackSpeed)player.playbackSpeed=guideSpeed;
                player.Play();Debug.Log("ASSEMBLY_FILM "+name+" "+index);
            }
            else {filmFailed93=true;notice="영상을 준비하지 못했어요. 3D 조립 보기를 이용해 주세요.";}
        }

        float PlaybackBar(float center,float progress,float left=20){
            int id=GUIUtility.GetControlID(FocusType.Passive);
            var area=new Rect(left,center-19,370-left,38);
            var e=Event.current;
            if(!busy&&e.type==EventType.MouseDown&&area.Contains(e.mousePosition))GUIUtility.hotControl=id;
            if(GUIUtility.hotControl==id&&(e.type==EventType.MouseDown||e.type==EventType.MouseDrag||e.type==EventType.MouseUp)){
                progress=Mathf.InverseLerp(left+10,360,e.mousePosition.x);
                if(e.type==EventType.MouseUp)GUIUtility.hotControl=0;
                e.Use();
            }
            float width=(350-left)*Mathf.Clamp01(progress);
            Card(new Rect(left+10,center-3,350-left,6),pale);
            if(width>0)Card(new Rect(left+10,center-3,width,6),teal);
            Card(new Rect(left+1+width,center-9,18,18),teal);
            Card(new Rect(left+7+width,center-3,6,6),Color.white);
            return progress;
        }

        void FilmPage(){
            Header("조립 영상",filmOrigin,false);
            if(page!=Page.AssemblyFilm)return;
            if(filmFailed93){
                Label(20,122,350,75,"영상을 불러오지 못했어요.\n설명서에서 3D 조립을 볼 수 있어요.",17,ink,true);
                Primary("이전 화면",()=>Go(filmOrigin));return;
            }
            if(!player.isPrepared||player.length<=0||player.frame<0){
                Label(20,120,350,56,"조립 영상을 준비하고 있어요",17,ink,true);return;
            }
            int index=Mathf.Clamp((int)(player.time*activeProduct.count/player.length),0,activeProduct.count-1);
            Label(20,78,350,36,activeProduct.title,22,ink,true);
            Label(20,120,350,32,"3D 조립 영상   ·   "+StageLabel(index),15,teal,true);
            Picture(new Rect(20,157,350,height-365),videoTexture);
            if(!player.isPrepared)return;
            float t=(float)player.time;
            float length=(float)player.length;
            float pos=PlaybackBar(height-179,t/Mathf.Max(1,length))*length;
            if(player.canSetTime&&Mathf.Abs(t-pos)>.01f)player.time=Mathf.Min(pos,Mathf.Max(0,length-.09f));
            if(Btn(new Rect(20,height-151,170,49),"처음부터",Color.white,ink)){player.time=0;player.Play();}
            if(Btn(new Rect(200,height-151,170,49),player.isPlaying?"일시 정지":"계속 재생",pale,teal)){
                if(player.isPlaying)player.Pause();else player.Play();
            }
            Primary(StageLabel(index)+" 설명서 열기",()=>{if(index==0&&filmOrigin==Page.Product)FirstPage();else OpenProductStep(index);});
        }
    }
}
