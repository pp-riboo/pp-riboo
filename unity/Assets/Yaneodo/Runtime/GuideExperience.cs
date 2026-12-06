using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.Video;

namespace Yaneodo {
 [Serializable] public sealed class LessonPack {public string id,title,product_number,source_url,content_version,resource_folder,media_folder,diagnostic_folder;public LessonStep[] steps;}
 [Serializable] public sealed class LessonStep {public string id,title,instruction,part_label,repair,model_key,normal,missing,video,animation_key;public int index,manual_page;public string[] part_ids,assembly_part_ids;public Bounds2D bbox;}
 [Serializable] public sealed class ArrivalIndex {public ArrivalStep[] steps;}
 [Serializable] public sealed class ArrivalStep {public string id,component,model_key,source_url,mapping_status,instruction;public int manual_step;public int[] pdf_pages;public string[] added_part_ids;public bool ai_enabled;}

 // The guide is the app's primary experience. Generated fixtures and real captures
 // use separate server session modes and can never share approval records.
 public sealed partial class GuideExperience:MonoBehaviour {
  enum Page {Home,Catalog,Arrival,ArrivalSteps,ArrivalModel,TruckBook,Detail,Steps,Guide,Capture,Result,Correction,AR,PhotoOverlay,FindPhoto,PaperGuide,PaperCheck,PaperAR,Video,CarVideo,Complete,Settings,TruckRepair,TruckParts,TruckManual,Step61,Repair61,Ar61,BasicBook,BasicLesson,RequiredParts,Quit}
  Page page=Page.Home;LessonPack pack;readonly ApiClient api=new ApiClient();Session session;Inspection inspection;
  ModelViewer viewer;CameraCapture camera;ArGuideController ar;VideoPlayer player;RenderTexture videoTexture;
  Texture2D photo,round,arrivalCover;Texture2D[] normals;Font font;GUIStyle text,button,input;bool fullVideo,styled,busy,demo=true,onDemand,origami,missingSample,assemblyView,modelProbe,importedPhoto,selectedFromGallery;int probeView;
  string notice="",parentId="",savedSession="";int current;float height,stepsDragUntil;Vector2 stepsScroll;
  ArrivalIndex arrivalIndex;ArrivalStep arrivalStep;Vector2 arrivalScroll;bool arrivalBottom;
  Color ink=new Color(.09f,.14f,.21f),muted=new Color(.42f,.47f,.53f),teal=new Color(.69f,.28f,.15f),pale=new Color(.98f,.90f,.84f),bg=new Color(.976f,.969f,.953f),coral=new Color(.81f,.28f,.20f);
  bool Car=>pack.id=="lego-31040-car";
  int Last=>pack.steps.Length-1;
  string SessionKey=>"guide.session."+pack.id;
  void SelectPack(bool car){pack=JsonUtility.FromJson<LessonPack>(Resources.Load<TextAsset>(car?"Car33/guide":"Guide30/guide").text);normals=new Texture2D[pack.steps.Length];for(int i=0;i<normals.Length;i++)normals[i]=Resources.Load<Texture2D>((car?"Car33":"Guide32")+"/"+Path.GetFileNameWithoutExtension(pack.steps[i].normal));session=null;inspection=null;current=0;modelProbe=false;stepsScroll=Vector2.zero;savedSession=PlayerPrefs.GetString(SessionKey,"");}
  LessonStep Step=>pack.steps[current];
  Issue CurrentIssue=>inspection!=null&&inspection.issues!=null&&inspection.issues.Length>0?inspection.issues[0]:null;
  bool Trial=>session!=null&&session.progression=="model_trial";
  string[] ProgressIds=>session==null?Array.Empty<string>():((demo?session.fixture_verified_step_ids:Trial?session.model_trial_verified_step_ids:session.verified_step_ids)??Array.Empty<string>());
  string RepairText=>CurrentIssue!=null?CurrentIssue.correction_text:Step.repair;
  void Awake() {
   Application.targetFrameRate=30;Screen.sleepTimeout=SleepTimeout.NeverSleep;
   SelectPack(true);
   arrivalCover=Resources.Load<Texture2D>("Truck31146/cover");if(arrivalCover==null)arrivalCover=Cover("Truck31146/front-preview");
   var arrivalJson=Resources.Load<TextAsset>("Truck31146/instruction-index");if(arrivalJson!=null)arrivalIndex=JsonUtility.FromJson<ArrivalIndex>(arrivalJson.text);
   font=Resources.Load<Font>("Fonts/NotoSansCJKkr-Regular");
   viewer=gameObject.AddComponent<ModelViewer>();viewer.Initialize();camera=gameObject.AddComponent<CameraCapture>();ar=FindFirstObjectByType<ArGuideController>();
   player=gameObject.AddComponent<VideoPlayer>();videoTexture=new RenderTexture(640,640,0);player.renderMode=VideoRenderMode.RenderTexture;player.targetTexture=videoTexture;player.isLooping=true;player.playOnAwake=false;player.audioOutputMode=VideoAudioOutputMode.None;
   player.errorReceived+=(v,message)=>{notice="영상을 열지 못했어요. 3D 안내로 확인해 주세요.";busy=false;};
   api.BaseUrl=PlayerPrefs.GetString("yaneodo.api_url","http://127.0.0.1:8000");savedSession=PlayerPrefs.GetString(SessionKey,"");
   LoadLibrarySettings();
   Debug.Log("GUIDE30_READY");
  }
  void Styles() {
   if(styled)return;round=new Texture2D(32,32,TextureFormat.RGBA32,false);var colors=new Color[1024];
   for(int y=0;y<32;y++)for(int x=0;x<32;x++){float dx=Mathf.Max(0,Mathf.Abs(x-15.5f)-7.5f),dy=Mathf.Max(0,Mathf.Abs(y-15.5f)-7.5f);colors[y*32+x]=new Color(1,1,1,Mathf.Clamp01(8.5f-Mathf.Sqrt(dx*dx+dy*dy)));}
   round.SetPixels(colors);round.Apply();
   text=new GUIStyle(GUI.skin.label){font=font,wordWrap=true,fontSize=16,padding=new RectOffset(0,0,0,0)};
   button=new GUIStyle(GUI.skin.button){font=font,fontSize=16,fontStyle=FontStyle.Bold,alignment=TextAnchor.MiddleCenter,wordWrap=true,border=new RectOffset(12,12,12,12),padding=new RectOffset(10,10,5,5)};
   button.normal.background=round;button.hover.background=round;button.active.background=round;button.focused.background=round;
   input=new GUIStyle(GUI.skin.textField){font=font,fontSize=15,padding=new RectOffset(12,12,12,12),border=new RectOffset(12,12,12,12)};input.normal.background=round;input.focused.background=round;input.normal.textColor=ink;input.focused.textColor=ink;styled=true;
  }
  void Label(float x,float y,float w,float h,string value,int size=16,Color? color=null,bool bold=false,TextAnchor align=TextAnchor.UpperLeft) {
   text.fontSize=size;text.normal.textColor=color??ink;text.fontStyle=bold?FontStyle.Bold:FontStyle.Normal;text.alignment=align;GUI.Label(new Rect(x,y,w,h),value,text);
  }
  void Card(Rect rect,Color color){GUI.DrawTexture(rect,Texture2D.whiteTexture,ScaleMode.StretchToFill,true,0,color,0,8);}
  bool Btn(Rect rect,string value,Color? fill=null,Color? fg=null,bool enabled=true) {
   bool old=GUI.enabled;GUI.enabled=enabled&&!busy;GUI.backgroundColor=fill??teal;button.normal.textColor=fg??Color.white;button.hover.textColor=button.normal.textColor;button.active.textColor=button.normal.textColor;
   bool clicked=GUI.Button(rect,value,button);GUI.backgroundColor=Color.white;GUI.enabled=old;return clicked;
  }
  void Primary(string label,Action action,bool enabled=true){if(Btn(new Rect(20,height-78,350,52),label,null,null,enabled))action();}
  void Secondary(float y,string label,Action action){if(Btn(new Rect(20,y,350,44),label,Color.white,ink))action();}
  void Header(string title,Page back,bool showSession=true) {
   if(Btn(new Rect(16,20,36,36),"<",Color.white,ink))Go(back);
   Label(63,25,245,30,title,18,null,true);if(Btn(new Rect(320,20,54,36),"설정",Color.white,muted))Go(Page.Settings);
   if(session!=null&&showSession) {Card(new Rect(20,68,86,24),demo?new Color(.93f,.90f,1):pale);Label(20,71,86,20,demo?"샘플 체험":modelProbe?"AI 합성 시험":"사진 확인",11,demo?new Color(.44f,.29f,.70f):teal,true,TextAnchor.MiddleCenter);Label(114,71,250,22,demo?"생성 이미지로 체험 · AI 판정 아님":modelProbe?"생성 렌더 입력 · 실제 신경망 추론":"안내와 사진을 함께 확인해 주세요",11,muted);}
  }
  void Picture(Rect r,Texture texture,Bounds2D box=null) {
   Card(r,new Color(.94f,.96f,.97f));if(texture==null)return;
   float ratio=Mathf.Min(r.width/texture.width,r.height/texture.height);var fit=new Rect(r.center.x-texture.width*ratio/2,r.center.y-texture.height*ratio/2,texture.width*ratio,texture.height*ratio);GUI.DrawTexture(fit,texture,ScaleMode.StretchToFill);
   if(box!=null){var b=new Rect(fit.x+box.x*fit.width,fit.y+box.y*fit.height,box.width*fit.width,box.height*fit.height);var old=GUI.color;GUI.color=coral;foreach(var edge in new[]{new Rect(b.x,b.y,b.width,2),new Rect(b.x,b.yMax-2,b.width,2),new Rect(b.x,b.y,2,b.height),new Rect(b.xMax-2,b.y,2,b.height)})GUI.DrawTexture(edge,Texture2D.whiteTexture);GUI.color=old;}
  }
  void OnGUI() {
   Styles();float scale=Screen.width/390f;height=Screen.height/scale;GUI.matrix=Matrix4x4.Scale(Vector3.one*scale);
   if((page!=Page.AR&&page!=Page.PaperAR&&page!=Page.Ar61)||ar==null||!ar.Active){GUI.color=bg;GUI.DrawTexture(new Rect(0,0,390,height),Texture2D.whiteTexture);GUI.color=Color.white;}
   if(page==Page.RequiredParts)RequiredPartsPage();else if(page==Page.BasicBook)BasicBookPage();else if(page==Page.BasicLesson)BasicLessonPage();else if(page==Page.Quit)QuitPage();else if(page==Page.Step61)StepGuide61();else if(page==Page.Repair61)RepairPage61();else if(page==Page.Ar61)ArPage61();
   switch(page){case Page.FindPhoto:FindPhotoPage39();break;case Page.PaperGuide:PaperPage39();break;case Page.PaperCheck:PaperCheck39();break;case Page.PaperAR:PaperArPage39();break;case Page.Home:Home();break;case Page.Catalog:Catalog();break;case Page.Arrival:Arrival();break;case Page.ArrivalSteps:ArrivalSteps();break;case Page.TruckBook:TruckBookPage();break;case Page.ArrivalModel:ArrivalModel();break;case Page.TruckRepair:TruckRepairPage();break;case Page.TruckParts:TruckPartsPage();break;case Page.TruckManual:TruckManualPage();break;case Page.Detail:Detail();break;case Page.Steps:Steps();break;case Page.Guide:GuidePage();break;case Page.Capture:CapturePage();break;case Page.Result:ResultPage();break;case Page.Correction:Correction();break;case Page.Video:VideoPage();break;case Page.CarVideo:CarVideoPage();break;case Page.AR:ArPage();break;case Page.PhotoOverlay:PhotoOverlayPage39();break;case Page.Complete:Complete();break;case Page.Settings:SettingsPage();break;}
   if(!string.IsNullOrEmpty(notice)){Card(new Rect(20,height-132,350,44),new Color(1,.95f,.83f));Label(30,height-126,330,34,notice,12,ink);}
   if(busy){GUI.color=new Color(.96f,.98f,1,.96f);GUI.DrawTexture(new Rect(0,0,390,height),Texture2D.whiteTexture);GUI.color=Color.white;Label(25,height/2-32,340,50,"잠깐만요, 확인하고 있어요",22,ink,true,TextAnchor.MiddleCenter);Label(35,height/2+24,320,45,"지금 단계와 사진을 연결하는 중이에요.",14,muted,false,TextAnchor.MiddleCenter);}
  }
  void Home(){Home39();}
  void Catalog(){Home39();}
  void Arrival() {
   Header("31146 조립 가이드",Page.Catalog,false);
   Picture(new Rect(20,82,350,160),arrivalCover);
   Label(20,254,350,34,"헬리콥터 운송 트럭",24,ink,true);
   Label(20,296,350,40,"트럭 63단계 · 헬리콥터 33단계",14,muted);
   if(Btn(new Rect(20,350,170,53),"조립 사진 → 설명서",pale,teal))StartTruckParts();
   if(Btn(new Rect(200,350,170,53),"낱개 부품 찾기",pale,teal))StartLoosePart();
   if(Btn(new Rect(20,417,170,45),"11 · 회색 모서리",Color.white,teal))Select61(11);
   if(Btn(new Rect(200,417,170,45),"40 · 빨간 덮개",Color.white,teal))Select61(40);
   if(developer39 && Btn(new Rect(20,469,350,35),"실사진 모델 점검",Color.white,muted))OpenPhoto39("assist","truck31146-real-review",Page.Arrival);
   Secondary(height-132,"전체 단계",()=>Go(Page.ArrivalSteps));
   Primary("설명서로 시작하기",()=>OpenBookStep(0));
  }
  void ArrivalSteps(){
   Header("31146 단계 둘러보기",Page.Arrival,false);
   Label(20,78,350,26,"트럭 63단계 · 헬리콥터 33단계",15,muted);
   if(Btn(new Rect(20,110,170,33),"트럭 처음",Color.white,teal))arrivalScroll=Vector2.zero;
   if(Btn(new Rect(200,110,170,33),"헬리콥터 처음",Color.white,teal))arrivalScroll=new Vector2(0,63*65);
   if(arrivalIndex==null||arrivalIndex.steps==null){Label(20,170,350,50,"단계 자료를 불러오지 못했어요.",16);return;}
   arrivalScroll=GUI.BeginScrollView(new Rect(20,156,350,height-305),arrivalScroll,new Rect(0,0,330,arrivalIndex.steps.Length*65));
   for(int i=0;i<arrivalIndex.steps.Length;i++){
    var row=arrivalIndex.steps[i];string name=(row.component=="truck"?"트럭":"헬리콥터")+" "+row.manual_step+"단계";
    if(Btn(new Rect(0,i*65,330,55),name+" · 설명서 "+row.pdf_pages[0]+"쪽"+(Reviewed61(row)?" · 사진 검사":string.IsNullOrEmpty(row.model_key)?"":" · 3D"),Color.white,Reviewed61(row)||!string.IsNullOrEmpty(row.model_key)?teal:ink,Time.unscaledTime>stepsDragUntil)){
     OpenBookStep(i);
    }
   }
   GUI.EndScrollView();
   if(Btn(new Rect(20,height-140,170,35),"이전 단계들",Color.white,teal))arrivalScroll.y=Mathf.Max(0,arrivalScroll.y-5*65);
   if(Btn(new Rect(200,height-140,170,35),"다음 단계들",Color.white,teal))arrivalScroll.y=Mathf.Min(Mathf.Max(0,arrivalIndex.steps.Length*65-(height-305)),arrivalScroll.y+5*65);
   Label(20,height-93,350,64,"모든 단계의 그림을 앱에서 넘겨 볼 수 있어요.",13,muted);
  }
  void ArrivalModel(){
   Header("트럭 "+arrivalStep.manual_step+"단계 · 3D",Page.TruckBook,false);
   string[] tips={"빨간 부품의 높은 쪽과 낮은 쪽을 확인해요.","긴 회색 판의 끝을 빨간 부품의 낮은 쪽에 끼워요.","뒤집은 뒤 검은 판을 회색 판 밑에 끼워요. 양 끝을 한 칸씩 남겨요."};
   Label(20,79,350,53,tips[arrivalStep.manual_step-1],17,ink,true);
   Picture(new Rect(20,145,350,Mathf.Min(260,height-420)),viewer.Texture);ViewerGestures39(new Rect(20,145,350,Mathf.Min(260,height-420)));
   float y=height-210;
   string[] designs={"4304","91988","2445"};
   string design=designs[arrivalStep.manual_step-1];
   if(Btn(new Rect(20,y-42,350,36),"이번 단계 부품 "+design+" 보기 ↗",Color.white,teal))PartLink(design);
   if(Btn(new Rect(20,y,109,38),"기본 각도",Color.white,teal))viewer.ResetView();
   if(Btn(new Rect(140,y,109,38),arrivalBottom?"윗면 보기":"아랫면 보기",Color.white,teal)){arrivalBottom=!arrivalBottom;viewer.FrameGuide(-48,arrivalBottom?-32:32);}
   if(Btn(new Rect(260,y,109,38),"완성 모습",Color.white,teal)){viewer.Lego.ManualPlayback=true;viewer.Lego.SetProgress(1);}
   if(Btn(new Rect(20,height-162,170,36),"동작 다시 보기",Color.white,teal)){viewer.Lego.ManualPlayback=false;viewer.Lego.Replay();}
   if(Btn(new Rect(200,height-162,170,36),"설명서 "+arrivalStep.pdf_pages[0]+"쪽",Color.white,ink))OpenTruckManual(arrivalStep,arrivalStep.pdf_pages[0],Page.ArrivalModel);
   if(Btn(new Rect(20,height-113,350,28),"내 사진 위에 겹쳐 보기",Color.white,teal))OpenPhotoOverlay(arrivalStep.model_key,"assemble",arrivalStep.added_part_ids,null,false,"31146 트럭 "+arrivalStep.manual_step+"단계",Page.ArrivalModel);
   Primary("조립한 모습 확인",()=>StartTruckPhoto(false));
  }
  void Detail() {
   Header("시작하기 전에",Page.Home,false);Picture(new Rect(20,78,350,165),normals[Last]);
   Label(20,260,350,34,pack.title,25,ink,true);Label(20,300,350,40,"LEGO "+pack.product_number+" · "+pack.steps.Length+"단계 · 3D 조립 안내",15,muted);
   Label(20,348,350,26,"어떻게 도와드릴까요?",18,ink,true);
   if(Btn(new Rect(20,386,350,48),"처음부터 · 매 단계 함께 확인",!onDemand?pale:Color.white,teal))onDemand=false;
   if(Btn(new Rect(20,446,350,48),"필요할 때 · 막힌 단계만 확인",onDemand?pale:Color.white,teal))onDemand=true;
   if(Btn(new Rect(20,508,Car?110:170,40),"전체 단계",Color.white,muted))Go(Page.Steps);
   if(Btn(new Rect(Car?140:200,508,Car?110:170,40),"설명서",Color.white,muted))Application.OpenURL(pack.source_url);if(Car&&Btn(new Rect(260,508,110,40),"조립 영상",Color.white,muted))Run(OpenCarVideo());
   Secondary(height-132,"사진 검사와 함께 시작 · 연구 서버",()=>Run(StartLesson(false)));
   Primary("설명서로 시작하기",()=>OpenOfflineStep(0));
  }
  void Progress(float y) {
   for(int i=0;i<pack.steps.Length;i++){bool done=session!=null&&Array.IndexOf(ProgressIds,pack.steps[i].id)>=0;Card(new Rect(20+i*(350f/pack.steps.Length),y,350f/pack.steps.Length-3,5),done?teal:i==current?new Color(.40f,.73f,.65f):new Color(.86f,.89f,.90f));}
  }
  void OpenOfflineStep(int index){
   current=Mathf.Clamp(index,0,Last);session=null;inspection=null;
   PlayerPrefs.SetInt("manual.step."+pack.id,current);PlayerPrefs.SetString("guide39.last",pack.id);
   PlayerPrefs.SetString("guide.mode."+pack.id,"manual");PlayerPrefs.Save();Go(Page.Guide);
  }
  void GuidePage() {
   Header(pack.title,Page.Detail);Progress(107);Label(20,127,350,22,$"STEP {current+1:00} / {pack.steps.Length:00}",12,teal,true);
   Label(20,154,350,40,Step.title,26,ink,true);Picture(new Rect(20,205,350,Mathf.Min(205,height-475)),normals[current]);
   float y=Mathf.Min(425,height-268);Label(20,y,350,52,LibraryText(pack.product_number,Step.id,Step.instruction),16);if(Btn(new Rect(20,y+50,350,35),"필요한 부품 보기 · "+Step.assembly_part_ids.Length+"개",Color.white,teal))OpenRequiredParts();
   if(Btn(new Rect(20,height-174,170,36),"움직임으로 보기",Color.white,teal))OpenMotion(true);
   if(Btn(new Rect(200,height-174,170,36),"단계 목록",Color.white,muted))Go(Page.Steps);
   if(session==null){
    if(current>0)Secondary(height-126,"이전 설명서 단계",()=>OpenOfflineStep(current-1));
    Primary(current<Last?"다음 설명서 단계":"전체 단계로",()=>{if(current<Last)OpenOfflineStep(current+1);else Go(Page.Steps);});
    return;
   }
   if(!onDemand&&Array.IndexOf(new[]{"car-step-05","car-step-12","car-step-17","car-step-21","comet-step-01","comet-step-03","comet-step-05"},Step.model_key)>=0)Secondary(height-126,"빠짐·위치·방향 함께 확인",()=>OpenPhoto39("assist",Step.model_key,Page.Guide));
   if(onDemand&&current<Last)Secondary(height-126,"검사 없이 다음 단계",()=>Run(Jump(current+1)));
   Primary(onDemand?"막힌 부분 확인하기":"조립했어요 · 사진 찍기",()=>BeginCapture(false));
  }
  void Steps() {
   Header("전체 "+pack.steps.Length+"단계",session==null?Page.Detail:Page.Guide);float y=session==null?85:112;
   stepsScroll=GUI.BeginScrollView(new Rect(20,y,350,height-y-190),stepsScroll,new Rect(0,0,330,pack.steps.Length*69));
   for(int i=0;i<pack.steps.Length;i++){int index=i;bool done=session!=null&&Array.IndexOf(ProgressIds,pack.steps[i].id)>=0;
    if(Btn(new Rect(0,i*69,330,57),(i+1).ToString("D2")+"   "+pack.steps[i].title+(done?"   완료":""),Color.white,done?teal:ink,Time.unscaledTime>stepsDragUntil)){if(session==null)OpenOfflineStep(index);else Run(Jump(index));}}
   GUI.EndScrollView();Label(20,height-160,350,48,"건너뛴 단계는 확인 완료로 기록하지 않아요.\n막힌 단계로 돌아와 사진을 확인할 수 있어요.",13,muted);
   Primary(session==null?"시작 방식 고르기":"현재 단계로 돌아가기",()=>Go(session==null?Page.Detail:Page.Guide));
  }
  void BeginCapture(bool recheck) {importedPhoto=false;selectedFromGallery=false;parentId=recheck&&inspection!=null&&!string.IsNullOrEmpty(inspection.step_id)?inspection.id:"";Go(Page.Capture);if(modelProbe)Run(LoadProbe(false));else if(demo)Run(LoadSample(false));else StartCoroutine(camera.StartCamera());}
  void CapturePage() {
   Header(string.IsNullOrEmpty(parentId)?"조립한 모습 확인":"고친 모습 다시 확인",Page.Guide);
   Label(20,113,350,36,Step.title,24,ink,true);
   if(!demo&&!modelProbe){if(Btn(new Rect(20,159,importedPhoto?170:350,38),"사진 불러오기",Color.white,teal))PickPhoto();if(importedPhoto&&Btn(new Rect(200,159,170,38),"다시 찍기",Color.white,muted)){importedPhoto=false;selectedFromGallery=false;StartCoroutine(camera.StartCamera());}}
   if(demo){if(Btn(new Rect(20,159,170,38),"정상 샘플",!missingSample?pale:Color.white,teal))Run(LoadSample(false));if(Btn(new Rect(200,159,170,38),"누락 샘플",missingSample?new Color(1,.90f,.85f):Color.white,coral))Run(LoadSample(true));}
   if(modelProbe){if(Btn(new Rect(20,159,109,38),"정상 입력",Color.white,teal))Run(LoadProbe(false));if(Btn(new Rect(140,159,109,38),"누락 입력",Color.white,coral))Run(LoadProbe(true));if(Btn(new Rect(260,159,110,38),"다른 시점",Color.white,teal)){probeView=1-probeView;Run(LoadProbe(missingSample));}}
   bool extraProbe=modelProbe&&Car&&current==Last;
   if(extraProbe&&Btn(new Rect(20,201,350,34),"다른 부품 누락 · 생성 입력",Color.white,coral))Run(LoadOtherProbe());
   Picture(new Rect(20,extraProbe?247:211,350,Mathf.Min(extraProbe?264:300,height-(extraProbe?421:385))),demo||modelProbe||importedPhoto?photo:camera.Preview);
   if(!demo&&!modelProbe&&!importedPhoto&&!camera.Ready)Label(40,322,310,90,camera.Status.Contains("permission")?"촬영하려면 카메라 권한을 허용해 주세요.":camera.Status.Contains("No camera")?"연결된 카메라가 없어요.\n샘플 체험으로 가이드를 살펴보세요.":camera.Status.Contains("timed out")?"카메라를 열지 못했어요.\n이전 단계로 돌아가 다시 시도해 주세요.":"카메라를 준비하고 있어요…",17,muted,false,TextAnchor.MiddleCenter);
   Label(20,height-167,350,55,modelProbe?"학습에 쓰지 않은 각도의 생성 렌더예요.\n정답을 보내지 않고 AI로 분석합니다.":demo?"준비된 생성 사진으로 진행해요.\n정상과 오류의 가이드 흐름을 체험해 보세요.":importedPhoto?"이 사진으로 확인할까요?\n다른 사진은 위 버튼에서 고를 수 있어요.":"작품 전체가 보이게 · 손을 치워 주세요.\n밝은 곳과 단순한 배경이 좋아요.",14,muted);
   Primary(demo?"이 사진 확인하기":modelProbe?"이 이미지를 AI로 분석":importedPhoto?"이 사진으로 확인하기":"사진 찍기",()=>{if(!demo&&!modelProbe&&!importedPhoto){var shot=camera.Snapshot();if(shot!=null){if(photo!=null)Destroy(photo);photo=shot;camera.StopCamera();importedPhoto=true;selectedFromGallery=false;}}else Run(Inspect());},demo||modelProbe||importedPhoto?photo!=null:camera.Ready);
  }
  void ResultPage() {
   Header("확인 결과",Page.Guide);bool pass=inspection!=null&&inspection.status=="passed",error=inspection!=null&&inspection.status=="needs_correction",trial=pass&&!demo&&inspection.can_trial_advance,held=pass&&!demo&&!inspection.can_advance&&!trial;
   Card(new Rect(20,113,350,82),pass?pale:error?new Color(1,.93f,.89f):Color.white);
   Label(35,129,320,34,held||trial?"정상으로 추정돼요":pass?"잘 맞췄어요!":error?(demo?"이 부품을 더해볼까요?":"이 부분을 확인해 주세요"):"한 번 더 확인해 주세요",24,pass?teal:error?coral:ink,true);
   Label(35,169,320,22,trial?"안내와 비교한 뒤 다음 단계로 진행해 주세요.":held?"실사진 승인 검증 전이라 진행은 보류해요.":pass?"지금 단계를 마쳤어요.":error?"표시된 곳을 정상 모습과 비교해 보세요.":"현재 시점에서는 확실히 판단하기 어려워요.",12,muted);
   if(error){Picture(new Rect(20,215,170,190),photo,CurrentIssue.bbox);Picture(new Rect(200,215,170,190),normals[current]);Label(20,412,170,24,"지금 모습",13,coral,true,TextAnchor.MiddleCenter);Label(200,412,170,24,"정상 모습",13,teal,true,TextAnchor.MiddleCenter);Label(20,452,350,66,RepairText,17);Secondary(height-134,"다시 사진 확인하기",()=>BeginCapture(true));Primary("해당 부품을 3D로 확인",()=>OpenMotion(false));}
   else{Picture(new Rect(20,215,350,245),photo??normals[current]);Label(20,481,350,70,trial?"사진에서는 큰 차이가 보이지 않아요. 안내와 비교한 뒤 다음 단계로 진행해 주세요. 이 결과는 참고용이에요.":held?"AI의 정상 추정과 자동 승인은 달라요. 실제 정상·누락 사진으로 승인 성능을 검증한 뒤 다음 단계 진행을 활성화합니다.":pass?(demo?"샘플 확인 완료예요. 실제 사진의 AI 승인과는 별도로 기록해요.":"정상 조립 확인을 완료했어요."):inspection.reason,15,muted);
    if(pass&&!held)Primary(trial?(current==Last?(ProgressIds.Length>=Last?"가이드 마치기":"현재 단계 확인 기록"):"확인했어요 · 다음 단계"):(current==Last?"완성 확인하기":"다음 단계로"),()=>Run(Advance()));else{Secondary(height-134,"3D 조립 방법 보기",()=>OpenMotion(true));Primary(modelProbe?"다른 AI 입력 확인":"다른 각도로 다시 촬영",()=>BeginCapture(true));}}
  }
  void OpenMotion(bool assembly){camera.StopCamera();assemblyView=assembly;var issue=CurrentIssue;if(!assembly&&issue==null){notice="확인된 부품 안내가 없어요.";return;}var ids=assembly?Step.assembly_part_ids:issue.part_ids;string key=assembly?Step.model_key:issue.model_key;string motion=assembly?"assemble":issue.animation_key;if(!viewer.OpenLego(key,motion,ids)){notice="3D 안내를 열지 못했어요.";return;}viewer.FrameGuide(Car?-35:18,Car?(current<3?-28:28):-12);Go(Page.Correction);Debug.Log("GUIDE31_3D "+Step.id+" "+motion);}
  void Correction() {
   Header(assemblyView?"조립 방법 보기":"부품을 이렇게 끼워요",inspection==null?Page.Guide:Page.Result);
   Label(20,115,350,48,assemblyView?Step.title:"초록 부품을 따라 끼워요",21,ink,true);Picture(new Rect(20,175,350,Mathf.Min(285,height-400)),viewer.Texture);ViewerGestures39(new Rect(20,175,350,Mathf.Min(285,height-400)));
   if(Btn(new Rect(20,height-225,109,35),"기본 각도",Color.white,teal))viewer.ResetView();
   if(Btn(new Rect(140,height-225,109,35),"다시 보기",Color.white,teal))viewer.Lego.Replay();
   if(Btn(new Rect(260,height-225,110,35),"영상 보기",Color.white,teal))Run(OpenVideo());
   Label(20,height-179,350,52,assemblyView?Step.instruction:RepairText,15,muted);
   if(Btn(new Rect(20,height-126,170,36),"사진 위에 겹치기",Color.white,teal)){var issue=CurrentIssue;OpenPhotoOverlay(assemblyView?Step.model_key:issue.model_key,assemblyView?"assemble":issue.animation_key,assemblyView?Step.assembly_part_ids:issue.part_ids,photo,modelProbe||demo,Step.title,Page.Correction);}
   if(Btn(new Rect(200,height-126,170,36),"카메라 마커 AR",Color.white,teal))Go(Page.AR);
   Primary(assemblyView?"조립 단계로 돌아가기":"고쳤어요 · 다시 확인",()=>{if(assemblyView)Go(Page.Guide);else BeginCapture(true);});
  }
  void VideoPage(){Header("수정 동작 영상",Page.Correction);Label(20,116,350,45,Step.title,24,ink,true);Picture(new Rect(20,178,350,320),videoTexture);Label(20,518,350,50,"LDraw 부품으로 만든 수정 안내 영상이에요.\n초록색 부품이 들어가는 방향을 확인하세요.",14,muted);Secondary(height-134,player.isPlaying?"일시 정지":"계속 재생",()=>{if(player.isPlaying)player.Pause();else player.Play();});Primary("3D 안내로 돌아가기",()=>Go(Page.Correction));}
  void CarVideoPage(){if(fullVideo){GUI.color=Color.black;GUI.DrawTexture(new Rect(0,0,390,height),Texture2D.whiteTexture);GUI.color=Color.white;GUI.DrawTexture(new Rect(0,0,390,height),videoTexture,ScaleMode.ScaleToFit);if(Btn(new Rect(8,height-36,60,28),"닫기",Color.white,ink)){fullVideo=false;Screen.orientation=ScreenOrientation.Portrait;}if(Btn(new Rect(76,height-36,90,28),player.isPlaying?"일시 정지":"재생",Color.white,teal)){if(player.isPlaying)player.Pause();else player.Play();}if(player.isPrepared){float t=(float)player.time;float n=GUI.HorizontalSlider(new Rect(180,height-27,196,16),t,0,(float)player.length);if(Mathf.Abs(n-t)>1)player.time=n;}return;}Header("자동차 조립 영상",Page.Home,false);Label(20,100,350,70,"작은 부품에서\n오프로드 자동차까지",27,ink,true);Label(20,187,350,35,"LEGO 31040 · 65개 부품 · 21단계",14,teal,true);if(Btn(new Rect(255,445,120,32),"크게 보기",Color.white,teal)){fullVideo=true;Screen.orientation=ScreenOrientation.LandscapeLeft;Debug.Log("GUIDE32_CAR_FULLSCREEN");}Picture(new Rect(12,240,366,206),videoTexture);Label(20,467,350,70,"직접 렌더한 3D 가이드 영상이에요.\n바퀴 수정·가상 AR 배치 예시를 포함해요.\n자동차 AI 판정과 실기기 AR 촬영은 아니에요.",13,muted);
   if(player.isPrepared){float t=(float)player.time;float next=GUI.HorizontalSlider(new Rect(20,222,350,16),t,0,(float)player.length);if(Mathf.Abs(next-t)>1)player.time=next;}
   Secondary(height-134,player.isPlaying?"일시 정지":"계속 재생",()=>{if(player.isPlaying)player.Pause();else player.Play();});Primary("처음부터 다시 보기",()=>{player.time=0;player.Play();});}
  void ArPage() {
   if(ar!=null&&ar.Active){OrbitSurface39(new Rect(20,112,350,height-310),v=>ar.Orbit(v.x*.5f,-v.y*.5f),r=>ar.UserScale=Mathf.Clamp(ar.UserScale/r,.3f,2));if(Btn(new Rect(20,height-180,350,35),"기본 각도로",Color.white,ink))ar.ResetView();bool tracked=ar.Lego!=null&&ar.Lego.gameObject.activeInHierarchy;Card(new Rect(12,15,366,90),Color.white);Label(26,28,338,34,tracked?"초록 부품을 따라 끼워 주세요":"마커를 다시 비춰 주세요",21,ink,true);Label(26,65,338,30,"점선은 이동 경로 · 연한 모양은 도착 자리",13,muted);if(Btn(new Rect(20,height-132,350,42),"동작 다시 보기",Color.white,teal)&&ar.Lego!=null)ar.Lego.Replay();if(Btn(new Rect(20,height-78,350,52),"AR 닫기"))Go(Page.Correction);return;}
   Header("내 책상에서 보기",Page.Correction);Label(20,112,350,38,"마커를 비추면 나타나요",25,ink,true);Picture(new Rect(85,172,220,220),Resources.Load<Texture2D>("marker-v1"));
   Label(25,414,340,76,"1  마커를 가로 15cm로 인쇄해요.\n2  책상 위에 놓고 카메라로 비춰요.\n3  마커 옆에서 부품 움직임을 확인해요.",16);
   string help="ARCore 지원 Android 기기가 필요해요. 실제 레고 위에 자동 정렬되는 기능은 아니에요.";
   if(ar!=null&&ar.Starting)help="AR을 준비하고 있어요…";
   else if(ar!=null&&ar.Status.Contains("installation"))help="Google Play AR 서비스가 필요해요. 지원 기기에서 설치한 뒤 다시 시도해 주세요.";
   else if(ar!=null&&(ar.Status.Contains("unsupported")||ar.Status.Contains("could not")||ar.Status.Contains("unavailable")))help="이 환경에서는 AR을 시작할 수 없어요. 3D·영상 안내를 이용해 주세요.";
   Label(25,505,340,88,help,13,muted);
   Primary(ar!=null&&ar.Starting?"AR 준비 중…":"AR 시작",()=>StartCoroutine(StartAR()),ar!=null&&!ar.Starting);
  }
  void Complete(){Header("완성",Page.Home);Label(20,124,350,94,Trial?"가이드를\n끝까지 따라왔어요":"해냈어요!\n가이드를 마쳤어요",30,teal,true);Picture(new Rect(20,220,350,265),normals[Last]);Label(20,509,350,60,demo?pack.steps.Length+"개 체험 단계를 모두 확인했어요.\n실제 조립 승인 기록은 만들지 않았어요.":Trial?pack.steps.Length+"개 단계를 AI 추정으로 진행했어요.\n실제 조립 검증 완료와는 별도 기록이에요.":pack.steps.Length+"개 단계를 모두 확인했어요.",16,muted);Primary("다른 가이드 둘러보기",()=>Go(Page.Home));}
  void SettingsPage(){Settings39();}
  void Go(Page next){
   bool sharePage=page==Page.TruckBook && next==Page.TruckBook && truckPageImage!=null && truckPdfPage==BookStep.pdf_pages[bookSheet];
   if(!sharePage && (page==Page.TruckManual||page==Page.TruckBook))ReleaseTruckManual();if(page==Page.PhotoOverlay&&next!=page)LeavePhotoOverlay();if(fullVideo&&next!=Page.CarVideo){fullVideo=false;Screen.orientation=ScreenOrientation.Portrait;}if((page==Page.Video||page==Page.CarVideo)&&next!=page)player.Stop();if((page==Page.AR||page==Page.PaperAR||page==Page.Ar61)&&next!=page&&ar!=null)ar.Exit();if(page==Page.FindPhoto&&next!=page)photoRevision39++;if(next!=Page.Capture)camera.StopCamera();page=next;viewer.ShowViewer(next==Page.PaperGuide||next==Page.ArrivalModel||next==Page.Repair61||next==Page.TruckRepair||next==Page.Correction||next==Page.Guide);notice="";if(next==Page.TruckBook)LoadBookPage(sharePage);}
  void Run(IEnumerator routine){if(!busy)StartCoroutine(Work(routine));}
  IEnumerator Work(IEnumerator routine){
   busy=true;notice="";var pending=new Stack<IEnumerator>();pending.Push(routine);
   try {while(pending.Count>0){object next=null;bool moved=false;Exception failure=null;
    try{moved=pending.Peek().MoveNext();if(moved)next=pending.Peek().Current;}catch(Exception e){failure=e;}
    if(failure!=null){notice="처리를 마치지 못했어요. 다시 시도해 주세요.";Debug.LogWarning("GUIDE30_WORK_FAILED "+failure.GetType().Name);break;}
    if(!moved){(pending.Pop() as IDisposable)?.Dispose();continue;}
    if(next is IEnumerator child)pending.Push(child);else yield return next;
   }}finally{while(pending.Count>0)(pending.Pop() as IDisposable)?.Dispose();busy=false;}
  }
  void Fail(string ignored){notice="요청을 완료하지 못했어요. 연결 상태를 확인하고 다시 시도해 주세요.";Debug.Log("GUIDE30_REQUEST_FAILED");}
  bool ValidateSession(Session s){bool valid=s!=null&&s.guide_id==pack.id&&s.content_version==pack.content_version&&(s.analysis_mode=="fixture"||s.analysis_mode=="real");if(s!=null&&!valid)notice="가이드 자료가 변경됐어요. 새 가이드를 시작해 주세요.";return valid;}
  void Save(Session s){PlayerPrefs.SetString("guide39.last",s.guide_id);session=s;demo=s.analysis_mode=="fixture";current=Array.FindIndex(pack.steps,x=>x.id==s.current_step_id);if(current<0)current=0;savedSession=s.id;PlayerPrefs.SetString(SessionKey,s.id);PlayerPrefs.Save();}
  IEnumerator StartLesson(bool samples){modelProbe=false;Session s=null;yield return api.Json<Session>("POST","/v1/sessions",new CreateSession{guide_id=pack.id,analysis_mode=samples?"fixture":"real",progression=samples?"verified":"model_trial",mode=onDemand?"on_demand":"step_by_step"},v=>s=v,Fail);if(!ValidateSession(s))yield break;PlayerPrefs.SetString("guide.mode."+pack.id,"session");Save(s);inspection=null;parentId="";Go(Page.Guide);Debug.Log("GUIDE31_SESSION "+s.analysis_mode);}
  IEnumerator Resume(){Session s=null;yield return api.Json<Session>("GET","/v1/sessions/"+savedSession,null,v=>s=v,Fail);if(!ValidateSession(s))yield break;Save(s);onDemand=s.mode=="on_demand";inspection=null;Go(s.completed||s.fixture_completed||s.model_trial_completed?Page.Complete:Page.Guide);}
  IEnumerator Jump(int index){if(session==null)yield break;Session s=null;yield return api.Json<Session>("POST","/v1/sessions/"+session.id+"/skip",new StepRequest{step_id=pack.steps[index].id},v=>s=v,Fail);if(!ValidateSession(s))yield break;PlayerPrefs.SetString("guide.mode."+pack.id,"session");Save(s);inspection=null;parentId="";Go(Page.Guide);Debug.Log("GUIDE30_SKIP "+Step.id);}
  IEnumerator LoadSample(bool missing){string path=Application.streamingAssetsPath+"/Guide30/"+(missing?Step.missing:Step.normal);if(!path.Contains("://"))path="file://"+path;using(var request=UnityWebRequestTexture.GetTexture(path)){yield return request.SendWebRequest();if(request.result!=UnityWebRequest.Result.Success){notice="샘플 사진을 열지 못했어요.";yield break;}if(photo!=null)Destroy(photo);photo=DownloadHandlerTexture.GetContent(request);missingSample=missing;}}
  IEnumerator StartProbe(){session=null;yield return StartLesson(false);if(session==null||demo)yield break;if(!Car){yield return Jump(4);if(current!=4)yield break;}modelProbe=true;probeView=0;if(Car)Go(Page.Guide);else{Go(Page.Capture);yield return LoadProbe(false);}}
  IEnumerator LoadProbe(bool missing){string path=Application.streamingAssetsPath+(Car?(current==17?"/Car34/":"/Car33/"):"/Guide31/")+"step-"+(current+1).ToString("D2")+"-"+(missing?"missing":"normal")+"-"+probeView+".png";if(!path.Contains("://"))path="file://"+path;using(var request=UnityWebRequestTexture.GetTexture(path)){yield return request.SendWebRequest();if(request.result!=UnityWebRequest.Result.Success){notice="AI 시험 이미지를 열지 못했어요.";yield break;}if(photo!=null)Destroy(photo);photo=DownloadHandlerTexture.GetContent(request);missingSample=missing;}}
  IEnumerator LoadOtherProbe(){
   string path=Application.streamingAssetsPath+"/Car34/other-missing.png";if(!path.Contains("://"))path="file://"+path;
   using(var request=UnityWebRequestTexture.GetTexture(path)){yield return request.SendWebRequest();if(request.result!=UnityWebRequest.Result.Success){notice="시험 이미지를 열지 못했어요.";yield break;}if(photo!=null)Destroy(photo);photo=DownloadHandlerTexture.GetContent(request);missingSample=true;}
  }
  void PickPhoto(){
#if UNITY_ANDROID && !UNITY_EDITOR
   camera.StopCamera();
   try{using(var unity=new AndroidJavaClass("com.unity3d.player.UnityPlayer"))using(var activity=unity.GetStatic<AndroidJavaObject>("currentActivity"))using(var picker=new AndroidJavaClass("org.ppriboo.yaneodo.PhotoPickerBridge")){picker.CallStatic("pick",activity,gameObject.name,"OnPhotoPicked");}}
   catch(Exception){notice="사진 선택기를 열지 못했어요. 카메라로 촬영해 주세요.";}
#else
   notice="Android에서 사진을 선택할 수 있어요.";
#endif
  }
  [UnityEngine.Scripting.Preserve]
  public void OnPhotoPicked(string path){
   if(string.IsNullOrEmpty(path)){pickingOverlayPhoto=false;picking39=false;if(page==Page.Capture)StartCoroutine(camera.StartCamera());return;}
   if(path=="ERROR"){pickingOverlayPhoto=false;picking39=false;notice="8MB 이하의 이미지 파일을 선택해 주세요.";return;}
   try{
    string resolved=Path.GetFullPath(path),expected=Path.Combine(Application.temporaryCachePath,"yaneodo-selected-photo.jpg");
#if UNITY_ANDROID && !UNITY_EDITOR
    // Unity may use external cache, while the picker uses Android's private
    // internal cache. Resolve that exact app-owned file, never a broad prefix.
    using(var unity=new AndroidJavaClass("com.unity3d.player.UnityPlayer"))using(var activity=unity.GetStatic<AndroidJavaObject>("currentActivity"))using(var cache=activity.Call<AndroidJavaObject>("getCacheDir")){
     expected=cache.Call<string>("getAbsolutePath")+"/yaneodo-selected-photo.jpg";
    }
#endif
    if(!string.Equals(resolved,Path.GetFullPath(expected),StringComparison.Ordinal))throw new IOException();
    var selected=new Texture2D(2,2,TextureFormat.RGB24,false);
    if(!selected.LoadImage(File.ReadAllBytes(resolved))){Destroy(selected);throw new IOException();}
    File.Delete(resolved);if(RoutePhoto39(selected))return;if(pickingOverlayPhoto){pickingOverlayPhoto=false;if(page==Page.PhotoOverlay)SetOverlayPhoto(selected,false,true);else Destroy(selected);return;}if(photo!=null)Destroy(photo);photo=selected;importedPhoto=true;selectedFromGallery=true;notice="";
   }catch(Exception){pickingOverlayPhoto=false;picking39=false;notice="선택한 사진을 읽지 못했어요.";}
  }
  IEnumerator Inspect(){if(session==null)yield break;if(!demo&&!modelProbe&&!importedPhoto){if(photo!=null)Destroy(photo);photo=camera.Snapshot();}if(photo==null)yield break;camera.StopCamera();Inspection result=null;inspection=null;string step=demo&&onDemand&&string.IsNullOrEmpty(parentId)?null:Step.id;
   yield return api.Inspect(session,step,parentId,null,photo.EncodeToJPG(95),v=>result=v,Fail,modelProbe?"diagnostic_synthetic":selectedFromGallery?"gallery":"camera");
   if(result==null)yield break;if(result.session_id!=session.id||(demo?result.source!="fixture":result.source=="fixture")){notice="사진과 검사 기록이 일치하지 않아요.";yield break;}
   int index=Array.FindIndex(pack.steps,x=>x.id==result.step_id);if(index>=0)current=index;inspection=result;Go(Page.Result);Debug.Log("GUIDE31_INSPECTION "+Step.id+" "+result.source+" "+result.status+" real_approval="+result.can_advance+" trial_advance="+result.can_trial_advance);
  }
  IEnumerator Advance(){if(inspection==null||inspection.status!="passed"||(!demo&&!inspection.can_advance&&!inspection.can_trial_advance))yield break;Session s=null;yield return api.Json<Session>("POST","/v1/sessions/"+session.id+(demo?"/fixture-advance":Trial?"/trial-advance":"/advance"),new AdvanceRequest{inspection_id=inspection.id},v=>s=v,Fail);if(!ValidateSession(s))yield break;PlayerPrefs.SetString("guide.mode."+pack.id,"session");Save(s);inspection=null;parentId="";Go(s.fixture_completed||s.completed||s.model_trial_completed?Page.Complete:Page.Guide);Debug.Log("GUIDE31_ADVANCE "+Step.id+" trial_steps="+(s.model_trial_verified_step_ids==null?0:s.model_trial_verified_step_ids.Length)+" fixture_complete="+s.fixture_completed+" real_complete="+s.completed);}
  IEnumerator OpenVideo(){Go(Page.Video);VideoSize(960,960);string path=Application.streamingAssetsPath+(Car?"/Car33/":"/Guide32/")+Step.video;if(!path.Contains("://"))path="file://"+path;using(var request=UnityWebRequest.Get(path)){yield return request.SendWebRequest();if(request.result!=UnityWebRequest.Result.Success){notice="영상을 열지 못했어요.";yield break;}string cache=Path.Combine(Application.temporaryCachePath,Step.video);File.WriteAllBytes(cache,request.downloadHandler.data);player.url=cache;}player.Prepare();float deadline=Time.realtimeSinceStartup+15;while(!player.isPrepared&&Time.realtimeSinceStartup<deadline)yield return null;if(player.isPrepared){player.Play();Debug.Log("GUIDE30_VIDEO "+Step.id);}else notice="영상 준비 시간이 길어지고 있어요. 3D 안내를 이용해 주세요.";}
  void VideoSize(int w,int h){if(videoTexture!=null){videoTexture.Release();Destroy(videoTexture);}videoTexture=new RenderTexture(w,h,0);player.targetTexture=videoTexture;}
  IEnumerator OpenCarVideo(){Go(Page.CarVideo);VideoSize(1280,720);string path=Application.streamingAssetsPath+"/Guide32/car-31040-full.mp4";if(!path.Contains("://"))path="file://"+path;using(var request=UnityWebRequest.Get(path)){yield return request.SendWebRequest();if(request.result!=UnityWebRequest.Result.Success){notice="자동차 영상을 열지 못했어요.";yield break;}string cache=Path.Combine(Application.temporaryCachePath,"car-31040-full.mp4");File.WriteAllBytes(cache,request.downloadHandler.data);player.url=cache;}player.Prepare();float deadline=Time.realtimeSinceStartup+20;while(!player.isPrepared&&Time.realtimeSinceStartup<deadline)yield return null;if(player.isPrepared){player.Play();Debug.Log("GUIDE32_CAR_VIDEO_READY");}else notice="영상 준비 시간이 길어지고 있어요.";}
  IEnumerator StartAR(){if(ar==null)yield break;camera.StopCamera();var issue=CurrentIssue;if(!assemblyView&&issue==null)yield break;if(!ar.ConfigureLego(assemblyView?Step.model_key:issue.model_key,assemblyView?"assemble":issue.animation_key,assemblyView?Step.assembly_part_ids:issue.part_ids)){notice="AR 안내 자산을 열지 못했어요.";yield break;}yield return ar.Enter();Debug.Log("GUIDE31_AR active="+ar.Active);}
  void Update(){
   if(page==Page.BasicBook && Input.touchCount==1){
    var t=Input.GetTouch(0);float sc=390f/Screen.width;
    if(t.phase==TouchPhase.Moved && (Screen.height-t.position.y)*sc>181){basicScroll.y=Mathf.Max(0,basicScroll.y+t.deltaPosition.y*sc);stepsDragUntil=Time.unscaledTime+.22f;}
   }
   if(page==Page.TruckParts && Input.touchCount==1) {
    var touch=Input.GetTouch(0);
    float scale=Screen.width/390f;
    float y=(Screen.height-touch.position.y)/scale;
    if(touch.phase==TouchPhase.Moved && y>192 && y<height-153) {
     truckPartScroll.y=Mathf.Max(0,truckPartScroll.y+touch.deltaPosition.y/scale);
     stepsDragUntil=Time.unscaledTime+.25f;
    }
   }
   if((page==Page.Home||page==Page.Catalog)&&Input.touchCount==1){var t=Input.GetTouch(0);float sc=Screen.width/390f;float y=(Screen.height-t.position.y)/sc;if(t.phase==TouchPhase.Moved&&y>315&&y<height-80){catalogScroll39.y=Mathf.Max(0,catalogScroll39.y+t.deltaPosition.y/sc);stepsDragUntil=Time.unscaledTime+.25f;}}

   if((page==Page.Steps||page==Page.ArrivalSteps)&&Input.touchCount>0){
    var touch=Input.GetTouch(0);float scale=Screen.width/390f;float y=(Screen.height-touch.position.y)/scale;
    if(touch.phase==TouchPhase.Moved&&y>(page==Page.ArrivalSteps?156:100)&&y<height-(page==Page.ArrivalSteps?149:180)){
     if(page==Page.ArrivalSteps&&arrivalIndex!=null)arrivalScroll.y=Mathf.Clamp(arrivalScroll.y+touch.deltaPosition.y/scale,0,Mathf.Max(0,arrivalIndex.steps.Length*65-(height-305)));
     else stepsScroll.y=Mathf.Clamp(stepsScroll.y+touch.deltaPosition.y/scale,0,Mathf.Max(0,pack.steps.Length*69-(height-(session==null?85:112)-190)));
     stepsDragUntil=Time.unscaledTime+.2f;
    }
   }
   if(!busy&&Input.GetKeyDown(KeyCode.Escape)){
    if(page==Page.FindPhoto||page==Page.PaperCheck){Go(photoBack39);return;}if(page==Page.PaperAR){Go(Page.PaperGuide);return;}if(page==Page.PaperGuide){Go(Page.Home);return;}if(page==Page.PhotoOverlay){Go(overlayReturn);return;}if(page==Page.Quit){Go(Page.Home);return;}if(page==Page.Home||page==Page.Catalog){Go(Page.Quit);return;}if(page==Page.RequiredParts){Go(Page.Guide);return;}if(page==Page.Guide&&session==null){Go(Page.Steps);return;}if(page==Page.BasicLesson){Go(Page.BasicBook);return;}if(page==Page.BasicBook){Go(Page.Home);return;}if(page==Page.Ar61){Go(Page.Repair61);return;}if(page==Page.Repair61){Go(Page.PaperCheck);return;}if(page==Page.Step61){Go(Page.TruckBook);return;}if(page==Page.TruckBook){if(bookZoom)bookZoom=false;else Go(Page.ArrivalSteps);return;}if(page==Page.CarVideo){Go(Page.Home);return;}
    if(page==Page.TruckManual){Go(truckManualBack);return;}if(page==Page.TruckParts){Go(truckPartsBack);return;}
    if(page==Page.TruckRepair){Go(Page.PaperCheck);return;}if(page==Page.ArrivalModel){Go(Page.TruckBook);return;}if(page==Page.ArrivalSteps){Go(Page.Arrival);return;}if(page==Page.Arrival){Go(Page.Catalog);return;}
    if(page==Page.AR)Go(Page.Correction);else Go(session==null?Page.Home:Page.Guide);
   }
  }
  void OnDestroy(){ReleaseTruckManual();if(selected39!=null)Destroy(selected39);if(photo!=null)Destroy(photo);if(round!=null)Destroy(round);if(videoTexture!=null){videoTexture.Release();Destroy(videoTexture);}if(player!=null)player.Stop();}
 }
}
