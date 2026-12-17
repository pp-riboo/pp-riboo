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
  enum Page {Home,Product,ResourcesMenu,AdvancedSettings,KitGuide,KitGrid,AssemblyFilm,Catalog,Arrival,ArrivalSteps,ArrivalModel,TruckBook,Detail,Steps,Guide,Capture,Result,Correction,AR,PhotoOverlay,FindPhoto,PaperGuide,PaperCheck,PaperAR,Video,CarVideo,Complete,Settings,TruckRepair,TruckParts,TruckManual,Step61,Repair61,Ar61,BasicBook,BasicLesson,RequiredParts,Quit,StepResult,PartSetup,PartResult,Placement,StepOrbit,Link81,Check94}
  Page page=Page.Home,settingsBack=Page.Home;LessonPack pack;readonly ApiClient api=new ApiClient();Session session;Inspection inspection;
  ModelViewer viewer;CameraCapture camera;ArGuideController ar;VideoPlayer player;RenderTexture videoTexture;
  Texture2D photo,round,arrivalCover;Font font;GUIStyle text,button,input;bool fullVideo,styled,busy,demo=true,onDemand,origami,missingSample,assemblyView,modelProbe,importedPhoto,selectedFromGallery;int probeView;
  string notice="",parentId="",savedSession="";int current;float height,stepsDragUntil;Vector2 stepsScroll;
  ArrivalIndex arrivalIndex;ArrivalStep arrivalStep;int stepGroup;bool showInspectionOptions;bool arrivalBottom;
  readonly Color ink=new Color(.082f,.115f,.205f),muted=new Color(.31f,.36f,.45f),
   teal=new Color(.13f,.30f,.81f),pale=new Color(.87f,.91f,1),
   bg=new Color(.951f,.962f,.986f),coral=new Color(.82f,.25f,.10f);
  bool Car=>pack.id=="lego-31040-car";
  int Last=>pack.steps.Length-1;
  string SessionKey=>"guide.session."+pack.id;
  void SelectPack(bool car){
   if(pack==null||Car!=car)pack=JsonUtility.FromJson<LessonPack>(Resources.Load<TextAsset>(car?"Car33/guide":"Guide30/guide").text);
   session=null;inspection=null;current=0;modelProbe=false;stepsScroll=Vector2.zero;
   savedSession=PlayerPrefs.GetString(SessionKey,"");
  }
  LessonStep shownStep;
  Texture2D shownImage;
  Texture2D Normal(int index){
   var step=pack.steps[index];
   if(step!=shownStep){
    shownStep=step;
    shownImage=Cover((Car?"Car33/":"Guide32/")+Path.GetFileNameWithoutExtension(step.normal));
   }
   return shownImage;
  }
  LessonStep Step=>pack.steps[current];
  Issue CurrentIssue=>inspection!=null&&inspection.issues!=null&&inspection.issues.Length>0?inspection.issues[0]:null;
  bool Trial=>session!=null&&session.progression=="model_trial";
  string[] ProgressIds=>session==null?Array.Empty<string>():((demo?session.fixture_verified_step_ids:Trial?session.model_trial_verified_step_ids:session.verified_step_ids)??Array.Empty<string>());
  string RepairText=>CurrentIssue!=null?CurrentIssue.correction_text:Step.repair;
  Texture2D launch101;
  float firstPaint101=-1f;
  bool Launch101(){
   if(launch101==null)return false;
   if(firstPaint101<0&&Event.current.type==EventType.Repaint)firstPaint101=Time.realtimeSinceStartup;
   if(firstPaint101>=0&&Time.realtimeSinceStartup-firstPaint101>=1.15f){
    Resources.UnloadAsset(launch101);launch101=null;return false;
   }
   var screen=new Rect(0,0,Screen.width,Screen.height);
   GUI.color=Color.blue;
   GUI.DrawTexture(screen,Texture2D.whiteTexture);
   GUI.color=Color.white;
   // Keep the central artwork visible on phones and wide tablets.
   float width=Mathf.Min(Screen.width,Screen.height*.77f);
   GUI.DrawTexture(new Rect((Screen.width-width)/2,0,width,Screen.height),launch101,ScaleMode.ScaleAndCrop);
   return true;
  }
  void Awake() {
   launch101=Resources.Load<Texture2D>("RibooLaunch101");
   Application.targetFrameRate=30;drawUntil=Time.unscaledTime+2f;Screen.sleepTimeout=SleepTimeout.SystemSetting;
   largeType=PlayerPrefs.GetInt("workshop.large")==1;
   guideSpeed=Mathf.Clamp(PlayerPrefs.GetFloat("workshop.speed",1f),.5f,1.5f);
   SelectPack(true);

   var arrivalJson=Resources.Load<TextAsset>("Truck31146/instruction-index");if(arrivalJson!=null)arrivalIndex=JsonUtility.FromJson<ArrivalIndex>(arrivalJson.text);
   if(arrivalIndex?.steps!=null){
    truckCount=Array.FindIndex(arrivalIndex.steps,s=>s.component!="truck");
    if(truckCount<0)truckCount=arrivalIndex.steps.Length;
   }
   font=Resources.Load<Font>("Fonts/NotoSansCJKkr-Regular");
   viewer=gameObject.AddComponent<ModelViewer>();viewer.Initialize();viewer.ShowViewer(false);camera=gameObject.AddComponent<CameraCapture>();ar=FindFirstObjectByType<ArGuideController>();
   player=gameObject.AddComponent<VideoPlayer>();player.renderMode=VideoRenderMode.RenderTexture;player.isLooping=true;player.playOnAwake=false;player.audioOutputMode=VideoAudioOutputMode.None;
   player.errorReceived+=(v,message)=>{filmFailed93=true;notice="영상을 열지 못했어요. 3D 안내로 확인해 주세요.";};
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
   text.fontSize=largeType?size+2:size;
   text.normal.textColor=color??ink;text.fontStyle=bold?FontStyle.Bold:FontStyle.Normal;text.alignment=align;
   if(largeType&&value!=null){
    sizing.text=value;
    while(text.fontSize>size&&text.CalcHeight(sizing,w)>h)text.fontSize--;
   }
   GUI.Label(new Rect(x,y,w,h),value,text);
  }
  readonly GUIContent sizing=new GUIContent();
  bool largeType;
  float guideSpeed=1;
  void Card(Rect rect,Color color){GUI.DrawTexture(rect,Texture2D.whiteTexture,ScaleMode.StretchToFill,true,0,color,0,14);}
  bool Btn(Rect rect,string value,Color? fill=null,Color? fg=null,bool enabled=true) {
   bool old=GUI.enabled;GUI.enabled=enabled&&!busy;GUI.backgroundColor=fill??teal;button.normal.textColor=fg??Color.white;button.hover.textColor=button.normal.textColor;button.active.textColor=button.normal.textColor;
   button.fontSize=largeType?18:16;
   if(rect.width<230||largeType){
    sizing.text=value;
    while(button.fontSize>12&&button.CalcSize(sizing).x>rect.width-1)button.fontSize--;
   }
   bool clicked=GUI.Button(rect,value,button);GUI.backgroundColor=Color.white;GUI.enabled=old;return clicked;
  }
  void Primary(string label,Action action,bool enabled=true){if(Btn(new Rect(20,height-78,350,52),label,null,null,enabled))action();}
  void Secondary(float y,string label,Action action){if(Btn(new Rect(20,y,350,44),label,Color.white,ink))action();}
  Page origin94;
  int which94;
  void Choose94(int step){
   origin94=page;which94=step;
   if(step<0){Go(Page.Check94);return;}
   if(IsTruck&&CloudProtocol96.Stage(arrivalIndex.steps[step].id)){StartCloud96();return;}
   Start86(ProductStepKey(step));
  }
  void Checks94(){
   Header("사진으로 확인하기",origin94,false);
   if(page!=Page.Check94)return;
   Label(20,76,350,29,activeProduct.product_number+"   ·   "+activeProduct.title,16,teal,true);
   Label(20,114,350,46,"어디까지 만들었나요?",24,ink,true);
   float y=171;
   if(Btn(new Rect(20,y,350,55),"검사할 단계 선택")){Go(Page.Product);OpenKitGrid(true);return;}
   Label(25,y+59,340,36,"설명서 번호를 알고 있을 때 선택하세요.",15,muted);
   y+=105;
   if(Btn(new Rect(20,y,350,55),"사진으로 단계 찾기",Color.white,ink)){Go(Page.Product);Finder86();return;}
   Label(25,y+59,340,36,"조립 사진과 비슷한 단계를 찾아요.",15,muted);
   y+=105;
   if(Btn(new Rect(20,y,350,55),"사진 검사 연습",pale,teal)){Go(Page.Product);Practice86();return;}
   Label(25,y+59,340,38,"예시 사진으로 검사와 수정을 따라 해요.",15,muted);
  }

  void Header(string title,Page back,bool showSession=true) {
   if(BackIcon(new Rect(16,16,44,44)))Go(back);
   Label(67,16,242,44,title,title.Length>13?15:17,ink,true,TextAnchor.MiddleCenter);
   if(page!=Page.Home && page!=Page.Catalog && page!=Page.Settings && page!=Page.AdvancedSettings && page!=Page.Quit &&
      Btn(new Rect(311,16,63,44),"홈",bg,teal))Go(Page.Home);
   if(session!=null&&showSession) {Card(new Rect(20,68,86,24),demo?new Color(.93f,.90f,1):pale);Label(20,71,86,20,demo?"샘플 체험":modelProbe?"AI 합성 시험":"사진 확인",11,demo?new Color(.44f,.29f,.70f):teal,true,TextAnchor.MiddleCenter);Label(114,71,250,22,demo?"생성 이미지로 체험 · AI 판정 아님":modelProbe?"생성 렌더 입력 · 실제 신경망 추론":"안내와 사진을 함께 확인해 주세요",11,muted);}
  }
  void Picture(Rect r,Texture texture,Bounds2D box=null) {
   Card(r,Color.white);if(texture==null)return;
   float ratio=Mathf.Min(r.width/texture.width,r.height/texture.height);var fit=new Rect(r.center.x-texture.width*ratio/2,r.center.y-texture.height*ratio/2,texture.width*ratio,texture.height*ratio);GUI.DrawTexture(fit,texture,ScaleMode.StretchToFill);
   if(box!=null){var b=new Rect(fit.x+box.x*fit.width,fit.y+box.y*fit.height,box.width*fit.width,box.height*fit.height);var old=GUI.color;GUI.color=coral;foreach(var edge in new[]{new Rect(b.x,b.y,b.width,2),new Rect(b.x,b.yMax-2,b.width,2),new Rect(b.x,b.y,2,b.height),new Rect(b.xMax-2,b.y,2,b.height)})GUI.DrawTexture(edge,Texture2D.whiteTexture);GUI.color=old;}
  }
  float uiScale=1;
  Vector2 uiOrigin;
  Vector2 TouchPoint(Vector2 point) => (new Vector2(point.x,Screen.height-point.y)-uiOrigin)/uiScale;
  void OnGUI() {
   if(Launch101())return;
   Styles();
   Rect safe=fullVideo?new Rect(0,0,Screen.width,Screen.height):Screen.safeArea;
   if(safe.width<1||safe.height<1)safe=new Rect(0,0,Screen.width,Screen.height);
   uiScale=fullVideo?safe.width/390f:Mathf.Min(safe.width/390f,safe.height/690f);
   uiOrigin=new Vector2(safe.center.x-195*uiScale,Screen.height-safe.yMax);
   height=safe.height/uiScale;
   GUI.matrix=Matrix4x4.TRS(uiOrigin,Quaternion.identity,Vector3.one*uiScale);
   if((page!=Page.AR&&page!=Page.PaperAR&&page!=Page.Ar61)||ar==null||!ar.Active){GUI.color=bg;GUI.DrawTexture(new Rect(-uiOrigin.x/uiScale,-uiOrigin.y/uiScale,Screen.width/uiScale,Screen.height/uiScale),Texture2D.whiteTexture);GUI.color=Color.white;}
   var drawn=page;
   bool preview=!readingLarge&&Previewing&&(page==Page.KitGuide||page==Page.TruckBook&&!bookZoom&&!bookTools||page==Page.Guide&&session==null);
   if(preview)height-=64;
   switch(page){
    case Page.AdvancedSettings:AdvancedSettings();break;
    case Page.ResourcesMenu:ResourcesMenu();break;
    case Page.RequiredParts:RequiredPartsPage();break;
    case Page.BasicBook:BasicBookPage();break;
    case Page.BasicLesson:BasicLessonPage();break;
    case Page.Quit:QuitPage();break;
    case Page.Step61:StepGuide61();break;
    case Page.Repair61:RepairPage61();break;
    case Page.Ar61:ArPage61();break;
    case Page.FindPhoto:FindPhotoPage39();break;
    case Page.StepOrbit:StepOrbitPage();break;
    case Page.PartSetup:PartSetupPage();break;
    case Page.Check94:Checks94();break;
    case Page.Link81:if(local86)LocalPage86();else LinkPage81();break;
    case Page.PartResult:PartResultPage();break;
    case Page.Placement:PlacementPage();break;
    case Page.StepResult:StepResult();break;
    case Page.PaperGuide:PaperPage39();break;
    case Page.PaperCheck:PaperCheck39();break;
    case Page.PaperAR:PaperArPage39();break;
    case Page.Product:ProductPage();break;
    case Page.KitGuide:KitPage();break;
    case Page.KitGrid:KitGridPage();break;
    case Page.AssemblyFilm:FilmPage();break;
    case Page.Home:Home();break;
    case Page.Catalog:Catalog();break;
    case Page.Arrival:Arrival();break;
    case Page.ArrivalSteps:ArrivalSteps();break;
    case Page.TruckBook:TruckBookPage();break;
    case Page.ArrivalModel:ArrivalModel();break;
    case Page.TruckRepair:TruckRepairPage();break;
    case Page.TruckParts:TruckPartsPage();break;
    case Page.TruckManual:TruckManualPage();break;
    case Page.Detail:Detail();break;
    case Page.Steps:Steps();break;
    case Page.Guide:GuidePage();break;
    case Page.Capture:CapturePage();break;
    case Page.Result:ResultPage();break;
    case Page.Correction:Correction();break;
    case Page.Video:VideoPage();break;
    case Page.CarVideo:CarVideoPage();break;
    case Page.AR:ArPage();break;
    case Page.PhotoOverlay:PhotoOverlayPage39();break;
    case Page.Complete:Complete();break;
    case Page.Settings:SettingsPage();break;}
   if(preview){height+=64;if(drawn==page&&Previewing)PreviewBar();}
   if(!string.IsNullOrEmpty(notice)){Card(new Rect(20,page==Page.FindPhoto?height-189:height-132,350,44),new Color(1,.95f,.83f));Label(30,page==Page.FindPhoto?height-183:height-126,330,34,notice,12,ink);}
   if(busy){GUI.color=new Color(.96f,.98f,1,.96f);GUI.DrawTexture(new Rect(0,0,390,height),Texture2D.whiteTexture);GUI.color=Color.white;Label(25,height/2-32,340,50,"잠깐만요, 확인하고 있어요",22,ink,true,TextAnchor.MiddleCenter);Label(35,height/2+24,320,45,local86?Busy86:cloud96?"이 단계의 조립 모형을 준비하고 있어요.":linked81?"PC와 부품 위치를 비교하고 있어요.":page==Page.StepOrbit||page==Page.KitGrid?"단계별 3D 모형을 준비하고 있어요.":"잠시만 기다려 주세요.",14,muted,false,TextAnchor.MiddleCenter);if(local86&&progressTotal86>0){float v=Mathf.Clamp01(progress86/(float)progressTotal86);Card(new Rect(65,height/2+82,260,7),pale);if(v>.03f)Card(new Rect(65,height/2+82,260*v,7),teal);CancelSearch88();}}
  }
  void Home(){Home39();}
  void Catalog(){Home39();}
  void Arrival() {
   Header("레고 31146",ProductBack,false);
   if(arrivalCover==null)arrivalCover=Cover("Model-truck");
   float y=height-(developer39?430:385);
   Card(new Rect(20,75,350,y-94),Color.white);
   GUI.DrawTexture(new Rect(38,87,314,y-118),arrivalCover,ScaleMode.ScaleToFit);
   Label(20,y,350,40,"헬리콥터 운송 트럭",25,ink,true);
   Label(20,y+44,350,28,"트럭 63단계  ·  헬리콥터 33단계",15,muted);
   Label(20,y+90,350,28,"전 단계 부품 검사와 3D 안내",16,teal,true);
   if(Btn(new Rect(20,y+137,170,44),"낱개 부품 찾기",Color.white,ink))StartLoosePart();
   if(Btn(new Rect(200,y+137,170,44),"조립 사진 · 서버",Color.white,ink))StartTruckParts();
   if(Btn(new Rect(20,y+190,170,42),"11단계 전용 검사",bg,muted))Select61(11);
   if(Btn(new Rect(200,y+190,170,42),"40단계 전용 검사",bg,muted))Select61(40);
   if(developer39 && Btn(new Rect(20,y+235,350,36),"실사진 모델 점검",Color.white,muted))OpenPhoto39("assist","truck31146-real-review",Page.Arrival);
   Secondary(height-132,"단계 번호로 찾기",()=>OpenKitGrid(false));
   Primary("1단계부터 보기",FirstPage);
  }

  string[] stepNumbers;
  int truckCount;
  string bookmarkedStep;
  void PrepareStepGrid(){
   if(stepNumbers==null)stepNumbers=Array.ConvertAll(arrivalIndex.steps,row=>row.manual_step.ToString());
   bookmarkedStep=PlayerPrefs.GetString(BookPosition,"");
   int index=Array.FindIndex(arrivalIndex.steps,s=>s.id==bookmarkedStep);
   stepGroup=index<truckCount?0:truckCount;
  }
  void ArrivalSteps(){
   Header("단계 찾기",ProductBack,false);
   if(page!=Page.ArrivalSteps)return;
   if(Btn(new Rect(20,73,170,46),"트럭 · "+truckCount+"단계",stepGroup==0?teal:Color.white,stepGroup==0?Color.white:ink))stepGroup=0;
   if(Btn(new Rect(200,73,170,46),"헬리콥터 · "+(arrivalIndex.steps.Length-truckCount)+"단계",stepGroup!=0?teal:Color.white,stepGroup!=0?Color.white:ink))stepGroup=truckCount;
   int count=stepGroup==0?truckCount:arrivalIndex.steps.Length-truckCount;
   int columns=stepGroup==0?7:6;
   int rows=(count+columns-1)/columns;
   float pitch=Mathf.Min(77,(height-229)/rows);
   float w=356f/columns;
   int saved=-1;
   for(int i=0;i<count;i++){
    int index=stepGroup+i;
    bool active=arrivalIndex.steps[index].id==bookmarkedStep;
    if(active)saved=index;
    var cell=new Rect(20+i%columns*w,138+i/columns*pitch,w-6,pitch-6);
    if(Btn(cell,stepNumbers[index],active?ink:Color.white,active?Color.white:ink)){
     OpenBookStep(index);return;
    }
   }
   if(saved>=0)Primary(ManualStepTitle(arrivalIndex.steps[saved])+" 이어서 보기",ResumeTruckBook);
   else Primary("1단계부터 만들기",()=>OpenBookStep(stepGroup));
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
   if(Btn(new Rect(20,height-119,350,36),"내 사진 위에 겹쳐 보기",Color.white,teal))OpenPhotoOverlay(arrivalStep.model_key,"assemble",arrivalStep.added_part_ids,null,false,"31146 트럭 "+arrivalStep.manual_step+"단계",Page.ArrivalModel);
   Primary("조립한 모습 확인",()=>StartTruckPhoto(false));
  }
  void Detail() {
   Header("레고 "+pack.product_number,ProductBack,false);
   float h=Mathf.Clamp(height-(showInspectionOptions?501:430),120,316);
   Card(new Rect(20,77,350,h),Color.white);
   GUI.DrawTexture(new Rect(40,93,310,h-32),Cover(Car?"Model-car":"Model-comet"),ScaleMode.ScaleToFit);
   float y=h+92;
   Label(20,y,350,38,pack.title,25,ink,true);
   Label(20,y+42,350,34,pack.steps.Length+"단계  ·  부품 사진 검사와 3D 안내",15,muted);
   if(Btn(new Rect(20,y+91,Car?170:350,44),"공식 설명서 ↗",Color.white,teal))Application.OpenURL(pack.source_url);
   if(Car&&Btn(new Rect(200,y+91,170,44),"조립 영상",Color.white,teal))Run(OpenFilm());
   if(Btn(new Rect(20,y+149,350,44),showInspectionOptions?"서버 옵션 닫기":"추가 검사 옵션 · 서버 연결",pale,teal))
    showInspectionOptions=!showInspectionOptions;
   if(showInspectionOptions){
    if(Btn(new Rect(20,y+203,170,44),"매 단계 확인")){onDemand=false;Run(StartLesson(false));}
    if(Btn(new Rect(200,y+203,170,44),"막힐 때만 확인")){onDemand=true;Run(StartLesson(false));}
   }
   Secondary(height-132,"단계 번호로 찾기",()=>OpenKitGrid(false));
   Primary("1단계부터 보기",FirstPage);
  }
  void Progress(float y) {
   for(int i=0;i<pack.steps.Length;i++){bool done=session!=null&&Array.IndexOf(ProgressIds,pack.steps[i].id)>=0;Card(new Rect(20+i*(350f/pack.steps.Length),y,350f/pack.steps.Length-3,5),done?teal:i==current?teal:new Color(.86f,.89f,.90f));}
  }
  void OpenOfflineStep(int index){
   current=Mathf.Clamp(index,0,Last);session=null;inspection=null;
   if(!Previewing){
    PlayerPrefs.SetInt("manual.step."+pack.id,current);RememberProject(pack.id,"lego");
    PlayerPrefs.SetString("guide.mode."+pack.id,"manual");PlayerPrefs.Save();
   }
   Go(Page.Guide);
  }
  static readonly string[] assistSteps={"car-step-05","car-step-12","car-step-17","car-step-21","comet-step-01","comet-step-03","comet-step-05"};
  void GuidePage() {
   if(session==null&&readingLarge){
    ReadLarge(Normal(current),current,Last+1,pack.product_number+"   ·   "+(current+1)+" / "+pack.steps.Length+"단계",new Rect(0,0,1,1));return;
   }
   Header(pack.title,session==null?ProductBack:Page.Detail);
   if(session==null){
    if(page!=Page.Guide)return;
    Progress(69);
    Label(20,86,204,36,(current+1)+" / "+pack.steps.Length+"단계",16,teal,true);
    if(Btn(new Rect(146,78,112,44),"단계 영상",bg,teal)){Run(OpenFilm(current));return;}
    if(Btn(new Rect(261,78,109,44),"단계 찾기",bg,teal)){OpenKitGrid(false);return;}
    Label(20,123,350,40,Step.title,23,ink,true);
    GuideImage(new Rect(20,170,350,height-402),Normal(current));
    Instruction(new Rect(20,height-224,350,75),LibraryText(pack.product_number,Step.id,Step.instruction));
    if(Btn(new Rect(20,height-145,96,49),"부품 "+Step.assembly_part_ids.Length+"개",Color.white,ink))OpenRequiredParts();
    if(Btn(new Rect(124,height-145,108,49),"3D 조립",Color.white,ink))OpenMotion(true);
    if(Btn(new Rect(240,height-145,130,49),"사진 검사",pale,teal)){if(Has86(Step.id))Start86(Step.id);else BeginParts(Step.id,pack.product_number+" · "+(current+1)+"단계");return;}
    if(Btn(new Rect(20,height-80,108,56),"이전",Color.white,ink,current>0))OpenOfflineStep(current-1);
    if(Btn(new Rect(138,height-80,232,56),current<Last?"다음 단계":Previewing?"목록으로":"완성 · 작품 목록")){
     if(current<Last)OpenOfflineStep(current+1);else FinishManual();
    }
    return;
   }
   float top=107;
   Progress(top);
   Label(20,top+13,350,24,$"{current+1} / {pack.steps.Length}단계",14,teal,true);
   Label(20,top+45,350,40,Step.title,24,ink,true);
   float y=height-286;
   Picture(new Rect(20,top+92,350,y-top-102),Normal(current));
   Label(20,y,350,55,LibraryText(pack.product_number,Step.id,Step.instruction),16);
   if(Btn(new Rect(20,y+59,170,43),"부품 · "+Step.assembly_part_ids.Length+"개",Color.white,teal))OpenRequiredParts();
   if(Btn(new Rect(200,y+59,170,43),"부품 사진 검사",pale,teal))
    BeginParts(Step.id,pack.product_number+" · "+(current+1)+"단계");
   if(Btn(new Rect(20,height-175,170,43),"3D 조립 보기",Color.white,ink))OpenMotion(true);
   if(Btn(new Rect(200,height-175,170,43),"단계 찾기",Color.white,muted))Go(Page.Steps);
   if(!onDemand&&Array.IndexOf(assistSteps,Step.model_key)>=0)Secondary(height-126,"빠짐·위치·방향 함께 확인",()=>OpenPhoto39("assist",Step.model_key,Page.Guide));
   if(onDemand&&current<Last)Secondary(height-126,"검사 없이 다음 단계",()=>Run(Jump(current+1)));
   Primary(onDemand?"막힌 부분 확인하기":"조립했어요 · 사진 찍기",()=>BeginCapture(false));
  }
  void Steps() {
   Header("전체 "+pack.steps.Length+"단계",session==null?ProductBack:Page.Guide);float y=session==null?85:112;
   if(page!=Page.Steps)return;
   if(session==null){
    int cols=pack.steps.Length<=8?1:2;
    int rows=(pack.steps.Length+cols-1)/cols;
    float pitch=Mathf.Min(80,(height-y-32)/rows);
    int saved=PlayerPrefs.GetInt("manual.step."+pack.id,-1);
    for(int i=0;i<pack.steps.Length;i++){
     var rect=new Rect(20+i%cols*180,y+i/cols*pitch,cols==1?350:170,pitch-6);
     bool active=i==saved;
     Card(rect,active?ink:Color.white);
     Label(rect.x+6,rect.y,30,rect.height,(i+1).ToString("D2"),14,active?Color.white:teal,true,TextAnchor.MiddleCenter);
     Label(rect.x+41,rect.y,rect.width-45,rect.height,pack.steps[i].title,cols==1?17:14,active?Color.white:ink,true,TextAnchor.MiddleLeft);
     if(!busy && GUI.Button(rect,GUIContent.none,GUIStyle.none)){OpenOfflineStep(i);return;}
    }
    return;
   }
   stepsScroll=GUI.BeginScrollView(new Rect(20,y,350,height-y-190),stepsScroll,new Rect(0,0,330,pack.steps.Length*69));
   for(int i=0;i<pack.steps.Length;i++){int index=i;bool done=session!=null&&Array.IndexOf(ProgressIds,pack.steps[i].id)>=0;
    if(Btn(new Rect(0,i*69,330,57),(i+1).ToString("D2")+"   "+pack.steps[i].title+(done?"   완료":""),Color.white,done?teal:ink,Time.unscaledTime>stepsDragUntil)){Run(Jump(index));}}
   GUI.EndScrollView();Label(20,height-160,350,48,"건너뛴 단계는 확인 완료로 기록하지 않아요.\n막힌 단계로 돌아와 사진을 확인할 수 있어요.",13,muted);
   Primary("현재 단계로 돌아가기",()=>Go(Page.Guide));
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
   if(error){Picture(new Rect(20,215,170,190),photo,CurrentIssue.bbox);Picture(new Rect(200,215,170,190),Normal(current));Label(20,412,170,24,"지금 모습",13,coral,true,TextAnchor.MiddleCenter);Label(200,412,170,24,"정상 모습",13,teal,true,TextAnchor.MiddleCenter);Label(20,452,350,66,RepairText,17);Secondary(height-134,"다시 사진 확인하기",()=>BeginCapture(true));Primary("해당 부품을 3D로 확인",()=>OpenMotion(false));}
   else{Picture(new Rect(20,215,350,245),photo??Normal(current));Label(20,481,350,70,trial?"사진에서는 큰 차이가 보이지 않아요. 안내와 비교한 뒤 다음 단계로 진행해 주세요. 이 결과는 참고용이에요.":held?"AI의 정상 추정과 자동 승인은 달라요. 실제 정상·누락 사진으로 승인 성능을 검증한 뒤 다음 단계 진행을 활성화합니다.":pass?(demo?"샘플 확인 완료예요. 실제 사진의 AI 승인과는 별도로 기록해요.":"정상 조립 확인을 완료했어요."):inspection.reason,15,muted);
    if(pass&&!held)Primary(trial?(current==Last?(ProgressIds.Length>=Last?"가이드 마치기":"현재 단계 확인 기록"):"확인했어요 · 다음 단계"):(current==Last?"완성 확인하기":"다음 단계로"),()=>Run(Advance()));else{Secondary(height-134,"3D 조립 방법 보기",()=>OpenMotion(true));Primary(modelProbe?"다른 AI 입력 확인":"다른 각도로 다시 촬영",()=>BeginCapture(true));}}
  }
  void OpenMotion(bool assembly){camera.StopCamera();assemblyView=assembly;var issue=CurrentIssue;if(!assembly&&issue==null){notice="확인된 부품 안내가 없어요.";return;}var ids=assembly?Step.assembly_part_ids:issue.part_ids;string key=assembly?Step.model_key:issue.model_key;string motion=assembly?"assemble":issue.animation_key;if(!viewer.OpenLego(key,motion,ids)){notice="3D 안내를 열지 못했어요.";return;}viewer.FrameGuide(Car?-35:18,Car?(current<3?-28:28):-12);Go(Page.Correction);Debug.Log("GUIDE31_3D "+Step.id+" "+motion);}
  void Correction() {
   Header(assemblyView?"조립 방법 보기":"부품을 이렇게 끼워요",inspection==null?Page.Guide:Page.Result);
   Label(20,115,350,48,assemblyView?Step.title:"초록 부품을 따라 끼워요",21,ink,true);Picture(new Rect(20,175,350,Mathf.Min(285,height-400)),viewer.Texture);ViewerGestures39(new Rect(20,175,350,Mathf.Min(285,height-400)));
   if(Btn(new Rect(20,height-225,109,35),"기본 각도",Color.white,teal))viewer.ResetView();
   if(Btn(new Rect(140,height-225,109,35),"다시 보기",Color.white,teal))viewer.Lego.Replay();
   if(Btn(new Rect(260,height-225,110,35),"단계 영상",Color.white,teal))Run(OpenFilm(current));
   Label(20,height-179,350,52,assemblyView?Step.instruction:RepairText,15,muted);
   if(Btn(new Rect(20,height-126,170,36),"사진 위에 겹치기",Color.white,teal)){var issue=CurrentIssue;OpenPhotoOverlay(assemblyView?Step.model_key:issue.model_key,assemblyView?"assemble":issue.animation_key,assemblyView?Step.assembly_part_ids:issue.part_ids,photo,modelProbe||demo,Step.title,Page.Correction);}
   if(Btn(new Rect(200,height-126,170,36),"카메라 마커 AR",Color.white,teal))Go(Page.AR);
   Primary(assemblyView?"조립 단계로 돌아가기":"고쳤어요 · 다시 확인",()=>{if(assemblyView)Go(Page.Guide);else BeginCapture(true);});
  }
  void VideoPage(){Header("수정 동작 영상",Page.Correction);Label(20,116,350,45,Step.title,24,ink,true);Picture(new Rect(20,178,350,320),videoTexture);Label(20,518,350,50,"LDraw 부품으로 만든 수정 안내 영상이에요.\n초록색 부품이 들어가는 방향을 확인하세요.",14,muted);Secondary(height-134,player.isPlaying?"일시 정지":"계속 재생",()=>{if(player.isPlaying)player.Pause();else player.Play();});Primary("3D 안내로 돌아가기",()=>Go(Page.Correction));}
  void CarVideoPage(){if(fullVideo){GUI.color=Color.black;GUI.DrawTexture(new Rect(0,0,390,height),Texture2D.whiteTexture);GUI.color=Color.white;GUI.DrawTexture(new Rect(0,0,390,height),videoTexture,ScaleMode.ScaleToFit);if(Btn(new Rect(8,height-36,60,28),"닫기",Color.white,ink)){fullVideo=false;Screen.orientation=ScreenOrientation.Portrait;}if(Btn(new Rect(76,height-36,90,28),player.isPlaying?"일시 정지":"재생",Color.white,teal)){if(player.isPlaying)player.Pause();else player.Play();}if(player.isPrepared){float t=(float)player.time;float n=GUI.HorizontalSlider(new Rect(180,height-27,196,16),t,0,(float)player.length);if(Mathf.Abs(n-t)>1)player.time=n;}return;}Header("자동차 조립 영상",Page.Detail,false);Label(20,100,350,70,"작은 부품에서\n오프로드 자동차까지",27,ink,true);Label(20,187,350,35,"LEGO 31040 · 65개 부품 · 21단계",14,teal,true);if(Btn(new Rect(255,445,120,32),"크게 보기",Color.white,teal)){fullVideo=true;Screen.orientation=ScreenOrientation.LandscapeLeft;Debug.Log("GUIDE32_CAR_FULLSCREEN");}Picture(new Rect(12,240,366,206),videoTexture);Label(20,467,350,70,"직접 렌더한 3D 가이드 영상이에요.\n바퀴 수정·가상 AR 배치 예시를 포함해요.\n자동차 AI 판정과 실기기 AR 촬영은 아니에요.",13,muted);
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
  void Complete(){Header("완성",Page.Home);Label(20,124,350,94,Trial?"가이드를\n끝까지 따라왔어요":"해냈어요!\n가이드를 마쳤어요",30,teal,true);Picture(new Rect(20,220,350,265),Normal(Last));Label(20,509,350,60,demo?pack.steps.Length+"개 체험 단계를 모두 확인했어요.\n실제 조립 승인 기록은 만들지 않았어요.":Trial?pack.steps.Length+"개 단계를 AI 추정으로 진행했어요.\n실제 조립 검증 완료와는 별도 기록이에요.":pack.steps.Length+"개 단계를 모두 확인했어요.",16,muted);Primary("다른 가이드 둘러보기",()=>Go(Page.Home));}
  void SettingsPage(){Settings39();}
  void Go(Page next){
   if(next!=page){readingLarge=false;if(page==Page.PaperGuide||page==Page.BasicLesson)CancelFold95();}
   drawUntil=Time.unscaledTime+1f;
   UnityEngine.Rendering.OnDemandRendering.renderFrameInterval=1;
   if(scene!=null && PartPage(page) && !PartPage(next))LeaveParts();
   else if((page==Page.Placement||page==Page.StepOrbit)&&next!=page)viewer.ReleasePlacement();
   if(linked81 && !Retain81(next))Release81();
   if(checking!=null && (page==Page.FindPhoto||page==Page.StepResult) &&
      next!=Page.FindPhoto && next!=Page.StepResult)ReleaseStepCheck();
   if(next==Page.Home||next==Page.Catalog){
    previousFilter=null;scrollSpeed=0;
    resumeLabel=null;
    if(selected39!=null){Destroy(selected39);selected39=null;}
    if(photo!=null){Destroy(photo);photo=null;}

   }
   Screen.sleepTimeout=next==Page.Home||next==Page.Catalog||next==Page.Settings
    ?SleepTimeout.SystemSetting:SleepTimeout.NeverSleep;
   if(next==Page.Home||next==Page.Catalog||next==Page.Product)previewId=null;
   if(next==Page.KitGrid&&page==Page.KitGrid)numberPad=false;
   if(next==Page.Settings&&page!=Page.AdvancedSettings)settingsBack=page;
   if(next==Page.ArrivalSteps&&activeProduct!=null&&IsTruck){OpenKitGrid(false);return;}
   if(next==Page.ArrivalSteps){
    if(arrivalIndex?.steps==null||arrivalIndex.steps.Length==0){notice="단계 자료를 열지 못했어요.";return;}
    PrepareStepGrid();
   }
   if(next==Page.Detail){showInspectionOptions=false;session=null;inspection=null;}

   bool sharePage=page==Page.TruckBook && next==Page.TruckBook && truckPageImage!=null && truckPdfPage==BookStep.pdf_pages[bookSheet];
   if(!sharePage && (page==Page.TruckManual||page==Page.TruckBook))ReleaseTruckManual();
   if(page==Page.PhotoOverlay&&next!=page)LeavePhotoOverlay();
   if(fullVideo&&next!=Page.CarVideo){fullVideo=false;Screen.orientation=ScreenOrientation.Portrait;}
   if(page==Page.KitGuide&&next!=page)ReleaseKitImage();
   if((page==Page.Video||page==Page.CarVideo||page==Page.AssemblyFilm)&&next!=page){
    player.Stop();player.targetTexture=null;
    if(videoTexture!=null){videoTexture.Release();Destroy(videoTexture);videoTexture=null;}
   }
   if((page==Page.AR||page==Page.PaperAR||page==Page.Ar61)&&next!=page&&ar!=null)ar.Exit();
   if(page==Page.FindPhoto&&next!=page){photoRevision39++;if(local86){ClearTicket81();picking39=false;Discard81(ref selected39);photoReady39=false;}}
   if(next!=Page.Capture)camera.StopCamera();
   page=next;
   if(next!=Page.BasicLesson)viewer.HideLesson87();
   viewer.ShowViewer(next==Page.BasicLesson||next==Page.StepOrbit||next==Page.Placement||next==Page.PaperGuide||next==Page.ArrivalModel||next==Page.Repair61||next==Page.TruckRepair||next==Page.Correction);
   notice="";
   if(next==Page.TruckBook){bookTools=false;LoadBookPage(sharePage);}
  }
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
  void Save(Session s){
   RememberProject(s.guide_id,"lego");session=s;demo=s.analysis_mode=="fixture";
   current=Array.FindIndex(pack.steps,x=>x.id==s.current_step_id);if(current<0)current=0;
   savedSession=s.id;PlayerPrefs.SetString(SessionKey,s.id);
   PlayerPrefs.SetInt("workshop.sessionStage."+s.guide_id,current);
   PlayerPrefs.SetInt("workshop.sessionDone."+s.guide_id,s.completed||s.fixture_completed||s.model_trial_completed?1:0);
   PlayerPrefs.Save();
  }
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
   if(string.IsNullOrEmpty(path)){pickingOverlayPhoto=false;picking39=false;if(page==Page.Capture||(page==Page.FindPhoto&&!photoReady39))StartCoroutine(camera.StartCamera());return;}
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

  void VideoSize(int w,int h){if(videoTexture!=null){videoTexture.Release();Destroy(videoTexture);}videoTexture=new RenderTexture(w,h,0);videoTexture.Create();
   var previous=RenderTexture.active;RenderTexture.active=videoTexture;GL.Clear(true,true,Color.white);RenderTexture.active=previous;
   player.targetTexture=videoTexture;}

  IEnumerator StartAR(){if(ar==null)yield break;camera.StopCamera();var issue=CurrentIssue;if(!assemblyView&&issue==null)yield break;if(!ar.ConfigureLego(assemblyView?Step.model_key:issue.model_key,assemblyView?"assemble":issue.animation_key,assemblyView?Step.assembly_part_ids:issue.part_ids)){notice="AR 안내 자산을 열지 못했어요.";yield break;}yield return ar.Enter();Debug.Log("GUIDE31_AR active="+ar.Active);}
  // Keep polling touch input at the normal rate. Static pages need fewer draws
  // once the pointer is idle. Never throttle the camera, AR or an animation.
  float drawUntil;
  void UpdateRendering(){
   bool still=(page==Page.Link81&&local86&&sheet86!=Sheet86.Motion)||page==Page.Settings||page==Page.ResourcesMenu||
     (page==Page.PaperGuide&&(foldPicker||!viewer.Paper.Playing))||
     (page==Page.StepOrbit&&!orbitSpinning)||
     (page==Page.Placement&&!coachRunning)||
     (page==Page.AssemblyFilm&&player.isPrepared&&!player.isPlaying)||
     page==Page.Product||page==Page.KitGuide||page==Page.KitGrid||page==Page.PartSetup||page==Page.PartResult||page==Page.Home||page==Page.Catalog||page==Page.Detail||
     page==Page.Arrival||page==Page.ArrivalSteps||page==Page.Steps||
     page==Page.Guide||page==Page.Step61||page==Page.BasicBook||
     (page==Page.BasicLesson&&(stepList87||viewer.Lesson87==null||!viewer.Lesson87.Running))||page==Page.RequiredParts||
     (page==Page.TruckBook&&truckPageImage!=null&&!bookZoom);
   if(!still||busy||Input.touchCount>0||Input.anyKey||Input.mouseScrollDelta.y!=0||
      TouchScreenKeyboard.visible)drawUntil=Time.unscaledTime+1f;
   bool liveCamera = camera != null && camera.Streaming;
   bool animating=settling95||viewer.Changing95||page==Page.AssemblyFilm&&player.isPlaying ||
       page==Page.BasicLesson&&!stepList87&&viewer.Lesson87!=null&&viewer.Lesson87.Running ||
       page==Page.PaperGuide&&!foldPicker&&viewer.Paper!=null&&viewer.Paper.Playing;
   int target = liveCamera||animating ? 60 : 30;
   if(Application.targetFrameRate!=target)Application.targetFrameRate=target;
   int interval=!liveCamera && Time.unscaledTime>drawUntil?5:1;
   if(UnityEngine.Rendering.OnDemandRendering.renderFrameInterval!=interval)
    UnityEngine.Rendering.OnDemandRendering.renderFrameInterval=interval;
  }
  void Update(){
   if(launch101!=null)return;
   UpdateRendering();
   AdvanceCoach();
   SpinStudyModel();
   if(page==Page.TruckParts && Input.touchCount==1) {
    var touch=Input.GetTouch(0);
    float scale=uiScale;
    float y=TouchPoint(touch.position).y;
    if(touch.phase==TouchPhase.Moved && y>192 && y<height-153) {
     truckPartScroll.y=Mathf.Max(0,truckPartScroll.y+touch.deltaPosition.y/scale);
     stepsDragUntil=Time.unscaledTime+.25f;
    }
   }
   if(page==Page.Home||page==Page.Catalog)ScrollShelf();

   if(page==Page.Steps&&session!=null&&Input.touchCount>0){
    var touch=Input.GetTouch(0);float scale=uiScale;float y=TouchPoint(touch.position).y;
    if(touch.phase==TouchPhase.Moved&&y>100&&y<height-180){
     stepsScroll.y=Mathf.Clamp(stepsScroll.y+touch.deltaPosition.y/scale,0,Mathf.Max(0,pack.steps.Length*69-(height-(session==null?85:112)-190)));
     stepsDragUntil=Time.unscaledTime+.2f;
    }
   }
   if(busy&&local86&&search86&&progressTotal86>0&&Input.GetKeyDown(KeyCode.Escape))stopFind88=true;
   if(!busy&&Input.GetKeyDown(KeyCode.Escape)){
    if(page==Page.Check94){Go(origin94);return;}
    if(readingLarge){readingLarge=false;return;}
    if(page==Page.StepOrbit){ExitOrbit();return;}
    if(page==Page.Placement){Go(placementOrigin);return;}
    if(page==Page.Link81){if(local86)Return86();else Go(Page.TruckBook);return;}
    if(page==Page.PartSetup){Go(partOrigin);return;}
    if(page==Page.PartResult){if(largeComparison!=0)largeComparison=0;else Go(example39?Page.PartSetup:partOrigin);return;}
    if(page==Page.StepResult){Go(checkReturn);return;}
    if(page==Page.AdvancedSettings){Go(Page.Settings);return;}
    if(page==Page.Settings){Go(settingsBack);return;}
    if(page==Page.ResourcesMenu){Go(Page.Product);return;}
    if(page==Page.AssemblyFilm){Go(filmOrigin);return;}
    if(page==Page.Product){Go(Page.Home);return;}
    if(page==Page.KitGrid){if(numberPad)numberPad=false;else Go(gridOrigin);return;}
    if(page==Page.Detail||page==Page.KitGuide){Go(ProductBack);return;}
    if(page==Page.Steps){Go(session==null?ProductBack:Page.Guide);return;}
    if(page==Page.Correction){Go(inspection==null?Page.Guide:Page.Result);return;}
    if(page==Page.FindPhoto||page==Page.PaperCheck){if(local86)ClearTicket81();Go(photoBack39);return;}if(page==Page.PaperAR){Go(Page.PaperGuide);return;}if(page==Page.PaperGuide){if(foldPicker)foldPicker=false;else if(foldFocus)foldFocus=false;else Go(Page.Home);return;}if(page==Page.PhotoOverlay){Go(overlayReturn);return;}if(page==Page.Quit){Go(Page.Home);return;}if(page==Page.Home||page==Page.Catalog){if(keyboardOpen){GUI.FocusControl(null);return;}if(query39.Length>0||search39!=null)CloseSearch();else if(shelf!=Shelf.All)SelectShelf(Shelf.All);else Go(Page.Quit);return;}if(page==Page.RequiredParts){Go(Page.Guide);return;}if(page==Page.Guide){Go(session==null?ProductBack:Page.Detail);return;}if(page==Page.BasicLesson){PreviousBasic87();return;}if(page==Page.BasicBook){Go(Page.Home);return;}if(page==Page.Ar61){Go(Page.Repair61);return;}if(page==Page.Repair61){Go(Page.PaperCheck);return;}if(page==Page.Step61){Go(Page.TruckBook);return;}if(page==Page.TruckBook){if(bookTools)bookTools=false;else if(bookZoom)bookZoom=false;else Go(ProductBack);return;}if(page==Page.CarVideo){Go(Page.Detail);return;}
    if(page==Page.TruckManual){Go(truckManualBack);return;}if(page==Page.TruckParts){Go(truckPartsBack);return;}
    if(page==Page.TruckRepair){Go(Page.PaperCheck);return;}if(page==Page.ArrivalModel){Go(Page.TruckBook);return;}if(page==Page.ArrivalSteps){Go(ProductBack);return;}if(page==Page.Arrival){Go(ProductBack);return;}
    if(page==Page.AR||page==Page.Video)Go(Page.Correction);
    else if(page==Page.Complete)Go(Page.Home);
    else Go(session==null?Page.Home:Page.Guide);
   }
  }
  void OnDestroy(){Release81();icons.Release();UnityEngine.Rendering.OnDemandRendering.renderFrameInterval=1;if(scene!=null)LeaveParts();if(checking!=null)ReleaseStepCheck();ReleaseTruckManual();if(selected39!=null)Destroy(selected39);if(photo!=null)Destroy(photo);if(round!=null)Destroy(round);if(videoTexture!=null){videoTexture.Release();Destroy(videoTexture);}if(player!=null)player.Stop();}
 }
}
