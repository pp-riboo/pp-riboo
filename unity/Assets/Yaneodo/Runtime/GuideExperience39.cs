using System;using System.Collections;using System.Collections.Generic;using UnityEngine;
namespace Yaneodo {
 [Serializable] public class CatalogEntry39 {public string id,title,subtitle,category,product_number,cover,keywords,destination,author,source;public int count;public KitStage[] stages;[NonSerialized] public string searchKey;}
 [Serializable] public class Catalog39 {public CatalogEntry39[] items;}
 [Serializable] public class SearchMatch39 {public string id,title;public float score;}
 [Serializable] public class SearchResults39 {public string source,status,product_number;public SearchMatch39[] items;}
 [Serializable] public class Assist39 {public string source,model_version,model_key,category,reason;public float confidence,error_score;public Bounds2D bbox;public bool can_advance,real_photo_validated;public TruckCorrection correction;public TruckPartMatch[] part_matches;}
 public sealed partial class GuideExperience {
  Catalog39 catalog39;string query39="",filter39="lego",searchMessage39="";Vector2 catalogScroll39;SearchResults39 search39;bool developer39,example39;
  PaperGuide39 paper39;int paperStep39;bool paperFinished39,picking39,photoReady39;string photoPurpose39="search",assistKey39="";Texture2D selected39;Assist39 hint39;int photoRevision39;Page photoBack39;int gestureFrame39;bool paperAr39;
  float listTop,listBottom;
  string resumeLabel;
  readonly List<CatalogEntry39> filteredEntries=new List<CatalogEntry39>();
  string previousQuery,previousFilter;
  SearchResults39 previousSearch;
  int otherHits;
  string paperCount91;
  void LoadCatalog39(){
   if(catalog39!=null)return;
   listView=PlayerPrefs.GetInt("workshop.list")==1;
   var entries=new List<CatalogEntry39>();
   foreach(string path in new[]{"catalog39","Workshop/kits","Workshop/folds"}){
    var data=Resources.Load<TextAsset>(path);
    entries.AddRange(JsonUtility.FromJson<Catalog39>(data.text).items);
    Resources.UnloadAsset(data);
   }
   LoadBasics87();
   int at=0;
   foreach(var work in scripts87.items){
    if(!work.id.StartsWith("fold-"))continue;
    entries.Insert(at++,new CatalogEntry39{id=work.id,title=work.title,category="origami",
     destination="fold91",keywords=work.keywords,product_number="",count=work.steps.Length,
     subtitle="정사각형 종이 · "+work.steps.Length+"단계"});
   }
   foreach(var item in entries){
    if(item.destination=="truck"){item.count=arrivalIndex.steps.Length;item.keywords+=" 플랫베드 트럭과 헬리콥터 flatbed truck with helicopter 헬기";}
    if(item.destination=="car"){item.count=21;item.keywords+=" 사막 레이서 데저트 레이서";}
    if(item.destination=="comet"){item.count=6;item.keywords+=" 우주 시대 이야기 tales of the space age";}
    if(item.destination=="paper"&&item.count==0)
     item.count=JsonUtility.FromJson<PaperGuide39>(Resources.Load<TextAsset>("Origami39/"+item.id).text).steps.Length;
    item.searchKey=SearchKey(item.product_number+" "+item.title+" "+item.keywords+(item.category=="lego"?" 레고 LEGO":" 종이접기"));
   }
   paperCount91=entries.FindAll(e=>e.category=="origami").Count+"종";
   catalog39=new Catalog39{items=entries.ToArray()};
   var lastId=PlayerPrefs.GetString("guide39.last","");
   var last=entries.Find(item=>item.id==lastId);
   filter39=PlayerPrefs.GetString("workshop.tab",last?.category??"lego")=="origami"?"origami":"lego";
  }

  static string SearchKey(string value){
   return value.ToLowerInvariant().Replace(" ","").Replace("-","").Replace("#","").Replace("·","");
  }
  void ResetCatalog(string category,string query=""){
   if(filter39!=category)SaveTab(category);
   shelf=Shelf.All;scrollSpeed=0;
   filter39=category;query39=query;search39=null;searchMessage39="";
   catalogScroll39=Vector2.zero;resumeLabel=null;
  }
  void CloseSearch(){ResetCatalog(filter39);GUI.FocusControl(null);}
  List<CatalogEntry39> FilteredCatalog(){
   if(previousQuery==query39&&previousFilter==filter39&&previousSearch==search39&&previousShelf==shelf)return filteredEntries;
   previousShelf=shelf;
   previousQuery=query39;previousFilter=filter39;previousSearch=search39;
   filteredEntries.Clear();otherHits=0;
   string phrase=SearchKey(query39);
   var words=Array.ConvertAll(query39.Split(new[]{' '},StringSplitOptions.RemoveEmptyEntries),SearchKey);
   foreach(var entry in catalog39.items){
    if(search39!=null){
     if(search39.items==null||!Array.Exists(search39.items,x=>x.id==entry.id))continue;
    }else if(!entry.searchKey.Contains(phrase)&&!Array.TrueForAll(words,w=>entry.searchKey.Contains(w)))continue;
    if(entry.category==filter39){if(query39.Length>0||search39!=null||MatchesShelf(entry))filteredEntries.Add(entry);}else otherHits++;
   }
   if(phrase.Length>0&&filter39=="origami"){
    if(basicBook==null)basicBook=JsonUtility.FromJson<BaseBook>(Resources.Load<TextAsset>("PaperBasics/lessons").text);
    foreach(var lesson in basicBook.items)
     if(SearchKey(lesson.title+" 기본형").Contains(phrase))
      filteredEntries.Add(new CatalogEntry39{destination="basic",category="origami",id=lesson.id,title=lesson.title,cover="PaperBasics/"+lesson.id,count=BasicCount87(lesson.id)});
   }
   if(shelf==Shelf.Active&&query39.Length==0&&search39==null){
    filteredEntries.Sort((a,b)=>PlayerPrefs.GetInt("workshop.order."+b.id).CompareTo(PlayerPrefs.GetInt("workshop.order."+a.id)));
   }
   return filteredEntries;
  }
  Texture2D Artwork(CatalogEntry39 entry){
   if(entry.category=="origami")return Cover("PaperCovers91/"+entry.id);
   return Cover(entry.destination=="kit"||entry.destination=="basic"?entry.cover:"Model-"+entry.destination);
  }
  int SavedIndex(CatalogEntry39 item){
   if(item.destination=="truck"){
    var saved=PlayerPrefs.GetString(BookPosition,"");
    return Array.FindIndex(arrivalIndex.steps,x=>x.id==saved);
   }
   if(item.category=="origami")return PlayerPrefs.GetInt("paper.manual."+item.id,-1);
   if(item.destination=="kit")return PlayerPrefs.GetInt("kit.step."+item.id,-1);
   return PlayerPrefs.GetString("guide.mode."+item.id)=="manual"?PlayerPrefs.GetInt("manual.step."+item.id,-1):-1;
  }
  CatalogEntry39 recent;
  int recentStage;
  bool Finished(CatalogEntry39 item){
   if(item.category=="origami")return PlayerPrefs.GetInt("paper.manual.complete."+item.id)==1;
   if(HasSession(item)&&PlayerPrefs.GetString("guide.mode."+item.id)=="session")return PlayerPrefs.GetInt("workshop.sessionDone."+item.id)==1;
   return PlayerPrefs.GetInt("workshop.complete."+item.id)==1;
  }
  bool HasSession(CatalogEntry39 item){
   return (item.destination=="car"||item.destination=="comet")&&PlayerPrefs.HasKey("guide.session."+item.id);
  }
  string LastProject(){
   string last=PlayerPrefs.GetString("workshop.last."+filter39,PlayerPrefs.GetString("guide39.last",""));
   recent=null;recentStage=-1;
   int newest=-1;
   foreach(var item in catalog39.items){
    if(item.category!=filter39||Finished(item))continue;
    int index=SavedIndex(item);
    if(index<0&&HasSession(item))index=PlayerPrefs.GetInt("workshop.sessionStage."+item.id,-1);
    if(index>=item.count||(index<0&&!HasSession(item)))continue;
    int stamp=PlayerPrefs.GetInt("workshop.order."+item.id);
    if(item.id!=last&&stamp<=newest)continue;
    newest=stamp;recent=item;recentStage=index;
    if(item.id==last)break;
   }
   if(recent==null)return "";
   if(recentStage<0)return "서버에 저장된 조립";
   if(recent.destination=="truck"){
    var step=arrivalIndex.steps[recentStage];
    int total=step.component=="truck"?truckCount:recent.count-truckCount;
    return (step.component=="truck"?"트럭 ":"헬리콥터 ")+step.manual_step+" / "+total+"단계";
   }
   return (recentStage+1)+" / "+recent.count+"단계";
  }
  GUIStyle searchField;
  bool listView,keyboardOpen;
  void Home39(){
   LoadCatalog39();
   bool lego=filter39=="lego";
   string tab=lego?"레고":"종이접기",other=lego?"종이접기":"레고";
   string alternate=lego?"origami":"lego";
   Label(20,9,166,45,tab,26,ink,true,TextAnchor.MiddleLeft);
   Label(lego?82:136,12,64,42,lego?"20종":paperCount91,15,muted,true,TextAnchor.MiddleLeft);
   var display=new Rect(209,10,91,43);
   Icon(listView?"grid":"list",new Rect(221,23,17,17),teal);
   Label(246,10,53,43,listView?"격자":"목록",15,teal,true,TextAnchor.MiddleLeft);
   if(PressArea(display)){
    listView=!listView;catalogScroll39=Vector2.zero;scrollSpeed=0;
    PlayerPrefs.SetInt("workshop.list",listView?1:0);PlayerPrefs.Save();return;
   }
   if(Btn(new Rect(307,10,63,43),"설정",Color.white,ink)){Go(Page.Settings);return;}
   if(searchField==null)searchField=new GUIStyle(input){padding=new RectOffset(40,8,10,10)};
   GUI.SetNextControlName("catalogQuery39");
   string typed=GUI.TextField(new Rect(20,62,248,47),query39,48,searchField);
   Icon("search",new Rect(33,76,19,19),muted);
   if(typed!=query39){
    // Android can restore the initial empty string when dismissing the keyboard.
    if(typed.Length==0&&keyboardOpen&&!TouchScreenKeyboard.visible)GUI.FocusControl(null);
    else ResetCatalog(filter39,typed);
   }
   keyboardOpen=TouchScreenKeyboard.visible;
   bool searching=query39.Length>0||search39!=null;
   if(query39.Length==0&&GUI.GetNameOfFocusedControl()!="catalogQuery39")
    Label(60,62,205,47,lego?"품번 또는 모델명 검색":"종이접기 이름 검색",15,muted,false,TextAnchor.MiddleLeft);
   if(Btn(new Rect(276,62,94,47),searching?"지우기":lego?"상자 사진":"기본형",pale,teal)){
    GUI.FocusControl(null);
    if(searching)CloseSearch();
    else if(lego)OpenPhoto39("search","",Page.Home);else OpenBasicBook();
    return;
   }
   var shown=FilteredCatalog();
   if(resumeLabel==null)resumeLabel=LastProject();
   listTop=130;
   if(searching){
    Label(21,120,163,43,"검색 결과  "+shown.Count,15,ink,true,TextAnchor.MiddleLeft);
    if(otherHits>0&&Btn(new Rect(188,119,182,43),other+" "+otherHits+"개 보기",bg,teal)){
     ResetCatalog(alternate,query39);GUI.FocusControl(null);return;
    }
    listTop=166;
   }else{
    bool showRecent=shelf==Shelf.All&&resumeLabel.Length>0;
    if(showRecent&&ContinueCard())return;
    float tabY=showRecent?285:122;
    if(ShelfBar(tabY))return;
    listTop=tabY+54;
   }
   if(searchMessage39.Length>0){Label(22,listTop,346,46,searchMessage39,14,ink);listTop+=50;}
   listBottom=height-70;
   var frame=new Rect(20,listTop,350,listBottom-listTop);
   int columns=listView?1:2;
   int pinned=!searching&&shelf==Shelf.All&&recent!=null?shown.IndexOf(recent):-1;
   int count=shown.Count-(pinned>=0?1:0);
   int rows=(count+columns-1)/columns;
   int visible=Mathf.Max(1,Mathf.RoundToInt(frame.height/(listView?91f:147f)));
   float pitch=Mathf.Clamp(frame.height/visible,listView?76:130,listView?105:178);
   float extent=rows*pitch;
   catalogScroll39.y=Mathf.Clamp(catalogScroll39.y,0,Mathf.Max(0,extent-frame.height));
   catalogScroll39=GUI.BeginScrollView(frame,catalogScroll39,new Rect(0,0,350,extent),false,false,GUIStyle.none,GUIStyle.none);
   CatalogEntry39 choice=null;
   for(int i=0;i<count;i++){
    float x=i%columns*180,y=(i/columns)*pitch;
    if(y+pitch<catalogScroll39.y||y>catalogScroll39.y+frame.height)continue;
    var item=shown[pinned>=0&&i>=pinned?i+1:i];
    var cell=new Rect(x,y,listView?350:170,pitch-9);
    ShelfCard(item,cell,out bool open,out bool toggled);
    if(open)choice=item;
   }
   GUI.EndScrollView();
   if(extent>frame.height){
    float scale=frame.height/extent;
    Card(new Rect(378,listTop+catalogScroll39.y*scale,4,frame.height*scale),new Color(.68f,.73f,.83f));
   }
   if(choice!=null){Choose39(choice,shelf==Shelf.Active);return;}
   if(shown.Count==0&&!searching)EmptyShelf();
   else if(shown.Count==0){
    Label(20,listTop+42,350,44,"일치하는 작품이 없어요",18,ink,true,TextAnchor.MiddleCenter);
    if(Btn(new Rect(20,listTop+98,350,46),tab+" 전체 보기",Color.white,teal))CloseSearch();
    if(lego&&Btn(new Rect(20,listTop+154,350,46),"공식 설명서에서 검색 ↗",Color.white,teal))
     Application.OpenURL(ManualLink+(System.Text.RegularExpressions.Regex.IsMatch(query39.Trim(),@"^[0-9]{4,7}$")?query39.Trim():""));
   }
   Card(new Rect(-15,height-72,420,90),Color.white);
   for(int i=0;i<2;i++){
    bool active=(i==0)==lego;
    float x=14+184*i,y=height-62;
    var area=new Rect(x,y,178,50);
    if(active)Card(area,pale);
    var c=active?teal:muted;
    float l=x+(i==0?54:39);
    if(i==0){
     Card(new Rect(l+2,y+17,7,6),c);Card(new Rect(l+13,y+17,7,6),c);
     Card(new Rect(l,y+21,22,12),c);
    }else{
     var matrix=GUI.matrix;
     GUI.matrix=matrix*Matrix4x4.TRS(new Vector3(l+11,y+25,0),Quaternion.Euler(0,0,45),Vector3.one);
     GUI.DrawTexture(new Rect(-8,-8,16,16),Texture2D.whiteTexture,ScaleMode.StretchToFill,true,0,c,0,2);
     GUI.DrawTexture(new Rect(-7,-7,7,7),Texture2D.whiteTexture,ScaleMode.StretchToFill,true,0,active?pale:Color.white,0,1);
     GUI.matrix=matrix;
    }
    Label(l+31,y,97,50,i==0?"레고":"종이접기",16,c,true,TextAnchor.MiddleLeft);
    if(!busy&&GUI.Button(area,GUIContent.none,GUIStyle.none)){
     ResetCatalog(i==0?"lego":"origami",query39);GUI.FocusControl(null);return;
    }
   }
  }

  void Choose39(CatalogEntry39 entry,bool resume=false){
   GUI.FocusControl(null);
   if(entry.destination=="fold91"){
    basicLesson=new BaseLesson{id=entry.id,title=entry.title};
    OpenBasics87();return;
   }
   if(entry.destination=="basic"){
    basicLesson=Array.Find(basicBook.items,x=>x.id==entry.id);OpenBasics87();return;
   }
   if(entry.destination=="paper"){OpenPaper39(entry.id);return;}
   SelectProduct(entry);
   if(resume)ResumeProduct();else Go(Page.Product);
  }
  void SelectProduct(CatalogEntry39 entry){
   if(entry.destination=="car"||entry.destination=="comet")SelectPack(entry.destination=="car");
   activeProduct=entry;
   previewId=null;
  }
  void CheckPaper(){
   var step=paper39.steps[paperStep39];
   StartStepCheck(step.id,paper39.title+" "+(paperStep39+1)+"단계",step.instruction,Cover("Origami39/"+step.normal));
  }
  CatalogEntry39 paperEntry;
  void OpenPaper39(string id){paperEntry=Array.Find(catalog39.items,x=>x.id==id);foldFocus=foldPicker=false;paper39=JsonUtility.FromJson<PaperGuide39>((Resources.Load<TextAsset>("Fold93/"+id) ?? Resources.Load<TextAsset>("Origami39/"+id)).text);paperStep39=Mathf.Clamp(PlayerPrefs.GetInt("paper.manual."+id,0),0,paper39.steps.Length-1);paperFinished39=false;SetPaperStep39(paperStep39);paperFinished39=paperStep39==paper39.steps.Length-1&&PlayerPrefs.GetInt("paper.manual.complete."+id,0)==1;if(paperFinished39){foldFocus=true;viewer.Paper.Pause();viewer.Paper.SetProgress(1);}}
  void SetPaperStep39(int index){paperStep39=Mathf.Clamp(index,0,paper39.steps.Length-1);hint39=null;paperFinished39=false;viewer.OpenPaper(paper39.steps[paperStep39].model_key);viewer.Paper.Speed=guideSpeed;Go(Page.PaperGuide);RememberProject(paper39.id,"origami");if(PlayerPrefs.GetInt("paper.manual.complete."+paper39.id)==0)PlayerPrefs.SetInt("paper.manual."+paper39.id,paperStep39);PlayerPrefs.Save();Debug.Log("GUIDE39_PAPER_STEP "+paper39.steps[paperStep39].id);}
  bool foldPicker,foldFocus;
  void FoldList(){
   if(BackIcon(new Rect(10,11,45,45))){foldPicker=false;return;}
   Label(68,11,295,45,"접을 단계 선택",20,ink,true,TextAnchor.MiddleLeft);
   float pitch=Mathf.Min(83,(height-161)/paper39.steps.Length);
   for(int i=0;i<paper39.steps.Length;i++){
    float y=80+i*pitch;
    bool active=i==paperStep39;
    var area=new Rect(20,y,350,pitch-8);
    Card(area,active?pale:Color.white);
    Label(31,y,43,area.height,(i+1).ToString("00"),17,teal,true,TextAnchor.MiddleCenter);
    Label(89,y,255,area.height,paper39.steps[i].title,17,ink,true,TextAnchor.MiddleLeft);
    if(!busy&&GUI.Button(area,GUIContent.none,GUIStyle.none)){
     foldPicker=false;SetPaperStep39(i);return;
    }
   }
   Secondary(height-72,"접기로 돌아가기",()=>foldPicker=false);
  }
  void PaperPage39(){
   if(foldPicker){FoldList();return;}
   var step=paper39.steps[paperStep39];
   var paper=viewer.Paper;
   if(BackIcon(new Rect(10,11,45,45))){
    if(foldFocus&&!paperFinished39)foldFocus=false;else Go(Page.Home);
    return;
   }
   Label(62,11,143,45,paper39.title,18,ink,true,TextAnchor.MiddleLeft);
   if(paperEntry!=null)LikeButton(paperEntry,new Rect(206,11,46,45));
   if(Btn(new Rect(259,12,111,44),"기본형 10종",Color.white,teal)){
    OpenBasicBook();return;
   }
   int count=paper39.steps.Length;
   for(int i=0;i<count;i++){
    float pitch=355f/count;
    Card(new Rect(20+i*pitch,68,pitch-5,5),i<=paperStep39?teal:new Color(.83f,.87f,.94f));
   }
   if(Btn(new Rect(20,87,133,44),"단계 선택  "+(paperStep39+1)+"/"+count,pale,teal)){CancelFold95();foldPicker=true;return;}
   Label(164,83,206,50,paperFinished39&&paper.Progress>.999f?"작품을 완성했어요":step.title,step.title.Length>10?16:18,ink,true,TextAnchor.MiddleLeft);
   float top=foldFocus?141:212;
   if(!foldFocus)Instruction(new Rect(22,136,346,67),paperFinished39?"완성한 작품을 돌려 보세요.":step.instruction);
   float bar=height-165;
   var area=new Rect(20,top,350,bar-top-22);
   ModelPanel(area);
   ViewerGestures39(area);
   if(!viewer.Changing95&&!settling95&&paper.Progress<.83f)DirectionCue(area,viewer.ProjectTip(paper.Progress),viewer.ProjectTip(1),false,true);
   if(settling95){Label(20,bar+22,350,45,"이 단계를 마무리해요",16,teal,true,TextAnchor.MiddleCenter);return;}
   float position=PlaybackBar(bar,paper.Progress);
   if(Mathf.Abs(position-paper.Progress)>.001f){paper.Pause();paper.SetProgress(position);}
   float y=bar+21;
   if(Btn(new Rect(20,y,112,45),paper.Playing?"일시 정지":paper.Progress>=.999f?"다시 접기":"계속 재생",pale,teal)){
    if(paper.Playing)paper.Pause();else paper.Resume();
   }
   if(Btn(new Rect(141,y,110,45),"기본 각도",Color.white,ink)){viewer.EndJoin95();viewer.ResetView();}
   if(Btn(new Rect(260,y,110,45),foldFocus?"설명 보기":"크게 보기",Color.white,ink)){foldFocus=!foldFocus;return;}
   if(paperFinished39){
    if(Btn(new Rect(20,height-81,165,56),"처음부터 다시",Color.white,ink)){
     foldFocus=false;PlayerPrefs.SetInt("paper.manual.complete."+paper39.id,0);SetPaperStep39(0);
    }
    if(Btn(new Rect(195,height-81,175,56),"작품 목록"))Go(Page.Home);
    return;
   }
   if(Btn(new Rect(20,height-81,113,56),"이전",Color.white,ink,paperStep39>0)){SetPaperStep39(paperStep39-1);return;}
   bool last=paperStep39==count-1;
   if(Btn(new Rect(143,height-81,227,56),last?"다 접었어요":"다음 단계")){
    if(last){paper.Pause();paper.SetProgress(1);paperFinished39=true;foldFocus=true;viewer.ResetView();resumeLabel=null;PlayerPrefs.SetInt("paper.manual.complete."+paper39.id,1);PlayerPrefs.Save();}
    else Continue95(false);
   }
  }
  bool localLoosePhoto;
  void OpenPhoto39(string purpose,string key,Page back){
   localLoosePhoto=purpose=="loose-part"&&!PlayerPrefs.HasKey("yaneodo.api_url")&&DevicePartsAvailable();
   example39=false;galleryPhoto39=false;hint39=null;photoPurpose39=purpose;assistKey39=key;photoBack39=back;photoRevision39++;photoReady39=false;picking39=false;if(selected39!=null){Destroy(selected39);selected39=null;}Go(Page.FindPhoto);if(!local86||!selecting86)StartCoroutine(camera.StartCamera());}
  void Example39(bool search){if(!search)OpenPaper39("paper-house");if(!search)SetPaperStep39(2);OpenPhoto39(search?"search":"assist",search?"":"paper-house-03",search?Page.Home:Page.PaperGuide);var bytes=Resources.Load<TextAsset>(search?"Examples39/search-car":"Examples39/house-underfold");selected39=new Texture2D(2,2,TextureFormat.RGB24,false);selected39.LoadImage(bytes.bytes);photoReady39=true;example39=true;camera.StopCamera();}
  bool galleryPhoto39;
  bool RoutePhoto39(Texture2D picked){if(!picking39)return false;picking39=false;if(page!=Page.FindPhoto){Destroy(picked);return true;}if(selected39!=null)Destroy(selected39);selected39=picked;example39=false;galleryPhoto39=true;photoReady39=true;photoRevision39++;camera.StopCamera();return true;}
  void SampleCard(int x,string state,string title){
   var area=new Rect(x,147,108,78);Card(area,Color.white);
   Picture(new Rect(x+3,149,102,49),Cover("Offline31146/"+arrivalStep.manual_step+"-"+state+"-thumb"));
   Label(x+2,200,104,22,title,13,teal,true,TextAnchor.MiddleCenter);
   if(GUI.Button(area,GUIContent.none,GUIStyle.none)&&!busy)Example61(state);
  }
  string PhotoGuideText(){
   switch(photoPurpose39){
    case PartPurpose:return photoReady39?"사진과 기준 그림의 각도를 맞춰 주세요.":"그림과 같은 방향으로 찍어 주세요.";
    case ShapePurpose:return "단색 바닥에서 그림과 같은 방향으로 작품 전체를 찍어 주세요.";
    case "loose-part":return "단색 바닥에 부품 하나만 놓고 가까이 찍어 주세요.";
    case "truck-parts":return "찾을 부품이 잘 보이게 찍어 주세요.";
    case "search":return "제품번호가 보이도록 상자 앞면을 크게 찍어 주세요.";
    case "book-compare":return "설명서와 같은 방향으로 작품을 찍어 주세요.";
   }
   if(photoBack39==Page.Step61 && Reviewed61(arrivalStep))
    return truckRecheck?"고친 부위가 보이게 찍어 주세요.":(Wedge61?"회색 모서리와 긴 판을 찍어 주세요.":"빨간 측면 덮개를 찍어 주세요.");
   return ActiveTruckPhoto?"트럭 "+arrivalStep.manual_step+"단계 전체를 찍어 주세요.":"작품 전체를 찍어 주세요.";
  }
  string PhotoUseText(){
   if(photoPurpose39==PartPurpose)return "사진을 전송하지 않고 부품의 누락과 위치, 방향을 비교해요.";
   if(photoPurpose39==ShapePurpose)return checking!=null&&checking.paper?"이 기기에서 종이의 바깥 윤곽만 비교해요.":"이 기기에서 전체 윤곽과 주요 색상을 비교해요.";
   if(example39)return "연습용 예시예요. 실제 조립 확인 기록은 남지 않아요.";
   if(photoPurpose39=="book-compare")return "기기에서 그림과 직접 비교해요. 자동 검사는 하지 않아요.";
   if(photoPurpose39=="search")return "이 기기에서 제품번호와 상자 그림을 확인해요.";
   if(localLoosePhoto)return "이 기기에서 부품 번호 후보를 찾아요.";
   if(Local61)return "사진을 서버에 보내지 않고 이 부위만 확인해요.";
   return "이 사진을 설정한 검사 서버로 보내요.";
  }
  void FindPhotoPage39(){
   if(linked81 && photoPurpose39==Purpose81){if(local86)Camera86();else Camera81();return;}
   bool parts=photoPurpose39==PartPurpose;
   bool shape=photoPurpose39==ShapePurpose||parts;
   Header(parts?partTitle:shape?checkTitle:photoPurpose39=="loose-part"?"낱개 부품 찾기":example39?"연습용 예시":photoPurpose39=="book-compare"?"설명서와 직접 비교":photoPurpose39=="truck-parts"?"부품으로 설명서 찾기":photoPurpose39=="search"?"상자 사진 검색":"만든 모습 확인",photoBack39,false);
   if(page!=Page.FindPhoto)return;
   Label(20,76,350,64,PhotoGuideText(),shape?18:20,ink,true);
   if(Local61){
    SampleCard(22,"normal","정상 예시");SampleCard(141,"missing","누락 예시");
    if(Wedge61)SampleCard(260,"misplaced","위치 예시");
   }
   float top=Local61?235:146;
   if(parts){
    top=231;
    Picture(new Rect(20,120,110,101),diagram);
    ExpandIcon(new Rect(20,120,110,101));
    if(PressArea(new Rect(20,120,110,101))){practiceMenu=false;Go(Page.PartSetup);return;}
    Label(142,119,227,40,scene.Joined?"조립체 연결":TargetName(scene.focus)+"  ·  "+scene.Number(scene.focus),15,ink,true,TextAnchor.MiddleLeft);
    if(Btn(new Rect(142,170,108,45),"각도 맞춤",pale,teal)){AdjustCameraAngle();return;}
    if(photoReady39){
     if(Btn(new Rect(257,170,113,45),"사진 90°",Color.white,teal)){RotatePartPhoto();return;}
    }else if(Btn(new Rect(257,170,113,45),"예시로 연습",Color.white,ink)){
     practiceMenu=true;Go(Page.PartSetup);return;
    }
   }else if(shape){
    top=221;
    if(comparisonImage!=null)Picture(new Rect(20,135,100,76),comparisonImage);
    bool image=comparisonImage!=null;
    Label(image?131:20,136,image?239:350,79,checkInstruction,13,muted);
   }
   var frame=new Rect(20,top,350,height-top-195);
   Picture(frame,photoReady39?selected39:camera.Preview);
   if(!photoReady39 && camera.Preview==null)
    Label(36,frame.center.y-36,318,76,"카메라가 보이지 않으면 아래에서 사진을 선택하거나 카메라를 다시 켜세요.",16,muted,false,TextAnchor.MiddleCenter);
   Label(22,height-185,346,46,PhotoUseText(),14,muted);
   bool retry=photoReady39||!camera.Ready;
   if(Btn(new Rect(20,height-133,retry?170:350,44),"사진 선택",Color.white,ink)){picking39=true;PickPhoto();}
   if(retry&&Btn(new Rect(200,height-133,170,44),photoReady39?"다시 찍기":"카메라 켜기",Color.white,ink)){
    if(selected39!=null){Destroy(selected39);selected39=null;}
    example39=false;galleryPhoto39=false;photoReady39=false;photoRevision39++;StartCoroutine(camera.StartCamera());
   }
   string action=shape?"이 사진 검사하기":photoPurpose39=="book-compare"?"그림과 직접 비교하기":photoPurpose39=="search"?"이 사진으로 찾기":example39?"예시로 연습하기":"사진 확인하기";
   Primary(photoReady39?action:"사진 찍기",()=>{
    if(photoReady39){Run(SubmitPhoto39());return;}
    var shot=camera.Snapshot();
    if(shot==null)return;
    if(selected39!=null)Destroy(selected39);
    selected39=shot;example39=false;galleryPhoto39=false;photoReady39=true;photoRevision39++;camera.StopCamera();
   },photoReady39||camera.Ready);
  }
  IEnumerator SubmitPhoto39(){int revision=photoRevision39;string key=assistKey39;
   if(photoPurpose39==PartPurpose){yield return InspectParts(revision);yield break;}
   if(photoPurpose39==ShapePurpose){yield return InspectStep(revision);yield break;}
   if(photoPurpose39=="book-compare"){compareBookPhoto=true;Go(Page.TruckBook);Debug.Log("TRUCK_BOOK_COMPARE "+BookStep.id);yield break;}
   if(Local61){yield return null;if(revision!=photoRevision39)yield break;
    int step=arrivalStep.manual_step;
    if(!example39 && ReviewedPhotoDevice.Available){
     byte[] jpg=selected39.EncodeToJPG(94);
     var inspection=System.Threading.Tasks.Task.Run(()=>ReviewedPhotoDevice.Check(jpg,step));
     while(!inspection.IsCompleted)yield return null;
     if(revision!=photoRevision39 || page!=Page.FindPhoto)yield break;
     hint39=inspection.IsFaulted?OfflineTruck61.SiteResult(step,-1,null,true):inspection.Result;
    }else hint39=OfflineTruck61.Check(selected39,step);
    Go(Page.PaperCheck);
    Debug.Log("TRUCK61_OFFLINE "+key+" "+hint39.category);yield break;}
   if(photoPurpose39=="loose-part"){yield return SubmitLoosePart(revision);yield break;}
   if(photoPurpose39=="truck-parts"){yield return SubmitTruckParts(revision);yield break;}
   if(photoPurpose39=="search"){yield return FindLegoBox(revision);yield break;}
   else{Assist39 result=null;string origin=example39?"diagnostic_synthetic":galleryPhoto39?"gallery":"camera";yield return api.Photo39<Assist39>("/v1/guide-assist",selected39.EncodeToJPG(94),key,v=>result=v,Fail,origin);if(revision!=photoRevision39||result==null)yield break;if(result.model_key!=key||result.can_advance){notice="사진과 단계가 일치하지 않아요. 다시 확인해 주세요.";yield break;}hint39=result;Go(Page.PaperCheck);Debug.Log("GUIDE39_PHOTO_HINT "+key+" "+result.category);}
  }
  void PaperCheck39(){
   if(assistKey39=="truck31146-real-review"){TruckRealReview60();return;}
   if(Reviewed61(arrivalStep) && photoBack39==Page.Step61){Result61();return;}
   if(ActiveTruckPhoto){TruckPhotoResult();return;}
   Header(example39?"생성 사진 확인":"사진 확인",photoBack39,false);Label(22,88,346,50,hint39.category=="normal"?"안내 모양과 비슷해요":hint39.category=="uncertain"?"다른 각도로 볼까요?":"이 부분을 살펴보세요",25,ink,true);
   Picture(new Rect(20,155,170,230),selected39,hint39.bbox);string resource=assistKey39.StartsWith("paper-")?"Origami39/"+assistKey39+"-normal":assistKey39.StartsWith("car-step-")?"Car33/"+assistKey39.Substring(4)+"-normal":assistKey39.StartsWith("comet-step-")?"Guide32/"+assistKey39.Substring(6)+"-normal":null;Picture(new Rect(200,155,170,230),resource==null?null:Resources.Load<Texture2D>(resource));Label(20,393,170,24,"내 사진",13,muted,false,TextAnchor.MiddleCenter);Label(200,393,170,24,"안내 모양",13,muted,false,TextAnchor.MiddleCenter);
   Label(22,438,346,65,hint39.reason,17,ink);Label(22,511,346,40,"사진 판단은 참고용이며, 완료 기록을 자동으로 바꾸지 않아요.",12,muted);
   Secondary(height-132,"고친 모습 다시 찍기",()=>OpenPhoto39("assist",assistKey39,photoBack39));Primary("만드는 방법 다시 보기",()=>{if(assistKey39.StartsWith("paper-")){viewer.Paper.Replay();Go(Page.PaperGuide);}else if(photoBack39==Page.ArrivalModel)Go(Page.ArrivalModel);else OpenMotion(true);});
  }
  void TruckRealReview60(){
   Header("31146 실사진 모델 점검",Page.Arrival,false);
   Label(22,86,346,50,"아직 조립 판정을 확정할 수 없어요",22,ink,true);
   Picture(new Rect(20,146,350,Mathf.Max(90,height-460)),selected39);
   Label(22,height-300,346,30,"오류 쪽 점수 "+hint39.error_score.ToString("F3")+" · 정확도가 아니에요",14,muted);
   Label(22,height-255,346,88,"정상·오류 사진으로 학습했지만 단계와 빠진 부품을 특정하지 못했어요. 자동 승인과 부품별 수정 안내는 보류합니다.",16,ink);
   Secondary(height-132,"다른 사진으로 다시 확인",()=>OpenPhoto39("assist","truck31146-real-review",Page.Arrival));
   Primary("설명서 단계와 비교하기",()=>Go(Page.ArrivalSteps));
  }
  void PaperArPage39(){
   Header("책상에서 보기",Page.PaperGuide,false);
   if(ar.Active){OrbitSurface39(new Rect(20,82,350,height-252),v=>ar.Orbit(v.x*.5f,-v.y*.5f),r=>ar.UserScale=Mathf.Clamp(ar.UserScale/r,.3f,2));Label(20,82,350,40,"손가락으로 방향과 크기를 바꿔 보세요.",14,ink);Secondary(height-132,"기본 각도",()=>ar.ResetView());Primary("돌아가기",()=>Go(Page.PaperGuide));return;}
   Picture(new Rect(85,134,220,220),Resources.Load<Texture2D>("marker-v1"));Label(25,388,340,100,"마커를 가로 15cm로 인쇄해 책상에 놓아요.\n지원 기기에서 마커를 비추면 접기 동작이 나타나요.\n사진 위 안내는 실물 추적과 달라요.",16,ink);Label(25,503,340,55,ar.Starting?"카메라를 준비하고 있어요…":"ARCore 지원 기기가 필요해요. 사용할 수 없다면 3D 안내를 이용해 주세요.",13,muted);Primary(ar.Starting?"준비 중…":"AR 시작",()=>StartCoroutine(ar.Enter()),!ar.Starting);
  }
  int orbitFinger39=-1;bool orbitMoved39;
  void OrbitSurface39(Rect rect,Action<Vector2> orbit,Action<float> zoom){
   int id=GUIUtility.GetControlID(FocusType.Passive);var e=Event.current;
   // Android does not reliably emit IMGUI MouseDrag for touch. Read touch deltas once per frame.
   if(Input.touchCount==1){if(gestureFrame39!=Time.frameCount){gestureFrame39=Time.frameCount;var t=Input.GetTouch(0);float scale=1/uiScale;var point=TouchPoint(t.position);if(t.phase==TouchPhase.Began){orbitFinger39=rect.Contains(point)?t.fingerId:-1;orbitMoved39=false;}if(t.phase==TouchPhase.Moved&&orbitFinger39==t.fingerId){orbit(new Vector2(t.deltaPosition.x,-t.deltaPosition.y)*scale);if(!orbitMoved39){Debug.Log("GUIDE39_ORBIT "+page);orbitMoved39=true;}}if(t.phase==TouchPhase.Ended||t.phase==TouchPhase.Canceled)orbitFinger39=-1;}return;}
   if(Input.touchCount==2){if(gestureFrame39!=Time.frameCount){var a=Input.GetTouch(0);var b=Input.GetTouch(1);Vector2 pa=TouchPoint(a.position),pb=TouchPoint(b.position);if(rect.Contains(pa)&&rect.Contains(pb)){float before=((a.position-a.deltaPosition)-(b.position-b.deltaPosition)).magnitude,after=(a.position-b.position).magnitude;if(after>5&&before>5)zoom(before/after);gestureFrame39=Time.frameCount;}}return;}
   if(e.type==EventType.MouseDown&&rect.Contains(e.mousePosition)){GUIUtility.hotControl=id;e.Use();}
   else if(e.type==EventType.MouseDrag&&GUIUtility.hotControl==id){orbit(e.delta);e.Use();}
   else if(e.type==EventType.MouseUp&&GUIUtility.hotControl==id){GUIUtility.hotControl=0;e.Use();}
   else if(e.type==EventType.ScrollWheel&&rect.Contains(e.mousePosition)){zoom(Mathf.Exp(e.delta.y*.07f));e.Use();}
  }
  void ViewerGestures39(Rect area){OrbitSurface39(area,v=>viewer.Orbit(v.x*.5f,-v.y*.5f),r=>viewer.Dolly(r));}
  int overlayMode39;
  void PhotoOverlayPage39(){
   Header("사진 위에서 보기",overlayReturn,false);Label(22,77,346,27,overlaySynthetic?"생성 사진 예시":overlayTitle,17,ink,true);Label(22,110,346,44,alignmentMessage,12,muted);
   var area=new Rect(20,165,350,height-385);Texture source=overlayCamera?camera.Preview:overlayPhoto;Picture(area,source);
   if(source!=null&&!overlayCamera){float scale=Mathf.Min(area.width/source.width,area.height/source.height);var fit=new Rect(area.center.x-source.width*scale/2,area.center.y-source.height*scale/2,source.width*scale,source.height*scale);var old=GUI.color;GUI.color=new Color(1,1,1,overlayOpacity);GUI.DrawTexture(fit,overlay.Texture,ScaleMode.StretchToFill,true);GUI.color=old;
    OrbitSurface39(area,d=>{if(overlayMode39==0){overlay.Yaw+=d.x*.5f;overlay.Pitch-=d.y*.5f;}else{overlay.X+=d.x/area.width;overlay.Y+=d.y/area.height;}alignmentMessage="직접 맞춘 위치예요. 실제 부품과 비교해 주세요.";},r=>overlay.Zoom=Mathf.Clamp(overlay.Zoom/r,.2f,4));}
   string[] labels={"회전","위치 이동","농도"};for(int i=0;i<3;i++)if(Btn(new Rect(20+i*120,height-208,110,34),labels[i],i==overlayMode39?pale:Color.white,teal)){if(i<2)overlayMode39=i;else overlayOpacity=overlayOpacity>.7f?.25f:overlayOpacity+.2f;}
   Label(22,height-165,346,24,"화면을 밀어 조절 · 두 손가락으로 확대",12,muted);
   if(Btn(new Rect(20,height-132,110,36),"사진 선택",Color.white,ink)){pickingOverlayPhoto=true;PickPhoto();}
   if(Btn(new Rect(140,height-132,110,36),overlayCamera?"사진 찍기":"카메라",Color.white,ink)){if(overlayCamera){var shot=camera.Snapshot();if(shot!=null)SetOverlayPhoto(shot,false,true);}else{overlayGeneration++;alignmentPending=false;overlayCamera=true;StartCoroutine(camera.StartCamera());}}
   if(Btn(new Rect(260,height-132,110,36),alignmentPending?"찾는 중…":"위치 찾기",Color.white,teal,overlayPhoto!=null&&!overlayCamera&&!alignmentPending&&overlayReturn!=Page.Repair61))StartCoroutine(RequestPhotoPose());
   Primary(overlay.Animate?"완성 위치 보기":"부품 움직임 보기",()=>{if(overlay.Animate)overlay.Animate=false;else overlay.Replay();},overlayPhoto!=null&&!overlayCamera);
  }
  void Settings39(){
   Header("설정",settingsBack,false);
   if(page!=Page.Settings)return;
   Label(20,86,350,35,"글자 크기",19,ink,true);
   for(int i=0;i<2;i++){
    bool on=(i==1)==largeType;
    if(Btn(new Rect(20+i*180,130,170,49),i==0?"기본":"크게",on?teal:Color.white,on?Color.white:ink)){
     largeType=i==1;PlayerPrefs.SetInt("workshop.large",i);PlayerPrefs.Save();
    }
   }
   Label(20,212,350,35,"재생 속도",19,ink,true);
   for(int i=0;i<3;i++){
    float speed=(i+1)*.5f;
    bool on=guideSpeed==speed;
    if(Btn(new Rect(20+i*120,255,110,49),i==0?"0.5배":i==1?"기본":"1.5배",on?teal:Color.white,on?Color.white:ink)){
     guideSpeed=speed;PlayerPrefs.SetFloat("workshop.speed",speed);PlayerPrefs.Save();
    }
   }
   Label(20,313,350,47,"조립 영상, 3D 부품 안내와 종이접기에 적용해요.",14,muted);
   Card(new Rect(20,372,350,121),Color.white);
   Label(36,385,320,32,"저장된 설명서",17,ink,true);
   bool cached=System.IO.File.Exists(System.IO.Path.Combine(Application.temporaryCachePath,"31146-6497655.pdf"));
   Label(36,423,320,66,cached?"기본 가이드와 31146 설명서가 있어요. 오프라인에서도 열 수 있어요.":"기본 가이드는 오프라인에서도 볼 수 있어요. 31146 설명서는 처음 열 때 인터넷이 필요해요.",14,muted);
   if(Btn(new Rect(20,516,350,52),"고급 설정  ·  연결 및 개발 도구",Color.white,ink))Go(Page.AdvancedSettings);
   Primary("돌아가기",()=>Go(settingsBack));
  }
  void AdvancedSettings(){
   Header("고급 설정",Page.Settings,false);
   if(page!=Page.AdvancedSettings)return;
   Label(22,80,346,25,"설명서 자료 서버",16,ink,true);
   libraryInput=GUI.TextField(new Rect(20,111,350,41),libraryInput,input);
   if(Btn(new Rect(20,162,350,38),"설명서 연결 확인 · 저장",Color.white,teal))
       StartCoroutine(RefreshLibrary(libraryInput,true));
   Label(22,211,346,41,libraryStatus,14,muted);
   Label(22,258,346,27,"사진 검사 서버 · 연구용",15,ink,true);
   inspectionInput=GUI.TextField(new Rect(20,287,350,41),inspectionInput,input);
   if(Btn(new Rect(20,337,350,38),"검사 주소 저장",Color.white,ink)){
    if(ApiClient.IsValidBaseUrl(inspectionInput)){api.BaseUrl=inspectionInput.TrimEnd('/');PlayerPrefs.SetString("yaneodo.api_url",api.BaseUrl);PlayerPrefs.Save();notice="검사 주소를 저장했어요.";}else notice="검사 서버 주소를 확인해 주세요.";
   }
   if(Btn(new Rect(20,388,350,37),developer39?"개발 도구 접기":"개발 도구",Color.white,muted))developer39=!developer39;
   if(developer39){if(Btn(new Rect(20,438,350,36),"샘플 가이드 흐름",Color.white,muted))Run(StartLesson(true));if(Btn(new Rect(20,483,350,36),"합성 이미지 검사",Color.white,muted))Run(StartProbe());if(Btn(new Rect(20,528,350,36),"사진 위 3D 예시",Color.white,muted))OpenPhotoProbe(0);}
   Primary("설정으로",()=>Go(Page.Settings));
  }
 }
}
