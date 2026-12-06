using System;using System.Collections;using System.Collections.Generic;using UnityEngine;
namespace Yaneodo {
 [Serializable] public class CatalogEntry39 {public string id,title,subtitle,category,product_number,cover,keywords,destination;}
 [Serializable] public class Catalog39 {public CatalogEntry39[] items;}
 [Serializable] public class SearchMatch39 {public string id,title;public float score;}
 [Serializable] public class SearchResults39 {public string source,status,product_number;public SearchMatch39[] items;}
 [Serializable] public class Assist39 {public string source,model_version,model_key,category,reason;public float confidence,error_score;public Bounds2D bbox;public bool can_advance,real_photo_validated;public TruckCorrection correction;public TruckPartMatch[] part_matches;}
 public sealed partial class GuideExperience {
  Catalog39 catalog39;string query39="",filter39="",searchMessage39="";Vector2 catalogScroll39;SearchResults39 search39;bool developer39,example39;
  PaperGuide39 paper39;int paperStep39;bool paperFinished39,picking39,photoReady39;string photoPurpose39="search",assistKey39="";Texture2D selected39;Assist39 hint39;int photoRevision39;Page photoBack39;int gestureFrame39;bool paperAr39;
  void LoadCatalog39(){if(catalog39==null)catalog39=JsonUtility.FromJson<Catalog39>(Resources.Load<TextAsset>("catalog39").text);}
  readonly List<CatalogEntry39> filteredEntries = new List<CatalogEntry39>();
  string previousQuery, previousFilter;
  SearchResults39 previousSearch;
  List<CatalogEntry39> FilteredCatalog(){
   if(previousQuery==query39 && previousFilter==filter39 && previousSearch==search39)return filteredEntries;
   previousQuery=query39;previousFilter=filter39;previousSearch=search39;filteredEntries.Clear();
   var words=query39.Split(new[]{' '},StringSplitOptions.RemoveEmptyEntries);
   foreach(var entry in catalog39.items){
    if(filter39.Length>0 && entry.category!=filter39)continue;
    if(search39!=null){
     if(search39.items==null || !Array.Exists(search39.items,item=>item.id==entry.id))continue;
    }else{
     string fields=entry.title+" "+entry.product_number+" "+entry.keywords;
     if(!Array.TrueForAll(words,word=>fields.IndexOf(word,StringComparison.OrdinalIgnoreCase)>=0))continue;
    }
    filteredEntries.Add(entry);
   }
   if(search39?.items!=null)filteredEntries.Sort((a,b)=>Array.FindIndex(search39.items,x=>x.id==a.id).CompareTo(Array.FindIndex(search39.items,x=>x.id==b.id)));
   return filteredEntries;
  }
  void Home39(){
   LoadCatalog39();Label(22,23,270,24,"야, 너도 할 수 있어!",16,ink,true);if(Btn(new Rect(310,17,60,34),"설정",Color.white,muted))Go(Page.Settings);
   Label(22,66,348,44,"무엇을 만들어볼까요?",27,ink,true);Label(23,113,342,25,"설명서를 찾고, 한 단계씩 따라가요.",14,muted);
   GUI.SetNextControlName("catalogQuery39");string typed=GUI.TextField(new Rect(20,154,282,46),query39,input);if(typed!=query39){query39=typed;search39=null;searchMessage39="";catalogScroll39=Vector2.zero;}
   if(string.IsNullOrEmpty(query39)&&GUI.GetNameOfFocusedControl()!="catalogQuery39")Label(33,166,255,25,"작품 이름 또는 제품번호",14,muted);
   if(Btn(new Rect(310,154,60,46),"검색",teal,Color.white)){search39=null;catalogScroll39=Vector2.zero;GUI.FocusControl(null);}
   if(filter39!="origami" && Btn(new Rect(20,212,filter39=="lego"?350:170,40),"레고 상자 사진 검색",pale,teal))OpenPhoto39("search","",Page.Home);
   if(filter39!="lego" && Btn(new Rect(filter39=="origami"?20:198,212,filter39=="origami"?350:172,40),"기본형 10종 설명서",pale,teal))OpenBasicBook();
   string[] captions={"전체","레고","종이접기"},values={"","lego","origami"};for(int i=0;i<3;i++)if(Btn(new Rect(20+i*120,269,110,34),captions[i],filter39==values[i]?pale:Color.white,filter39==values[i]?teal:muted)){filter39=values[i];catalogScroll39=Vector2.zero;}
   float top=318;if(!string.IsNullOrEmpty(searchMessage39)){Label(22,311,346,38,searchMessage39,12,muted);top=353;}
   var shown=FilteredCatalog();
   catalogScroll39=GUI.BeginScrollView(new Rect(20,top,350,height-top-88),catalogScroll39,new Rect(0,0,330,shown.Count*105),false,false,GUIStyle.none,GUIStyle.none);
   for(int i=0;i<shown.Count;i++){var entry=shown[i];var rect=new Rect(0,i*105,330,95);Card(rect,Color.white);Picture(new Rect(9,i*105+9,80,77),Cover(entry.cover));Label(103,i*105+17,214,28,entry.title,17,ink,true);Label(103,i*105+51,214,30,entry.subtitle,12,muted);if(GUI.Button(rect,GUIContent.none,GUIStyle.none)&&Time.unscaledTime>stepsDragUntil)Choose39(entry);}
   GUI.EndScrollView();
   if(shown.Count==0){Label(27,top+24,336,60,"아직 등록된 가이드가 없어요.\n제품번호로 공식 설명서를 찾아보세요.",17,ink);if(Btn(new Rect(20,top+103,350,44),"공식 레고 설명서 찾기",Color.white,teal)){string q=query39.Trim();bool number=System.Text.RegularExpressions.Regex.IsMatch(q,@"^\d{4,7}$");Application.OpenURL("https://www.lego.com/ko-kr/service/building-instructions"+(number?"/"+q:""));}}
   if(Btn(new Rect(20,height-66,170,40),"둘러보기",pale,teal)){query39="";search39=null;searchMessage39="";filter39="";catalogScroll39=Vector2.zero;}
   if(Btn(new Rect(200,height-66,170,40),"이어서 만들기",Color.white,ink)){Resume39();}
  }
  void Choose39(CatalogEntry39 entry){PlayerPrefs.SetString("guide39.last",entry.id);PlayerPrefs.Save();searchMessage39="";if(entry.destination=="paper"){OpenPaper39(entry.id);return;}if(entry.destination=="truck"){Go(Page.Arrival);return;}SelectPack(entry.destination=="car");Go(Page.Detail);}
  void Resume39(){string id=PlayerPrefs.GetString("guide39.last",pack.id);if(id.StartsWith("paper-")){OpenPaper39(id);return;}if(id=="lego-31146"){ResumeTruckBook();return;}SelectPack(id=="lego-31040-car");if(PlayerPrefs.GetString("guide.mode."+pack.id,"")=="manual")OpenOfflineStep(PlayerPrefs.GetInt("manual.step."+pack.id));else if(!string.IsNullOrEmpty(savedSession))Run(Resume());else Go(Page.Detail);}
  void OpenPaper39(string id){paper39=JsonUtility.FromJson<PaperGuide39>(Resources.Load<TextAsset>("Origami39/"+id).text);paperStep39=Mathf.Clamp(PlayerPrefs.GetInt("paper.manual."+id,0),0,paper39.steps.Length-1);paperFinished39=false;SetPaperStep39(paperStep39);paperFinished39=PlayerPrefs.GetInt("paper.manual.complete."+id,0)==1;}
  void SetPaperStep39(int index){paperStep39=Mathf.Clamp(index,0,paper39.steps.Length-1);hint39=null;paperFinished39=false;viewer.OpenPaper(paper39.steps[paperStep39].model_key);Go(Page.PaperGuide);PlayerPrefs.SetString("guide39.last",paper39.id);PlayerPrefs.SetInt("paper.manual."+paper39.id,paperStep39);PlayerPrefs.Save();Debug.Log("GUIDE39_PAPER_STEP "+paper39.steps[paperStep39].id);}
  void PaperPage39(){
   Header(paper39.title,Page.Home,false);var step=paper39.steps[paperStep39];Label(22,77,346,24,(paperStep39+1)+" / "+paper39.steps.Length+" 단계",13,teal,true);Label(22,111,346,36,paperFinished39?"작품을 완성했어요":step.title,24,ink,true);
   var area=new Rect(20,159,350,Mathf.Max(180,height-425));Picture(area,viewer.Texture);OrbitSurface39(area,v=>viewer.Orbit(v.x*.5f,-v.y*.5f),r=>viewer.Dolly(r));
   Label(22,area.yMax+8,346,25,"한 손가락으로 회전 · 두 손가락으로 확대",12,muted);
   if(Btn(new Rect(20,height-225,110,34),viewer.Paper.Playing?"멈추기":"다시 접기",Color.white,teal)){if(viewer.Paper.Playing)viewer.Paper.Playing=false;else viewer.Paper.Replay();}
   if(Btn(new Rect(140,height-225,110,34),"기본 각도",Color.white,ink)){viewer.ResetView();}
   if(Btn(new Rect(260,height-225,110,34),"확대 ＋",Color.white,teal))viewer.Dolly(.82f);
   Label(22,height-180,346,50,paperFinished39?"완성했어요. 다음 작품도 설명서에서 고를 수 있어요.":step.instruction,16,ink);
   if(Btn(new Rect(20,height-123,170,35),"이전 단계",Color.white,muted,paperStep39>0))SetPaperStep39(paperStep39-1);
   if(Btn(new Rect(200,height-123,170,35),"축소 －",Color.white,teal))viewer.Dolly(1.22f);
   Primary(paperFinished39?"다른 작품 찾기":paperStep39==paper39.steps.Length-1?"다 접었어요":"접었어요 · 다음 단계",()=>{if(paperFinished39)Go(Page.Home);else if(paperStep39==paper39.steps.Length-1){paperFinished39=true;PlayerPrefs.SetInt("paper.manual.complete."+paper39.id,1);PlayerPrefs.Save();}else SetPaperStep39(paperStep39+1);});
  }
  void OpenPhoto39(string purpose,string key,Page back){example39=false;galleryPhoto39=false;hint39=null;photoPurpose39=purpose;assistKey39=key;photoBack39=back;photoRevision39++;photoReady39=false;picking39=false;if(selected39!=null){Destroy(selected39);selected39=null;}Go(Page.FindPhoto);StartCoroutine(camera.StartCamera());}
  void Example39(bool search){if(!search)OpenPaper39("paper-house");if(!search)SetPaperStep39(2);OpenPhoto39(search?"search":"assist",search?"":"paper-house-03",search?Page.Home:Page.PaperGuide);var bytes=Resources.Load<TextAsset>(search?"Examples39/search-car":"Examples39/house-underfold");selected39=new Texture2D(2,2,TextureFormat.RGB24,false);selected39.LoadImage(bytes.bytes);photoReady39=true;example39=true;camera.StopCamera();}
  bool galleryPhoto39;
  bool RoutePhoto39(Texture2D picked){if(!picking39)return false;picking39=false;if(page!=Page.FindPhoto){Destroy(picked);return true;}if(selected39!=null)Destroy(selected39);selected39=picked;example39=false;galleryPhoto39=true;photoReady39=true;photoRevision39++;camera.StopCamera();return true;}
  void SampleCard(int x,string state,string title){
   var area=new Rect(x,147,108,78);Card(area,Color.white);
   Picture(new Rect(x+3,149,102,49),Cover("Offline31146/"+arrivalStep.manual_step+"-"+state+"-thumb"));
   Label(x+2,200,104,22,title,13,teal,true,TextAnchor.MiddleCenter);
   if(GUI.Button(area,GUIContent.none,GUIStyle.none))Example61(state);
  }
  void FindPhotoPage39(){
   Header(photoPurpose39=="loose-part"?"낱개 부품 찾기":example39?"생성 사진 예시":photoPurpose39=="book-compare"?"설명서와 직접 비교":photoPurpose39=="truck-parts"?"부품으로 설명서 찾기":photoPurpose39=="search"?"사진으로 찾기":"만든 모습 확인",photoBack39,false);Label(22,84,346,54,photoPurpose39=="loose-part"?"단색 바닥에 부품 하나를 놓고\n가까이 찍어 주세요.":photoPurpose39=="truck-parts"?"찾을 부품이 보이게\n가까이 찍어 주세요.":photoPurpose39=="search"?"상자의 제품번호가 크게\n보이도록 찍어 주세요.":photoBack39==Page.Step61 && Reviewed61(arrivalStep)?(truckRecheck?"고친 부위가 보이게 찍어 주세요.":Site61+" 부위가 보이게 찍어 주세요."):ActiveTruckPhoto?(truckRecheck?"고친 트럭 ":"트럭 ")+arrivalStep.manual_step+"단계의 모습을\n전체가 보이게 찍어 주세요.":"작품 전체가\n잘 보이게 찍어 주세요.",22,ink,true);
   Picture(new Rect(20,Local61?234:155,350,height-(Local61?419:340)),photoReady39?selected39:camera.Preview);Label(24,height-171,342,45,photoPurpose39=="loose-part"?"촬영한 사진을 설정된 분석 서버로 보내 부품 후보를 찾아요.":photoPurpose39=="book-compare"?"사진은 이 기기에서 설명서 그림과 함께 표시해요.":photoPurpose39=="truck-parts"?"사진에서 식별한 부품을 쓰는 단계를 찾아요.":photoPurpose39=="search"?"상자에 인쇄된 제품번호를 기기에서 읽어요.":"사진 판단은 참고용이에요. 안내 모양과 함께 확인해요.",13,muted);
   if(Local61){SampleCard(22,"normal","정상");SampleCard(141,"missing","타일 누락");if(Wedge61)SampleCard(260,"misplaced","긴 판 위치");}
   if(Btn(new Rect(20,height-123,170,36),"사진 선택",Color.white,ink)){picking39=true;PickPhoto();}
   if(Btn(new Rect(200,height-123,170,36),"다시 찍기",Color.white,ink)){example39=false;galleryPhoto39=false;photoReady39=false;photoRevision39++;StartCoroutine(camera.StartCamera());}
   Primary(photoReady39?(photoPurpose39=="book-compare"?"그림과 직접 비교하기":photoPurpose39=="search"?"이 사진으로 찾기":"사진 확인하기"):"사진 찍기",()=>{if(!photoReady39){example39=false;galleryPhoto39=false;var shot=camera.Snapshot();if(shot!=null){if(selected39!=null)Destroy(selected39);selected39=shot;photoReady39=true;photoRevision39++;camera.StopCamera();}}else Run(SubmitPhoto39());},photoReady39||camera.Ready);
  }
  IEnumerator SubmitPhoto39(){int revision=photoRevision39;string key=assistKey39;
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
   if(Input.touchCount==1){if(gestureFrame39!=Time.frameCount){gestureFrame39=Time.frameCount;var t=Input.GetTouch(0);float scale=390f/Screen.width;var point=new Vector2(t.position.x*scale,(Screen.height-t.position.y)*scale);if(t.phase==TouchPhase.Began){orbitFinger39=rect.Contains(point)?t.fingerId:-1;orbitMoved39=false;}if(t.phase==TouchPhase.Moved&&orbitFinger39==t.fingerId){orbit(new Vector2(t.deltaPosition.x,-t.deltaPosition.y)*scale);if(!orbitMoved39){Debug.Log("GUIDE39_ORBIT "+page);orbitMoved39=true;}}if(t.phase==TouchPhase.Ended||t.phase==TouchPhase.Canceled)orbitFinger39=-1;}return;}
   if(Input.touchCount==2){if(gestureFrame39!=Time.frameCount){var a=Input.GetTouch(0);var b=Input.GetTouch(1);float s=390f/Screen.width;Vector2 pa=new Vector2(a.position.x*s,(Screen.height-a.position.y)*s),pb=new Vector2(b.position.x*s,(Screen.height-b.position.y)*s);if(rect.Contains(pa)&&rect.Contains(pb)){float before=((a.position-a.deltaPosition)-(b.position-b.deltaPosition)).magnitude,after=(a.position-b.position).magnitude;if(after>5&&before>5)zoom(before/after);gestureFrame39=Time.frameCount;}}return;}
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
   Header("설정",Page.Home,false);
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
   Primary("가이드로 돌아가기",()=>Go(Page.Home));
  }
 }
}
