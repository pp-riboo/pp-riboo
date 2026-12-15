using System;using System.Collections;using UnityEngine;
namespace Yaneodo {
 public sealed partial class GuideExperience {
  PhotoOverlay38 overlay;Texture2D overlayPhoto;bool overlayOwnsPhoto,overlaySynthetic,overlayCamera,alignmentPending,pickingOverlayPhoto;int overlayGeneration,overlayProbe;float overlayOpacity=.62f;
  string overlayTitle="",alignmentMessage="사진 위 위치를 맞춰 보세요.";Page overlayReturn;PhotoProbes38 photoProbes;
  void OpenPhotoOverlay(string key,string motion,string[] ids,Texture2D background,bool synthetic,string title,Page back){
   if(overlay==null)overlay=gameObject.AddComponent<PhotoOverlay38>();if(!overlay.Open(key,motion,ids)){notice="이 단계의 3D 자산을 열지 못했어요.";return;}
   overlayReturn=back;overlayTitle=title;Go(Page.PhotoOverlay);overlay.enabled=true;overlay.SetVisible(true);SetOverlayPhoto(background,synthetic,false);
  }
  void OpenPhotoProbe(int index){
   if(photoProbes==null){var t=Resources.Load<TextAsset>("Photo38/probes");if(t==null){notice="생성 시험 자료가 없어요.";return;}photoProbes=JsonUtility.FromJson<PhotoProbes38>(t.text);}
   overlayProbe=index%photoProbes.items.Length;var p=photoProbes.items[overlayProbe];
   OpenPhotoOverlay(p.model_key,p.motion,p.part_ids,Resources.Load<Texture2D>(p.image),true,p.title,Page.Catalog);
  }
  void SetOverlayPhoto(Texture2D value,bool synthetic,bool owned){
   overlayGeneration++;alignmentPending=false;overlayCamera=false;camera.StopCamera();
   if(overlayOwnsPhoto&&overlayPhoto!=null&&overlayPhoto!=value)Destroy(overlayPhoto);overlayPhoto=value;overlayOwnsPhoto=owned;overlaySynthetic=synthetic;
   if(value!=null)overlay.SetImageSize(value.width,value.height);alignmentMessage=synthetic?"생성 사진 · 부품 형태/정답 미검증":"사진의 레고 위치와 3D를 맞춰 주세요.";
   Debug.Log("GUIDE38_PHOTO_OPEN "+overlay.Key+" generated="+synthetic);
  }
  void LeavePhotoOverlay(){overlayGeneration++;alignmentPending=false;overlayCamera=false;if(overlay!=null){overlay.SetVisible(false);overlay.enabled=false;}
   if(overlayOwnsPhoto&&overlayPhoto!=null)Destroy(overlayPhoto);
   overlayPhoto=null;overlayOwnsPhoto=false;
  }
  float OverlaySlider(float y,string caption,float value,float min,float max){Label(20,y,74,21,caption,12,muted);return GUI.HorizontalSlider(new Rect(99,y+5,270,19),value,min,max);}
  void PhotoOverlayPage(){
   Header("사진 위 3D 안내",overlayReturn,false);Label(20,74,350,23,overlayTitle,16,ink,true);Label(20,100,350,35,alignmentMessage,12,muted);
   var area=new Rect(20,143,350,Mathf.Max(130,height-465));Texture inputPhoto=overlayCamera?camera.Preview:overlayPhoto;
   Picture(area,inputPhoto);
   if(inputPhoto!=null&&!overlayCamera){float scale=Mathf.Min(area.width/inputPhoto.width,area.height/inputPhoto.height);var fit=new Rect(area.center.x-inputPhoto.width*scale/2,area.center.y-inputPhoto.height*scale/2,inputPhoto.width*scale,inputPhoto.height*scale);var old=GUI.color;GUI.color=new Color(1,1,1,overlayOpacity);GUI.DrawTexture(fit,overlay.Texture,ScaleMode.StretchToFill,true);GUI.color=old;}
   if(inputPhoto==null)Label(42,area.y+30,306,72,"지금 단계의 레고 사진을 선택하거나 촬영해 주세요.",17,muted);
   float toolbar=height-310;
   if(Btn(new Rect(20,toolbar,109,32),"내 사진",Color.white,teal)){pickingOverlayPhoto=true;PickPhoto();}
   if(Btn(new Rect(140,toolbar,109,32),overlayCamera?"사진 찍기":"카메라",Color.white,teal)){
    if(overlayCamera){var shot=camera.Snapshot();if(shot!=null)SetOverlayPhoto(shot,false,true);}
    else{overlayGeneration++;alignmentPending=false;overlayCamera=true;StartCoroutine(camera.StartCamera());}
   }
   if(Btn(new Rect(260,toolbar,110,32),"시험 사진",Color.white,muted))OpenPhotoProbe(overlayProbe+1);
   float y=height-267;var x=overlay.X;var yy=overlay.Y;var z=overlay.Zoom;var yaw=overlay.Yaw;var pitch=overlay.Pitch;var roll=overlay.Roll;
   overlay.X=OverlaySlider(y,"좌우",x,-.6f,.6f);overlay.Y=OverlaySlider(y+23,"위아래",yy,-.6f,.6f);overlay.Zoom=OverlaySlider(y+46,"크기",z,.3f,2.5f);
   overlay.Yaw=OverlaySlider(y+69,"좌우 회전",yaw,-180,180);overlay.Pitch=OverlaySlider(y+92,"위아래 각도",pitch,-180,180);overlay.Roll=OverlaySlider(y+115,"기울기",roll,-180,180);
   if(x!=overlay.X||yy!=overlay.Y||z!=overlay.Zoom||yaw!=overlay.Yaw||pitch!=overlay.Pitch||roll!=overlay.Roll)alignmentMessage="직접 맞춘 위치 · 자동 조립 승인이 아니에요.";
   if(Btn(new Rect(20,height-120,170,32),alignmentPending?"AI 정렬 중…":"AI 위치 찾기",Color.white,teal,overlayPhoto!=null&&!overlayCamera&&!alignmentPending))StartCoroutine(RequestPhotoPose());
   if(Btn(new Rect(200,height-120,170,32),"겹치기 농도",Color.white,teal))overlayOpacity=overlayOpacity>.7f?.3f:overlayOpacity+.2f;
   Primary(overlay.Animate?"완성 위치 보기":"이 위치에서 끼우는 동작",()=>{if(overlay.Animate)overlay.Animate=false;else overlay.Replay();Debug.Log("GUIDE38_PHOTO_MOTION animated="+overlay.Animate);},overlayPhoto!=null&&!overlayCamera);
  }
  IEnumerator RequestPhotoPose(){
   if(!overlayPhoto.isReadable){alignmentMessage="선택한 사진을 분석용으로 읽을 수 없어요. 내 사진에서 다시 선택해 주세요.";yield break;}
   int generation=overlayGeneration;string key=overlay.Key;alignmentPending=true;alignmentMessage="사진과 목표 3D를 비교하고 있어요. 위치를 직접 맞추며 기다릴 수 있어요.";PhotoJob38 job=null;string failure="";
   yield return api.AlignPhoto(key,overlayPhoto.EncodeToJPG(95),v=>job=v,e=>failure=e);
   if(generation!=overlayGeneration)yield break;
   float deadline=Time.realtimeSinceStartup+620;
   while(job!=null&&(job.state=="queued"||job.state=="running")&&Time.realtimeSinceStartup<deadline){
    yield return new WaitForSeconds(2);if(generation!=overlayGeneration)yield break;PhotoJob38 next=null;yield return api.Json<PhotoJob38>("GET","/v1/photo-alignment/"+job.id,null,v=>next=v,e=>failure=e);job=next;
   }
   if(generation!=overlayGeneration)yield break;alignmentPending=false;
   if(job!=null&&job.state=="complete"&&job.model_key==key&&job.pose!=null){
    bool applied=overlay.Apply(job.pose);alignmentMessage=applied?"AI 정렬 후보 · 부품 위치를 확인해 주세요.":job.pose.reason;Debug.Log("GUIDE38_PHOTO_ALIGNMENT "+(applied?"candidate":"manual_required"));
   }else alignmentMessage="자동 정렬을 사용할 수 없어요. 사진 위 위치를 직접 맞춰 주세요.";
  }
 }
}
