using System;
using UnityEngine;
namespace Yaneodo {
    public sealed partial class GuideExperience {
        static readonly Color good86=new Color(.025f,.454f,.323f),mint86=new Color(.867f,.973f,.925f);
        static readonly Color amber86=new Color(.70f,.272f,.05f),peach86=new Color(1,.932f,.868f);
        const TextAnchor left86=TextAnchor.MiddleLeft,mid86=TextAnchor.MiddleCenter;
        string Stamp86=>Training88?"합성 연습":"내 사진";
        void Tag86(float x,float y,float w,string value,Color color,Color fill){
            Card(new Rect(x,y,w,28),fill);
            Label(x+2,y,w-4,28,value,13,color,true,mid86);
        }
        string PartName86(int index){
            if(info81==null||index<0||index>=info81.parts.Length)return "추가 부품";
            string code=info81.parts[index];int same=0,order=0;
            for(int j=0;j<info81.parts.Length;j++)if(info81.parts[j]==code){same++;if(j<=index)order++;}
            return "부품 "+code+(same>1?"  ·  같은 부품 "+order+" / "+same:"");
        }
        string Sub86()=>info81==null?"":(info81.manual>0?"설명서 "+info81.manual+"쪽   ·   ":"")
            +FocusText88();
        bool Title86(string title){
            if(BackIcon(new Rect(16,14,44,44))){Return86();return true;}
            Label(66,14,251,44,title,title.Length>13?15:18,ink,true,mid86);
            if(Btn(new Rect(316,14,57,44),"홈",bg,teal)){Go(Page.Home);return true;}
            return false;
        }
        void LocalPage86(){
            if(Title86(sheet86==Sheet86.Search||sheet86==Sheet86.Choices?"사진으로 단계 찾기":
                sheet86==Sheet86.Motion?"사진 위 조립 안내":sheet86==Sheet86.Practice?"사진 검사 연습":partTitle))return;
            if(sheet86==Sheet86.Search){FindIntro86();return;}
            if(sheet86==Sheet86.Choices){ChoosePage86();return;}
            if(mesh86==null){
                if(failure81!="")Label(24,147,340,85,failure81,16,amber86,true,mid86);
                Secondary(height-85,"설명서로 돌아가기",Return86);return;
            }
            if(sheet86==Sheet86.Result){Result86();return;}
            if(sheet86==Sheet86.Motion){MotionPage86();return;}
            if(sheet86==Sheet86.Part){LensPage86();return;}
            if(sheet86==Sheet86.Point){PointPage87();return;}
            if(sheet86==Sheet86.Practice){ExercisePage86();return;}
            Tag86(20,73,93,"기기 검사",teal,pale);
            Label(124,72,249,30,Sub86(),14,muted,false,left86);
            Label(20,117,350,42,Group88?"묶음의 위치를 확인해요":"이번에 끼운 곳을 확인해요",23,ink,true,left86);
            float lower=height-326;
            Picture(new Rect(20,174,350,lower-183),diagram);
            Label(22,lower,345,64,Note88(),16,ink,false,left86);
            Label(22,lower+69,346,50,failure81!=""?failure81:"휴대폰에서만 분석해요. 이 검사는 사진을 저장하거나 서버로 보내지 않아요.",14,failure81!=""?coral:muted,false,left86);
            bool sample=HasPractice86(key81);
            if(Btn(new Rect(20,height-201,sample?170:350,45),"부품별 위치 보기",Color.white,ink,InspectFocusSite86()>=0)){
                Lens86(FirstSlot86());return;
            }
            if(sample&&Btn(new Rect(200,height-201,170,45),"합성 사진 연습",Color.white,teal)){sheet86=Sheet86.Practice;return;}
            if(Btn(new Rect(20,height-145,350,50),"앨범에서 선택",pale,teal)){Select86(true);return;}
            Primary("카메라로 찍기",()=>Select86(false));
        }
        int InspectFocusSite86(){
            if(mesh86==null)return -1;
            return scene.focus>=0&&scene.focus<mesh86.slots.Length&&mesh86.slots[scene.focus]>0?scene.focus:Array.FindIndex(mesh86.slots,x=>x>0);
        }
        void ExercisePage86(){
            Tag86(20,72,87,"합성 연습",teal,pale);
            Label(119,72,250,29,"사진마다 실제 모델이 분석해요",14,muted,false,left86);
            Label(20,110,350,39,Name86(key81),24,ink,true,left86);
            int i=0;bool truck=chapter86=="truck"||chapter86=="helicopter";
            foreach(string k in index86.practice){
                if(truck?!(k.StartsWith("truck-")||k.StartsWith("helicopter-")):!k.StartsWith(chapter86+"-",StringComparison.Ordinal))continue;
                string label=k.StartsWith("helicopter-")?"헬기 10":k.Substring(k.LastIndexOf('-')+1).TrimStart('0')+"단계";
                float width=truck?71:119;
                if(Btn(new Rect(20+width*i,159,width-8,43),label,k==key81?teal:Color.white,k==key81?Color.white:ink)){
                    if(k!=key81)Run(Setup86(k));return;
                }
                i++;
            }
            Picture(new Rect(20,216,350,height-480),diagram);
            Label(22,height-254,344,30,Sub86(),15,teal,true,left86);
            Label(22,height-218,346,60,"조립 모형으로 만든 연습 사진입니다. 오류를 찾으면 위치를 보고 고친 사진으로 다시 비교해요.",15,muted,false,left86);
            if(Btn(new Rect(20,height-146,350,51),"정상 사진 검사",pale,teal)){Run(PracticePhoto86(0));return;}
            Primary("부품을 뺀 사진 검사",()=>Run(PracticePhoto86(1)));
        }
        void ViewSquare86(Rect area,Texture image,bool crop){
            if(!crop||image==null){Picture(area,image);return;}
            int w=image.width,h=image.height;
            int side=Math.Min(w,h);
            Detail81(area,image,new Rect((float)((w-side)/2)/w,(float)((h-side)/2)/h,side/(float)w,side/(float)h),null);
        }
        void Camera86(){
            Header(search86?"단계 찾기":partTitle,Page.Link81,false);
            if(page!=Page.FindPhoto)return;
            bool ready=photoReady39&&selected39!=null;
            bool point=local86&&sheet86==Sheet86.Point;
            bool repeat=cloud96?Repeat100:prior86>=0;
            if(!search86&&!point){
                Label(20,70,210,38,repeat?"고친 자리 다시 확인":cloud96?"서버 검사":"휴대폰 검사",20,ink,true,left86);
                if(cloud96&&!repeat&&!ready){
                    if(Btn(new Rect(224,68,146,42),"휴대폰 검사",pale,teal)){Phone97();return;}
                }else if(repeat)Tag86(264,75,106,cloud96?"서버 검사":"휴대폰 검사",teal,pale);
                else if(local86&&!ready&&Btn(new Rect(224,68,146,42),"검사 옵션",pale,teal)){Go(Page.Link81);return;}
                if(repeat){
                    int slot=cloud96?(Located100?part96:tracked100):prior86;
                    bool old=before81!=null&&!(cloud96&&Located100);
                    if(old||picture81!=null)
                        Detail81(new Rect(20,115,101,82),old?before81:picture81,old?oldSpot81:spot81,old?oldMask86:mask81);
                    else Picture(new Rect(20,115,101,82),next81!=null?next81:diagram);
                    Label(133,113,238,86,PartName86(slot)+"\n표시한 곳과 조립체 전체가 보이게 찍어 주세요.",15,muted,false,left86);
                }else{
                    Picture(new Rect(20,118,101,77),local86&&next81!=null?next81:diagram);
                    Label(133,113,238,86,"단색 배경에 놓고 손을 떼세요. 조립체 전체가 보이게 찍어 주세요.",15,muted,false,left86);
                }
            }else if(point){
                Label(20,72,350,35,"선택한 한 곳을 다시 확인해요",20,ink,true,left86);
                Picture(new Rect(20,118,101,77),destination86);
                Label(133,113,238,86,LensName86()+"\n같은 부위가 보이게 놓으세요.",15,muted,false,left86);
            }else{
                Label(20,72,350,35,Type86(Family86)+" 전체가 보이게 찍어요",20,ink,true,left86);
                Label(21,113,346,64,"상자 대신 조립 중인 작품을 찍으세요. 단색 바닥에서 다른 블록과 떨어뜨려 놓으면 좋아요.",15,muted,false,left86);
            }
            float y=search86?184:207;
            var rect=new Rect(20,y,350,height-y-211);
            var inputImage=ready?selected39:camera.Preview;
            ViewSquare86(rect,inputImage,local86&&square86);
            if(local86&&inputImage!=null&&inputImage.width!=inputImage.height&&Btn(new Rect(277,y+6,86,39),square86?"전체 보기":"가운데만",pale,teal)){
                square86=!square86;failure81="";
            }
            if(!ready&&camera.Preview==null)Label(36,rect.center.y-42,318,82,"카메라가 보이지 않으면 권한을 확인하거나\n앨범에서 사진을 선택해 주세요.",15,muted,false,mid86);
            Label(20,height-206,350,54,failure81!=""?failure81:cloud96?"검사를 누르면 이 사진을 AWS와 학과 서버로 보내요.":ready?"이 사진을 휴대폰에서만 비교합니다.":"단색 배경에서 화면의 3분의 2 정도를 채워 주세요.",14,failure81==""?muted:coral,false,mid86);
            if(Btn(new Rect(20,height-144,170,49),"앨범에서 선택",Color.white,ink)){PickLocal81();return;}
            if(Btn(new Rect(200,height-144,170,49),ready?"다시 찍기":"카메라 켜기",Color.white,teal,ready||!camera.Ready)){
                Discard81(ref selected39);photoReady39=false;photoRevision39++;failure81="";square86=true;StartCoroutine(camera.StartCamera());return;
            }
            Primary(ready?(search86?"비슷한 단계 찾기":repeat||point?"같은 자리 재검사":cloud96?"서버에 보내서 검사":"이 사진 검사하기"):"사진 찍기",()=>{
                if(ready){if(cloud96)StartCoroutine(Send96());else Run(ReadPhoto86());return;}
                var shot=camera.Snapshot();
                if(shot==null)return;
                Discard81(ref selected39);selected39=shot;photoReady39=true;photoRevision39++;failure81="";camera.StopCamera();
            },ready||camera.Ready);
        }
        void FindIntro86(){
            Label(20,78,350,33,activeProduct.product_number+"  ·  "+activeProduct.title,15,teal,true,left86);
            Label(20,119,350,44,"어디까지 만들었나요?",25,ink,true,left86);
            if(IsTruck)for(int i=0;i<2;i++){
                bool current=i==chapterTab86;
                if(Btn(new Rect(20+180*i,178,170,46),i==0?"트럭":"헬리콥터",current?teal:Color.white,current?Color.white:ink))chapterTab86=i;
            }
            float top=IsTruck?240:184;
            Picture(new Rect(20,top,350,height-top-325),Artwork(activeProduct));
            Label(20,height-307,350,45,"조립 사진 한 장으로 찾아요",19,ink,true,left86);
            Label(20,height-258,349,101,failure81!=""?failure81:IsKit?"이 앱의 3D 가이드에서 비슷한 단계를 세 개까지 보여줘요. 단계 번호는 공식 설명서와 다를 수 있어요.":"선택한 "+Type86(Family86)+"의 모양과 색을 비교해 비슷한 단계를 세 개까지 보여줘요. 가려진 부분이 있으면 앞뒤 단계도 확인해 주세요.",16,failure81==""?muted:coral,false,left86);
            if(Btn(new Rect(20,height-145,350,50),"앨범에서 선택",pale,teal)){Select86(true);return;}
            Primary("카메라로 찍기",()=>Select86(false));
        }
        void ChoosePage86(){
            int n=guesses86==null?0:guesses86.Length;
            Label(20,71,350,40,n>0?(ReferenceNotes88.IsExample(source87)?"연습 사진과 비슷한 단계":"내 사진과 비슷한 단계"):"맞는 단계를 찾기 어려워요",22,ink,true,left86);
            Label(20,114,350,53,n>0?"부품이 빠지면 앞 단계와 비슷할 수 있어요. 만들고 있던 단계를 선택해 검사하세요.":"단색 바닥에서 손과 다른 부품을 치우고 전체 모습이 보이도록 찍어 주세요.",15,muted);
            Picture(new Rect(20,172,350,height-530+(3-n)*85),picture81);
            float y=height-346+(3-n)*85;
            for(int j=0;j<n;j++){
                var k=guesses86[j].key;
                Card(new Rect(20,y,350,78),Color.white);
                GUI.DrawTexture(new Rect(24,y+4,83,70),thumb86[j],ScaleMode.ScaleToFit);
                Label(113,y+5,133,32,k.StartsWith("kit-")?"앱 "+(Index86(k)+1)+"단계":Name86(k),16,ink,true,left86);
                if(Btn(new Rect(110,y+35,111,39),"설명서",Color.white,teal)){GoToManual86(Index86(k));return;}
                if(Btn(new Rect(237,y+14,123,51),"여기 검사",j==0?teal:pale,j==0?Color.white:teal)){Choose86(k);return;}
                y+=85;
            }
            if(Btn(new Rect(20,height-78,170,52),"다시 찾기",Color.white,ink)){Return86();return;}
            if(Btn(new Rect(200,height-78,170,52),"직접 선택",pale,teal)){
                var source=back86;
                if(source==Page.KitGrid)Go(source);
                else {Go(Page.Product);OpenKitGrid(true);}
            }
        }
    }
}
