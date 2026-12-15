using System;
using UnityEngine;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        const string BookPosition = "guide.31146.position";
        int bookIndex, bookSheet;
        bool compareBookPhoto, bookZoom, bookTools, wholeBookPage;
        float bookMagnification;
        Vector2 bookPan;
        ArrivalStep BookStep => arrivalIndex.steps[bookIndex];

        void RememberBookStep(int index, int sheet)
        {
            bookIndex = Mathf.Clamp(index, 0, arrivalIndex.steps.Length - 1);
            bookSheet = Mathf.Clamp(sheet, 0, BookStep.pdf_pages.Length - 1);
            if(Previewing)return;
            PlayerPrefs.SetString(BookPosition, BookStep.id);
            PlayerPrefs.SetInt(BookPosition + ".page", bookSheet);
            RememberProject("lego-31146","lego");
            PlayerPrefs.Save();
        }

        void OpenBookStep(int index, int sheet = 0)
        {
            if (arrivalIndex?.steps == null || arrivalIndex.steps.Length == 0) return;
            compareBookPhoto = false;
            bookZoom = bookTools = wholeBookPage = false;
            RememberBookStep(index, sheet);
            Go(Page.TruckBook);
        }

        void ResumeTruckBook()
        {
            var id = PlayerPrefs.GetString(BookPosition, "");
            int index = Array.FindIndex(arrivalIndex.steps, row => row.id == id);
            OpenBookStep(Mathf.Max(0, index), PlayerPrefs.GetInt(BookPosition + ".page", 0));
        }

        void LoadBookPage(bool reuse)
        {
            truckManualStep = BookStep;
            truckPdfPage = BookStep.pdf_pages[bookSheet];
            manualMessage = "공식 설명서 그림을 여는 중이에요…";
            if (reuse) Debug.Log("TRUCK_MANUAL_RENDERED " + BookStep.id + " " + truckPdfPage + " cached");
            else StartCoroutine(LoadTruckManual(++manualGeneration, truckPdfPage));
            Debug.Log("TRUCK_BOOK " + BookStep.id + " " + truckPdfPage);
        }

        // Coordinates are normalized from the verified 6497655 booklet.
        // Include the parts callout, not just the final assembly silhouette.
        static Rect StepPanel(ArrivalStep step)
        {
            int n=step.manual_step;
            bool truck=step.component=="truck";
            int divider=0;
            bool right=false;
            int top=1,bottom=176;
            if(truck){
                if(n==1){divider=144;right=true;}
                if(n==2||n==3||n==9||n==10||n==31||n==32||n==42||n==43||n==46||n==47){
                    divider=n==31||n==32?149:150;right=n==3||n==10||n==32||n==43||n==47;
                }
                if(n==4||n==5||n==7||n==8||n==11||n==12||n==16||n==17||n==26||n==27||n==33||n==34||
                    n==44||n==45||n==48||n==49){
                    divider=n==26||n==27?143:139;right=n==5||n==8||n==12||n==17||n==27||n==34||n==45||n==49;
                }
                if(n>=20&&n<=25){
                    divider=n<23?150:139;
                    right=n!=20&&n!=23;
                    if(n==21)bottom=84;
                    if(n==22)top=84;
                    if(n==24)bottom=93;
                    if(n==25)top=93;
                }
                if(n>=35&&n<=37){
                    divider=150;right=n==37;
                    if(n==35)bottom=87;
                    if(n==36)top=87;
                }
                if(n==38||n==39){divider=132;right=n==39;}
            }else{
                if(n<=26||n==28||n==29){
                    divider=139;
                    if(n<=2||n==10||n==11||n==14||n==15||n==18||n==19||(n>=22&&n<=24))divider=150;
                    if(n==6||n==7)divider=144;
                    if(n==25||n==26)divider=131;
                    right=n==2||n==5||(n>=6&&n<=21&&n%2==1)||n==24||n==26||n==29;
                    if(n==3||n==22)bottom=89;
                    if(n==4||n==23)top=89;
                }
            }
            if(divider==0)return new Rect(0,0,1,1);
            float x=right?divider+1:0;
            return new Rect(x/290f,1-bottom/186f,((right?290:divider-1)-x)/290f,(bottom-top)/186f);
        }

        void DrawBookPanel(Rect area,Rect uv)
        {
            Card(area,Color.white);
            float w=truckPageImage.width*uv.width,h=truckPageImage.height*uv.height;
            float ratio=Mathf.Min(area.width/w,area.height/h);
            var fit=new Rect(area.center.x-w*ratio/2,area.center.y-h*ratio/2,w*ratio,h*ratio);
            GUI.DrawTextureWithTexCoords(fit,truckPageImage,uv);
            ExpandIcon(area);
            if(!busy&&GUI.Button(area,GUIContent.none,GUIStyle.none)){
                bookZoom=true;
                bookMagnification=1;
                bookPan=Vector2.zero;
            }
        }

        void TruckBookPage()
        {
            var step = BookStep;
            if(bookZoom){
                ReadLarge(truckPageImage,bookIndex,arrivalIndex.steps.Length,ManualStepTitle(step)+"  ·  "+truckPdfPage+"쪽",
                    wholeBookPage?new Rect(0,0,1,1):StepPanel(step));
                return;
            }
            if(bookTools) {
                Header(ManualStepTitle(step), Page.TruckBook, false);
                if(page!=Page.TruckBook || !bookTools)return;
                Label(20,88,350,44,"설명서 도구",23,ink,true);
                if(Btn(new Rect(20,154,350,50),"공식 PDF 열기 ↗",Color.white,ink))
                    Application.OpenURL(TruckPdf+"#page="+truckPdfPage);
                if(Btn(new Rect(20,216,350,50),"내 사진과 도면 직접 비교",Color.white,ink)){
                    bookTools=false;OpenPhoto39("book-compare","",Page.TruckBook);
                }
                if(Reviewed61(step) && Btn(new Rect(20,278,350,50),"전용 검사와 AR 안내",Color.white,ink)){
                    bookTools=false;Select61(step.manual_step);
                }
                if(!string.IsNullOrEmpty(step.model_key) && step.manual_step<=3 &&
                    Btn(new Rect(20,278,350,50),"기존 3D와 사진 겹쳐 보기",Color.white,ink)){
                    bookTools=false;OpenTruckStep(step);
                }
                if(Btn(new Rect(20,340,350,50),wholeBookPage?"단계만 보기":"원본 "+truckPdfPage+"쪽 보기",Color.white,ink,truckPageImage!=null)){
                    bookTools=false;
                    if(StepPanel(step).width<1)wholeBookPage=!wholeBookPage;
                    else {bookZoom=true;bookMagnification=1;bookPan=Vector2.zero;}
                }
                Primary("단계로 돌아가기",()=>bookTools=false);
                return;
            }
            Header(ManualStepTitle(step), ProductBack, false);
            if(page!=Page.TruckBook)return;
            int total=step.component=="truck"?truckCount:arrivalIndex.steps.Length-truckCount;
            Card(new Rect(20,65,350,5),pale);
            Card(new Rect(20,65,350f*step.manual_step/total,5),teal);
            bool compare=compareBookPhoto && selected39!=null;
            Rect panel=StepPanel(step);
            if(Btn(new Rect(14,77,103,44),"단계 찾기",bg,teal)){OpenKitGrid(false);return;}
            if(Btn(new Rect(120,77,149,44),"이 단계 영상",bg,teal)){Run(OpenFilm(bookIndex));return;}
            if(Btn(new Rect(270,77,106,44),compare?"사진 닫기":"더 보기",bg,teal)){
                if(compare){compareBookPhoto=false;Destroy(selected39);selected39=null;}
                else bookTools=true;
                return;
            }
            var area=new Rect(20,128,350,height-360);
            if(compare){
                float half=(area.height-8)/2;
                Picture(new Rect(area.x,area.y,area.width,half),selected39);
                area=new Rect(area.x,area.y+half+8,area.width,half);
            }
            if(truckPageImage!=null)DrawBookPanel(area,wholeBookPage?new Rect(0,0,1,1):panel);
            else Label(area.x,area.y,area.width,area.height,manualMessage,16,muted,false,TextAnchor.MiddleCenter);
            string hint=LibraryText("31146",step.id,step.instruction);
            if(string.IsNullOrEmpty(hint))hint=step.pdf_pages.Length>1?
                "그림 "+step.manual_step+"번  ·  "+(bookSheet+1)+" / "+step.pdf_pages.Length+"쪽  ·  그림을 누르면 확대할 수 있어요.":
                "그림을 눌러 확대하고 다음 단계로 넘겨 보세요.";
            Label(20,height-226,350,76,hint,16,ink,false,TextAnchor.MiddleLeft);
            if(Btn(new Rect(20,height-145,107,49),"3D 보기",Color.white,ink)){BeginParts(step.id,ManualStepTitle(step),true);return;}
            if(Btn(new Rect(135,height-145,110,49),"사진 검사",teal,Color.white)){Start86(step.id);return;}
            if(Btn(new Rect(253,height-145,117,49),"USB 검사",pale,teal)){Start81(step);return;}
            if(Btn(new Rect(20,height-80,108,56),"이전",Color.white,ink,bookIndex>0||bookSheet>0)){
                if(bookSheet>0)OpenBookStep(bookIndex,bookSheet-1);
                else OpenBookStep(bookIndex-1,arrivalIndex.steps[bookIndex-1].pdf_pages.Length-1);
                return;
            }
            bool morePages=bookSheet+1<step.pdf_pages.Length;
            bool moreSteps=bookIndex+1<arrivalIndex.steps.Length;
            string next=morePages?"다음 쪽":moreSteps?"다음  ·  "+ManualStepTitle(arrivalIndex.steps[bookIndex+1]):Previewing?"목록으로":"완성 · 작품 목록";
            if(Btn(new Rect(138,height-80,232,56),next)){
                if(morePages)OpenBookStep(bookIndex,bookSheet+1);
                else if(moreSteps)OpenBookStep(bookIndex+1);
                else FinishManual();
            }
        }


    }
}
