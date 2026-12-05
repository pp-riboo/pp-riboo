using System;
using UnityEngine;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        const string BookPosition = "guide.31146.position";
        int bookIndex, bookSheet;
        bool compareBookPhoto, bookZoom;
        float bookMagnification;
        Vector2 bookPan;
        ArrivalStep BookStep => arrivalIndex.steps[bookIndex];

        void RememberBookStep(int index, int sheet)
        {
            bookIndex = Mathf.Clamp(index, 0, arrivalIndex.steps.Length - 1);
            bookSheet = Mathf.Clamp(sheet, 0, BookStep.pdf_pages.Length - 1);
            PlayerPrefs.SetString(BookPosition, BookStep.id);
            PlayerPrefs.SetInt(BookPosition + ".page", bookSheet);
            PlayerPrefs.SetString("guide39.last", "lego-31146");
            PlayerPrefs.Save();
        }

        void OpenBookStep(int index, int sheet = 0)
        {
            if (arrivalIndex?.steps == null || arrivalIndex.steps.Length == 0) return;
            compareBookPhoto = false;
            bookZoom = false;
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

        void TruckBookPage()
        {
            var step = BookStep;
            if (bookZoom && truckPageImage != null) { ZoomedBookPage(); return; }
            Header("헬리콥터 운송 트럭", Page.ArrivalSteps, false);
            Label(20, 76, 345, 28, "전체 " + (bookIndex + 1) + " / " + arrivalIndex.steps.Length + " · 설명서 " + truckPdfPage + "쪽", 14, teal, true);
            Label(20, 106, 345, 40, ManualStepTitle(step), 25, ink, true);
            float panelHeight = Mathf.Max(78, height - 425);
            var area = new Rect(20, 153, 350, panelHeight);
            if (compareBookPhoto && selected39 != null)
            {
                float half = (area.height - 12) / 2;
                Picture(new Rect(area.x, area.y, area.width, half), selected39);
                area = new Rect(area.x, area.y + half + 12, area.width, half);
            }
            if (truckPageImage != null)
            {
                Picture(area, truckPageImage);
                if (Btn(new Rect(area.xMax-82,area.y+3,79,37),"확대",Color.white,teal)) {
                    bookZoom=true; bookMagnification=2; bookPan=Vector2.zero;
                }
            }
            else Label(area.x, area.y, area.width, area.height, manualMessage, 15, muted, false, TextAnchor.MiddleCenter);
            float y = height - 265;
            string hint = LibraryText("31146", step.id, step.instruction);
            Label(20, y, 350, 66, string.IsNullOrEmpty(hint) ? "그림에서 "+step.manual_step+"번을 찾아 새로 추가하는 부품의 위치와 방향을 맞춰 주세요." : hint, 15, ink);
            if (Btn(new Rect(20,height-199,170,38), "원본 PDF ↗", Color.white, teal))
                Application.OpenURL(TruckPdf + "#page=" + truckPdfPage);
            if (Reviewed61(step))
            {
                if (Btn(new Rect(200,height-199,170,38),"사진 검사 · 3D 수정",pale,teal)) Select61(step.manual_step);
            }
            else if (!string.IsNullOrEmpty(step.model_key))
            {
                if (Btn(new Rect(200,height-199,170,38),"3D 조립 안내",pale,teal)) OpenTruckStep(step);
            }
            else if (Btn(new Rect(200,height-199,170,38),compareBookPhoto?"다시 찍어 비교":"내 사진과 직접 비교",Color.white,teal))
                OpenPhoto39("book-compare","",Page.TruckBook);

            if (Btn(new Rect(20,height-143,170,39),"이전",Color.white,ink,bookIndex>0 || bookSheet>0))
            {
                if (bookSheet>0) OpenBookStep(bookIndex,bookSheet-1);
                else OpenBookStep(bookIndex-1,arrivalIndex.steps[bookIndex-1].pdf_pages.Length-1);
            }
            if (Btn(new Rect(200,height-143,170,39),"전체 단계",Color.white,ink)) Go(Page.ArrivalSteps);
            bool morePages = bookSheet + 1 < step.pdf_pages.Length;
            bool moreSteps = bookIndex + 1 < arrivalIndex.steps.Length;
            Primary(morePages ? "이 단계의 다음 쪽" : moreSteps ? "다음 설명서 단계" : "설명서 마치기", () => {
                if (morePages) OpenBookStep(bookIndex, bookSheet + 1);
                else if (moreSteps) OpenBookStep(bookIndex + 1);
                else Go(Page.Arrival);
            });
        }

        void ZoomedBookPage()
        {
            Label(20,32,350,40,ManualStepTitle(BookStep)+" · 설명서 확대",22,ink,true);
            var frame = new Rect(10,86,370,height-244);
            float fit = Mathf.Min(frame.width/truckPageImage.width,frame.height/truckPageImage.height);
            float w=truckPageImage.width*fit*bookMagnification, h=truckPageImage.height*fit*bookMagnification;
            float dx=Mathf.Max(0,(w-frame.width)/2),dy=Mathf.Max(0,(h-frame.height)/2);
            bookPan=new Vector2(Mathf.Clamp(bookPan.x,-dx,dx),Mathf.Clamp(bookPan.y,-dy,dy));
            GUI.BeginGroup(frame);
            GUI.DrawTexture(new Rect((frame.width-w)/2+bookPan.x,(frame.height-h)/2+bookPan.y,w,h),truckPageImage);
            GUI.EndGroup();
            OrbitSurface39(frame,d=>bookPan+=d,ratio=>bookMagnification=Mathf.Clamp(bookMagnification/ratio,1,4));
            if(Btn(new Rect(20,height-140,170,40),"축소 －",Color.white,teal))bookMagnification=Mathf.Max(1,bookMagnification/1.3f);
            if(Btn(new Rect(200,height-140,170,40),"확대 ＋",Color.white,teal))bookMagnification=Mathf.Min(4,bookMagnification*1.3f);
            Primary("단계 설명으로",()=>bookZoom=false);
        }
    }
}
