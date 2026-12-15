using System;
using System.Collections;
using UnityEngine;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        static bool Reviewed61(ArrivalStep step) => step != null && step.component == "truck" &&
            (step.manual_step == 11 || step.manual_step == 40);
        bool Wedge61 => arrivalStep.manual_step == 11;
        string Key61 => "truck31146-step-" + arrivalStep.manual_step;
        string Site61 => Wedge61 ? "회색 모서리와 긴 판" : "빨간 측면 덮개";
        string Stage61 => "트럭 " + arrivalStep.manual_step + "단계";
        string Inspect61 => Wedge61 ? "위에서 찍어 회색 모서리 두 곳과 긴 회색 판 사이가 보이게 해 주세요."
                                    : "빨간 덮개가 붙는 옆면과 그 주위 부품이 보이게 찍어 주세요.";
        bool arAttempt61;

        bool offline61=true;
        bool Local61 => offline61 && photoPurpose39=="assist" && photoBack39==Page.Step61 && Reviewed61(arrivalStep);

        void Example61(string state) {
            var data=Resources.Load<TextAsset>("Offline31146/"+arrivalStep.manual_step+"-"+state);
            if(data==null)return;
            var tex=new Texture2D(2,2,TextureFormat.RGB24,false);
            if(!tex.LoadImage(data.bytes)){Destroy(tex);return;}
            if(selected39!=null)Destroy(selected39);
            selected39=tex;example39=true;galleryPhoto39=false;photoReady39=true;
            photoRevision39++;camera.StopCamera();
        }

        void Select61(int number)
        {
            var row = Array.Find(arrivalIndex.steps, s => Reviewed61(s) && s.manual_step == number);
            if (row == null) return;
            arrivalStep = row;
            RememberBookStep(Array.IndexOf(arrivalIndex.steps,row), 0);
            truckRecheck = false;
            Go(Page.Step61);
        }

        void StepGuide61()
        {
            Header(Stage61, Page.TruckBook, false);
            Label(20, 80, 350, 44, Site61, 24, ink, true);
            Label(20, 137, 350, 77, Inspect61, 17, ink);
            Label(20, 226, 350, 35, "설명서 "+arrivalStep.pdf_pages[0]+"쪽 · 확인할 부품", 15, muted);
            if(Btn(new Rect(20,265,Wedge61?170:350,46),Wedge61?"삼각 타일 27263 ↗":"빨간 타일 63864 ↗",Color.white,teal))PartLink(Wedge61?"27263":"63864");
            if(Wedge61 && Btn(new Rect(200,265,170,46),"긴 판 3832 ↗",Color.white,teal))PartLink("3832");
            Label(20,345,350,30,"사진을 어디에서 확인할까요?",16,ink,true);
            if(Btn(new Rect(20,387,170,46),"내 기기",offline61?teal:Color.white,offline61?Color.white:ink))offline61=true;
            if(Btn(new Rect(200,387,170,46),"검사 서버",offline61?Color.white:teal,offline61?ink:Color.white))offline61=false;
            Label(20,446,350,62,offline61?"인터넷 없이 확인할 수 있어요. 사진은 이 기기에서만 처리해요.":"사진을 설정한 서버에 보내요. 서버 주소는 홈의 설정에서 바꿀 수 있어요.",15,muted);
            Secondary(height - 132, "설명서 그림 보기", () => OpenTruckManual(arrivalStep, arrivalStep.pdf_pages[0], Page.Step61));
            Primary("내 조립 사진 확인", () => Photo61(false));
        }

        void Photo61(bool recheck)
        {
            truckRecheck = recheck;
            OpenPhoto39("assist", Key61, Page.Step61);
        }

        bool Repairable61()
        {
            var c = hint39?.correction;
            if (!Reviewed61(arrivalStep) || hint39?.model_key != Key61 || hint39.model_version != "truck-step61" ||
                hint39.can_advance || hint39.bbox == null ||
                c == null || c.model_key != "truck31146-repair-" + arrivalStep.manual_step ||
                c.basis != "reviewed_site_comparison" || c.part_ids == null) return false;
            if (hint39.category == "misplaced") return Wedge61 && c.slot == "plate11" && c.animation_key == "seat-long-plate" &&
                c.part_ids.Length == 1 && c.part_ids[0] == "s11-long-plate";
            if (hint39.category != "missing" || c.animation_key != "assemble") return false;
            return Wedge61
                ? c.slot == "wedge11" && c.part_ids.Length == 2 && c.part_ids[0] == "s11-gray-left" && c.part_ids[1] == "s11-gray-right"
                : c.slot == "hood40" && c.part_ids.Length == 1 && c.part_ids[0] == "s40-side-cover";
        }

        void Result61()
        {
            Header(Stage61 + (example39 ? " · 연습 결과" : truckRecheck ? " · 재확인" : " · 사진 결과"), Page.Step61, false);
            bool normal = hint39.category == "normal";
            bool correctable = Repairable61();
            bool misplaced = hint39.category == "misplaced";
            Label(20, 79, 350, 50, normal ? (example39 ? "정상 예시를 확인했어요" : "확인한 부분은 정상이에요") :
                misplaced ? "긴 판의 위치를 확인해 주세요" : correctable ? "이 부품 자리가 설명서와 달라요" : "이 각도로는 판단하기 어려워요", 22, ink, true);
            var area = new Rect(20, 138, 350, Mathf.Max(100, height - 436));
            Picture(area, selected39, hint39.bbox);
            Label(22, area.yMax + 9, 346, 69, hint39.reason, 15, ink);
            if (Btn(new Rect(20, height-180, 170, 38), "설명서 보기", Color.white, teal))
                OpenTruckManual(arrivalStep, arrivalStep.pdf_pages[0], Page.PaperCheck);
            if (Btn(new Rect(200, height-180, 170, 38), "다른 각도 확인", Color.white, teal)) Photo61(truckRecheck);
            if(example39)Label(20,height-132,350,42,"연습 결과예요. 내 조립 상태는 따로 확인해 주세요.",14,muted);
            if (correctable) Primary("해당 부품 끼우기 · 3D", OpenRepair61);
            else if (normal) Primary("다음 설명서 단계 보기", () => {
                var next = Array.Find(arrivalIndex.steps, s => s.component == "truck" && s.manual_step == arrivalStep.manual_step + 1);
                if (next != null) OpenBookStep(Array.IndexOf(arrivalIndex.steps, next));
            });
            else Primary(misplaced ? "판을 고친 뒤 다시 찍기" : "다시 찍어 확인", () => Photo61(misplaced || truckRecheck));
        }

        void OpenRepair61()
        {
            if (!Repairable61()) return;
            var c = hint39.correction;
            if (!viewer.OpenLego(c.model_key, c.animation_key, c.part_ids)) { notice="3D 부품을 불러오지 못했어요."; return; }
            viewer.FrameGuide(-42, Wedge61 ? 50 : 25);
            Go(Page.Repair61);
            Debug.Log("TRUCK61_REPAIR " + c.model_key);
        }

        void RepairPage61()
        {
            Header(Stage61 + " · 3D 수정", Page.PaperCheck, false);
            Label(20, 80, 350, 68, hint39.category == "misplaced" ? "긴 회색 판을 들어 끝이 두 삼각 타일 사이에 오도록 다시 눌러 주세요."
                : Wedge61 ? "양옆의 부품 색을 확인하고 그림처럼 연회색 삼각 타일 두 개를 끼워 주세요."
                : "돌기가 보이는 빨간 부품을 확인하고 옆면에 매끈한 1×3 타일을 끼워 주세요. 반대쪽도 확인하세요.", 17, ink, true);
            var area = new Rect(20, 151, 350, Mathf.Max(100, height - 405));
            Picture(area, viewer.Texture);
            ViewerGestures39(area);
            if(Btn(new Rect(area.xMax-61,area.y+5,55,34),"＋",Color.white,teal))viewer.Dolly(.82f);
            MotionShortcuts(height-232);
            if (Btn(new Rect(20, height-171, 170, 43), "내 사진 위에 보기", Color.white, teal)) {
                var c = hint39.correction;
                OpenPhotoOverlay(c.model_key, c.animation_key, c.part_ids, selected39, example39, Stage61 + " · " + Site61, Page.Repair61);
                if (page == Page.PhotoOverlay) {
                    var b = hint39.bbox;
                    overlay.X = b.x + b.width * .5f - .5f;
                    overlay.Y = b.y + b.height * .5f - .5f;
                    overlay.Zoom = Mathf.Clamp(Mathf.Max(b.width, b.height) * 3f, .25f, .95f);
                    alignmentMessage = "표시한 위치에서 시작해요. 사진에 맞춰 각도와 크기를 조절해 주세요.";
                }
            }
            if (Btn(new Rect(200,height-171,170,43), "마커 AR", Color.white, teal)) {
                var c = hint39.correction;
                if (ar != null && ar.ConfigureLego(c.model_key, c.animation_key, c.part_ids)) {
                    arAttempt61=false; Go(Page.Ar61);
                } else notice="AR 부품을 불러오지 못했어요.";
            }
            Primary("고친 모습 다시 확인", () => Photo61(true));
        }

        IEnumerator StartAr61()
        {
            arAttempt61=true;
            yield return ar.Enter();
            Debug.Log("TRUCK61_AR active=" + ar.Active + " status=" + ar.Status);
        }

        void ArPage61()
        {
            Header(Stage61 + " · 마커 AR", Page.Repair61, false);
            if (ar.Active) {
                var area = new Rect(20,90,350,height-245);
                OrbitSurface39(area, d => ar.Orbit(d.x*.5f,-d.y*.5f), r => ar.UserScale=Mathf.Clamp(ar.UserScale/r,.3f,2));
                Card(new Rect(20,78,350,52),Color.white);Label(30,88,326,32,ar.Status,14,ink,true);
                if(Btn(new Rect(120,height-135,150,40),"부품 확대 ＋",Color.white,teal))ar.UserScale=Mathf.Min(2,ar.UserScale*1.25f);
                Primary("3D 수정 안내로", () => Go(Page.Repair61));
                return;
            }
            Picture(new Rect(90,103,210,210), Resources.Load<Texture2D>("marker-v1"));
            Label(20,328,350,90,"가로 15cm로 인쇄한 마커를 카메라에 비추세요. 마커 옆에 수정 동작이 나타나요.",16,ink);
            if (arAttempt61 && !ar.Starting) Label(20,425,350,69,"이 환경에서는 카메라 추적을 시작하지 못했어요. 사진 위 보기와 3D 안내를 이용할 수 있어요.",14,muted);
            Secondary(height-132,"3D 수정 안내로",()=>Go(Page.Repair61));
            Primary(ar.Starting ? "카메라 준비 중" : "AR 시작",()=>StartCoroutine(StartAr61()),!ar.Starting);
        }
    }
}
