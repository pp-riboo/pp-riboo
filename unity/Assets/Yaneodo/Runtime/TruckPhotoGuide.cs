using System;
using UnityEngine;

namespace Yaneodo
{
    [Serializable]
    public sealed class TruckCorrection
    {
        public string model_key, animation_key, expected_part_id, basis, slot;
        public string[] part_ids;
    }

    public sealed partial class GuideExperience
    {
        bool truckRecheck;

        bool ActiveTruckPhoto => photoBack39 == Page.ArrivalModel && arrivalStep != null &&
            photoPurpose39 == "assist" && assistKey39 == arrivalStep.model_key;

        void OpenTruckStep(ArrivalStep row)
        {
            if (!viewer.OpenLego(row.model_key, "assemble", row.added_part_ids))
            {
                notice = "이 단계의 3D를 열지 못했어요.";
                return;
            }
            arrivalStep = row;
            arrivalBottom = row.manual_step == 3;
            viewer.FrameGuide(-48, arrivalBottom ? -32 : 32);
            Go(Page.ArrivalModel);
            Debug.Log("GUIDE37_TRUCK3D " + row.id);
        }

        void StartTruckPhoto(bool recheck)
        {
            truckRecheck = recheck;
            OpenPhoto39("assist", arrivalStep.model_key, Page.ArrivalModel);
        }

        // A step-level class score alone cannot identify an individual brick.
        // Accept the current server evidence only for the reviewed 91988 binding.
        internal static bool HasTruckCorrection(ArrivalStep step, Assist39 hint)
        {
            var c = hint?.correction;
            return step != null && step.model_key == "truck31146-step-02" &&
                hint?.model_key == step.model_key && hint.category == "missing" && !hint.can_advance &&
                c != null && c.model_key == step.model_key && c.basis == "stage_geometry_comparison" &&
                c.expected_part_id == "91988" && c.animation_key == "assemble" &&
                step.added_part_ids?.Length == 1 && c.part_ids?.Length == 1 &&
                c.part_ids[0] == "truck31146-part-002" && c.part_ids[0] == step.added_part_ids[0];
        }

        void TruckPhotoResult()
        {
            bool normal = hint39.category == "normal";
            bool uncertain = hint39.category == "uncertain";
            bool correction = HasTruckCorrection(arrivalStep, hint39);
            int stepNumber = arrivalStep.manual_step;
            Header("트럭 " + stepNumber + "단계 · " + (truckRecheck ? "재확인" : "사진 확인"), Page.ArrivalModel, false);
            string title = normal ? "안내 모양과 비슷해요" : uncertain ? "다른 각도로 찍어 주세요" :
                correction ? "긴 회색 판을 확인해 주세요" : "안내 그림과 비교해 보세요";
            Label(20, 85, 350, 44, title, 23, ink, true);

            float imageHeight = Mathf.Clamp(height - 450, 70, 195);
            Picture(new Rect(20, 135, 170, imageHeight), selected39, hint39.bbox);
            var reference = Resources.Load<Texture2D>("Truck31146/step-" + stepNumber.ToString("D2") + "-normal");
            Picture(new Rect(200, 135, 170, imageHeight), reference);
            float bottom = 135 + imageHeight;
            Label(20, bottom + 6, 170, 24, "내 사진", 13, muted, false, TextAnchor.MiddleCenter);
            Label(200, bottom + 6, 170, 24, "설명서 " + stepNumber + "단계", 13, muted, false, TextAnchor.MiddleCenter);
            Label(22, bottom + 36, 346, 55, correction ?
                "긴 회색 판이 들어갈 자리에서 차이가 보여요. 빨간 부품의 낮은 쪽과 판의 끝을 확인해 주세요." :
                hint39.reason, 16, ink);

            var observed = hint39.part_matches == null ? null :
                Array.Find(hint39.part_matches, match => LinkedMatch(match, true));
            if (observed != null)
            {
                string label = observed.evidence == "missing" ? "누락 후보 " : "보이는 부품 후보 ";
                Label(22, height - 244, 346, 34, label + observed.design_id + " · " + observed.part_name, 14, teal, true);
                Secondary(height - 188, "부품이 나오는 설명서", () => ShowTruckParts(hint39.part_matches, Page.PaperCheck));
            }
            else
            {
                Label(22, height - 244, 346, 38, "사진에서 개별 부품을 특정하기 어려워요.", 14, muted);
                Secondary(height - 188, "선택한 단계 · 설명서 " + arrivalStep.pdf_pages[0] + "쪽",
                    () => OpenTruckManual(arrivalStep, arrivalStep.pdf_pages[0], Page.PaperCheck));
            }

            Secondary(height - 132, uncertain ? "다른 각도로 찍기" : "다시 찍어 확인", () => StartTruckPhoto(truckRecheck));
            if (correction)
                Primary("회색 판 끼우는 방법 · 3D", OpenTruckRepair);
            else if (normal)
                Primary(stepNumber < 3 ? "다음 단계 보기" : "다음 설명서 단계 보기", NextTruckStep);
            else
                Primary("이 단계의 조립 방법", () => OpenTruckStep(arrivalStep));
        }

        void NextTruckStep()
        {
            var next = Array.Find(arrivalIndex.steps, r => r.component == arrivalStep.component &&
                r.manual_step == arrivalStep.manual_step + 1);
            if (next != null && !string.IsNullOrEmpty(next.model_key)) OpenTruckStep(next);
            else
            {
                if (next != null) arrivalScroll.y = Array.IndexOf(arrivalIndex.steps, next) * 65f;
                Go(Page.ArrivalSteps);
            }
        }

        void OpenTruckRepair()
        {
            if (!HasTruckCorrection(arrivalStep, hint39)) return;
            var correction = hint39.correction;
            if (!viewer.OpenLego(correction.model_key, correction.animation_key, correction.part_ids))
            {
                notice = "이 부품의 3D 안내를 열지 못했어요.";
                return;
            }
            viewer.FrameGuide(-48, 32);
            Go(Page.TruckRepair);
            Debug.Log("TRUCK_PHOTO_REPAIR " + correction.model_key + " " + correction.part_ids[0]);
        }

        void TruckRepairPage()
        {
            Header("트럭 2단계 · 긴 회색 판", Page.PaperCheck, false);
            Label(22, 80, 346, 56, "판의 끝을 빨간 부품의 낮은 쪽에 끼워 주세요.", 19, ink, true);
            var area = new Rect(20, 146, 350, Mathf.Max(120, height - 379));
            Picture(area, viewer.Texture);
            ViewerGestures39(area);
            if (Btn(new Rect(20, height - 209, 170, 38), "동작 다시 보기", Color.white, teal))
                viewer.Lego.Replay();
            if (Btn(new Rect(200, height - 209, 170, 38), "기본 각도", Color.white, ink))
                viewer.FrameGuide(-48, 32);
            Secondary(height - 140, "내 사진 위에 겹쳐 보기", () => {
                var correction = hint39.correction;
                OpenPhotoOverlay(correction.model_key, correction.animation_key, correction.part_ids,
                    selected39, example39, "트럭 2단계 · 긴 회색 판", Page.TruckRepair);
            });
            Primary("고친 모습 다시 찍기", () => StartTruckPhoto(true));
        }
    }
}
