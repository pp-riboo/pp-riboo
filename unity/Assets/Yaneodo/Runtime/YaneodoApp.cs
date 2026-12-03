using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    public sealed class YaneodoApp : MonoBehaviour
    {
        enum ScreenPage { Home, Guide, Result, Model, AR, Research }
        readonly ApiClient api = new ApiClient();
        CameraCapture capture;
        ModelViewer viewer;
        ArGuideController ar;
        GuideList catalog;
        Guide guide;
        Session session;
        Inspection inspection;
        ResearchCatalog researchCatalog;
        ResearchModel researchModel;
        ResearchResult researchResult;
        Texture2D researchPhoto;
        string expectedResearchState = "";
        bool researchDomainConfirmed, researchStale;
        bool manualTestInput;
        int manualTestIndex;
        Texture2D photo, normalImage;
        ScreenPage page, returnFromModel, returnFromAr;
        string message = "서버를 연결한 뒤 가이드를 선택하세요. / Connect the local API to begin.";
        string productNumber = "", fixtureScenario = "correction", apiToken = "";
        bool fixture, onDemand, busy, requestStepEstimate, inspectionStale;
        Vector2 scroll;
        GUIStyle titleStyle, bodyStyle, smallStyle, buttonStyle, fieldStyle, badgeStyle;
        Font uiFont;
        bool stylesReady;

        void Awake()
        {
            Application.targetFrameRate = 30;
            Screen.sleepTimeout = SleepTimeout.NeverSleep;
            api.BaseUrl = PlayerPrefs.GetString("yaneodo.api_url", "http://127.0.0.1:8000");
            capture = gameObject.AddComponent<CameraCapture>();
            viewer = gameObject.AddComponent<ModelViewer>(); viewer.Initialize();
            ar = FindFirstObjectByType<ArGuideController>();
            uiFont = Resources.Load<Font>("Fonts/NotoSansCJKkr-Regular");
            if (uiFont == null) uiFont = Font.CreateDynamicFontFromOSFont(new[] { "Malgun Gothic", "Noto Sans CJK KR", "Arial" }, 24);
        }
        void ConfigureStyles()
        {
            if (stylesReady) return;
            titleStyle = new GUIStyle(GUI.skin.label) { font = uiFont, fontSize = 35, fontStyle = FontStyle.Bold, wordWrap = true };
            bodyStyle = new GUIStyle(GUI.skin.label) { font = uiFont, fontSize = 25, wordWrap = true, padding = new RectOffset(6, 6, 7, 7) };
            smallStyle = new GUIStyle(bodyStyle) { fontSize = 20 };
            badgeStyle = new GUIStyle(bodyStyle) { fontSize = 22, fontStyle = FontStyle.Bold };
            buttonStyle = new GUIStyle(GUI.skin.button) { font = uiFont, fontSize = 24, wordWrap = true, padding = new RectOffset(14, 14, 16, 16), margin = new RectOffset(5, 5, 7, 7) };
            fieldStyle = new GUIStyle(GUI.skin.textField) { font = uiFont, fontSize = 23, padding = new RectOffset(12, 12, 12, 12) };
            titleStyle.normal.textColor = new Color(.07f, .13f, .21f);
            bodyStyle.normal.textColor = new Color(.1f, .18f, .25f); smallStyle.normal.textColor = new Color(.26f, .34f, .40f);
            badgeStyle.normal.textColor = new Color(.6f, .24f, .05f);
            stylesReady = true;
        }
        void OnGUI()
        {
            ConfigureStyles();
            float scale = Screen.width / 720f;
            float height = Screen.height / scale;
            GUI.matrix = Matrix4x4.TRS(Vector3.zero, Quaternion.identity, Vector3.one * scale);
            if (page == ScreenPage.AR) { DrawAr(height); return; }
            GUI.color = new Color(.96f, .97f, .98f); GUI.DrawTexture(new Rect(0, 0, 720, height), Texture2D.whiteTexture); GUI.color = Color.white;
            GUILayout.BeginArea(new Rect(22, 24, 676, height - 48));
            scroll = GUILayout.BeginScrollView(scroll);
            GUILayout.Label("야, 너도 할 수 있어!", titleStyle);
            GUILayout.Label("제작 가이드 · 초기 연결 검증판", smallStyle);
            string badge = session != null && session.analysis_mode == "fixture" ? "TEST / 테스트 시나리오 — AI 분석 아님" : "REAL / 실제 분석 요청 — 모델 준비 상태를 확인합니다";
            if (page == ScreenPage.Research) badge = "RESEARCH / 실제 학습 모델 · 연구 범위 · 조립 승인 안 함";
            GUILayout.Label(badge, badgeStyle);
            GUI.enabled = !busy;
            switch (page)
            {
                case ScreenPage.Home: DrawHome(); break;
                case ScreenPage.Guide: DrawGuide(); break;
                case ScreenPage.Result: DrawResult(); break;
                case ScreenPage.Model: DrawModel(); break;
                case ScreenPage.Research: DrawResearch(); break;
            }
            GUI.enabled = true;
            if (busy) GUILayout.Label("처리 중… / Working…", badgeStyle);
            GUILayout.Space(12); GUILayout.Label(message, smallStyle);
            GUILayout.EndScrollView(); GUILayout.EndArea();
        }
        bool Button(string text) => GUILayout.Button(text, buttonStyle, GUILayout.MinHeight(58));
        void Label(string text) => GUILayout.Label(text ?? "", bodyStyle);
        void DrawHome()
        {
#if DEVELOPMENT_BUILD || UNITY_EDITOR
            if(Button("v29 공개 실사진·합성 입력 시험 / Public test")) Run(ManualResearchTest());
#endif
            Label("종이접기 2종 · 레고 2종은 선정 대기 중입니다. 아래 접기 동작은 기술 검증용이며 실제 작품으로 확정하지 않았습니다.");
            Label("서버 주소 / API URL");
            api.BaseUrl = GUILayout.TextField(api.BaseUrl, fieldStyle);
            Label("API token (서버가 요구할 때만 입력, 저장하지 않음)");
            apiToken = GUILayout.PasswordField(apiToken, '*', fieldStyle); api.Token = apiToken;
            if (Button("가이드 불러오기 / Connect")) Run(LoadCatalog());
            GUILayout.BeginHorizontal();
            if (Button(onDemand ? "막힐 때 검사 ✓" : "단계별 검사 ✓")) onDemand = !onDemand;
            if (Button(fixture ? "테스트 모드 ✓" : "실제 요청 모드 ✓")) fixture = !fixture;
            GUILayout.EndHorizontal();
            Label(fixture ? "선택한 정답을 돌려주는 테스트입니다. 촬영 내용의 AI 판단이 아니며 실제 통과 기록에 포함되지 않습니다." : "학습된 모델이 없으면 '분석 준비 안 됨'으로 표시하고 통과시키지 않습니다.");
            Label("레고 제품번호 / Product number");
            productNumber = GUILayout.TextField(productNumber, fieldStyle);
            if (Button("등록된 제품 찾기 / Find registered guide"))
            {
                GuideSummary match = null;
                if (catalog?.items != null) foreach (var item in catalog.items) if (!string.IsNullOrWhiteSpace(productNumber) && item.product_number == productNumber.Trim()) { match = item; break; }
                if (match == null) message = "등록된 제품이 없습니다. 패키지 OCR은 후속 구현입니다.";
                else Run(OpenGuide(match.id));
            }
            if (catalog?.items != null) foreach (var item in catalog.items)
            {
                bool ready = item.step_count > 0;
                GUI.enabled = !busy && ready;
                if (Button(item.title + "\n" + item.content_status + " · " + item.step_count + " 단계")) Run(OpenGuide(item.id));
                GUI.enabled = !busy;
            }
            if (Button("3D 접기 동작 연결 확인 / 3D technical check")) OpenModel(ScreenPage.Home);
            if(Button("레고 21340 OMR 미리보기 · 작품 선정 전"))
            {
                if(viewer.OpenLegoPreview("candidate-21340")) {returnFromModel=ScreenPage.Home;SetPage(ScreenPage.Model);}
                else message="OMR 미리보기 자산을 불러오지 못했습니다.";
            }
            if (Button("AR 마커 연결 확인 / AR technical check")) Run(OpenAr());
            if (Button("실제 학습 모델로 사진 분석 / Research models")) Run(LoadResearch());
        }
        void DrawResearch()
        {
#if DEVELOPMENT_BUILD || UNITY_EDITOR
            if(manualTestInput) {
                Label("PUBLIC TEST / 공개 실사진·OMR 합성 입력 · 카메라 촬영 아님 · 정답은 모델에 전달하지 않음");
                if(Button("다음 공개 사진으로 재검사")) Run(ManualResearchTest());
            }
#endif
            Label("공개 데이터로 학습한 연구 모델을 선택합니다. 다른 작품의 정확성이나 조립 완료를 보증하지 않습니다.");
            if (Button("모델 목록 새로고침")) Run(LoadResearch());
            if (researchCatalog == null || !researchCatalog.enabled)
                Label("서버의 연구 분석 기능이 꺼져 있거나 연결되지 않았습니다.");
            if (researchCatalog?.items != null) foreach (var item in researchCatalog.items)
            {
                if (Button((researchModel?.id == item.id ? "✓ " : "") + item.title))
                {
                    researchModel = item; researchResult = null; researchDomainConfirmed = false; expectedResearchState = "";
                    if (researchPhoto != null) Destroy(researchPhoto); researchPhoto = null;
                }
            }
            if (researchModel != null)
            {
                Label("모델: " + researchModel.model_version + "\n대상: " + researchModel.domain + "\n자료: " + researchModel.data_version);
                if (researchModel.limitations != null) foreach (var limit in researchModel.limitations) GUILayout.Label("· " + limit, smallStyle);
                Label("자료 사용 조건: " + researchModel.license);
                if (Button(researchDomainConfirmed ? "✓ 이 연구 모델과 같은 대상을 촬영합니다" : "촬영 대상이 위 연구 대상과 같음을 확인")) researchDomainConfirmed = !researchDomainConfirmed;
                if (researchModel.expected_state_ids != null && researchModel.expected_state_ids.Length > 0)
                {
                    Label((string.IsNullOrEmpty(researchModel.context_label) ? "기대 단계" : researchModel.context_label) + " (필수, 아래 ID만 입력)");
                    expectedResearchState = GUILayout.TextField(expectedResearchState, fieldStyle);
                    GUILayout.Label(string.Join(", ", researchModel.expected_state_ids), smallStyle);
                }
                DrawCapture();
                GUI.enabled = !busy && capture.Ready && researchDomainConfirmed && ValidResearchState() && researchCatalog != null && researchCatalog.enabled;
                if (Button("촬영 → 실제 모델 분석 / Analyze photo")) Run(AnalyzeResearchPhoto());
                GUI.enabled = !busy;
            }
            if (researchResult != null)
            {
                Label("분석 상태: " + researchResult.decision + "\n예측: " + researchResult.predicted_label);
                Label(researchResult.reason);
                if(!researchStale && researchResult.preview_model_key=="candidate-21340")
                {
                    Label("오류 부품 대응 미확인 · 정상 OMR 참고 보기만 제공합니다.");
                    if(Button("정상 3D 참고 → 돌아와서 재촬영"))
                    {
                        if(viewer.OpenLegoPreview("candidate-21340")) {capture.StopCamera();returnFromModel=ScreenPage.Research;SetPage(ScreenPage.Model);}
                    }
                }
                if (researchStale) Label("새 요청이 실패했습니다. 아래 사진과 점수는 이전 요청 결과입니다.");
                if (researchPhoto != null) DrawImage(researchPhoto, 420, false, researchResult.regions);
                if (researchResult.scores != null) foreach (var score in researchResult.scores)
                    Label(score.label + ": " + score.score.ToString("0.000"));
                Label("출처: " + researchResult.source + " · " + researchResult.model_version + "\n점수의 의미와 한계는 위 모델 설명을 확인하세요. 다음 단계 승인에 사용하지 않습니다.");
            }
            BackHome();
        }
        void DrawGuide()
        {
            Label(guide?.title);
            if (session.completed || session.fixture_completed)
            {
                Label(session.completed ? "모든 단계를 실제 검사로 완료했습니다." : "기술 검증 흐름을 완료했습니다. 실제 AI 검증 완료가 아닙니다.");
                BackHome(); return;
            }
            var step = CurrentStep();
            if (step == null) { Label("가이드 단계가 없습니다."); BackHome(); return; }
            Label(step.title); Label(step.instruction);
            if (normalImage != null) { Label("이 단계의 정상 상태 / Normal reference"); DrawImage(normalImage, 320, false); }
            Label("실제 검증 " + (session.verified_step_ids?.Length ?? 0) + "개 / 테스트 검증 " + (session.fixture_verified_step_ids?.Length ?? 0) + "개");
            if (!string.IsNullOrEmpty(step.video_url) && Button("단계 영상 보기"))
            {
                var url = AbsoluteUrl(step.video_url);
                if (IsHttpUrl(url)) Application.OpenURL(url); else message = "지원하지 않는 영상 주소입니다.";
            }
            if (Button("정상 상태와 접기 동작 3D")) OpenModel(ScreenPage.Guide);
            if (Button("AR로 접기 동작 보기")) Run(OpenAr());
            DrawCapture();
            if (session.mode == "on_demand")
            {
                if (Button(requestStepEstimate ? "현재 단계 추정 요청 ✓" : "선택한 단계로 검사 ✓")) requestStepEstimate = !requestStepEstimate;
                Label("건너뛰기는 검증 완료가 아닙니다. 막힌 순간 검사하면 단계 후보를 확인할 수 있습니다.");
            }
            DrawScenario();
            GUI.enabled = !busy && capture.Ready;
            if (Button("촬영하고 검사 / Capture & inspect")) Run(TakeAndInspect(false));
            GUI.enabled = !busy;
            if (session.mode == "on_demand")
                foreach (var item in guide.steps)
                    if (item.id != session.current_step_id && Button("검사 없이 이동 / " + item.title)) Run(Skip(item.id));
            BackHome();
        }
        void DrawCapture()
        {
            Label("얼굴을 제외하고 작품만 촬영하세요. 사진은 연결한 검사 서버로 전송됩니다.");
            if (capture.Preview != null) DrawImage(capture.Preview, 360, false);
            Label(capture.Status);
            if (Button(capture.Ready ? "카메라 다시 시작 / Restart camera" : "카메라 켜기 / Start camera")) Run(capture.StartCamera());
        }
        void DrawScenario()
        {
            if (session?.analysis_mode != "fixture") return;
            Label("TEST 응답 선택 (사진의 실제 상태와 무관)");
            GUILayout.BeginHorizontal();
            if (Button((fixtureScenario == "correction" ? "✓ " : "") + "수정 필요")) fixtureScenario = "correction";
            if (Button((fixtureScenario == "pass" ? "✓ " : "") + "테스트 통과")) fixtureScenario = "pass";
            if (Button((fixtureScenario == "uncertain" ? "✓ " : "") + "판단 보류")) fixtureScenario = "uncertain";
            GUILayout.EndHorizontal();
        }
        void DrawResult()
        {
            if (inspection == null) { page = ScreenPage.Guide; return; }
            Label(StatusText(inspection.status));
            if (inspectionStale) Label("최근 검사 요청이 실패했습니다. 아래 사진과 결과는 이전 기록이며 다음 단계 승인에 사용할 수 없습니다. 재촬영해 주세요.");
            GUILayout.Label("출처: " + inspection.source + " | 모델: " + (inspection.model_version ?? "없음"), badgeStyle);
            Label(inspection.reason);
            if (photo != null) DrawImage(photo, 420, true);
            if (inspection.status == "needs_step_confirmation" && inspection.step_candidates != null)
            {
                Label("가능한 단계를 확인해 주세요. 선택만으로 통과하지 않습니다.");
                foreach (var candidate in inspection.step_candidates)
                    if (Button(candidate.step_id + " · 후보 점수 " + candidate.confidence.ToString("P0"))) Run(ConfirmStep(candidate.step_id));
            }
            if (inspection.issues != null) foreach (var issue in inspection.issues)
            {
                Label(issue.message); Label("수정 방법: " + issue.correction_text);
                if (issue.bbox == null) Label("오류 위치를 확정하지 못했습니다. 영역을 임의로 표시하지 않습니다.");
            }
            if (normalImage != null) { Label("정상 기준 / Normal reference"); DrawImage(normalImage, 320, false); }
            if (inspection.issues != null && inspection.issues.Length > 0)
            {
                if (Button("정상 상태 · 수정 동작 3D")) OpenModel(ScreenPage.Result);
                if (Button("AR 수정 동작")) Run(OpenAr());
            }
            if (!inspectionStale && inspection.can_advance && inspection.source == "model")
            { if (Button("검증 완료 · 다음 단계 / Next verified step")) Run(Advance(false)); }
            else if (!inspectionStale && inspection.source == "fixture" && inspection.status == "passed")
            { if (Button("TEST 전용 다음 단계 — 실제 승인 아님")) Run(Advance(true)); }
            DrawScenario();
            DrawCapture();
            GUI.enabled = !busy && capture.Ready && inspection.status != "needs_step_confirmation";
            if (Button("수정 후 재촬영 · 재검증 / Capture again")) Run(TakeAndInspect(true));
            GUI.enabled = !busy;
            if (Button("가이드로 돌아가기")) SetPage(ScreenPage.Guide);
            BackHome();
        }
        void DrawModel()
        {
            Label(viewer.Lego != null ? (viewer.LegoPreview ? "21340 OMR 미리보기 · 실제 오류 분석 아님" : "OMR 교정 · 노란색: 수정 대상") : "직접 만든 접기 동작 기술 예제 / 실제 작품 미선정");
            var rect = GUILayoutUtility.GetRect(640, 480, GUILayout.ExpandWidth(true));
            GUI.DrawTexture(rect, viewer.Texture, ScaleMode.ScaleToFit);
            GUILayout.BeginHorizontal();
            if (Button("↶ 회전")) viewer.Rotate(-25);
            if (Button("회전 ↷")) viewer.Rotate(25);
            if (Button("확대 +")) viewer.Zoom(-.05f);
            if (Button("축소 -")) viewer.Zoom(.05f);
            GUILayout.EndHorizontal();
            if(viewer.Lego != null)
            {
                if(!viewer.LegoPreview && Button("부품 수정 동작 다시 보기")) viewer.Lego.Replay();
                Label("LDraw OMR: Vincent Messenet / 부품별 저작권·라이선스 고지는 앱 자산에 포함");
                if(Button(viewer.LegoPreview ? "돌아가기" : "검사 결과로 돌아가 재촬영")) SetPage(returnFromModel);
                return;
            }
            if (Button(viewer.Model.ShowIncorrect ? "오류 방향 표시 중 → 정상 보기" : "정상 방향 표시 중 → 오류 예제 보기")) viewer.Model.ShowIncorrect = !viewer.Model.ShowIncorrect;
            Label("청록색: 고정 면 · 노란색: 움직이는 정상 면 · 빨간색: 반대 방향 예시");
            float newAngle = GUILayout.HorizontalSlider(viewer.Model.Angle, 0, 178, GUILayout.Height(40));
            if (Mathf.Abs(newAngle - viewer.Model.Angle) > .5f) viewer.Model.SetAngle(newAngle);
            if (Button("접기 동작 재생 / Replay fold")) viewer.Model.Replay();
            if (Button("돌아가기 / Back")) SetPage(returnFromModel);
        }
        void DrawAr(float height)
        {
            GUI.color = new Color(1, 1, 1, .94f); GUI.DrawTexture(new Rect(10, 18, 700, 260), Texture2D.whiteTexture); GUI.color = Color.white;
            GUILayout.BeginArea(new Rect(26, 28, 668, 235));
            Label("AR 접기 기술 예제 / 15 cm marker"); Label(ar != null ? ar.Status : "AR setup missing");
            GUILayout.EndArea();
            GUILayout.BeginArea(new Rect(22, height - 200, 676, 185));
            if(ar?.Lego!=null) {if(Button("부품 수정 동작 재생")) ar.Lego.Replay();}
            else if (ar?.Model != null && Button("정상 접기 동작 재생")) ar.Model.Replay();
            GUI.enabled = ar == null || !ar.Starting;
            if (Button("AR 종료 / Exit AR")) { ar?.Exit(); SetPage(returnFromAr); }
            GUI.enabled = true; GUILayout.EndArea();
        }
        void DrawImage(Texture2D texture, float maxHeight, bool drawIssues, Bounds2D[] researchRegions = null)
        {
            var area = GUILayoutUtility.GetRect(640, maxHeight, GUILayout.ExpandWidth(true));
            float ratio = Mathf.Min(area.width / texture.width, area.height / texture.height);
            var rect = new Rect(area.x + (area.width - texture.width * ratio) / 2, area.y, texture.width * ratio, texture.height * ratio);
            GUI.DrawTexture(rect, texture, ScaleMode.StretchToFill);
            if (researchRegions != null) foreach (var bounds in researchRegions) DrawBox(rect, bounds);
            if (!drawIssues || inspection?.issues == null) return;
            foreach (var issue in inspection.issues)
            {
                var b = issue.bbox; if (b == null) continue;
                DrawBox(rect, b);
            }
        }
        static void DrawBox(Rect rect, Bounds2D b)
        {
                if (b == null) return;
                float x = Mathf.Clamp01(b.x), y = Mathf.Clamp01(b.y);
                var box = new Rect(rect.x + x * rect.width, rect.y + y * rect.height, Mathf.Clamp(b.width, 0, 1 - x) * rect.width, Mathf.Clamp(b.height, 0, 1 - y) * rect.height);
                GUI.color = new Color(1, .15f, .15f);
                GUI.DrawTexture(new Rect(box.x, box.y, box.width, 4), Texture2D.whiteTexture);
                GUI.DrawTexture(new Rect(box.x, box.yMax - 4, box.width, 4), Texture2D.whiteTexture);
                GUI.DrawTexture(new Rect(box.x, box.y, 4, box.height), Texture2D.whiteTexture);
                GUI.DrawTexture(new Rect(box.xMax - 4, box.y, 4, box.height), Texture2D.whiteTexture);
                GUI.color = Color.white;
        }
        void BackHome() { if (Button("처음으로 / Home")) { capture.StopCamera(); ClearImages(); SetPage(ScreenPage.Home); session = null; inspection = null; } }
        void SetPage(ScreenPage next) { page = next; scroll = Vector2.zero; }
        void OpenModel(ScreenPage previous)
        {
            string modelKey = CurrentModelKey();
            if (previous != ScreenPage.Home && modelKey != "demo-fold")
            {
                var issue=inspection?.issues != null && inspection.issues.Length>0 ? inspection.issues[0] : null;
                if(previous!=ScreenPage.Result || issue==null || viewer==null || !viewer.OpenLego(modelKey,issue.animation_key,issue.part_ids))
                {message="검수된 OMR 3D 부품·교정 동작 자료가 아직 연결되지 않았습니다.";return;}
                capture.StopCamera();returnFromModel=previous;SetPage(ScreenPage.Model);return;
            }
            viewer.OpenFold();
            if (!viewer.Model.SetMotion(previous == ScreenPage.Home ? "fold" : CurrentMotionKey()))
            { message = "이 수정 동작의 3D 애니메이션이 아직 없습니다."; return; }
            capture.StopCamera(); returnFromModel = previous; SetPage(ScreenPage.Model);
        }
        GuideStep CurrentStep()
        {
            if (guide?.steps == null || session == null) return null;
            string stepId = page == ScreenPage.Result && !string.IsNullOrEmpty(inspection?.step_id) ? inspection.step_id : session.current_step_id;
            foreach (var step in guide.steps) if (step.id == stepId) return step;
            return null;
        }
        void Run(IEnumerator routine) { if (!busy) StartCoroutine(RunBusy(routine)); }
        IEnumerator RunBusy(IEnumerator routine)
        {
            busy = true;
            // Unity normally drives nested enumerators itself, so their exceptions do
            // not reach a try/finally surrounding `yield return routine`.
            var pending = new Stack<IEnumerator>(); pending.Push(routine);
            try
            {
                while (pending.Count > 0)
                {
                    object current = null; bool moved = false, failed = false;
                    try { moved = pending.Peek().MoveNext(); if (moved) current = pending.Peek().Current; }
                    catch (Exception) { failed = true; }
                    if (failed) { Fail("요청 처리 중 오류가 발생했습니다. 다시 시도해 주세요."); yield break; }
                    if (!moved) { (pending.Pop() as IDisposable)?.Dispose(); continue; }
                    if (current is IEnumerator nested) pending.Push(nested);
                    else yield return current;
                }
            }
            finally
            {
                busy = false;
                while (pending.Count > 0)
                {
                    try { (pending.Pop() as IDisposable)?.Dispose(); }
                    catch (Exception) { Fail("요청 정리 중 오류가 발생했습니다. 다시 시도해 주세요."); }
                }
            }
        }
        void Fail(string error) { message = error; }
        IEnumerator LoadCatalog()
        {
            yield return api.Json<GuideList>("GET", "/v1/guides", null, value => { catalog = value; message = "가이드 목록을 불러왔습니다."; PlayerPrefs.SetString("yaneodo.api_url", api.BaseUrl); }, Fail);
        }
        IEnumerator LoadResearch()
        {
            yield return api.Json<ResearchCatalog>("GET", "/v1/research/models", null, value =>
            {
                researchCatalog = value; researchModel = null; researchResult = null; researchDomainConfirmed = false; expectedResearchState = ""; researchStale = false;
                if (researchPhoto != null) Destroy(researchPhoto); researchPhoto = null;
                SetPage(ScreenPage.Research);
                message = value.enabled ? "실제 연구 모델 목록입니다. 모델별 지원 대상을 확인하세요." : "서버에서 ENABLE_RESEARCH_MODELS 설정과 모델 파일을 확인하세요.";
            }, Fail);
        }
        IEnumerator AnalyzeResearchPhoto()
        {
            if (researchModel == null || !researchDomainConfirmed || !ValidResearchState()) yield break;
            var captured = capture.Snapshot(); if (captured == null) { Fail("카메라를 켜 주세요."); yield break; }
            manualTestInput=false;
            yield return AnalyzeResearchTexture(captured);
        }
        IEnumerator AnalyzeResearchTexture(Texture2D captured)
        {
            var jpg = captured.EncodeToJPG(90); capture.StopCamera(); researchStale = true;
            ResearchResult result = null;
            yield return api.ResearchInspect(researchModel.id, researchModel.domain, expectedResearchState.Trim(), jpg, value => result = value, Fail);
            if (result == null) { Destroy(captured); yield break; }
            if (result.source != "model" || result.can_advance || result.evaluation_scope != "public_dataset_research_only"
                || result.model_id != researchModel.id || result.domain != researchModel.domain) { Destroy(captured); Fail("연구 응답의 출처/범위/모델이 맞지 않아 표시를 중단했습니다."); yield break; }
            if (researchPhoto != null) Destroy(researchPhoto); researchPhoto = captured;
            researchResult = result; researchStale = false;
            message = (manualTestInput ? "공개 시험 사진" : "촬영 사진") + "으로 실제 모델을 실행했습니다. 연구 결과이며 가이드 승인 기록에 포함되지 않습니다.";
        }
#if DEVELOPMENT_BUILD || UNITY_EDITOR
        IEnumerator ManualResearchTest()
        {
            ResearchCatalog models=null;
            yield return api.Json<ResearchCatalog>("GET","/v1/research/models",null,value=>models=value,Fail);
            if(models==null || !models.enabled) {Fail("개발 서버의 실험 모델을 활성화하세요.");yield break;}
            ResearchModel selected=null;foreach(var model in models.items)if(model.id=="lego-multiview-v29-experimental")selected=model;
            if(selected==null) {Fail("v29 실험 모델이 없습니다. 기본 모델로 대체하지 않습니다.");yield break;}
            int index=manualTestIndex%16;
            string filename; string state;
            if(index<4) {filename="real-"+index.ToString("D2")+".png";state=index<2?"Pig":"Elephant";}
            else {int generated=index-4;filename=(generated%2==0?"normal-":"missing-")+(generated/2).ToString("D2")+".png";state="OMR21340-manual-book2";}
            researchCatalog=models;researchModel=selected;expectedResearchState=state;researchDomainConfirmed=true;manualTestInput=true;
            string path=Application.streamingAssetsPath+"/EmulatorV29/"+filename;
            if(!path.Contains("://"))path="file://"+path;
            using(var request=UnityWebRequestTexture.GetTexture(path)) {
                yield return request.SendWebRequest();if(request.result!=UnityWebRequest.Result.Success){Fail("공개 시험 이미지 읽기 실패");yield break;}
                var texture=DownloadHandlerTexture.GetContent(request);SetPage(ScreenPage.Research);yield return AnalyzeResearchTexture(texture);
                if(!researchStale && researchResult!=null) {
                    manualTestIndex++;Debug.Log("YANEODO_EMULATOR_V29 "+filename+" "+JsonUtility.ToJson(researchResult));
                }
            }
        }
#endif
        bool ValidResearchState() => researchModel != null && (researchModel.expected_state_ids == null || researchModel.expected_state_ids.Length == 0 || Array.IndexOf(researchModel.expected_state_ids, expectedResearchState.Trim()) >= 0);
        IEnumerator OpenGuide(string id)
        {
            Guide loaded = null;
            yield return api.Json<Guide>("GET", "/v1/guides/" + UnityWebRequest.EscapeURL(id), null, value => loaded = value, Fail);
            if (loaded == null) yield break;
            yield return api.Json<Session>("POST", "/v1/sessions", new CreateSession { guide_id = id, mode = onDemand ? "on_demand" : "step_by_step", analysis_mode = fixture ? "fixture" : "real" }, value =>
            {
                guide = loaded; session = value; inspection = null; requestStepEstimate = onDemand;
                ClearImages(); SetPage(ScreenPage.Guide); message = "검사는 새 사진으로 요청합니다.";
            }, Fail);
            if (session != null && session.guide_id == id) yield return LoadNormalReference();
        }
        IEnumerator Skip(string stepId)
        {
            yield return api.Json<Session>("POST", "/v1/sessions/" + session.id + "/skip", new StepRequest { step_id = stepId }, value => { session = value; inspection = null; ClearImages(); message = "검사 없이 이동했습니다. 검증 완료로 기록되지 않습니다."; }, Fail);
            yield return LoadNormalReference();
        }
        IEnumerator TakeAndInspect(bool recheck)
        {
            var captured = capture.Snapshot();
            if (captured == null) { Fail("카메라를 먼저 켜 주세요."); yield break; }
            var jpg = captured.EncodeToJPG(90);
            string parentId = recheck ? inspection?.id : null;
            string stepId = requestStepEstimate && !recheck ? null : (recheck ? inspection?.step_id : session.current_step_id);
            inspectionStale = true;
            capture.StopCamera();
            Inspection result = null;
            yield return api.Inspect(session, stepId, parentId, fixtureScenario, jpg, value => result = value, Fail);
            if (result == null) { Destroy(captured); yield break; }
            if (result.session_id != session.id || (session.analysis_mode == "fixture" ? result.source != "fixture" : result.source == "fixture"))
            { Destroy(captured); Fail("세션 또는 실제/테스트 모드가 일치하지 않는 응답입니다."); yield break; }
            if (photo != null) Destroy(photo); photo = captured;
            inspection = result; inspectionStale = false; SetPage(ScreenPage.Result);
            message = result.source == "fixture" ? "이 결과는 명시적으로 선택한 테스트 응답입니다. AI 정확도 증거가 아닙니다." : "서버가 반환한 상태를 그대로 표시합니다.";
            yield return api.Json<Session>("GET", "/v1/sessions/" + session.id, null, value => session = value, Fail);
            yield return LoadNormalReference();
        }
        IEnumerator ConfirmStep(string stepId)
        {
            yield return api.Json<Inspection>("POST", "/v1/inspections/" + inspection.id + "/confirm-step", new StepRequest { step_id = stepId }, value => { inspection = value; message = "단계 확인을 기록했습니다. 수정 후 새 사진으로 재검증하세요."; }, Fail);
            yield return api.Json<Session>("GET", "/v1/sessions/" + session.id, null, value => session = value, Fail);
            yield return LoadNormalReference();
        }
        IEnumerator Advance(bool test)
        {
            yield return api.Json<Session>("POST", "/v1/sessions/" + session.id + (test ? "/fixture-advance" : "/advance"), new AdvanceRequest { inspection_id = inspection.id }, value =>
            {
                session = value; inspection = null; ClearImages();
                SetPage(ScreenPage.Guide); message = test ? "테스트 진행 기록입니다. 실제 승인 수는 변하지 않습니다." : "검증된 다음 단계로 이동했습니다.";
            }, Fail);
            yield return LoadNormalReference();
        }
        IEnumerator LoadNormalReference()
        {
            if (normalImage != null) { Destroy(normalImage); normalImage = null; }
            string url = null;
            if (inspection?.issues != null) foreach (var issue in inspection.issues) if (!string.IsNullOrEmpty(issue.normal_image_url)) { url = issue.normal_image_url; break; }
            if (string.IsNullOrEmpty(url)) url = CurrentStep()?.normal_image_url;
            if (string.IsNullOrEmpty(url)) yield break;
            string targetUrl = AbsoluteUrl(url);
            if (!IsHttpUrl(targetUrl)) { message += "\n정상 기준 이미지 주소가 올바르지 않습니다."; yield break; }
            using (var request = UnityWebRequestTexture.GetTexture(targetUrl))
            {
                if (!string.IsNullOrEmpty(api.Token) && SameOrigin(api.BaseUrl, targetUrl))
                { request.SetRequestHeader("X-API-Key", api.Token); request.redirectLimit = 0; }
                request.timeout = 10; yield return request.SendWebRequest();
                if (request.result == UnityWebRequest.Result.Success) normalImage = DownloadHandlerTexture.GetContent(request);
                else message += "\n정상 기준 이미지를 불러오지 못했습니다.";
            }
        }
        IEnumerator OpenAr()
        {
            if (ar == null) { Fail("AR 씬 설정이 없습니다. Prepare Project를 실행하세요."); yield break; }
            if(session!=null && CurrentModelKey()!="demo-fold")
            {
                var issue=page==ScreenPage.Result && inspection?.issues!=null && inspection.issues.Length>0 ? inspection.issues[0] : null;
                if(issue==null || !ar.ConfigureLego(issue.model_key,issue.animation_key,issue.part_ids))
                {Fail("검수된 OMR 부품·교정 동작 AR 자료가 없습니다.");yield break;}
                capture.StopCamera();returnFromAr=page;SetPage(ScreenPage.AR);yield return ar.Enter();yield break;
            }
            ar.ConfigureFold();
            ar.MotionKey = session == null ? "fold" : CurrentMotionKey();
            if (ar.MotionKey != "fold" && ar.MotionKey != "unfold" && ar.MotionKey != "fold-half") { Fail("이 수정 동작의 AR 애니메이션이 아직 없습니다."); yield break; }
            if (ar.Model != null) ar.Model.SetMotion(ar.MotionKey);
            capture.StopCamera(); returnFromAr = page; SetPage(ScreenPage.AR); yield return ar.Enter();
        }
        string CurrentModelKey()
        {
            if (page == ScreenPage.Result && inspection?.issues != null && inspection.issues.Length > 0)
                return inspection.issues[0].model_key;
            return CurrentStep()?.model_key;
        }
        string CurrentMotionKey()
        {
            if (page == ScreenPage.Result && inspection?.issues != null && inspection.issues.Length > 0)
                return inspection.issues[0].animation_key;
            return CurrentStep()?.animation_key ?? "fold";
        }
        string AbsoluteUrl(string value) => value.StartsWith("http://", StringComparison.OrdinalIgnoreCase) || value.StartsWith("https://", StringComparison.OrdinalIgnoreCase) ? value : api.BaseUrl.TrimEnd('/') + "/" + value.TrimStart('/');
        static bool IsHttpUrl(string value) => Uri.TryCreate(value, UriKind.Absolute, out var uri) && (uri.Scheme == Uri.UriSchemeHttp || uri.Scheme == Uri.UriSchemeHttps);
        static bool SameOrigin(string a, string b) => Uri.TryCreate(a, UriKind.Absolute, out var first) && Uri.TryCreate(b, UriKind.Absolute, out var second) && first.Scheme == second.Scheme && first.Host == second.Host && first.Port == second.Port;
        static string StatusText(string value)
        {
            switch (value)
            {
                case "unavailable": return "분석 준비 안 됨 / Analysis unavailable";
                case "needs_correction": return "수정이 필요해요 / Correction needed";
                case "passed": return "검사 결과: 통과 / Passed (출처를 확인하세요)";
                case "uncertain": return "판단 보류 · 다른 각도로 촬영해 주세요";
                case "needs_step_confirmation": return "현재 단계를 확인해 주세요";
                default: return "알 수 없는 응답: " + value;
            }
        }
        void ClearImages() { if (photo != null) Destroy(photo); if (normalImage != null) Destroy(normalImage); photo = null; normalImage = null; }
        void OnDestroy() { ClearImages(); if (researchPhoto != null) Destroy(researchPhoto); }
    }
}
