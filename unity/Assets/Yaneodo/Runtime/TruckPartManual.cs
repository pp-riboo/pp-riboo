using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    [Serializable]
    public sealed class TruckManualRef
    {
        public string component, booklet_id, manual_url, color_name;
        public int manual_step, pdf_page;
    }

    [Serializable]
    public sealed class TruckPartMatch
    {
        public string evidence, instance_id, design_id, part_name, color_name;
        public Bounds2D bbox;
        public TruckManualRef[] manual_refs;
    }

    [Serializable]
    public sealed class TruckPartSearch
    {
        public string status, product_number, source;
        public bool can_advance;
        public TruckPartMatch[] part_matches;
    }

    public sealed partial class GuideExperience
    {
        const string TruckPdf = "https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6497655.pdf";
        const string TruckPdfHash = "a2606bfae30236c3adfeb0fe20b1e4c287c90eb8d4f76c4ee4396c43ec4b4621";
        TruckPartMatch[] truckMatches;
        Page truckPartsBack, truckManualBack;
        Vector2 truckPartScroll;
        ArrivalStep truckManualStep;
        int truckPdfPage, manualGeneration;
        string manualMessage;
        Texture2D truckPageImage;
        UnityWebRequest manualDownload;

        void StartTruckParts()
        {
            truckMatches = null;
            OpenPhoto39("truck-parts", null, Page.Arrival);
        }

        IEnumerator SubmitTruckParts(int revision)
        {
            TruckPartSearch response = null;
            yield return api.Photo39<TruckPartSearch>("/v1/guide-parts/photo", selected39.EncodeToJPG(94),
                null, data => response = data, Fail, galleryPhoto39 ? "gallery" : "camera", "31146");
            if (revision != photoRevision39 || response == null) yield break;
            if (response.product_number != "31146" || response.can_advance || response.source != "model" ||
                (response.status != "candidates" && response.status != "uncertain"))
            {
                notice = "31146 설명서 결과를 불러오지 못했어요.";
                yield break;
            }
            ShowTruckParts(response.status == "candidates" ? response.part_matches : null, Page.Arrival);
        }

        [Serializable] class DesignFile { public string id, part_file; }
        [Serializable] class DesignFiles { public DesignFile[] parts; }
        readonly SortedDictionary<string,int> requiredDesigns = new SortedDictionary<string,int>();

        void OpenRequiredParts()
        {
            requiredDesigns.Clear();
            var model = Resources.Load<TextAsset>("Lego/" + Step.model_key);
            if (model == null) { notice = "부품 목록을 열지 못했어요."; return; }
            var designs = JsonUtility.FromJson<DesignFiles>(model.text);
            foreach (var part in designs.parts)
            {
                if (Array.IndexOf(Step.assembly_part_ids, part.id) < 0) continue;
                var design = Path.GetFileNameWithoutExtension(part.part_file);
                if (string.IsNullOrEmpty(design)) continue;
                requiredDesigns.TryGetValue(design, out int count);
                requiredDesigns[design] = count + 1;
            }
            Go(Page.RequiredParts);
            Debug.Log("GUIDE_REQUIRED_PARTS " + Step.model_key + " " + requiredDesigns.Count);
        }

        void RequiredPartsPage()
        {
            Header("이번 단계에 필요한 부품", Page.Guide, false);
            Label(20,86,350,42,Step.title,23,ink,true);
            Label(20,133,350,50,"부품 번호를 누르면 사진과 모양을 볼 수 있어요.",15,muted);
            int i = 0;
            foreach (var entry in requiredDesigns)
            {
                var cell = new Rect(20 + (i % 2) * 179, 197 + (i / 2) * 56, 169, 47);
                if (Btn(cell,entry.Key + " · " + entry.Value + "개 ↗",Color.white,teal)) PartLink(entry.Key);
                i++;
            }
            Primary("조립 설명으로", () => Go(Page.Guide));
        }

        ArrivalStep LinkedStep(TruckManualRef link)
        {
            if (link == null || arrivalIndex?.steps == null || link.booklet_id != "6497655" ||
                link.pdf_page < 1 || link.manual_url != TruckPdf + "#page=" + link.pdf_page) return null;
            return Array.Find(arrivalIndex.steps, row => row.component == link.component &&
                row.manual_step == link.manual_step && row.pdf_pages != null &&
                Array.IndexOf(row.pdf_pages, link.pdf_page) >= 0);
        }

        bool LinkedMatch(TruckPartMatch match, bool allowMissing)
        {
            return match != null && (match.evidence == "visible" || allowMissing && match.evidence == "missing") &&
                !string.IsNullOrEmpty(match.design_id) && match.manual_refs != null &&
                Array.Exists(match.manual_refs, link => LinkedStep(link) != null);
        }

        void ShowTruckParts(TruckPartMatch[] matches, Page back)
        {
            loosePartResult = null;
            truckMatches = matches == null ? Array.Empty<TruckPartMatch>() :
                Array.FindAll(matches, match => LinkedMatch(match, back == Page.PaperCheck));
            truckPartScroll = Vector2.zero;
            truckPartsBack = back;
            Go(Page.TruckParts);
            Debug.Log("TRUCK_PART_REFERENCES " + truckMatches.Length);
        }

        string ManualStepTitle(ArrivalStep row) => (row.component == "truck" ? "트럭 " : "헬리콥터 ") + row.manual_step + "단계";

        static string PartCheckHint(TruckPartMatch match)
        {
            if (match.design_id == "91988") return "91988은 돌기 2×14개예요. 2×12개인 2445와 비교해 주세요.";
            if (match.design_id == "2445") return "2445는 돌기 2×12개예요. 2×14개인 91988과 비교해 주세요.";
            return null;
        }

        void TruckPartsPage()
        {
            if (loosePartResult != null) { LoosePartPage(); return; }
            Header("부품과 설명서", truckPartsBack, false);
            bool found = truckMatches != null && truckMatches.Length > 0;
            Label(20, 82, 350, 44, found ? "부품을 쓰는 단계" : "부품을 특정하기 어려워요", 23, ink, true);
            if (found)
            {
                Label(20, 135, 350, 50, "설명서에서 비교할 단계를 선택해 주세요.", 15, muted);
                float total = 0;
                foreach (var match in truckMatches)
                    total += 96 + (PartCheckHint(match) != null ? 48 : 0) +
                        50 * Array.FindAll(match.manual_refs, link => LinkedStep(link) != null).Length;
                var window = new Rect(20, 192, 350, Mathf.Max(85, height - 345));
                truckPartScroll = GUI.BeginScrollView(window, truckPartScroll, new Rect(0, 0, 326, total));
                float y = 0;
                foreach (var match in truckMatches)
                {
                    Picture(new Rect(0, y, 108, 78), selected39, match.bbox);
                    bool missing = match.evidence == "missing";
                    Label(118, y, 206, 22, missing ? "누락 후보 · 예상 위치" : "부품 후보 · 사진 속 위치", 13, teal);
                    string name = string.IsNullOrEmpty(match.part_name) ? "부품" : match.part_name;
                    if (Btn(new Rect(116,y+25,210,45), name+" · "+match.design_id+" ↗",pale,teal, Time.unscaledTime>stepsDragUntil)) PartLink(match.design_id);
                    y += 88;
                    string hint = PartCheckHint(match);
                    if (hint != null)
                    {
                        Label(0, y, 326, 44, hint, 14, muted);
                        y += 48;
                    }
                    foreach (var link in match.manual_refs)
                    {
                        var row = LinkedStep(link);
                        if (row == null) continue;
                        string title = ManualStepTitle(row) + " · 설명서 " + link.pdf_page + "쪽";
                        if (Btn(new Rect(0, y, 326, 41), title, Color.white, ink, Time.unscaledTime > stepsDragUntil))
                            OpenTruckManual(row, link.pdf_page, Page.TruckParts);
                        y += 50;
                    }
                    y += 8;
                }
                GUI.EndScrollView();
            }
            else
            {
                Picture(new Rect(20, 145, 350, Mathf.Max(85, Mathf.Min(250, height - 370))), selected39);
                Label(22, Mathf.Max(85, Mathf.Min(250, height - 370)) + 160, 346, 70,
                    "부품의 돌기와 옆면이 보이게 다시 찍거나 설명서에서 단계를 골라 주세요.", 16, ink);
            }
            Secondary(height - 132, "단계 목록", () => Go(Page.ArrivalSteps));
            Primary(truckPartsBack == Page.PaperCheck ? "사진 확인 결과로" : "다른 사진으로 찾기", () => {
                if (truckPartsBack == Page.PaperCheck) Go(Page.PaperCheck);
                else StartTruckParts();
            });
        }

        void OpenTruckManual(ArrivalStep step, int pdfPage, Page back)
        {
            if (step?.pdf_pages == null || Array.IndexOf(step.pdf_pages, pdfPage) < 0) return;
            truckManualStep = step;
            truckManualBack = back;
            truckPdfPage = pdfPage;
            Go(Page.TruckManual);
            manualMessage = "설명서를 여는 중이에요…";
            StartCoroutine(LoadTruckManual(++manualGeneration, pdfPage));
        }

        void TruckManualPage()
        {
            Header("31146 공식 설명서", truckManualBack, false);
            Label(20, 80, 350, 40, ManualStepTitle(truckManualStep) + " · " + truckPdfPage + "쪽", 22, ink, true);
            var area = new Rect(12, 132, 366, Mathf.Max(100, height - 306));
            if (truckPageImage != null) Picture(area, truckPageImage);
            else Label(area.x, area.y, area.width, area.height, manualMessage, 16, muted, false, TextAnchor.MiddleCenter);
            Secondary(height - 132, "LEGO 원본 PDF 열기", () => Application.OpenURL(TruckPdf + "#page=" + truckPdfPage));
            Primary("돌아가기", () => Go(truckManualBack));
        }

        long checkedPdfTicks = -1;
        bool VerifiedTruckPdf(string path)
        {
            if (!File.Exists(path) || new FileInfo(path).Length != 16715280) return false;
            var ticks = File.GetLastWriteTimeUtc(path).Ticks;
            bool cached = path.EndsWith(".pdf", StringComparison.OrdinalIgnoreCase);
            if (cached && checkedPdfTicks == ticks) return true;
            using (var stream = File.OpenRead(path))
            using (var hash = SHA256.Create())
            {
                bool matches = BitConverter.ToString(hash.ComputeHash(stream)).Replace("-", "").ToLowerInvariant() == TruckPdfHash;
                if (cached && matches) checkedPdfTicks = ticks;
                return matches;
            }
        }

        void ReleaseTruckManual()
        {
            manualGeneration++;
            if (manualDownload != null) manualDownload.Abort();
            if (truckPageImage != null) Destroy(truckPageImage);
            truckPageImage = null;
        }

        IEnumerator LoadTruckManual(int generation, int number)
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            string cache = Path.Combine(Application.temporaryCachePath, "31146-6497655.pdf");
            string partial = cache + "." + generation + ".part";

            try
            {
                if(!VerifiedTruckPdf(cache)){
                    var book=Resources.Load<TextAsset>("Guided81/Manual");
                    if(book!=null){
                        try {
                            File.WriteAllBytes(partial,book.bytes);
                            if(VerifiedTruckPdf(partial))File.Copy(partial,cache,true);
                        } catch(IOException){} finally { Resources.UnloadAsset(book); }
                    }
                }
                if (!VerifiedTruckPdf(cache))
                {
                    using (var request = UnityWebRequest.Get(TruckPdf))
                    {
                        request.downloadHandler = new DownloadHandlerFile(partial) { removeFileOnAbort = true };
                        request.timeout = 25;
                        manualDownload = request;
                        yield return request.SendWebRequest();
                        if (manualDownload == request) manualDownload = null;
                        if (generation != manualGeneration) yield break;
                        if (request.result != UnityWebRequest.Result.Success || !VerifiedTruckPdf(partial))
                        {
                            manualMessage = "설명서를 가져오지 못했어요. 원본 PDF에서 " + number + "쪽을 열어 주세요.";
                            yield break;
                        }
                    }
                    if (File.Exists(cache)) File.Delete(cache);
                    File.Move(partial, cache);
                }
                if (generation != manualGeneration) yield break;
                AndroidJavaClass bridge = null;
                int ticket = 0;
                try {
                    bridge = new AndroidJavaClass("org.ppriboo.yaneodo.TruckManualBridge");
                    ticket = bridge.CallStatic<int>("start",cache,number);
                } catch (AndroidJavaException) { bridge?.Dispose(); bridge = null; }
                if (bridge != null) using (bridge) {
                    sbyte[] data = null;
                    float timeout=Time.realtimeSinceStartup+15f;
                    while (generation == manualGeneration && Time.realtimeSinceStartup<timeout) {
                        yield return null;
                        if (generation != manualGeneration) yield break;
                        try { data = bridge.CallStatic<sbyte[]>("poll",ticket); }
                        catch (AndroidJavaException) { break; }
                        if (data != null) break;
                    }
                    if (generation != manualGeneration) yield break;
                    if (data != null && data.Length > 0) {
                        var png = new byte[data.Length];
                        Buffer.BlockCopy(data,0,png,0,data.Length);
                        var rendered = new Texture2D(2,2,TextureFormat.RGB24,false);
                        if (rendered.LoadImage(png,true)) {
                            truckPageImage = rendered;
                            Debug.Log("TRUCK_MANUAL_RENDERED " + truckManualStep.id + " " + number);
                        } else Destroy(rendered);
                    }
                }
                if (truckPageImage == null) manualMessage = "페이지를 열지 못했어요. 원본 PDF에서 " + number + "쪽을 열어 주세요.";
            }
            finally
            {
                if (File.Exists(partial)) File.Delete(partial);

            }
#else
            manualMessage = "원본 PDF에서 " + number + "쪽을 열어 주세요.";
            yield break;
#endif
        }
    }
}
