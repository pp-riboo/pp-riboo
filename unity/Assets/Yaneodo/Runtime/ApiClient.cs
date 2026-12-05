using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    public sealed partial class ApiClient
    {
        public string BaseUrl = "http://127.0.0.1:8000";
        public string Token = "";
        public static bool IsValidBaseUrl(string value)
        {
            return Uri.TryCreate(value, UriKind.Absolute, out var uri)
                && (uri.Scheme == Uri.UriSchemeHttps || (uri.Scheme == Uri.UriSchemeHttp && uri.IsLoopback))
                && string.IsNullOrEmpty(uri.UserInfo) && string.IsNullOrEmpty(uri.Query) && string.IsNullOrEmpty(uri.Fragment);
        }
        void Authenticate(UnityWebRequest request)
        {
            // A redirected API request must never forward the user's key to another origin.
            request.redirectLimit = 0;
            if (!string.IsNullOrEmpty(Token)) request.SetRequestHeader("X-API-Key", Token);
        }
        public IEnumerator Json<T>(string method, string path, object body, Action<T> done, Action<string> fail)
        {
            if (!IsValidBaseUrl(BaseUrl)) { fail("서버 주소는 계정·쿼리 없이 http(s) 주소로 입력해 주세요."); yield break; }
            using (var request = new UnityWebRequest(BaseUrl.TrimEnd('/') + path, method))
            {
                request.downloadHandler = new DownloadHandlerBuffer();
                request.timeout = 20;
                Authenticate(request);
                if (body != null)
                {
                    request.uploadHandler = new UploadHandlerRaw(Encoding.UTF8.GetBytes(JsonUtility.ToJson(body)));
                    request.SetRequestHeader("Content-Type", "application/json");
                }
                yield return request.SendWebRequest();
                Finish(request, done, fail);
            }
        }
        public IEnumerator Inspect(Session session, string stepId, string parentId, string scenario,
            byte[] jpg, Action<Inspection> done, Action<string> fail, string inputOrigin = "camera")
        {
            if (!IsValidBaseUrl(BaseUrl)) { fail("서버 주소가 올바르지 않습니다."); yield break; }
            var data = new List<IMultipartFormSection> { new MultipartFormDataSection("session_id", session.id) };
            data.Add(new MultipartFormDataSection("input_origin", inputOrigin));
            if (!string.IsNullOrEmpty(stepId)) data.Add(new MultipartFormDataSection("step_id", stepId));
            if (!string.IsNullOrEmpty(parentId)) data.Add(new MultipartFormDataSection("parent_inspection_id", parentId));
            if (session.analysis_mode == "fixture" && !string.IsNullOrEmpty(scenario)) data.Add(new MultipartFormDataSection("fixture_scenario", scenario));
            data.Add(new MultipartFormFileSection("image", jpg, "capture.jpg", "image/jpeg"));
            using (var request = UnityWebRequest.Post(BaseUrl.TrimEnd('/') + "/v1/inspections", data))
            {
                request.timeout = 20;
                Authenticate(request);
                yield return request.SendWebRequest();
                Finish(request, done, fail);
            }
        }
        public IEnumerator ResearchInspect(string modelId, string domain, string expectedState, byte[] jpg,
            Action<ResearchResult> done, Action<string> fail)
        {
            if (!IsValidBaseUrl(BaseUrl)) { fail("서버 주소가 올바르지 않습니다."); yield break; }
            var data = new List<IMultipartFormSection>
            {
                new MultipartFormDataSection("model_id", modelId),
                new MultipartFormDataSection("declared_domain", domain),
                new MultipartFormFileSection("image", jpg, "capture.jpg", "image/jpeg")
            };
            if (!string.IsNullOrEmpty(expectedState)) data.Add(new MultipartFormDataSection("expected_state_id", expectedState));
            using (var request = UnityWebRequest.Post(BaseUrl.TrimEnd('/') + "/v1/research/assembly-errors", data))
            {
                request.timeout = 60;
                Authenticate(request);
                yield return request.SendWebRequest();
                Finish(request, done, fail);
            }
        }
        public IEnumerator AlignPhoto(string modelKey,byte[] jpg,Action<PhotoJob38> done,Action<string> fail)
        {
            if(!IsValidBaseUrl(BaseUrl)){fail("서버 주소가 올바르지 않습니다.");yield break;}
            var data=new List<IMultipartFormSection>{new MultipartFormDataSection("model_key",modelKey),new MultipartFormFileSection("image",jpg,"capture.jpg","image/jpeg")};
            using(var request=UnityWebRequest.Post(BaseUrl.TrimEnd('/')+"/v1/photo-alignment",data)){
                request.timeout=25;Authenticate(request);yield return request.SendWebRequest();Finish(request,done,fail);
            }
        }
        static void Finish<T>(UnityWebRequest request, Action<T> done, Action<string> fail)
        {
            if (request.result != UnityWebRequest.Result.Success)
            { fail("HTTP " + request.responseCode + ": " + request.error + "\n" + request.downloadHandler.text); return; }
            T value;
            try { value = JsonUtility.FromJson<T>(request.downloadHandler.text); }
            catch (Exception e) { fail("Invalid response: " + e.Message); return; }
            if (value == null) { fail("서버가 비어 있는 응답을 반환했습니다. 다시 요청해 주세요."); return; }
            done(value);
        }
    }
}
