using System;
using System.Collections;
using System.IO;
using System.Reflection;
using UnityEditor;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo.Editor
{
    // Deterministic runtime-contract checks; does not claim camera/AR device validation.
    public static class AuditSmoke
    {
        const BindingFlags Members = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
        static void Check(bool value, string name) { if (!value) throw new InvalidOperationException(name); }
        static IEnumerator Broken() { yield return null; throw new InvalidOperationException("controlled failure"); }
        static IEnumerator Nested() { yield return Broken(); }
        static IEnumerator Waiting() { while (true) yield return null; }
        static FieldInfo Field(string name) => typeof(YaneodoApp).GetField(name, Members);
        static MethodInfo Method(string name) => typeof(YaneodoApp).GetMethod(name, Members);
        public static void Run()
        {
            Check(ApiClient.IsValidBaseUrl("http://127.0.0.1:8000"), "loopback URL");
            Check(ApiClient.IsValidBaseUrl("https://example.org/api"), "HTTPS base path");
            foreach (var invalid in new[] {"file:///capture", "http://name:secret@example.org", "https://example.org/?token=secret", "https://example.org/#key", ""})
                Check(!ApiClient.IsValidBaseUrl(invalid), "credentials/invalid URL rejected");
            var api = new ApiClient { Token = "test-only-key" };
            using (var request = new UnityWebRequest("http://127.0.0.1:8000", "GET"))
            {
                typeof(ApiClient).GetMethod("Authenticate", Members).Invoke(api, new object[] {request});
                Check(request.redirectLimit == 0 && request.GetRequestHeader("X-API-Key") == "test-only-key", "authenticated redirect policy");
            }
            var go = new GameObject("Audit inactive app"); go.SetActive(false);
            try
            {
                var app = go.AddComponent<YaneodoApp>();
                var runner = (IEnumerator)Method("RunBusy").Invoke(app, new object[] {Nested()});
                int iterations = 0; while (runner.MoveNext()) { Check(++iterations < 10, "nested runner terminates"); }
                Check(!(bool)Field("busy").GetValue(app), "nested failure releases UI");
                Check(((string)Field("message").GetValue(app)).Contains("다시"), "nested failure displays recovery");
                runner = (IEnumerator)Method("RunBusy").Invoke(app, new object[] {Waiting()}); runner.MoveNext();
                Check((bool)Field("busy").GetValue(app), "pending runner busy");
                ((IDisposable)runner).Dispose(); Check(!(bool)Field("busy").GetValue(app), "cancelled runner releases UI");
                Field("guide").SetValue(app, new Guide { steps = new[] { new GuideStep {id="a",model_key="demo-fold"}, new GuideStep {id="b",model_key="another-model"} } });
                Field("session").SetValue(app, new Session {current_step_id="a"});
                Field("inspection").SetValue(app, new Inspection {step_id="b",issues=new[] {new Issue {model_key="missing-asset",animation_key="fold"}}});
                var resultPage = Enum.Parse(Field("page").FieldType, "Result"); Field("page").SetValue(app, resultPage);
                Check(((GuideStep)Method("CurrentStep").Invoke(app,null)).id=="b", "inspection step overrides stale session");
                Check((string)Method("CurrentModelKey").Invoke(app,null)=="missing-asset", "correction asset respected");
                Method("OpenModel").Invoke(app,new[] {resultPage});
                Check(((string)Field("message").GetValue(app)).Contains("3D"), "unsupported correction does not show demo model");
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
            BuildTools.ValidateProject();
            string folder = Path.GetFullPath("Builds"); Directory.CreateDirectory(folder);
            File.WriteAllText(Path.Combine(folder,"audit-contract-smoke.json"), "{\"passed\":true,\"checks\":[\"base_url_validation\",\"authenticated_redirect_block\",\"nested_exception_recovery\",\"cancelled_request_recovery\",\"inspection_step_context\",\"correction_asset_identity\",\"AR_project_configuration\"],\"physical_device_test\":false,\"network_requests_sent\":false}");
            Debug.Log("YANEODO_AUDIT_CONTRACT_SMOKE_OK");
        }
    }
}
