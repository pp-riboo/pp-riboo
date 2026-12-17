using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        [Serializable] class LibraryStep { public string id, instruction; }
        [Serializable] class LibraryBook { public string product; public LibraryStep[] steps; }
        [Serializable] class GuideLibrary { public int schema; public LibraryBook[] books; }

        const string DefaultLibrary = "https://raw.githubusercontent.com/pp-riboo/pp-riboo/android-guide-preview-v2/infra/guide-site";
        const string LibraryPref = "guide.library.base";
        string libraryInput, inspectionInput;
        string libraryStatus = "기본 설명서를 사용할 수 있어요.";
        int libraryGeneration;
        Dictionary<string,string> library = new Dictionary<string,string>();

        string LibraryText(string product, string step, string bundled)
        {
            return library.TryGetValue(product + "/" + step, out var instruction) ? instruction : bundled;
        }

        // Cap incoming bytes while receiving chunked responses, including on the development loopback.
        sealed class LibraryDownload : DownloadHandlerScript
        {
            readonly byte[] content = new byte[128 * 1024];
            int length;
            protected override bool ReceiveData(byte[] data, int count)
            {
                if (data == null || count < 0 || count > content.Length - length) return false;
                Buffer.BlockCopy(data, 0, content, length, count);
                length += count;
                return true;
            }
            public string ReadText() => Encoding.UTF8.GetString(content, 0, length);
        }

        Dictionary<string,string> ReadLibrary(string text)
        {
            var payload = JsonUtility.FromJson<GuideLibrary>(text);
            if (payload?.schema != 1 || payload.books?.Length != 3) return null;
            var expected = new HashSet<string>();
            foreach (var name in new[]{"Car33/guide","Guide30/guide"}) {
                var guide = JsonUtility.FromJson<LessonPack>(Resources.Load<TextAsset>(name).text);
                foreach (var step in guide.steps) expected.Add(guide.product_number + "/" + step.id);
            }
            foreach (var step in arrivalIndex.steps) expected.Add("31146/" + step.id);
            var result = new Dictionary<string,string>();
            var products = new HashSet<string>();
            foreach (var book in payload.books) {
                if (book?.steps == null || !products.Add(book.product)) return null;
                foreach (var step in book.steps) {
                    if (step == null || string.IsNullOrWhiteSpace(step.instruction) || step.instruction.Length > 380 ||
                        step.instruction.IndexOfAny(new[]{'<','>'}) >= 0) return null;
                    var id = book.product + "/" + step.id;
                    if (!expected.Remove(id)) return null;
                    result.Add(id, step.instruction);
                }
            }
            return expected.Count == 0 ? result : null;
        }

        void LoadLibrarySettings()
        {
            libraryInput = PlayerPrefs.GetString(LibraryPref, DefaultLibrary);
            inspectionInput = api.BaseUrl;
            if (!string.IsNullOrEmpty(libraryInput)) StartCoroutine(RefreshLibrary(libraryInput,false));
        }

        IEnumerator RefreshLibrary(string address, bool save)
        {
            int generation = ++libraryGeneration;
            address = address.Trim().TrimEnd('/');
            if (address.Length == 0) {
                library.Clear();
                PlayerPrefs.SetString(LibraryPref,"");PlayerPrefs.Save();
                libraryStatus = "앱에 담긴 설명서를 사용해요.";yield break;
            }
            if (!ApiClient.IsValidBaseUrl(address)) {
                libraryStatus = "HTTPS 주소를 확인해 주세요.";yield break;
            }
            libraryStatus = "설명서를 확인하고 있어요…";
            var download = new LibraryDownload();
            using (var request = new UnityWebRequest(address + "/v1/guide-library.json","GET",download,null)) {
                request.timeout=10;request.redirectLimit=0;
                yield return request.SendWebRequest();
                if (generation != libraryGeneration) yield break;
                Dictionary<string,string> incoming = null;
                if (request.result == UnityWebRequest.Result.Success) {
                    try { incoming = ReadLibrary(download.ReadText()); } catch (ArgumentException) { }
                }
                if (incoming == null) {libraryStatus = "갱신에 실패했어요. 기존 설명서를 계속 사용해요.";yield break;}
                library = incoming;
                if (save) {PlayerPrefs.SetString(LibraryPref,address);PlayerPrefs.Save();}
                libraryStatus = "레고 설명서 3종 · "+library.Count+"단계 연결됨";
                Debug.Log("GUIDE_LIBRARY_READY " + library.Count);
            }
        }
    }
}
