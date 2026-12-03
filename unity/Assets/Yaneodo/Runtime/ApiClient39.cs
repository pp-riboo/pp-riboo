using System;using System.Collections;using System.Collections.Generic;using UnityEngine.Networking;
namespace Yaneodo {public sealed partial class ApiClient {
 public IEnumerator Photo39<T>(string endpoint,byte[] jpg,string key,Action<T> done,Action<string> fail,string inputOrigin=null,string productNumber=null){
  if(!IsValidBaseUrl(BaseUrl)){fail("Invalid server");yield break;}var data=new List<IMultipartFormSection>{new MultipartFormFileSection("image",jpg,"photo.jpg","image/jpeg")};if(!string.IsNullOrEmpty(key))data.Add(new MultipartFormDataSection("model_key",key));
  if(!string.IsNullOrEmpty(inputOrigin))data.Add(new MultipartFormDataSection("input_origin",inputOrigin));
  if(!string.IsNullOrEmpty(productNumber))data.Add(new MultipartFormDataSection("product_number",productNumber));
  using(var request=UnityWebRequest.Post(BaseUrl.TrimEnd('/')+endpoint,data)){request.timeout=100;Authenticate(request);yield return request.SendWebRequest();Finish(request,done,fail);}
 }
}}
