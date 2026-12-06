using System;
using System.Collections;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Networking;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        [DllImport("riboo_parts")] static extern int loose_parts_version();
        [DllImport("riboo_parts")] static extern int loose_parts(byte[] model, int modelSize,
            byte[] jpeg, int size, [Out] float[] scores);
        static bool partSessionReady;

        static bool DevicePartsAvailable()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            try { return loose_parts_version()==1; }
            catch (DllNotFoundException) { }
            catch (EntryPointNotFoundException) { }
#endif
            return false;
        }

        IEnumerator ReadDevicePart(byte[] jpeg, string[] designs, Action<LooseResult> done)
        {
            if (designs==null || designs.Length!=87) yield break;
            byte[] model=null;
            if (!partSessionReady)
            {
                using (var request=UnityWebRequest.Get(Application.streamingAssetsPath+"/parts31146.onnx"))
                {
                    yield return request.SendWebRequest();
                    if (request.result!=UnityWebRequest.Result.Success) yield break;
                    model=request.downloadHandler.data;
                }
            }
            var scores=new float[designs.Length];
            var job=Task.Run(()=>loose_parts(model,model?.Length??0,jpeg,jpeg.Length,scores));
            while(!job.IsCompleted) yield return null;
            if (job.IsFaulted || job.IsCanceled || job.Result<0) yield break;
            bool found=job.Result==1;
            if(found) partSessionReady=true;
            var order=found?Enumerable.Range(0,designs.Length).OrderByDescending(i=>scores[i])
                .Take(6).Select(i=>designs[i]).ToArray():Array.Empty<string>();
            done(new LooseResult { source="model", scope="isolated_part", product_number="31146",
                model_version="31146-loose-device-1",status=found?"candidates":"uncertain",
                candidate_ids=order.Take(3).ToArray(),next_ids=order.Skip(3).ToArray(),
                alternative_ids=Array.Empty<string>(),auto_show=false,can_advance=false });
            Debug.Log("LOOSE31146_ON_DEVICE "+(found?"candidates "+string.Join(",",order):"uncertain"));
        }
    }
}
