using System;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using UnityEngine;

namespace Yaneodo {
    internal static class BoxLayout31146 {
        [DllImport("riboo_box", EntryPoint="riboo_box_pose")]
        static extern int Suggest(byte[] jpeg,int length,byte[] model,int size);

        static byte[] model;
        static readonly System.Threading.SemaphoreSlim worker=new(1,1);

        // Called from the Unity thread. A navigation or new capture invalidates the caller's ticket.
        public static async Task<bool> Check(byte[] jpeg) {
            if(jpeg==null || jpeg.Length==0)return false;
            model??=Resources.Load<TextAsset>("Box31146Layout")?.bytes;
            if(model==null)return false;
            await worker.WaitAsync().ConfigureAwait(false);
            try {
                return await Task.Run(()=>Suggest(jpeg,jpeg.Length,model,model.Length)==1).ConfigureAwait(false);
            }
            catch(DllNotFoundException){return false;}
            catch(EntryPointNotFoundException){return false;}
            catch(BadImageFormatException){return false;}
            finally {worker.Release();}
        }
    }
}
