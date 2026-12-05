using System.Runtime.InteropServices;
using UnityEngine;

namespace Yaneodo {
    internal static class ReviewedPhotoDevice {
        internal static bool Available => Application.platform == RuntimePlatform.Android &&
            Application.identifier == "org.ppriboo.yaneodo.rehearsal";

        [DllImport("riboo_site", EntryPoint="reviewed_site")]
        static extern int Inspect(byte[] jpeg, int length, int step, [Out] float[] box);

        internal static Assist39 Check(byte[] jpeg,int step) {
            var box=new float[4];
            int state=Inspect(jpeg,jpeg.Length,step,box);
            return OfflineTruck61.SiteResult(step,state,new Bounds2D{x=box[0],y=box[1],width=box[2],height=box[3]},true);
        }
    }
}
