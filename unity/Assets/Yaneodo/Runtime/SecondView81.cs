using System;
using System.Collections;
using System.Threading.Tasks;
using UnityEngine;
namespace Yaneodo
{
    public sealed partial class AssemblyScene
    {
        // Device-only guidance. This is projected visibility, not a neural defect label.
        public int Covered81(int target)=>reference.Count(added[target]);
        public AssemblyScene OtherView81(int wanted){
            if(added.Length==0)return this;
            int n=Math.Max(0,Math.Min(added.Length-1,wanted));
            int low=Covered81(n);
            for(int i=0;i<added.Length;i++)
                if(Covered81(i)<low){n=i;low=Covered81(i);}
            var copy=new AssemblyScene{key=key,parts=parts,added=added,group=group,pivot=pivot,focus=n};
            int best=-1,a=yaw,b=pitch;
            foreach(int tilt in new[]{36,66,-36,-66})foreach(int angle in new[]{-45,45,135,-135}){
                if(Math.Cos((angle-yaw)*Math.PI/180)>.90&&Math.Abs(pitch-tilt)<16)continue;
                copy.Frame(angle,tilt,88);var view=copy.Render(88);
                int score=0;
                for(int i=0;i<added.Length;i++){
                    int seen=view.Count(added[i]);
                    score+=Math.Min(45,seen)*(Covered81(i)<26?4:1);
                    if(i==n)score+=Math.Min(500,seen)*4;
                }
                if(score>best){best=score;a=angle;b=tilt;}
            }
            return copy.AtAngle(a,b);
        }
    }
    public sealed partial class GuideExperience
    {
        int checked81=-1;
        bool alternative81;
        IEnumerator OtherView81(){
            var current=scene;
            if(current==null)yield break;
            var job=Task.Run(()=>current.OtherView81(current.focus));
            while(!job.IsCompleted)yield return null;
            if(job.IsFaulted||job.IsCanceled||current!=scene)yield break;
            scene=job.Result;alternative81=true;
            defaultYaw=scene.yaw;defaultPitch=scene.pitch;
            Discard81(ref diagram);diagram=PartTexture(scene.Preview(0,true));
            PartCamera();
        }
        void Supplement81(){
            if(example39||partAnswer==null||linked81||scene==null)return;
            var a=partAnswer;
            if(checked81>=0){
                if(a.variant>0&&checked81!=a.target){
                    a.variant=0;a.state="hold";a.tip="이전과 다른 부위에 차이가 보여요. 두 부위를 직접 확인해 주세요.";
                }else if(a.variant==0){
                    if(checked81>=scene.added.Length||scene.Covered81(checked81)<26||a.state=="hold"){
                        a.state="hold";a.tip="고친 부위가 잘 보이지 않아요. 그림에서 강조한 자리를 확인해 주세요.";
                    }else{
                        a.tip="다시 찍은 사진에서 같은 경고가 보이지 않아요. 고친 부위는 직접 확인해 주세요.";
                        checked81=-1;
                    }
                }
            }
            if(a.variant==0&&a.visible<a.total&&a.state!="hold"){
                a.state="hold";
                a.tip=alternative81?"아직 확인하기 어려운 부품이 있어요. 3D에서 반대편도 확인해 주세요.":"한 장으로 모든 부품을 확인하기 어려워요. 다른 각도에서 가린 곳을 찍어 주세요.";
            }
        }
    }
}
