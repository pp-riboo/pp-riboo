using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        const string ShapePurpose="step-outline";
        Dictionary<string,StepProfile> stepProfiles;
        StepProfile checking;
        ShapeReading reading;
        Texture2D comparisonImage;
        bool ownComparison;
        string checkTitle, checkInstruction;
        Page checkReturn;

        void StartStepCheck(string key, string title, string instruction, Texture2D image)
        {
            if (stepProfiles==null) {
                var asset=Resources.Load<TextAsset>("StepProfiles");
                if (asset==null) { notice="사진 검사 자료를 열지 못했어요.";return; }
                var data=JsonUtility.FromJson<StepProfiles>(asset.text);
                stepProfiles=new Dictionary<string,StepProfile>();
                foreach (var profile in data.items) stepProfiles.Add(profile.key,profile);
                var folds=Resources.Load<TextAsset>("Workshop/profiles");
                foreach(var profile in JsonUtility.FromJson<StepProfiles>(folds.text).items)
                    stepProfiles.Add(profile.key,profile);
                Resources.UnloadAsset(folds);
            }
            if (!stepProfiles.TryGetValue(key,out checking)) {
                notice="이 단계의 사진 검사 자료를 확인해 주세요.";return;
            }
            checkReturn=page;
            checkTitle=title;
            checkInstruction=instruction;
            comparisonImage=image;
            ownComparison=false;
            if (checking.crop!=null && image!=null) {
                var crop=checking.crop;
                float width=crop[2]-crop[0], height=crop[3]-crop[1];
                comparisonImage=ReadPatch(image,new Vector2(width,height),new Vector2(crop[0],1-crop[3]),448);
                ownComparison=true;
            }
            RetakeStep();
        }

        void RetakeStep()
        {
            reading=null;
            OpenPhoto39(ShapePurpose,checking.key,checkReturn);
        }

        void ReleaseStepCheck()
        {
            if (ownComparison && comparisonImage!=null) Destroy(comparisonImage);
            comparisonImage=null;
            ownComparison=false;
            if (selected39!=null) Destroy(selected39);
            selected39=null;
            photoReady39=false;
            reading=null;
            checking=null;
        }

        // Read only a small texture, including when the original is a non-readable PDF page.
        static Texture2D ReadPatch(Texture image,Vector2 scale,Vector2 offset,int limit)
        {
            float width=image.width*scale.x, height=image.height*scale.y;
            float ratio=Mathf.Min(1,limit/Mathf.Max(width,height));
            int w=Mathf.Max(1,Mathf.RoundToInt(width*ratio));
            int h=Mathf.Max(1,Mathf.RoundToInt(height*ratio));
            var previous=RenderTexture.active;
            var buffer=RenderTexture.GetTemporary(w,h,0,RenderTextureFormat.ARGB32);
            try {
                Graphics.Blit(image,buffer,scale,offset);
                RenderTexture.active=buffer;
                var patch=new Texture2D(w,h,TextureFormat.RGB24,false);
                patch.ReadPixels(new Rect(0,0,w,h),0,0,false);
                patch.Apply(false);
                return patch;
            } finally {
                RenderTexture.active=previous;
                RenderTexture.ReleaseTemporary(buffer);
            }
        }

        IEnumerator InspectStep(int revision)
        {
            var profile=checking;
            if (profile==null || profile.key!=assistKey39 || selected39==null) yield break;
            yield return null;
            var patch=ReadPatch(selected39,Vector2.one,Vector2.zero,240);
            int w=patch.width,h=patch.height;
            byte[] rgb=patch.GetRawTextureData();
            Destroy(patch);
            var job=System.Threading.Tasks.Task.Run(()=>StepPhotoCheck.Inspect(profile,rgb,w,h));
            while (!job.IsCompleted) yield return null;
            if (revision!=photoRevision39 || page!=Page.FindPhoto || profile!=checking) yield break;
            if (job.IsFaulted || job.IsCanceled) { notice="사진을 읽지 못했어요. 다른 사진을 선택해 주세요."; yield break; }
            reading=job.Result;
            largeComparison=0;
            referenceCorner=checking.paper?PaperCorner(comparisonImage,reading.quadrant):null;
            Debug.Log("STEP_PHOTO "+profile.key+" "+reading.state);
            Go(Page.StepResult);
        }

        Bounds2D PaperCorner(Texture source,int quadrant)
        {
            if(source==null||quadrant<0)return null;
            var patch=ReadPatch(source,Vector2.one,Vector2.zero,160);
            var colors=patch.GetPixels32();
            int w=patch.width,h=patch.height;
            Destroy(patch);
            var bgColor=colors[0];
            int left=w,right=0,low=h,high=0;
            for(int i=0;i<colors.Length;i++){
                var c=colors[i];
                if(Math.Abs(c.r-bgColor.r)+Math.Abs(c.g-bgColor.g)+Math.Abs(c.b-bgColor.b)<60)continue;
                left=Math.Min(left,i%w);right=Math.Max(right,i%w);
                low=Math.Min(low,i/w);high=Math.Max(high,i/w);
            }
            if(right<=left||high<=low)return null;
            float width=(right-left+1)*.5f/w,height=(high-low+1)*.5f/h;
            return new Bounds2D{x=(float)left/w+quadrant%2*width,y=1-(float)(high+1)/h+quadrant/2*height,width=width,height=height};
        }
        Bounds2D referenceCorner;
        void PaperResult(){
            bool review=reading.state=="review",held=reading.state=="hold";
            var box=review?new Bounds2D{x=reading.x,y=reading.y,width=reading.width,height=reading.height}:null;
            Label(20,74,350,42,reading.title,22,ink,true);
            CompareViews(123,height-320,comparisonImage,box,referenceCorner,"내 사진","접힌 모습");
            float top=height-309;
            Card(new Rect(20,top,350,114),Color.white);
            Label(34,top+10,324,30,held?"촬영 방법":paper39.steps[paperStep39].title,17,teal,true);
            Label(34,top+41,324,69,held?reading.tip:checkInstruction,16,ink,false,TextAnchor.MiddleLeft);
            Label(21,height-190,348,47,held?"사진에서 윤곽이 잘 보이면 다시 검사할 수 있어요.":
                review?"표시된 모서리를 맞춰 보세요. 안쪽에 접힌 부분은 직접 확인하세요.":
                "바깥 모양을 비교했어요. 접힌 선과 앞뒷면도 직접 확인하세요.",14,muted);
            if(Btn(new Rect(20,height-137,170,45),"단계로 돌아가기",Color.white,ink)){Go(checkReturn);return;}
            if(Btn(new Rect(200,height-137,170,45),held?"접는 법 보기":"다시 찍기",Color.white,teal)){
                if(held)ReplayCheckedFold();else RetakeStep();
                return;
            }
            if(held)Primary("다시 촬영하거나 선택",RetakeStep);
            else Primary(review?"3D로 다시 접어 보기":"3D로 접힌 모습 보기",()=>{
                if(review){ReplayCheckedFold();return;}
                Go(Page.PaperGuide);viewer.ResetView();viewer.Paper.Pause();viewer.Paper.SetProgress(1);
            });
        }
        void ReplayCheckedFold(){
            foldPicker=foldFocus=false;
            Go(Page.PaperGuide);
            viewer.ResetView();
            viewer.Paper.Replay();
        }

        void StepResult()
        {
            if (reading==null || checking==null) { Go(checkReturn);return; }
            var result=reading;
            Header(checkTitle,checkReturn,false);
            if (page!=Page.StepResult) return;
            if(checking.paper&&checkReturn==Page.PaperGuide){PaperResult();return;}
            bool held=result.state=="hold";
            Label(20,79,350,44,result.title,22,ink,true);
            float h=height-459;
            var box=result.state=="review"?new Bounds2D{x=result.x,y=result.y,width=result.width,height=result.height}:null;
            if (comparisonImage!=null) {
                Picture(new Rect(20,134,170,h),selected39,box);
                Picture(new Rect(200,134,170,h),comparisonImage);
                Label(20,138+h,170,27,"내 사진",14,ink,true,TextAnchor.MiddleCenter);
                Label(200,138+h,170,27,"단계 그림",14,teal,true,TextAnchor.MiddleCenter);
            } else {
                Picture(new Rect(20,134,350,h),selected39,box);
                Label(20,138+h,350,27,"내 사진",14,ink,true,TextAnchor.MiddleCenter);
            }
            Label(20,height-283,350,76,result.tip,16,ink);
            Label(20,height-204,350,64,checking.paper?"종이 색상과 내부 접힘은 비교하지 않아요. 자동으로 완료 처리되지 않아요.":
                "윤곽과 주요 색상만 비교해요. 개별 부품의 누락·위치는 확정할 수 없어요.",14,muted);
            if (held || result.state=="review") {
                Secondary(height-132,"단계 설명으로 돌아가기",()=>Go(checkReturn));
                Primary(held?"다시 찍기":"다른 사진으로 재검사",RetakeStep);
            } else {
                Secondary(height-132,"다른 사진으로 검사",RetakeStep);
                Primary("단계 설명으로 돌아가기",()=>Go(checkReturn));
            }
        }
    }
}
