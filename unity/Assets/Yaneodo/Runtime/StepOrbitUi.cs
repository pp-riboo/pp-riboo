using System.Collections;
using System.Threading.Tasks;
using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        int orbitIndex,defaultYaw,defaultPitch;
        float studyYaw,studyPitch,studyZoom;
        bool orbitSpinning,orbitFromCamera,pickOrbitNumber;
        float spinAfter;
        void StartStepOrbit(int index){
            pickOrbitNumber=false;
            orbitFromCamera=false;
            partOrigin=Page.KitGrid;
            practiceMenu=false;
            partAnswer=null;
            orbitSpinning=true;
            Run(PrepareParts(ProductStepKey(index),-1,false,index));
        }
        void ShowStepOrbit(int index){
            bool first=page!=Page.StepOrbit;
            orbitIndex=index;
            if(first){
                studyYaw=scene.yaw;studyPitch=scene.pitch;studyZoom=1;
            }
            if(!orbitFromCamera){
                partTitle=activeProduct.product_number+" · "+StageLabel(index);
                if(IsTruck)gridOffset=index>=truckCount?truckCount:0;
                else gridOffset=index/63*63;
            }
            spinAfter=Time.unscaledTime+.8f;
            viewer.Place(scene,scene.focus,-1);
            viewer.SetStudyAngle(studyYaw,studyPitch,studyZoom);
            Go(Page.StepOrbit);
        }
        // Rotate only the working copy, keeping the source photo and the result overlay aligned.
        void RotatePartPhoto(){
            if(selected39==null)return;
            int w=selected39.width,h=selected39.height;
            var inputPixels=selected39.GetPixels32();
            var outputPixels=new Color32[inputPixels.Length];
            for(int y=0;y<h;y++)for(int x=0;x<w;x++)outputPixels[(w-1-x)*h+y]=inputPixels[y*w+x];
            var rotated=new Texture2D(h,w,TextureFormat.RGBA32,false);
            rotated.SetPixels32(outputPixels);
            rotated.Apply(false);
            Destroy(selected39);
            selected39=rotated;
            photoRevision39++;
        }
        void AdjustCameraAngle(){
            orbitFromCamera=true;orbitSpinning=false;
            ShowStepOrbit(-1);
        }
        void SpinStudyModel(){
            if(page!=Page.StepOrbit||busy||viewer.Lego==null||!orbitSpinning||Time.unscaledTime<spinAfter)return;
            studyYaw=Mathf.Repeat(studyYaw+Mathf.Min(.07f,Time.unscaledDeltaTime)*22,360);
            viewer.SetStudyAngle(studyYaw,studyPitch,studyZoom);
        }
        void StudyAngle(float yaw,float pitch,float zoom){
            orbitSpinning=false;
            studyYaw=Mathf.Repeat(yaw,360);
            studyPitch=Mathf.Clamp(pitch,-90,90);
            studyZoom=Mathf.Clamp(zoom,.75f,2.6f);
            viewer.SetStudyAngle(studyYaw,studyPitch,studyZoom);
        }
        void ExitOrbit(){
            if(!orbitFromCamera){Go(Page.KitGrid);return;}
            Go(Page.FindPhoto);
            if(!photoReady39)StartCoroutine(camera.StartCamera());
        }
        IEnumerator UseStudyAngle(){
            int a=Mathf.RoundToInt(studyYaw),b=Mathf.RoundToInt(studyPitch);
            var original=scene;
            var job=Task.Run(()=>original.AtAngle(a,b));
            while(!job.IsCompleted)yield return null;
            if(job.IsFaulted||job.IsCanceled){notice="각도를 적용하지 못했어요. 추천 각도로 돌아가 주세요.";yield break;}
            scene=job.Result;
            if(diagram!=null)Destroy(diagram);
            diagram=PartTexture(scene.Preview());
            Debug.Log("GUIDE_ANGLE "+scene.key+" "+a+" "+b);
            if(orbitFromCamera)ExitOrbit();else PartCamera();
        }
        void StepOrbitPage(){
            if(BackIcon(new Rect(12,12,44,44))){ExitOrbit();return;}
            Label(60,12,orbitFromCamera?242:155,44,orbitFromCamera?"촬영 각도 맞추기":"3D로 단계 찾기",18,ink,true,TextAnchor.MiddleLeft);
            if(!orbitFromCamera&&Btn(new Rect(211,12,100,44),"번호 선택",Color.white,teal)){
                pickOrbitNumber=true;Go(Page.KitGrid);return;
            }
            if(Btn(new Rect(309,12,65,44),"홈",bg,teal)){Go(Page.Home);return;}
            if(orbitFromCamera){
                Label(22,70,340,42,partTitle,18,ink,true,TextAnchor.MiddleLeft);
            }else{
                int index=orbitIndex;
                if(Btn(new Rect(20,70,74,46),"이전",Color.white,ink,index>0)){
                    Run(PrepareParts(ProductStepKey(index-1),-1,false,index-1));return;
                }
                Label(95,70,200,46,StageLabel(index),19,ink,true,TextAnchor.MiddleCenter);
                if(Btn(new Rect(296,70,74,46),"다음",Color.white,ink,index<activeProduct.count-1)){
                    Run(PrepareParts(ProductStepKey(index+1),-1,false,index+1));return;
                }
            }
            var area=new Rect(20,129,350,height-365);
            ModelPanel(area);
            if(orbitFromCamera&&photoReady39&&selected39!=null)
                Picture(new Rect(area.x+5,area.y+5,86,86),selected39);
            if(!busy){
                if(Event.current.type==EventType.MouseDown&&area.Contains(Event.current.mousePosition))orbitSpinning=false;
                OrbitSurface39(area,d=>StudyAngle(studyYaw+d.x*.65f,studyPitch-d.y*.55f,studyZoom),
                    ratio=>StudyAngle(studyYaw,studyPitch,studyZoom/ratio));
            }
            float y=height-224;
            if(Btn(new Rect(20,y,113,45),orbitSpinning?"회전 멈춤":"자동 회전",pale,teal))orbitSpinning=!orbitSpinning;
            if(Btn(new Rect(140,y,103,45),"위에서",Color.white,ink))StudyAngle(0,90,1);
            if(Btn(new Rect(250,y,120,45),"추천 각도",Color.white,ink))StudyAngle(defaultYaw,defaultPitch,1);
            Label(22,y+51,346,36,"손으로 돌리거나 두 손가락으로 확대해 보세요.",14,muted,false,TextAnchor.MiddleCenter);
            if(orbitFromCamera){
                Label(22,y+89,346,47,"실물과 같은 면이 보이도록 맞추세요.\n이 각도로 기준 그림을 다시 만들어요.",14,ink,false,TextAnchor.MiddleCenter);
                Primary("이 각도 적용",()=>Run(UseStudyAngle()));
            }else{
                Label(22,y+88,346,45,activeProduct.title+"   ·   "+activeProduct.product_number,15,ink,true,TextAnchor.MiddleCenter);
                if(Btn(new Rect(20,height-78,163,52),"설명서 열기",Color.white,teal)){
                    if(orbitIndex==0)FirstPage();else OpenProductStep(orbitIndex);
                    return;
                }
                if(Btn(new Rect(192,height-78,178,52),"이 구도로 검사"))Run(UseStudyAngle());
            }
        }

    }
}
