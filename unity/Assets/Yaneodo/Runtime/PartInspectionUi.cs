using System;
using System.Collections;
using System.Threading.Tasks;
using UnityEngine;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        const string PartPurpose="assembly-photo";
        AssemblyLibrary partLibrary;
        string libraryName;
        AssemblyScene scene;
        PartReading partAnswer;
        Texture2D diagram;
        Page partOrigin, placementOrigin;
        string partTitle;
        bool partZoom, practiceMenu;
        int placementTarget;

        void BeginParts(string key,string title,bool animate=false)
        {
            checked81=-1;alternative81=false;
            partOrigin=page;
            partTitle=title;
            practiceMenu=false;
            partAnswer=null;
            Run(PrepareParts(key,-1,animate));
        }

        IEnumerator PrepareParts(string key,int target,bool animate,int browseIndex=-1)
        {
            yield return null;
            bool kit=key.StartsWith("kit-",StringComparison.Ordinal);
            string bundle=kit?"Workshop/"+key.Split('-')[1]:"AssemblyParts";
            bool join=kit && Array.Exists(activeProduct.stages,x=>x.id==key&&x.joined);
            byte[] bytes=null;
            if(libraryName!=bundle){
                var asset=Resources.Load<TextAsset>(bundle);
                if(asset==null){notice="부품 자료를 불러오지 못했어요.";yield break;}
                bytes=asset.bytes;
                Resources.UnloadAsset(asset);
            }
            var library=partLibrary;
            var job=Task.Run(()=>{
                if(bytes!=null){
                    if(kit){
                        using(var file=new System.IO.MemoryStream(bytes))
                        using(var input=new System.IO.Compression.GZipStream(file,System.IO.Compression.CompressionMode.Decompress))
                        using(var buffer=new System.IO.MemoryStream()){
                            input.CopyTo(buffer);
                            bytes=buffer.ToArray();
                        }
                    }
                    library=new AssemblyLibrary(bytes);
                }
                var next=library.Read(key);
                if(join && next.added.Length>1)next.Join();
                next.Prepare(target);
                return next;
            });
            while(!job.IsCompleted)yield return null;
            if(job.IsFaulted||job.IsCanceled){notice="단계 자료를 열지 못했어요.";yield break;}
            libraryName=bundle;partLibrary=library;
            ClearTeachingImages();
            scene=job.Result;
            if(diagram!=null) Destroy(diagram);
            diagram=PartTexture(scene.Preview());
            Debug.Log("PART_READY "+key+" "+scene.focus+" "+scene.added.Length);
            defaultYaw=scene.yaw;defaultPitch=scene.pitch;
            if(browseIndex>=0)ShowStepOrbit(browseIndex);
            else if(animate)OpenPlacement(scene.focus,target<0?partOrigin:placementOrigin);
            else if(target<0)PartCamera();
            else Go(Page.PartSetup);
        }

        static Texture2D PartTexture(byte[] rgb)
        {
            var texture=new Texture2D(AssemblyScene.Size,AssemblyScene.Size,TextureFormat.RGB24,false);
            texture.LoadRawTextureData(rgb);
            texture.Apply(false);
            return texture;
        }

        bool PartPage(Page p) => (linked81 && Retain81(p))||p==Page.StepOrbit||p==Page.PartSetup||p==Page.PartResult||p==Page.Placement||
            (p==Page.FindPhoto && photoPurpose39==PartPurpose);

        void LeaveParts()
        {
            if(diagram!=null)Destroy(diagram);
            if(selected39!=null)Destroy(selected39);
            ClearTeachingImages();
            selected39=diagram=null;
            scene=null;
            partAnswer=null;
            photoReady39=example39=false;
            if(page==Page.Placement||page==Page.StepOrbit)viewer.ReleasePlacement();
        }

        void PartCamera()
        {
            if(linked81){Again81();return;}
            if(!example39 && partAnswer!=null && partAnswer.variant>0)checked81=partAnswer.target;
            partAnswer=null;
            OpenPhoto39(PartPurpose,scene.key,page==Page.PartSetup?Page.PartSetup:partOrigin);
        }

        void OpenPlacement(int target,Page back)
        {
            placementOrigin=back;
            placementTarget=target;
            poseVariant=back==Page.PartResult && partAnswer!=null && partAnswer.target==target?partAnswer.variant:0;
            viewer.Place(scene,target,poseVariant);
            var model=viewer.Lego;
            partZoom=poseVariant>0&&model.TargetBounds.size.magnitude<model.PresentationBounds.size.magnitude*.55f;
            if(partZoom)viewer.FocusPlacement(scene,true);
            StartCoach();
            Go(Page.Placement);
            Debug.Log("PART_3D "+scene.key+" "+scene.Number(target));
        }

        void PartExample(int variant)
        {
            if(selected39!=null)Destroy(selected39);
            selected39=PartTexture(scene.Preview(variant));
            example39=true;
            photoReady39=true;
            partAnswer=null;
            Run(InspectParts(photoRevision39));
        }

        IEnumerator InspectParts(int revision)
        {
            var currentScene=scene;
            if(currentScene==null||selected39==null)yield break;
            yield return null;
            Texture2D patch=example39?selected39:ReadPatch(selected39,Vector2.one,Vector2.zero,336);
            int width=patch.width,h=patch.height;
            byte[] rgb=patch.GetRawTextureData();
            if(patch!=selected39)Destroy(patch);
            var job=Task.Run(()=>currentScene.Inspect(rgb,width,h));
            while(!job.IsCompleted)yield return null;
            if(revision!=photoRevision39||currentScene!=scene)yield break;
            if(job.IsFaulted||job.IsCanceled){notice="사진을 읽을 수 없어요. 다른 사진을 선택해 주세요.";yield break;}
            partAnswer=job.Result;
            Supplement81();
            ClearTeachingImages();
            if(partAnswer.variant>0)ShowTeachingImages(partAnswer.target,width,h);
            Debug.Log("PART_CHECK "+scene.key+" "+partAnswer.state+" "+partAnswer.target+" example="+example39);
            Go(Page.PartResult);
        }

        string PartName(int target) => scene.Joined?"결합할 조립체  ·  "+scene.group.Length+"개":
            "부품 "+scene.Number(target)+"   ·   "+(target+1)+" / "+scene.added.Length;

        void PartPicker(float y,bool animate)
        {
            if(linked81&&animate){
                string label=local86?(modelSlot86!=null&&scene==modelSlot86?LensName86():PartName86(placementTarget)):
                    cloud96&&sites99!=null&&placementTarget==part96?
                    "부품 "+info81.parts[part96]+"   ·   확인할 위치 "+(selected99+1)+" / "+sites99.Count:
                    "기준 부품  "+scene.Number(placementTarget)+"   ·   "+(placementTarget+1)+" / "+scene.added.Length;
                Label(20,y,350,44,label,16,ink,true,TextAnchor.MiddleCenter);return;
            }
            int currentPart=animate?placementTarget:scene.focus;
            Label(66,y,258,44,PartName(currentPart),16,ink,true,TextAnchor.MiddleCenter);
            if(scene.added.Length<=1)return;
            int dir=Btn(new Rect(20,y,46,44),"<",Color.white,ink)?-1:Btn(new Rect(324,y,46,44),">",Color.white,ink)?1:0;
            if(dir!=0)Run(PrepareParts(scene.key,(currentPart+scene.added.Length+dir)%scene.added.Length,animate));
        }

        void PartSetupPage()
        {
            Header(partTitle,partOrigin,false);
            if(page!=Page.PartSetup)return;
            Label(20,80,350,40,practiceMenu?"검사 결과 미리 보기":"이 각도로 찍어 주세요",24,ink,true);
            Label(20,124,350,53,practiceMenu?"아래에서 예시를 고르세요. 가려진 부품이나 대칭인 모양은 판별이 어려울 수 있어요.":"손과 그림자를 피하고, 단색 바닥에서 그림 속 조립체 전체가 보이게 찍어 주세요.",15,muted);
            Picture(new Rect(20,184,350,height-454),diagram);
            PartPicker(height-260,false);
            if(practiceMenu){
                if(Btn(new Rect(20,height-200,79,45),"기준",Color.white,teal))PartExample(0);
                if(Btn(new Rect(107,height-200,79,45),"누락",warmTint,coral,scene.parts.Length>1))PartExample(1);
                if(Btn(new Rect(194,height-200,90,45),"한 칸 이동",Color.white,teal,scene.parts.Length>1))PartExample(2);
                if(Btn(new Rect(292,height-200,78,45),"회전",Color.white,teal))PartExample(6);
            }else Label(20,height-207,350,52,"새로 끼운 부품 중 보이는 부분을 확인해요. 사진은 이 기기에서만 처리해요.",14,muted);
            if(Btn(new Rect(20,height-135,170,44),"3D로 보기",Color.white,ink))OpenPlacement(scene.focus,Page.PartSetup);
            if(Btn(new Rect(200,height-135,170,44),practiceMenu?"연습 닫기":"예시로 연습",Color.white,ink))practiceMenu=!practiceMenu;
            Primary("사진 찍기 또는 선택",PartCamera);
        }

        void PartResultPage()
        {
            Header(partTitle,example39?Page.PartSetup:partOrigin,false);
            if(page!=Page.PartResult||partAnswer==null)return;
            var answer=partAnswer;
            bool issue=answer.variant!=0,held=answer.state=="hold";
            if(issue){IssueResult(answer);return;}
            string title=held?"사진을 다시 찍어 주세요":"보이는 부분은 비슷해요";
            Label(20,69,350,23,example39?"연습 결과  ·  합성 예시":"사진 검사  ·  기기에서 처리",14,teal,true);
            Label(20,95,350,41,title,22,ink,true);
            CompareViews(144,height-306,diagram,null,null,example39?"연습 사진":"내 사진","기준 모습");
            float row=height-299;
            Label(20,row+14,350,36,held?"촬영할 때 확인할 점":"비교한 부품  "+answer.visible+" / "+answer.total,19,ink,true);
            Label(20,row+57,350,91,answer.tip,16,muted);
            if(Btn(new Rect(20,height-138,170,46),partOrigin==Page.Home?"홈으로":partOrigin==Page.KitGrid?"단계 목록":"단계로 돌아가기",Color.white,ink)){Go(partOrigin);return;}
            if(Btn(new Rect(200,height-138,170,46),held?"3D 위치 보기":"다시 검사",Color.white,teal)){
                if(held)OpenPlacement(answer.target,Page.PartResult);else if(example39)Go(Page.PartSetup);else PartCamera();
                return;
            }
            if(held&&!alternative81&&!example39&&answer.visible<answer.total)Primary("다른 각도를 보고 다시 찍기",()=>Run(OtherView81()));
            else if(held)Primary("다시 촬영하거나 선택",PartCamera);
            else Primary("3D로 위치 확인",()=>OpenPlacement(answer.target,Page.PartResult));
        }

        void PlacementPage()
        {
            Header(partTitle,placementOrigin,false);
            if(page!=Page.Placement||viewer.Lego==null)return;
            var model=viewer.Lego;
            float t=model.Progress;
            if(poseVariant>0){FixView();return;}
            int step=t<.27f?0:t<.85f?1:2;
            PartPicker(71,true);
            Label(20,121,350,26,"초록색으로 표시한 부품의 위치를 확인하세요.",15,muted);
            if(Btn(new Rect(20,153,170,42),partZoom?"전체 보기":"부품 확대",Color.white,ink)){
                partZoom=!partZoom;viewer.FocusPlacement(scene,partZoom);
            }
            if(Btn(new Rect(200,153,170,42),"기본 각도",Color.white,ink))viewer.FocusPlacement(scene,partZoom);
            var area=new Rect(20,201,350,height-430);
            ModelPanel(area);
            ViewerGestures39(area);
            DirectionCue(area,viewer.ProjectPart(model.MovingCenter),viewer.ProjectPart(model.GoalCenter),t>.86f);
            if(Btn(new Rect(20,height-219,109,44),coachRunning?"일시 정지":t>=.999f?"다시 보기":"계속 재생",pale,teal))ToggleCoach();
            float newT=PlaybackBar(height-197,t,135);
            if(Mathf.Abs(newT-t)>.001f)FreezeCoach(newT);
            for(int i=0;i<3;i++){
                string verb=i==0?"부품 찾기":i==1?"맞추기":"끼우기";
                bool active=step==i;
                var r=new Rect(20+i*119,height-165,112,44);
                if(Btn(r,(i+1)+"  "+verb,active?(step==2?goalTint:pale):Color.white,active?(step==2?goalInk:teal):muted))
                    FreezeCoach(i*.5f);
            }
            string hint=step==0?"그림과 같은 부품을 찾으세요.":
                step==1?"표시한 자리에 부품을 맞추세요.":"표시한 자리에 빈틈없이 끼우세요.";
            Label(18,height-119,354,35,hint,16,ink,true,TextAnchor.MiddleCenter);
            if(local86){
                if(sheet86==Sheet86.Point){Primary("한 곳 검사로 돌아가기",()=>Go(Page.Link81));return;}
                if(sheet86==Sheet86.Part){Primary("부품으로 돌아가기",()=>Go(Page.Link81));return;}
                if(read86!=null&&!read86.Ready&&read86.report[5]!=4)Primary(example86?"수정 사진 검사":"고친 뒤 다시 찍기",Shoot86);
                else Primary(read86==null?"사진 검사로 돌아가기":"확인 결과로 돌아가기",()=>Go(Page.Link81));
            }else if(linked81&&cloud96){
                if(state96=="error")Primary(Repeat100?"같은 자리 재검사":"수정 후 다시 검사",Again96);
                else Primary("검사 결과로 돌아가기",()=>Go(Page.Link81));
            }else if(linked81&&result81!=null){
                if(result81.state=="REVIEW"||result81.state=="PERSISTS"||result81.state=="UNCERTAIN")
                    Primary(demo81?"수정 후 합성 사진 검사":"고친 부위 다시 찍기",Again81);
                else Primary("검사 결과로 돌아가기",()=>Go(Page.Link81));
            }else Primary("사진 검사하기",PartCamera);
        }
    }
}
