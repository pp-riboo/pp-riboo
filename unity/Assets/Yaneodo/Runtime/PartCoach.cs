using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        // Colour labels correspond to the palette in the packaged assembly meshes.
        static string BrickColour(Piece piece){
            var c=piece.color;
            int rgb=(Mathf.RoundToInt(c[0]*255)<<16)|(Mathf.RoundToInt(c[1]*255)<<8)|Mathf.RoundToInt(c[2]*255);
            switch(rgb){
                case 0x1B2A34:return "검정";
                case 0x969696:case 0x8A928D:case 0x898788:return "회색";
                case 0x646464:case 0x545955:case 0x635F52:case 0x767676:return "진회색";
                case 0xF4F4F4:case 0xFCFCFC:return "흰색";
                case 0xB40000:case 0xC91A09:return "빨강";
                case 0x19325A:return "남색";
                case 0xFAC80A:case 0xF5CD2F:return "노랑";
                case 0xD7BA8C:return "베이지";
                case 0x68C3E2:case 0x9DC3F7:return "하늘색";
                case 0xD67923:case 0xFCAC00:case 0xF08F1C:return "주황";
                case 0x469BC3:case 0x1E5AA8:return "파랑";
                case 0xA5CA18:case 0xC0FF00:return "연두";
                case 0x58AB41:case 0x00852B:case 0x237841:return "초록";
                case 0x5F3109:case 0x897D62:return "갈색";
                case 0xAA7F2E:return "황금색";
                case 0xFF9ECD:return "분홍";
                default:return "";
            }
        }
        static string BrickKind(string number){
            switch(number){
                case "3024":return "1×1 판";
                case "3023":return "1×2 판";
                case "3623":return "1×3 판";
                case "3710":return "1×4 판";
                case "3666":return "1×6 판";
                case "3460":return "1×8 판";
                case "3022":return "2×2 판";
                case "3021":return "2×3 판";
                case "3020":return "2×4 판";
                case "3795":return "2×6 판";
                case "3832":return "2×10 판";
                case "3005":return "1×1 블록";
                case "3004":return "1×2 블록";
                case "3010":return "1×4 블록";
                case "3003":return "2×2 블록";
                case "3002":return "2×3 블록";
                case "3001":return "2×4 블록";
                case "6141":return "원형 판";
                case "3070b":return "1×1 타일";
                case "3069b":return "1×2 타일";
                case "63864":return "1×3 타일";
                case "2431":return "1×4 타일";
                case "87079":return "2×4 타일";
                case "54200":case "3040b":return "경사 부품";
                case "93273":case "11477":case "50950":case "15068":return "곡면 부품";
                default:return "부품";
            }
        }
        string TargetName(int index){
            if(scene.Joined)return "조립체  ·  부품 "+scene.group.Length+"개";
            return BrickColour(scene.parts[scene.added[index]])+" "+BrickKind(scene.Number(index));
        }
        string TargetCode(int index){
            return scene.Joined?"이번 단계에서 연결할 묶음":"부품 번호  "+scene.Number(index);
        }
        string ErrorType(int v)=>v==1?"누락 의심":v<=5?"위치 오류 의심":v==8?"뒤집힘 의심":"방향 오류 의심";
        // Project the inverse of the detected stud offset into the reference image.
        string CorrectionVector(int variant){
            if(variant<2||variant>5)return ChangeAction(variant);
            float x=variant==2?-1:variant==3?1:0;
            float z=variant==4?-1:variant==5?1:0;
            var d=Quaternion.Inverse(Quaternion.Euler(scene.pitch,scene.yaw,0))*new Vector3(x,0,z);
            if(d.x*d.x+d.y*d.y<.08f)return "초록 자리로 한 칸";
            int pos=(Mathf.RoundToInt(Mathf.Atan2(d.y,d.x)*Mathf.Rad2Deg/45)+8)%8;
            return moveDirections[pos]+" 한 칸";
        }
        static readonly string[] moveDirections={"오른쪽으로","오른쪽 위로","위로","왼쪽 위로","왼쪽으로","왼쪽 아래로","아래로","오른쪽 아래로"};
        void PartSummary(float top,int target,int variant,bool inModel){
            Card(new Rect(20,top,350,96),Color.white);
            GUI.DrawTexture(new Rect(27,top+5,87,86),portrait,ScaleMode.ScaleToFit);
            Label(124,top+5,238,25,TargetCode(target),13,muted,false,TextAnchor.MiddleLeft);
            Label(123,top+28,238,30,TargetName(target),19,ink,true,TextAnchor.MiddleLeft);
            Label(123,top+59,240,31,inModel?ChangeAction(variant):CorrectionVector(variant),17,goalInk,true,TextAnchor.MiddleLeft);
        }
        void IssueCompare(float top,float bottom,int variant){
            int next=largeComparison;
            for(int i=1;i<=2;i++){
                bool current=i==1,active=largeComparison==i;
                float x=current?20:200;
                var color=current?coral:goalInk;
                var head=new Rect(x,top,170,41);
                Panel(head,current?warmTint:goalTint,12);
                string caption=current?(variant==1?"빈자리 확인":"현재 위치"):"올바른 위치";
                if(variant>=6)caption=current?"현재 방향":"올바른 방향";
                Label(x+4,top,139,41,active?"나란히 보기":caption,15,color,true,TextAnchor.MiddleCenter);
                if(!active)Icon("expand",new Rect(x+139,top+12,17,17),color);
                if(PressArea(head))next=active?0:i;
                if(largeComparison!=0&&!active)continue;
                Rect area=new Rect(active?20:x,top+46,active?350:170,bottom-top-46);
                var image=current?selected39:goalDiagram;
                var box=current?new Bounds2D{x=partAnswer.x,y=partAnswer.y,width=partAnswer.w,height=partAnswer.h}:goalBox;
                Card(area,Color.white);
                float fit=Mathf.Min(area.width/image.width,area.height/image.height);
                float scale=fit;
                if(active&&box!=null){
                    float focus=Mathf.Min(area.width/Mathf.Max(1,box.width*image.width),area.height/Mathf.Max(1,box.height*image.height));
                    scale=Mathf.Clamp(focus*.69f,fit,fit*5);
                }
                float w=scale*image.width,h=scale*image.height;
                float cx=box==null?.5f:box.x+box.width/2,cy=box==null?.5f:box.y+box.height/2;
                float dx=w<=area.width?(area.width-w)/2:Mathf.Clamp(area.width/2-w*cx,area.width-w,0);
                float dy=h<=area.height?(area.height-h)/2:Mathf.Clamp(area.height/2-h*cy,area.height-h,0);
                GUI.BeginGroup(area);
                Rect placement=new Rect(dx,dy,w,h);
                GUI.DrawTexture(placement,image);
                if(current&&photoOutline!=null)GUI.DrawTexture(placement,photoOutline);
                else MarkArea(placement,image,box,color);
                GUI.EndGroup();
                if(PressArea(area))next=active?0:i;
            }
            largeComparison=next;
        }
        void IssueResult(PartReading answer){
            int v=answer.variant;
            Label(20,68,225,36,ErrorType(v),22,ink,true,TextAnchor.MiddleLeft);
            Label(225,68,145,36,example39?"연습용 예시":"내 사진  ·  후보 1개",14,example39?teal:muted,true,TextAnchor.MiddleRight);
            PartSummary(113,answer.target,v,false);
            IssueCompare(221,height-221,v);
            string line1=v==1?"주황색 테두리 안이 비었는지 확인하세요.":"주황색 테두리 안의 부품을 먼저 빼세요.";
            if(scene.Joined)line1=v==1?"주황색 자리에 조립체가 있는지 확인하세요.":"표시된 조립체를 먼저 분리하세요.";
            string line2=v==1?"없다면 위 모양을 초록 자리에 끼우세요.":
                v<=5?"그림 기준으로 "+CorrectionVector(v)+" 옮기세요.":v==8?"위아래를 뒤집어 초록 자리에 끼우세요.":
                (v==6?"90°":"180°")+" 돌려서 초록색 방향과 맞추세요.";
            Label(20,height-214,350,32,line1,15,ink,false,TextAnchor.MiddleLeft);
            Label(20,height-182,350,32,line2,15,ink,true,TextAnchor.MiddleLeft);
            if(Btn(new Rect(20,height-140,170,46),example39?"다른 예시":"다시 촬영",Color.white,teal)){
                if(example39)Go(Page.PartSetup);else PartCamera();
                return;
            }
            if(Btn(new Rect(200,height-140,170,46),"완성 위치 보기",Color.white,goalInk)){
                OpenPlacement(answer.target,Page.PartResult);ShowPose(true);return;
            }
            Primary("3D로 고치는 순서 보기",()=>OpenPlacement(answer.target,Page.PartResult));
        }
        int fixedPose;
        void ShowPose(bool after){
            FreezeCoach(after?1:0);
            fixedPose=after?2:1;
            if(after||poseVariant==1)viewer.Lego.RevealLocation(!after);
        }
        void FixView(){
            var model=viewer.Lego;
            PartSummary(66,placementTarget,poseVariant,true);
            var area=new Rect(20,173,350,height-435);
            ModelPanel(area);
            ViewerGestures39(area);
            float t=model.Progress;
            DirectionCue(area,viewer.ProjectPart(model.MovingCenter),viewer.ProjectPart(model.GoalCenter),t>.86f||fixedPose!=0);
            bool missing=poseVariant==1;
            string badge=fixedPose==1?(missing?"빈자리":"잘못된 위치"):fixedPose==2?"맞는 위치":t>=.999f?"수정 후":missing?"부품 끼우기":"수정 동작";
            Panel(new Rect(27,180,90,30),Color.white,11);
            Label(27,180,90,30,badge,13,fixedPose==1?coral:goalInk,true,TextAnchor.MiddleCenter);
            float y=height-254;
            if(Btn(new Rect(20,y,109,43),partZoom?"전체 보기":"부품 확대",Color.white,ink)){
                partZoom=!partZoom;viewer.FocusPlacement(scene,partZoom);
            }
            if(Btn(new Rect(139,y,112,43),"기본 각도",Color.white,ink))viewer.FocusPlacement(scene,partZoom);
            if(Btn(new Rect(261,y,109,43),coachRunning?"멈추기":fixedPose!=0||t>=.999f?"다시 보기":"계속 보기",pale,teal)){
                if(fixedPose!=0)StartCoach();else ToggleCoach();
            }
            float pos=PlaybackBar(height-191,t);
            if(Mathf.Abs(pos-t)>.001f)FreezeCoach(pos);
            int step=fixedPose==1?0:fixedPose==2?2:t<.27f?0:t<.85f?1:2;
            for(int i=0;i<3;i++){
                string verb=i==0?"수정 전":i==2?"수정 후":missing?"맞추기":poseVariant<=5?"한 칸 이동":poseVariant==8?"뒤집기":poseVariant==6?"90° 회전":"180° 회전";
                bool on=i==step;
                if(Btn(new Rect(20+i*119,height-166,112,44),verb,on?(i==0?warmTint:i==2?goalTint:pale):Color.white,
                      on?(i==0?coral:i==2?goalInk:teal):muted)){
                    if(i==1)FreezeCoach(.5f);else ShowPose(i==2);
                }
            }
            string hint=step==0?(missing?"빈자리를 찾고 위 부품을 준비하세요.":"주황색으로 표시된 부분을 분리하세요."):
                step==1?(missing?"초록색 자리에 돌기를 맞추세요.":poseVariant<=5?"들어 올린 뒤 한 칸 옮기세요.":poseVariant==8?"위아래가 바뀌도록 뒤집으세요.":"모서리 방향을 그림과 맞추세요."):"맞춘 자리를 눌러 단단히 끼우세요.";
            Label(18,height-120,354,36,hint,16,ink,true,TextAnchor.MiddleCenter);
            if(example39)Primary("수정 후 예시로 재검사",()=>PartExample(0));
            else Primary("고쳤어요  ·  다시 검사",PartCamera);
        }
    }
}
