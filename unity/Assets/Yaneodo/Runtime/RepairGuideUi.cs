using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        readonly Color goalInk=new Color(.02f,.43f,.34f);
        readonly Color goalTint=new Color(.86f,.96f,.92f);
        readonly Color warmTint=new Color(1f,.92f,.86f);
        int largeComparison;
        Texture2D portrait,goalDiagram,photoOutline;
        Bounds2D goalBox;
        int poseVariant;
        bool coachRunning;
        float coachTime;

        void ClearTeachingImages(){
            if(portrait!=null)Destroy(portrait);
            if(goalDiagram!=null)Destroy(goalDiagram);
            if(photoOutline!=null)Destroy(photoOutline);
            portrait=goalDiagram=photoOutline=null;
            largeComparison=0;
            goalBox=null;
        }
        void ShowTeachingImages(int target,int width,int height){
            if(partAnswer.outline!=null){
                photoOutline=new Texture2D(width,height,TextureFormat.RGBA32,false);
                photoOutline.LoadRawTextureData(partAnswer.outline);
                photoOutline.Apply(false,true);
                partAnswer.outline=null;
            }
            portrait=PartTexture(scene.PartPortrait(target));
            goalDiagram=PartTexture(scene.Destination(target,out var b));
            if(b!=null)goalBox=new Bounds2D{x=b[0],y=b[1],width=b[2],height=b[3]};
        }
        static string ChangeLabel(int variant){
            if(variant==1)return "부품이 빠진 것 같아요";
            if(variant<=5)return "한 칸 어긋난 것 같아요";
            if(variant==8)return "위아래가 바뀐 것 같아요";
            return "방향이 다른 것 같아요";
        }
        static string ChangeAction(int variant){
            if(variant<=1)return "빈자리에 끼우기";
            if(variant<=5)return "한 칸 옮기기";
            if(variant==6)return "90° 돌리기";
            if(variant==7)return "180° 돌리기";
            return "뒤집기";
        }

        void MarkArea(Rect area,Texture image,Bounds2D box,Color color){
            if(box==null||image==null)return;
            float scale=Mathf.Min(area.width/image.width,area.height/image.height);
            float w=image.width*scale,h=image.height*scale;
            var mark=new Rect(area.center.x+(box.x-.5f)*w-4,area.center.y+(box.y-.5f)*h-4,
                box.width*w+8,box.height*h+8);
            if(mark.width<25){mark.x-=(25-mark.width)/2;mark.width=25;}
            if(mark.height<25){mark.y-=(25-mark.height)/2;mark.height=25;}
            mark.xMin=Mathf.Max(mark.xMin,area.x+3);mark.yMin=Mathf.Max(mark.yMin,area.y+3);
            mark.xMax=Mathf.Min(mark.xMax,area.xMax-3);mark.yMax=Mathf.Min(mark.yMax,area.yMax-3);
            float len=Mathf.Min(17,mark.width*.4f,mark.height*.4f);
            for(int i=0;i<4;i++){
                float x=(i&1)==0?mark.x:mark.xMax,y=i<2?mark.y:mark.yMax;
                for(int border=1;border>=0;border--){
                    float b=border+1.6f;
                    var c=border>0?Color.white:color;
                    Card(new Rect(x-((i&1)==0?0:len)-b,y-b,len+2*b,b*2),c);
                    Card(new Rect(x-b,y-(i<2?0:len)-b,b*2,len+2*b),c);
                }
            }
        }
        // Both references use the full sensor aspect ratio, even when enlarged.
        void CompareViews(float top,float bottom,Texture after,Bounds2D left,Bounds2D right,
            string first,string second){
            int next=largeComparison;
            float high=bottom-top-40;
            for(int i=1;i<=2;i++){
                bool show=largeComparison==0||largeComparison==i;
                bool active=largeComparison==i;
                var color=i==1?(left==null?ink:coral):goalInk;
                if(show){
                    var area=new Rect(active?20:i==1?20:200,top,active?350:170,high);
                    var picture=i==1?selected39:after;
                    Picture(area,picture);
                    if(i==1&&left!=null&&page==Page.PartResult&&photoOutline!=null)
                        GUI.DrawTexture(area,photoOutline,ScaleMode.ScaleToFit);
                    else MarkArea(area,picture,i==1?left:right,color);
                    if(!busy&&GUI.Button(area,GUIContent.none,GUIStyle.none))next=active?0:i;
                }
                var label=new Rect(i==1?20:200,bottom-39,170,38);
                if(active)Card(label,i==1?warmTint:goalTint);
                Label(label.x,label.y,170,38,active?"나란히 보기":(i==1?first:second)+"  ＋",15,color,true,TextAnchor.MiddleCenter);
                if(!busy&&GUI.Button(label,GUIContent.none,GUIStyle.none))next=active?0:i;
            }
            largeComparison=next;
        }
        void StartCoach(){
            fixedPose=0;coachTime=-.85f;coachRunning=true;
            viewer.Lego.ManualPlayback=true;
            viewer.Lego.SetProgress(0);
        }
        void AdvanceCoach(){
            if(page!=Page.Placement||viewer.Lego==null||!coachRunning||busy)return;
            coachTime+=Mathf.Min(.08f,Time.unscaledDeltaTime)*guideSpeed;
            float t=Mathf.Clamp01(coachTime/4.5f);
            viewer.Lego.SetProgress(t);
            if(t>=1)coachRunning=false;
        }
        void FreezeCoach(float t){
            fixedPose=0;coachRunning=false;coachTime=t*4.5f;
            viewer.Lego.SetProgress(t);
        }
        void ToggleCoach(){
            if(coachRunning)coachRunning=false;
            else if(viewer.Lego.Progress>=.999f)StartCoach();
            else coachRunning=true;
        }

        // Keep the arrow anchored to the selected piece while the user orbits.
        void DirectionCue(Rect area,Vector3 start,Vector3 end,bool seated,bool arrowOnly=false){
            if(Event.current.type!=EventType.Repaint||end.z<=0||start.z<=0)return;
            float n=Mathf.Min(area.width,area.height);
            var a=area.center+new Vector2(start.x-.5f,.5f-start.y)*n;
            var b=area.center+new Vector2(end.x-.5f,.5f-end.y)*n;
            if(!area.Contains(b))return;
            var delta=b-a;
            float len=delta.magnitude;
            if(len>20&&!seated&&area.Contains(a)){
                var saved=GUI.matrix;
                GUI.matrix=saved*Matrix4x4.TRS(new Vector3(b.x,b.y,0),Quaternion.Euler(0,0,Mathf.Atan2(delta.y,delta.x)*Mathf.Rad2Deg),Vector3.one);
                for(int border=1;border>=0;border--){
                    float width=border==1?7:3;
                    Color c=border==1?Color.white:teal;
                    var m=GUI.matrix;
                    Card(new Rect(-len+6,-width*.5f,len-6,width),c);
                    for(int side=-1;side<=1;side+=2){
                        GUI.matrix=m*Matrix4x4.Rotate(Quaternion.Euler(0,0,side*36));
                        Card(new Rect(-13,-width*.5f,15,width),c);
                    }
                    GUI.matrix=m;
                }
                GUI.matrix=saved;
            }else if(!arrowOnly){
                Card(new Rect(b.x-9,b.y-9,18,18),Color.white);
                Card(new Rect(b.x-7,b.y-7,14,14),goalInk);
                Card(new Rect(b.x-3,b.y-3,6,6),Color.white);
            }
        }

        void MotionShortcuts(float y){
            var model=viewer.Lego;
            if(model==null)return;
            if(Btn(new Rect(20,y,106,43),"끼우기 전",Color.white,ink)){model.ManualPlayback=true;model.SetProgress(0);}
            if(Btn(new Rect(134,y,121,43),model.ManualPlayback?"동작 보기":"멈추기",pale,teal)){
                model.ManualPlayback=!model.ManualPlayback;
                if(!model.ManualPlayback)model.Replay();
            }
            if(Btn(new Rect(263,y,107,43),"끼운 모습",Color.white,ink)){model.ManualPlayback=true;model.SetProgress(1);}
        }
    }
}
