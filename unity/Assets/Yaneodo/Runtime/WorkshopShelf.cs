using UnityEngine;

namespace Yaneodo {
    public sealed partial class GuideExperience {
        readonly GuideIcons icons=new GuideIcons();
        readonly Color pink=new Color(.91f,.19f,.36f);
        readonly Color border=new Color(.88f,.90f,.94f);
        enum Shelf {All,Active,Liked,Finished}
        Shelf shelf, previousShelf;
        readonly string[] shelfLabels={"전체","진행 중","찜","완성"};
        bool CanResume(CatalogEntry39 e)=>!Finished(e)&&(SavedIndex(e)>=0||HasSession(e));
        bool MatchesShelf(CatalogEntry39 item){
            switch(shelf){
                case Shelf.Active: return CanResume(item);
                case Shelf.Liked: return Liked(item);
                case Shelf.Finished: return Finished(item);
                default: return true;
            }
        }
        bool Liked(CatalogEntry39 item)=>PlayerPrefs.GetInt("workshop.like."+item.id)==1;
        void SelectShelf(Shelf value){
            shelf=value;catalogScroll39=Vector2.zero;scrollSpeed=0;
            GUI.FocusControl(null);
        }
        void Icon(string name,Rect area,Color tint){
            if(Event.current.type==EventType.Repaint)
                GUI.DrawTexture(area,icons.Get(name),ScaleMode.ScaleToFit,true,0,tint,0,0);
        }
        void Panel(Rect r,Color color,float radius){
            GUI.DrawTexture(r,Texture2D.whiteTexture,ScaleMode.StretchToFill,true,0,color,0,radius);
        }
        bool PressArea(Rect area){
            return !busy&&GUI.Button(area,GUIContent.none,GUIStyle.none);
        }
        bool LikeButton(CatalogEntry39 item,Rect area){
            if(item.destination=="basic")return false;
            bool saved=Liked(item);
            Icon(saved?"like":"heart",new Rect(area.center.x-10,area.center.y-10,20,20),saved?pink:new Color(.5f,.55f,.66f));
            if(!PressArea(area)||Time.unscaledTime<stepsDragUntil)return false;
            PlayerPrefs.SetInt("workshop.like."+item.id,saved?0:1);
            PlayerPrefs.Save();
            previousFilter=null;
            return true;
        }
        bool ShelfBar(float top){
            Panel(new Rect(20,top,350,44),new Color(.898f,.918f,.956f),14);
            for(int i=0;i<4;i++){
                Rect r=new Rect(23+i*86,top+3,86,38);
                bool selected=i==(int)shelf;
                if(selected)Panel(r,Color.white,11);
                Label(r.x,r.y,r.width,r.height,shelfLabels[i],15,selected?teal:muted,selected,TextAnchor.MiddleCenter);
                if(PressArea(new Rect(r.x,top,r.width,44))){SelectShelf((Shelf)i);return true;}
            }
            return false;
        }
        void EmptyShelf(){
            string title=shelf==Shelf.Active?"진행 중인 작품이 없어요":shelf==Shelf.Liked?"찜한 작품이 없어요":"아직 완성한 작품이 없어요";
            string tip=shelf==Shelf.Active?"작품을 시작하면 마지막으로 본 단계가 여기에 남아요.":
                shelf==Shelf.Liked?"목록에서 하트를 눌러 만들고 싶은 작품을 모아 보세요.":"마지막 단계에서 완성을 누른 작품을 모아 볼 수 있어요.";
            float y=(listTop+listBottom)/2-104;
            if(shelf==Shelf.Liked)Icon("heart",new Rect(178,y-10,34,34),pink);
            Label(20,y+30,350,40,title,20,ink,true,TextAnchor.MiddleCenter);
            Label(40,y+76,310,58,tip,15,muted,false,TextAnchor.UpperCenter);
            if(Btn(new Rect(89,y+150,212,49),"전체 작품 보기"))SelectShelf(Shelf.All);
        }

        bool ContinueCard(){
            bool lego=recent.category=="lego";
            var dark=lego?new Color(.105f,.179f,.38f):new Color(.045f,.267f,.292f);
            var accent=lego?new Color(.61f,.79f,1):new Color(.55f,.94f,.83f);
            Panel(new Rect(20,121,350,154),dark,20);
            Panel(new Rect(33,134,92,77),Color.white,14);
            GUI.DrawTexture(new Rect(37,138,84,69),Artwork(recent),ScaleMode.ScaleToFit);
            Label(140,128,160,25,"이어서 만들기",13,accent,true,TextAnchor.MiddleLeft);
            if(lego)Icon("next",new Rect(337,139,13,13),Color.white);
            Label(140,151,218,28,recent.title,18,Color.white,true,TextAnchor.MiddleLeft);
            Label(140,178,219,24,(lego?recent.product_number+"  ·  ":"")+resumeLabel,14,Color.white,false,TextAnchor.MiddleLeft);
            if(recentStage>=0){
                float progress=(recentStage+1f)/recent.count;
                if(recent.destination=="truck"){
                    var row=arrivalIndex.steps[recentStage];
                    progress=(float)row.manual_step/(row.component=="truck"?truckCount:recent.count-truckCount);
                }
                Panel(new Rect(140,207,211,4),new Color(1,1,1,.22f),2);
                Panel(new Rect(140,207,Mathf.Max(4,211*progress),4),accent,2);
            }
            if(PressArea(new Rect(20,121,350,96))){Choose39(recent);return true;}
            if(recentStage>=0){
                var photoArea=new Rect(33,219,143,44);
                Panel(photoArea,new Color(1,1,1,.15f),12);
                if(lego)Icon("camera",new Rect(61,231,20,20),Color.white);
                if(lego)Label(86,219,86,44,"사진 검사",15,Color.white,true,TextAnchor.MiddleLeft);else Label(33,219,143,44,"기본형 10종",15,Color.white,true,TextAnchor.MiddleCenter);
                if(PressArea(photoArea)){
                    GUI.FocusControl(null);
                    if(lego){SelectProduct(recent);CheckProduct(recentStage);}
                    else OpenBasicBook();
                    return true;
                }
            }
            int num=recent.destination=="truck"?arrivalIndex.steps[recentStage].manual_step:recentStage+1;
            if(Btn(recentStage<0?new Rect(33,219,324,44):new Rect(185,219,172,44),
                recentStage<0?"이어서 만들기":num+"단계 열기",Color.white,dark)){
                Choose39(recent,true);return true;
            }
            return false;
        }

        void ShelfCard(CatalogEntry39 item,Rect r,out bool open,out bool like){
            var image=Artwork(item);
            int saved=SavedIndex(item);
            bool done=Finished(item);
            bool active=!done&&saved>=0;
            bool lego=item.category=="lego";
            string prefix=lego?item.product_number+"  ·  ":item.destination=="basic"?"기본형  ·  ":"";
            string progress=active?(item.destination=="truck"?ManualStepTitle(arrivalIndex.steps[saved]):(saved+1)+" / "+item.count+"단계"):item.count+"단계";
            string meta=(done?"완성  ·  ":"")+prefix+progress;
            var color=done?goalInk:active?teal:muted;
            Panel(r,Color.white,16);
            var heart=listView?new Rect(r.xMax-49,r.center.y-23,46,46):new Rect(r.xMax-44,r.y,44,44);
            if(listView){
                if(image!=null)GUI.DrawTexture(new Rect(12,r.y+8,72,r.height-16),image,ScaleMode.ScaleToFit);
                Label(98,r.center.y-29,202,31,item.title,17,ink,true,TextAnchor.MiddleLeft);
                Label(98,r.center.y+3,207,26,meta,meta.Length>16?13:14,color,false,TextAnchor.MiddleLeft);
            }else{
                if(image!=null)GUI.DrawTexture(new Rect(r.x+23,r.y+7,118,r.height-66),image,ScaleMode.ScaleToFit);
                Label(r.x+5,r.yMax-55,160,28,item.title,item.title.Length>9?14:16,ink,true,TextAnchor.MiddleCenter);
                Label(r.x+3,r.yMax-30,164,23,meta,meta.Length>14?12:13,color,false,TextAnchor.MiddleCenter);
            }
            like=LikeButton(item,heart);
            open=!like&&PressArea(r)&&Time.unscaledTime>stepsDragUntil;
        }
        float scrollSpeed;
        bool draggingShelf;
        Vector2 dragStart;
        void ScrollShelf(){
            if(Input.touchCount>0){
                var t=Input.GetTouch(0);
                var p=TouchPoint(t.position);
                if(t.phase==TouchPhase.Began){
                    draggingShelf=p.y>listTop&&p.y<listBottom;
                    dragStart=p;scrollSpeed=0;
                }else if(t.phase==TouchPhase.Moved&&draggingShelf&&Mathf.Abs(dragStart.y-p.y)>5){
                    float d=t.deltaPosition.y/uiScale;
                    catalogScroll39.y=Mathf.Max(0,catalogScroll39.y+d);
                    scrollSpeed=Mathf.Clamp(d/Mathf.Max(.015f,t.deltaTime),-1900,1900);
                    stepsDragUntil=Time.unscaledTime+.14f;
                }else if(t.phase==TouchPhase.Stationary||t.phase==TouchPhase.Canceled)scrollSpeed=0;
            }else if(Mathf.Abs(scrollSpeed)>12){
                float dt=Mathf.Min(Time.unscaledDeltaTime,.06f);
                catalogScroll39.y+=scrollSpeed*dt;
                scrollSpeed*=Mathf.Exp(-8*dt);
                drawUntil=Time.unscaledTime+.2f;
            }
        }
    }
}
