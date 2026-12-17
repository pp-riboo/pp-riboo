using UnityEngine;
namespace Yaneodo {
    public sealed partial class GuideExperience {
        bool BackIcon(Rect rect){
            Icon("back",new Rect(rect.center.x-10,rect.center.y-10,20,20),ink);
            return PressArea(rect);
        }

        bool settling95;
        int version95;
        void CancelFold95(){version95++;settling95=false;viewer.EndJoin95();}
        void Continue95(bool book){
            if(settling95)return;
            StartCoroutine(Finish95(book,version95));
        }
        System.Collections.IEnumerator Finish95(bool book,int token){
            settling95=true;
            viewer.EndJoin95();
            float start=book?viewer.Lesson87.Progress:viewer.Paper.Progress;
            if(book)viewer.Lesson87.Scrub(start);else viewer.Paper.Pause();
            float span=Mathf.Clamp((1-start)*.82f,.14f,.82f);
            if(start<.9999f){
                for(float t=0;t<span;){
                    if(token!=version95)yield break;
                    t+=Mathf.Min(.06f,Time.unscaledDeltaTime);
                    float u=Mathf.SmoothStep(start,1,t/span);
                    if(book)viewer.Lesson87.Scrub(u);else viewer.Paper.SetProgress(u);
                    yield return null;
                }
            }
            if(token!=version95)yield break;
            settling95=false;
            if(book){
                var now=lesson87.steps[basicStep];
                var next=lesson87.steps[basicStep+1];
                viewer.Remember95(now.cut||next.cut||!string.IsNullOrEmpty(next.join));
                float speed=viewer.Lesson87.Speed;
                PlayBasic87(basicStep+1);viewer.Lesson87.Speed=speed;
            }else{
                viewer.Remember95(false);
                SetPaperStep39(paperStep39+1);
            }
            viewer.BeginJoin95();
        }
        void ModelPanel(Rect rect){
            Card(rect,page==Page.PaperGuide?Color.white:new Color(.91f,.94f,.96f));
            GUI.DrawTexture(rect,viewer.Texture,ScaleMode.ScaleToFit);
            viewer.DrawJoin95(rect);
        }

        string lastInstruction,formattedInstruction;
        int instructionSize;
        bool instructionLarge;
        // Prefer spaces and sentence boundaries to wrapping the last syllable on its own.
        void Instruction(Rect frame,string value){
            if(string.IsNullOrEmpty(value))return;
            if(value!=lastInstruction||largeType!=instructionLarge){
                lastInstruction=value;instructionLarge=largeType;
                text.fontStyle=FontStyle.Normal;
                formattedInstruction=value;
                for(instructionSize=largeType?19:17;instructionSize>=14;instructionSize--){
                    text.fontSize=instructionSize;
                    string line="",result="";
                    foreach(string word in value.Split(' ')){
                        string next=line.Length==0?word:line+" "+word;
                        sizing.text=next;
                        if(line.Length>0&&(line.EndsWith(".")||text.CalcSize(sizing).x>frame.width-3)){
                            result+=line+"\n";line=word;
                        }else line=next;
                    }
                    sizing.text=result+line;
                    if(text.CalcHeight(sizing,frame.width)<=frame.height){formattedInstruction=sizing.text;break;}
                }
            }
            text.fontSize=instructionSize;text.fontStyle=FontStyle.Normal;text.normal.textColor=ink;
            text.alignment=TextAnchor.MiddleLeft;
            GUI.Label(frame,formattedInstruction,text);
        }

        bool readingLarge;
        void ExpandIcon(Rect r){
            Panel(new Rect(r.xMax-42,r.y+7,35,35),new Color(1,1,1,.92f),11);
            Icon("expand",new Rect(r.xMax-33,r.y+16,17,17),teal);
        }
        void OpenReader(){
            bookMagnification=1;
            bookPan=Vector2.zero;
            readingLarge=true;
        }
        void GuideImage(Rect r,Texture image){
            Picture(r,image);
            if(image==null)return;
            ExpandIcon(r);
            if(PressArea(r))OpenReader();
        }
        void MoveReader(int direction){
            if(page==Page.TruckBook){
                int sheet=bookSheet+direction;
                int index=bookIndex;
                if(sheet<0){index--;sheet=arrivalIndex.steps[index].pdf_pages.Length-1;}
                else if(sheet>=BookStep.pdf_pages.Length){index++;sheet=0;}
                OpenBookStep(index,sheet);bookZoom=true;
            }else if(page==Page.KitGuide)OpenProductStep(kitIndex+direction);
            else OpenOfflineStep(current+direction);
            bookPan=Vector2.zero;
        }
        void ReadLarge(Texture image,int index,int total,string title,Rect uv){
            bool truck=page==Page.TruckBook;
            if(BackIcon(new Rect(15,12,44,44))||Btn(new Rect(277,12,96,44),"설명 보기",pale,teal)){
                readingLarge=bookZoom=false;return;
            }
            Label(65,12,207,44,title,17,ink,true,TextAnchor.MiddleLeft);
            var frame=new Rect(10,73,370,height-236);
            Card(frame,Color.white);
            if(image!=null){
                float w=image.width*uv.width,h=image.height*uv.height;
                float scale=Mathf.Min(frame.width/w,frame.height/h)*bookMagnification;
                w*=scale;h*=scale;
                float dx=Mathf.Max(0,(w-frame.width)/2),dy=Mathf.Max(0,(h-frame.height)/2);
                bookPan=new Vector2(Mathf.Clamp(bookPan.x,-dx,dx),Mathf.Clamp(bookPan.y,-dy,dy));
                GUI.BeginGroup(frame);
                GUI.DrawTextureWithTexCoords(new Rect((frame.width-w)/2+bookPan.x,(frame.height-h)/2+bookPan.y,w,h),image,uv);
                GUI.EndGroup();
                OrbitSurface39(frame,d=>bookPan+=d,ratio=>bookMagnification=Mathf.Clamp(bookMagnification/ratio,1,4));
            }else Label(25,frame.center.y-48,340,96,manualMessage,15,ink,false,TextAnchor.MiddleCenter);
            if(Btn(new Rect(20,height-149,105,46),"축소",Color.white,teal,bookMagnification>1))bookMagnification=Mathf.Max(1,bookMagnification/1.4f);
            if(Btn(new Rect(135,height-149,120,46),Mathf.RoundToInt(bookMagnification*100)+"%  초기화",Color.white,muted)){
                bookMagnification=1;bookPan=Vector2.zero;
            }
            if(Btn(new Rect(265,height-149,105,46),"확대",Color.white,teal,bookMagnification<4))bookMagnification=Mathf.Min(4,bookMagnification*1.4f);
            bool prev=truck&&bookSheet>0, next=truck&&bookSheet<BookStep.pdf_pages.Length-1;
            if(Btn(new Rect(20,height-83,133,55),prev?"이전 쪽":"이전 단계",Color.white,ink,prev||index>0)){
                MoveReader(-1);return;
            }
            if(index==total-1&&!next){
                if(Btn(new Rect(163,height-83,207,55),"단계로 돌아가기"))readingLarge=bookZoom=false;
            }else if(Btn(new Rect(163,height-83,207,55),next?"다음 쪽":"다음 단계"))MoveReader(1);
        }
    }
}
