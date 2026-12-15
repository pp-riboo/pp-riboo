using System;
using System.Collections;
using System.Threading.Tasks;
using UnityEngine;

namespace Yaneodo {
    [Serializable] public sealed class SlotOrigin87 {
        public string key;
        public string[] source;
        public int[] offset;
        public bool[] known;
    }
    [Serializable] public sealed class SlotTable87 {public SlotOrigin87[] records;}
    public sealed partial class GuideExperience {
        SlotTable87 origins87,extra88;
        SlotOrigin87 origins86;
        int lensSlot86=-1;
        Texture2D portrait86,destination86,layer86;
        Rect targetBox86;
        AssemblyScene modelSlot86;
        bool lensZoom86,lensPhoto86,motionLens86;
        bool Match86=>read86!=null&&read86.raw[13]>=.60f&&read86.raw[15]>=.79f;
        void LoadOrigins86(string key){
            if(origins87==null){
                var bytes=PhoneModel86.ReadAsset("Phone86/Origin");
                origins87=JsonUtility.FromJson<SlotTable87>(System.Text.Encoding.UTF8.GetString(bytes));
            }
            bool workshop=key.StartsWith("kit-");
            if(workshop&&extra88==null)
                extra88=JsonUtility.FromJson<SlotTable87>(System.Text.Encoding.UTF8.GetString(PhoneModel86.ReadAsset("Kit88/Origin")));
            var o=Array.Find((workshop?extra88:origins87).records,r=>r.key==key);
            if(o==null||o.source.Length!=info81.total||o.offset.Length!=info81.total||o.known.Length!=info81.total)
                throw new InvalidOperationException();
            origins86=o;
        }
        void CloseLens86(){
            listParts88=false;modelSlot86=null;lensSlot86=-1;
            Discard81(ref portrait86);Discard81(ref destination86);Discard81(ref layer86);
            lensZoom86=lensPhoto86=motionLens86=false;
        }
        void ExitLens86(){
            CloseLens86();scene=mesh86.scene;
            sheet86=read86==null?Sheet86.Start:Sheet86.Result;
        }
        bool CanSee86(int slot)=>Match86&&slot>0&&origins86!=null&&slot<=origins86.known.Length&&
            origins86.known[slot-1]&&read86.Visible(slot)>=32;
        int FirstSlot86(){
            if(prior86>=0)return mesh86.slots[prior86];
            if(Match86){
                int best=0,at=0;
                foreach(int n in mesh86.slots)if(n>0){
                    int area=read86.Visible(n);
                    if(area>best){best=area;at=n;}
                }
                if(at>0)return at;
            }
            int j=InspectFocusSite86();
            return j>=0?mesh86.slots[j]:-1;
        }
        void Lens86(int slot,bool usePhoto=true){
            if(origins86==null||slot<1||slot>origins86.known.Length||!origins86.known[slot-1]){
                notice="정확한 위치를 확인할 수 없는 부품이에요.";return;
            }
            Run(PrepareLens86(slot,usePhoto));
        }
        IEnumerator PrepareLens86(int slot,bool usePhoto){
            var m=mesh86;var shot=read86;var model=phone86;
            var scenePart=new AssemblyScene{parts=m.scene.parts,key=m.scene.key,added=new[]{slot-1}};
            bool overlay=CanSee86(slot);byte[] image=null,part=null,layer=null;
            task86="선택한 부품의 모양과 단계를 찾고 있어요.";
            var worker=Task.Run(()=>{
                scenePart.Prepare(0);
                part=scenePart.PartPortrait(0);
                image=scenePart.Preview(0,true);
                if(overlay)layer=model.Draw(m.Any(slot),shot,1f);
            });
            while(!worker.IsCompleted)yield return null;
            task86="";
            if(!local86||mesh86!=m||page!=Page.Link81)yield break;
            if(worker.IsFaulted||worker.IsCanceled){notice="부품 모양을 준비하지 못했어요.";yield break;}
            CloseLens86();
            scene=mesh86.scene;modelSlot86=scenePart;lensSlot86=slot;
            portrait86=PartTexture(part);destination86=PartTexture(image);
            layer86=Frame86.FromRGBA(layer);lensPhoto86=usePhoto&&layer86!=null;
            if(layer86!=null)targetBox86=Region81(layer86);
            sheet86=Sheet86.Part;
        }
        void LensPlace86(){
            if(modelSlot86==null)return;
            scene=modelSlot86;
            Run(Place81(0));
        }
        void StepLens86(int dir){
            var slots=mesh86.slots;
            int i=Array.IndexOf(slots,lensSlot86);
            int baseIndex=i<0?(dir>0?-1:0):i;
            for(int k=1;k<=slots.Length;k++){
                int j=(baseIndex+slots.Length+dir*k)%slots.Length;
                if(slots[j]>0){Lens86(slots[j],lensPhoto86);return;}
            }
        }
        string LensName86(){
            if(modelSlot86==null)return "";
            int i=Array.IndexOf(mesh86.slots,lensSlot86);
            return i>=0?PartName86(i):"부품 "+modelSlot86.Number(0);
        }
        // Taps are queries into the registered CAD depth buffer. They cannot create
        // a detector verdict, select the recheck site or mark a step as passed.
        void TapSlot86(Rect area,Rect crop){
            if(!Match86||busy||Event.current.type!=EventType.MouseUp||Event.current.button!=0)return;
            float d=Mathf.Min(area.width,area.height);
            var box=new Rect(area.center.x-.5f*d,area.center.y-.5f*d,d,d);
            Vector2 m=Event.current.mousePosition;
            if(!box.Contains(m))return;
            int x=Mathf.Clamp((int)(384*(crop.x+crop.width*((m.x-box.x)/d))),0,383);
            int y=Mathf.Clamp((int)(384*(1-crop.yMax+crop.height*((m.y-box.y)/d))),0,383);
            int pos=read86.owners[y*384+x];
            Event.current.Use();
            if(pos==0){notice="조립체 안쪽을 눌러 주세요.";return;}
            notice="";
            if(pos!=lensSlot86)Lens86(pos);
        }
        void LensPage86(){
            if(lensSlot86<=0||modelSlot86==null)return;
            if(listParts88){Parts88();return;}
            int i=Array.IndexOf(mesh86.slots,lensSlot86);
            string key=origins86.source[lensSlot86-1];
            int index=key==""?-1:Index86(key);
            bool many=mesh86.slots.Length>1||i<0;
            bool hasPhoto=layer86!=null;
            Tag86(20,69,95,Training88?"합성 연습":"설명서 기준",teal,pale);
            if(mesh86.slots.Length>1){
                string where=i<0?"이전 단계":index!=manualIndex86?"묶음 ":"";
                string count=i<0?"":(i+1)+" / "+mesh86.slots.Length;
                if(Btn(new Rect(131,61,239,43),"부품 목록   ·   "+where+count,pale,teal)){List88(i);return;}
            }else Label(126,68,244,30,i>=0?"이번 단계  1 / 1":"이전 단계 부품",14,muted,true,TextAnchor.MiddleRight);
            Card(new Rect(20,107,350,103),Color.white);
            GUI.DrawTexture(new Rect(27,114,89,89),portrait86,ScaleMode.ScaleToFit);
            Label(126,114,234,36,LensName86().Replace("  ·  같은 부품 ","   ·   "),16,ink,true,left86);
            if(index>=0){
                if(Btn(new Rect(125,155,233,45),(key.StartsWith("kit-")?"앱 "+(index+1)+"단계":Name86(key))+" 설명서 보기",pale,teal)){
                    GoToManual86(index);return;
                }
            }else Label(126,156,237,41,"이전 설명서 단계 미연결",14,muted,false,left86);
            var area=new Rect(20,221,350,height-489);
            if(lensPhoto86&&hasPhoto){
                var uv=lensZoom86?targetBox86:new Rect(0,0,1,1);
                Detail81(area,picture81,uv,layer86);TapSlot86(area,uv);
            }else Picture(area,destination86);
            float y=height-257;
            if(Btn(new Rect(20,y,71,44),"이전",Color.white,ink,many)){StepLens86(-1);return;}
            if(Btn(new Rect(100,y,190,44),hasPhoto?(lensPhoto86?"3D 기준 그림":"사진에서 보기"):"이번 단계 부품",pale,teal,hasPhoto)){
                lensPhoto86=!lensPhoto86;
            }
            if(Btn(new Rect(299,y,71,44),"다음",Color.white,ink,many)){StepLens86(1);return;}
            string desc=hasPhoto&&!lensPhoto86?"3D 모형에 표시된 위치를 사진과 비교해 보세요.":hasPhoto?"사진을 누르면 해당 위치의 부품을 찾아요. 정렬이 어긋나면 설명서로 확인하세요.":
                read86==null?"초록색은 선택한 부품이 들어갈 자리예요. 3D를 돌려서 끼울 곳을 살펴보세요.":
                "사진에서 이 부위가 가려졌거나 각도가 맞지 않아 3D 기준만 보여드려요.";
            Label(22,y+52,346,55,desc,15,muted,false,left86);
            if(hasPhoto){
                bool single=!example86&&lastPixels87!=null&&key!=""&&index>=0;
                if(Btn(new Rect(20,height-139,single?101:170,47),lensZoom86?"사진 전체":"자리 확대",Color.white,ink)){
                    lensPhoto86=true;lensZoom86=!lensZoom86;
                }
                if(single&&Btn(new Rect(128,height-139,107,47),"여기만 검사",pale,teal)){
                    Run(CompareSite87(lastPixels87,false));return;
                }
                if(Btn(new Rect(single?242:200,height-139,single?128:170,47),"사진 위 안내",pale,teal)){
                    motionLens86=true;sheet86=Sheet86.Motion;StartMotion86(false);return;
                }
            }else if(Btn(new Rect(20,height-139,350,47),read86==null?"검사로 돌아가기":"결과로 돌아가기",pale,teal)){ExitLens86();return;}
            Primary("3D로 끼울 위치 보기",LensPlace86);
        }
    }
}
