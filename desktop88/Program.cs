using System;
using System.Linq;
using System.Drawing;
using System.IO;
using System.Collections.Generic;
using System.Windows.Forms;
using System.Threading.Tasks;
namespace Yaneodo {
    public struct Color32 { public byte r,g,b; }
    public class Program {
        public static readonly string Resources=Path.GetFullPath(Path.Combine(AppDomain.CurrentDomain.BaseDirectory,@"..\unity\Assets\Yaneodo\Resources"));
        public static PhoneIndex86 catalog;
        public static string Family(string key){return key.Substring(0,key.LastIndexOf('-'));}
        public static readonly string[] States={"HOLD","QUIET","REVIEW","PERSISTS","CLEARED","PARTIAL","CONFLICT","RETAKE"};
        public static readonly string[] Labels={"다른 각도에서 찍어 주세요","뚜렷한 차이가 보이지 않아요","표시한 자리를 확인하세요","아직 차이가 보여요","이전 경고가 해제됐어요","이전 자리가 개선됐어요. 다른 위치는 확인이 필요해요","다른 위치도 확인하세요","같은 자리가 보이게 다시 찍어 주세요"};
        public static byte[] Frame(byte[] b){
            using(var stream=new MemoryStream(b))
            using(var img=new Bitmap(stream)){
                if(img.Width<24||img.Height<24||(long)img.Width*img.Height>34000000)throw new InvalidDataException();
                if(Array.IndexOf(img.PropertyIdList,274)>=0){
                    int pos=img.GetPropertyItem(274).Value[0];
                    int[] turns={0,0,4,2,6,5,1,7,3};
                    if(pos<1||pos>8)throw new InvalidDataException();
                    img.RotateFlip((RotateFlipType)turns[pos]);
                }
                double scale=Math.Min(1,1440.0/Math.Max(img.Width,img.Height));
                int w=Math.Max(24,(int)Math.Round(scale*img.Width)),h=Math.Max(24,(int)Math.Round(scale*img.Height));
                using(var thumb=new Bitmap(img,w,h)){
                    var pixels=new Color32[w*h];
                    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
                        Color c=thumb.GetPixel(x,h-1-y);
                        pixels[y*w+x]=new Color32{r=c.R,g=c.G,b=c.B};
                    }
                    return Frame86.Fit(pixels,w,h);
                }
            }
        }
        public static byte[] Example(string key,int n){
            if(!catalog.practice.Contains(key)||n<0||n>2)throw new InvalidDataException();
            return Frame(PhoneModel86.ReadAsset((key.StartsWith("kit-")?"Kit88":"Phone86")+"/Examples/"+key+"_"+n));
        }
        public static Bitmap Show(byte[] rgb,Reading86 result){
            byte[] overlay=result.overlay;
            var image=new Bitmap(384,384);
            for(int y=0;y<384;y++)for(int x=0;x<384;x++){
                int p=3*(384*y+x),m=4*(384*(383-y)+x);
                int r=rgb[p],g=rgb[p+1],b=rgb[p+2];
                if(overlay!=null&&overlay[m+3]>0){
                    r=(r+2*overlay[m])/3;g=(g+2*overlay[m+1])/3;b=(b+2*overlay[m+2])/3;
                }
                image.SetPixel(x,y,Color.FromArgb(r,g,b));
            }
            return image;
        }
        static void Exercise(string key){
            var e=new PhoneModel86(Family(key),catalog);var a=e.Load(key,false);
            var first=e.Check(a,Example(key,0));var second=e.Check(a,Example(key,1));
            if(!second.Alert||second.Index<0)throw new InvalidDataException();
            var third=e.Check(a,Example(key,2),second.Index);
            Console.WriteLine("Synthetic {0}   {1} > {2} ({3}) > {4}",key,States[first.State],States[second.State],a.scene.Number(second.Index),States[third.State]);
            if(first.State!=1||second.State!=2||third.State!=4||third.Index!=second.Index||second.overlay==null||!second.overlay.Any(x=>x>0))throw new InvalidDataException();
        }
        [STAThread] public static int Main(string[] args){
            try{
                catalog=PhoneModel86.Index();
                if(args.Length==0){
                    Application.EnableVisualStyles();Application.Run(new Studio());return 0;
                }
                if(args.Length!=1||(args[0]!="--check"&&args[0]!="--audit"))return 2;
                Exercise("truck-14");
                if(args[0]=="--audit"){
                    int count=0,slots=0;
                    foreach(var group in catalog.items.GroupBy(r=>Family(r.stage))){
                        var engine=new PhoneModel86(group.Key,catalog);
                        foreach(var row in group){var s=engine.Load(row.stage,false);count++;slots+=s.slots.Length;}
                    }
                    if(count!=666||slots!=2451)throw new InvalidDataException();
                    Console.WriteLine("Verified {0} steps, {1} sites",count,slots);
                    foreach(var key in catalog.practice)if(key!="truck-14")Exercise(key);
                }
                return 0;
            }catch(Exception err){Console.WriteLine("Check failed: "+err.GetType().Name);return 1;}
        }
    }
    public sealed class Studio:Form {
        readonly ComboBox step=new ComboBox();
        readonly Label message=new Label();
        readonly PictureBox preview=new PictureBox();
        readonly Panel panel=new Panel();
        int prior=-1;
        string source="";
        readonly List<byte[]> seen=new List<byte[]>();
        Button Add(string name,int x,int y,int w,Action onClick){
            var b=new Button{Text=name,Left=x,Top=y,Width=w,Height=42,FlatStyle=FlatStyle.Flat,BackColor=Color.White,ForeColor=Color.FromArgb(12,83,83)};
            b.FlatAppearance.BorderColor=Color.FromArgb(182,206,204);b.Click+=delegate{onClick();};panel.Controls.Add(b);return b;
        }
        void ResetSession(){
            prior=-1;source="";seen.Clear();var old=preview.Image;preview.Image=null;if(old!=null)old.Dispose();
            message.Text="정상 → 누락 → 복구 순서로 확인하세요.\n실물 사진은 선택한 단계의 추가 위치만 비교합니다.";
        }
        public Studio(){
            Text="리부 88   /   사진으로 조립 확인";Font=new Font("Malgun Gothic",10);AutoScaleMode=AutoScaleMode.Dpi;
            ClientSize=new Size(710,564);BackColor=Color.FromArgb(245,249,248);FormBorderStyle=FormBorderStyle.FixedSingle;MaximizeBox=false;
            panel.Dock=DockStyle.Fill;Controls.Add(panel);
            var title=new Label{Text="조립 단계 확인",Left=20,Top=15,Width=285,Height=40,Font=new Font(Font.Name,16,FontStyle.Bold)};
            panel.Controls.Add(title);
            step.SetBounds(20,64,238,38);step.DropDownStyle=ComboBoxStyle.DropDown;step.AutoCompleteMode=AutoCompleteMode.SuggestAppend;step.AutoCompleteSource=AutoCompleteSource.ListItems;
            foreach(var row in Program.catalog.items)step.Items.Add(row.stage);
            step.Text="truck-14";step.TextChanged+=delegate{ResetSession();};panel.Controls.Add(step);
            Add("31146 트럭 14단계 연습",20,119,238,delegate{step.Text="truck-14";ResetSession();});
            Add("① 합성 정상",20,171,238,()=>ProcessInput(0));Add("② 합성 누락",20,220,238,()=>ProcessInput(1));Add("③ 합성 복구",20,269,238,()=>ProcessInput(2));
            Add("내 사진 열기 · 재검사",20,350,238,()=>ProcessInput(-1));Add("다시 시작",20,402,238,ResetSession);
            preview.SetBounds(285,27,403,417);preview.SizeMode=PictureBoxSizeMode.Zoom;preview.BackColor=Color.FromArgb(228,237,234);panel.Controls.Add(preview);
            message.SetBounds(20,458,665,75);panel.Controls.Add(message);
            panel.Controls.Add(new Label{Text="기기 안에서만 처리합니다. 결과는 설명서와 대조하세요. 자동 승인은 꺼져 있습니다.",Left=20,Top=531,Height=27,Width=680,ForeColor=Color.DimGray});
            ResetSession();
        }
        async void ProcessInput(int sample){
            string key=step.Text;
            var row=Program.catalog.items.FirstOrDefault(x=>x.stage==key);
            if(row==null){message.Text="목록에서 단계를 선택하세요.";return;}
            if(sample>=0&&!Program.catalog.practice.Contains(key)){message.Text="이 단계에는 연습 이미지가 없습니다. 내 사진을 선택하세요.";return;}
            string mode=sample<0?"선택 사진":"합성 연습";
            if(source!=""&&source!=mode)ResetSession();
            byte[] original=null;
            try{
                if(sample<0){
                    using(var dialog=new OpenFileDialog{Filter="사진|*.jpeg;*.jpg;*.png",Multiselect=false,RestoreDirectory=true,AddExtension=false,AutoUpgradeEnabled=false}){
                        if(dialog.ShowDialog()!=DialogResult.OK)return;
                        using(var f=dialog.OpenFile()){if(f.Length>32000000)throw new InvalidDataException();using(var m=new MemoryStream()){f.CopyTo(m);original=m.ToArray();}}
                    }
                }
                if(sample==0)ResetSession();
                panel.Enabled=false;message.Text="선택한 단계와 맞추고 있습니다…";
                int prev=prior;
                byte[] rgb=await Task.Run(()=>sample<0?Program.Frame(original):Program.Example(key,sample));
                if(seen.Any(x=>x.SequenceEqual(rgb))){message.Text="이미 확인한 사진입니다. 다른 사진을 선택하세요.";return;}
                var result=await Task.Run(()=>{var engine=new PhoneModel86(Program.Family(key),Program.catalog);return engine.Check(engine.Load(key,false),rgb,prev);});
                if(IsDisposed)return;
                source=mode;seen.Add(rgb);
                if(result.State==2)prior=result.Index;
                var old=preview.Image;preview.Image=Program.Show(rgb,result);if(old!=null)old.Dispose();
                string part=result.Index<0?"":"   ·   "+row.parts[result.Index]+"   "+row.ids[result.Index];
                message.Text=mode+"    "+key+part+"\n"+Program.Labels[result.State]+"    "+result.Seen+" / "+row.ids.Length+"곳 비교";
                if(result.Ready)prior=-1;
            }catch{if(!IsDisposed)message.Text="검사할 수 없습니다. 사진과 모델 파일을 확인하세요.";}
            finally{if(!IsDisposed)panel.Enabled=true;}
        }
    }
}
