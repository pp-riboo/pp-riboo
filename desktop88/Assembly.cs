// Portable adaptation of the v88 Unity runtime for the Windows framework compiler.
using System;
using System.IO;
using System.Collections.Generic;
using System.Text;

namespace Yaneodo
{
    // Shared, immutable metre-space meshes. No Unity calls on the inspection worker.
    public sealed class AssemblyLibrary
    {
        readonly byte[] data;
        readonly int[] offsets;
        readonly Dictionary<string,int[]> index = new Dictionary<string,int[]>();
        public IEnumerable<string> Keys {get{return index.Keys;}}
        static string Text(BinaryReader r) {return Encoding.UTF8.GetString(r.ReadBytes(r.ReadInt32()));}

        public AssemblyLibrary(byte[] bytes)
        {
            data=bytes;
            using(var r=new BinaryReader(new MemoryStream(data))) {
                if (Encoding.ASCII.GetString(r.ReadBytes(4))!="RBP1") throw new InvalidDataException();
                offsets=new int[r.ReadInt32()];
                for(int i=0;i<offsets.Length;i++) {
                    int n=r.ReadInt32();
                    offsets[i]=(int)r.BaseStream.Position;
                    r.BaseStream.Seek(n,SeekOrigin.Current);
                }
                int count=r.ReadInt32();
                while(count-->0) {
                    string key=Text(r);
                    var refs=new int[r.ReadInt32()];
                    for(int i=0;i<refs.Length;i++) refs[i]=r.ReadInt32();
                    index.Add(key,refs);
                }
            }
        }

        public AssemblyScene Read(string key,bool merge=true)
        {
            var refs=index[key];
            var parts=new Piece[refs.Length];
            var added=new List<int>();
            using(var r=new BinaryReader(new MemoryStream(data))) {
                for(int i=0;i<refs.Length;i++) {
                    r.BaseStream.Position=offsets[Math.Abs(refs[i])-1];
                    if(refs[i]>0)added.Add(i);
                    var p=parts[i]=new Piece { name=Text(r), color=new[]{r.ReadSingle(),r.ReadSingle(),r.ReadSingle()} };
                    p.v=new float[r.ReadInt32()];
                    p.t=new int[r.ReadInt32()];
                    Buffer.BlockCopy(data,(int)r.BaseStream.Position,p.v,0,p.v.Length*4);
                    Buffer.BlockCopy(data,(int)r.BaseStream.Position+p.v.Length*4,p.t,0,p.t.Length*4);
                    for(int c=0;c<3;c++){
                        float lo=float.MaxValue,hi=float.MinValue;
                        for(int j=c;j<p.v.Length;j+=3){lo=Math.Min(lo,p.v[j]);hi=Math.Max(hi,p.v[j]);}
                        p.center[c]=(lo+hi)*.5f;
                    }
                }
            }
            var scene=new AssemblyScene { key=key, parts=parts, added=added.ToArray() };
            if(merge&&(key=="truck-27"||key=="truck-39"||key=="truck-51"||key=="truck-63"||
               key=="helicopter-26"||key=="helicopter-33"||key=="comet-06"))scene.Join();
            return scene;
        }
    }

    public sealed class Piece
    {
        public string name;
        public float[] v,color,center=new float[3];
        public int[] t;
    }

    public sealed class PartReading
    {
        public int target,variant,visible,total;
        public byte[] outline;
        public float x,y,w,h;
        public string state="hold",tip="사진 각도와 배경을 확인해 주세요.";
    }

    public sealed partial class AssemblyScene
    {
        public const int Size=224;
        public string key;
        public Piece[] parts;
        public int[] added;
        public int[] group;
        float[] pivot;
        public bool Joined {get{return group!=null;}}
        public int[] Members(int target) {return Joined?group:new[]{added[target]};}
        public int yaw,pitch;
        float ca,sa,cb,sb,scale,ox,oy;
        Layer reference;
        // Reuse the largest projected mesh across all camera and pose hypotheses.
        float[] projection=Array.Empty<float>();
        public int focus;
        internal void Join(){
            group=added;
            added=new[]{group[0]};
            pivot=new float[3];
            foreach(int i in group)for(int k=0;k<3;k++)pivot[k]+=parts[i].center[k]/group.Length;
        }
        public string Number(int target) {return Joined?"조립체":parts[added[target]].name.Replace(".dat","");}

        sealed class Layer
        {
            public int[] id,rgb;
            public float[] z;
            public int n;
            public Layer(int size){
                n=size;
                id=new int[n*n]; rgb=new int[n*n]; z=new float[n*n];
            }
            public void ResetFrom(Layer other){
                Array.Copy(other.id,id,id.Length);
                Array.Copy(other.rgb,rgb,rgb.Length);
                Array.Copy(other.z,z,z.Length);
            }
            public int Count(int p) {
                int count=0;
                foreach(int i in id)if(i==p+1)count++;
                return count;
            }
            public void Outline(){
                for(int i=n;i<id.Length-n;i++) {
                    if(id[i]==0) continue;
                    if(id[i]!=id[i+1]||id[i]!=id[i+n]||Math.Abs(z[i]-z[i+1])>.003f||Math.Abs(z[i]-z[i+n])>.003f)
                        rgb[i]=(rgb[i]>>1)&0x7f7f7f;
                }
            }
        }

        // Project in the same coordinate system as ModelViewer (Unity bottom-up RGB).
        void Frame(int a,int b,int n)
        {
            yaw=a;pitch=b;
            ca=(float)Math.Cos(a*Math.PI/180); sa=(float)Math.Sin(a*Math.PI/180);
            cb=(float)Math.Cos(b*Math.PI/180); sb=(float)Math.Sin(b*Math.PI/180);
            float x0=10,y0=10,x1=-10,y1=-10;
            foreach(var p in parts) {
                var v=p.v;
                for(int j=0;j<v.Length;j+=3) {
                    float x=v[j]*ca-v[j+2]*sa, y=v[j+1]*cb+(v[j]*sa+v[j+2]*ca)*sb;
                    x0=Math.Min(x0,x);x1=Math.Max(x1,x);y0=Math.Min(y0,y);y1=Math.Max(y1,y);
                }
            }
            scale=.78f*n/Math.Max(x1-x0,y1-y0);
            ox=(n-1-(x0+x1)*scale)*.5f; oy=(n-1-(y0+y1)*scale)*.5f;
        }

        // Test physical offsets of one stud or a quarter/half turn about the part centre.
        void Draw(Layer layer,int index,int variant=0)
        {
            var p=parts[index];bool member=Joined&&Array.IndexOf(group,index)>=0;
            var c=member?pivot:p.center;var v=p.v;var t=p.t;
            float dx=variant==2?.008f:variant==3?-.008f:0;
            float dz=variant==4?.008f:variant==5?-.008f:0;
            if(projection.Length<v.Length)projection=new float[v.Length];
            var u=projection;
            for(int j=0;j<v.Length;j+=3){
                float x=v[j]+dx,y=v[j+1],z=v[j+2]+dz;
                if(variant==6){x=c[0]+v[j+2]-c[2];z=c[2]-v[j]+c[0];}
                if(variant==7){x=2*c[0]-x;z=2*c[2]-z;}
                if(variant==8){y=2*c[1]-y;z=2*c[2]-z;}
                float d=x*sa+z*ca;
                u[j]=ox+(x*ca-z*sa)*scale;
                u[j+1]=oy+(y*cb+d*sb)*scale;
                u[j+2]=y*sb-d*cb;
            }
            int n=layer.n;
            for(int j=0;j<t.Length;j+=3) {
                int a=t[j]*3,b=t[j+1]*3,d=t[j+2]*3;
                float ax=u[a],ay=u[a+1],az=u[a+2];
                float bx=u[b]-ax,by=u[b+1]-ay,bz=u[b+2]-az;
                float cx=u[d]-ax,cy=u[d+1]-ay,cz=u[d+2]-az;
                float det=bx*cy-by*cx;
                if(Math.Abs(det)<.0001f)continue;
                int l=Math.Max(0,(int)Math.Ceiling(ax+Math.Min(0,Math.Min(bx,cx))));
                int r=Math.Min(n-1,(int)Math.Floor(ax+Math.Max(0,Math.Max(bx,cx))));
                int low=Math.Max(0,(int)Math.Ceiling(ay+Math.Min(0,Math.Min(by,cy))));
                int high=Math.Min(n-1,(int)Math.Floor(ay+Math.Max(0,Math.Max(by,cy))));
                if(l>r||low>high)continue;
                float nx=(by*cz-bz*cy)*scale/det, ny=(bz*cx-bx*cz)*scale/det;
                float shade=.68f+.32f*Math.Max(0,(.75f-.35f*nx+.55f*ny)/(float)Math.Sqrt(1+nx*nx+ny*ny));
                int rgb=((int)(p.color[0]*shade*255)<<16)|((int)(p.color[1]*shade*255)<<8)|(int)(p.color[2]*shade*255);
                for(int y=low;y<=high;y++)for(int x=l;x<=r;x++) {
                    float f=((x-ax)*cy-(y-ay)*cx)/det,g=((y-ay)*bx-(x-ax)*by)/det;
                    if(f<-.0001f||g<-.0001f||f+g>1.0001f)continue;
                    int k=y*n+x;
                    float z=az+f*bz+g*cz;
                    if(layer.id[k]!=0 && z<=layer.z[k])continue;
                    layer.id[k]=(member?group[0]:index)+1;layer.z[k]=z;layer.rgb[k]=rgb;
                }
            }
        }

        Layer Render(int n,int omit=-1)
        {
            var layer=new Layer(n);
            for(int i=0;i<parts.Length;i++)if(i!=omit && !(Joined && omit>=0 && Array.IndexOf(group,i)>=0))Draw(layer,i);
            return layer;
        }

        public void Prepare(int target)
        {
            focus=Math.Max(0,target);
            int best=-1,a=0,b=0;
            // Prefer views exposing the selected brick, then other additions.
            foreach(int tilt in new[]{34,-34,66,-66})foreach(int angle in new[]{-38,52,142,-128}){
                Frame(angle,tilt,80);
                var view=Render(80);
                int coverage=0,visible=0,largest=0;
                for(int i=0;i<added.Length;i++){
                    int count=view.Count(added[i]);
                    coverage+=Math.Min(24,count);
                    if(count>visible){visible=count;largest=i;}
                }
                int score=coverage*2+(target<0?visible:view.Count(added[focus]))*(target<0?1:5);
                if(score>best){best=score;a=angle;b=tilt;if(target<0)focus=largest;}
            }
            Frame(a,b,Size);
            reference=Render(Size);
            reference.Outline();
        }

        // Reproject the actual parts, including their depth and visibility, at the selected angle.
        public AssemblyScene AtAngle(int angle,int tilt){
            var copy=new AssemblyScene{key=key,parts=parts,added=added,group=group,pivot=pivot,focus=focus};
            copy.Frame(angle,tilt,Size);
            copy.reference=copy.Render(Size);
            copy.reference.Outline();
            return copy;
        }

        public byte[] Preview(int variant=0,bool highlight=false)
        {
            int idx=added[focus];
            var layer=reference;
            if(variant!=0){
                layer=Render(Size,idx);
                if(variant!=1)foreach(int i in Members(focus))Draw(layer,i,variant);
                layer.Outline();
            }
            var bytes=new byte[Size*Size*3];
            for(int i=0;i<layer.id.Length;i++){
                int rgb=layer.id[i]==0?(highlight?0xffffff:0x86ABD8):layer.rgb[i];
                if(highlight && layer.id[i]==idx+1)rgb=0x00a885;
                bytes[3*i]=(byte)(rgb>>16);bytes[3*i+1]=(byte)(rgb>>8);bytes[3*i+2]=(byte)rgb;
            }
            return bytes;
        }

        // Keep the inspection render unchanged. Derive the two teaching views from the
        // winning part, which may differ from the part selected before taking a photo.
        public byte[] PartPortrait(int target)
        {
            var sample=new AssemblyScene {parts=Array.ConvertAll(Members(target),i=>parts[i])};
            sample.Frame(yaw,pitch,Size);
            var layer=sample.Render(Size);
            layer.Outline();
            return LessonImage(layer,0);
        }

        public byte[] Destination(int target,out float[] bounds)
        {
            int id=added[target]+1;
            var box=Box.Empty;
            for(int k=0;k<reference.id.Length;k++)if(reference.id[k]==id)box.Add(k,Size);
            bounds=box.r<0?null:new[]{box.x/(float)Size,1-(box.t+1)/(float)Size,
                box.Width/(float)Size,box.Height/(float)Size};
            return LessonImage(reference,id);
        }

        static byte[] LessonImage(Layer layer,int target)
        {
            int peak=1;
            if(target!=0)for(int i=0;i<layer.id.Length;i++)if(layer.id[i]==target){
                int p=layer.rgb[i];
                peak=Math.Max(peak,(p>>16)+((p>>8)&255)+(p&255));
            }
            var bytes=new byte[layer.id.Length*3];
            for(int i=0;i<layer.id.Length;i++){
                int rgb=layer.id[i]==0?0xffffff:layer.rgb[i];
                if(target!=0&&layer.id[i]==target){
                    int value=((rgb>>16)+((rgb>>8)&255)+(rgb&255))*130/peak;
                    rgb=((53+value)<<8)|(41+value*3/4);
                }
                bytes[3*i]=(byte)(rgb>>16);bytes[3*i+1]=(byte)(rgb>>8);bytes[3*i+2]=(byte)rgb;
            }
            return bytes;
        }

        struct Box
        {
            public int x,y,r,t;
            public int Width {get{return r-x+1;}}
            public int Height {get{return t-y+1;}}
            public static Box Empty {get{return new Box{x=10000,y=10000,r=-1,t=-1};}}
            public void Add(int i,int width) {
                x=Math.Min(x,i%width);r=Math.Max(r,i%width);
                y=Math.Min(y,i/width);t=Math.Max(t,i/width);
            }
        }

        static int Difference(int a,int b)
        {
            return Math.Abs((a>>16)-(b>>16))+Math.Abs(((a>>8)&255)-((b>>8)&255))+Math.Abs((a&255)-(b&255));
        }

        static Layer Segment(byte[] rgb,int w,int h,out Box bounds)
        {
            bounds=Box.Empty;
            if(w<32||h<32||w>448||h>448||rgb==null||rgb.Length!=w*h*3)return null;
            int[] border=new int[2*w+2*h-4];
            var image=new Layer(Math.Max(w,h));
            int n=0;
            for(int i=0;i<w*h;i++){
                int color=image.rgb[i]=(rgb[3*i]<<16)|(rgb[3*i+1]<<8)|rgb[3*i+2];
                if(i%w==0||i%w==w-1||i<w||i>=w*(h-1))border[n++]=color;
            }
            Array.Sort(border);
            int background=border[n/2],noise=0,count=0;
            foreach(int c in border)if(Difference(c,background)>82)noise++;
            if(noise>n*.09f)return null;
            for(int i=w;i<w*(h-1);i++){
                if(i%w==0||i%w==w-1||Difference(image.rgb[i],background)<75)continue;
                if(Difference(image.rgb[i+1],background)<75 && Difference(image.rgb[i-1],background)<75)continue;
                image.id[i]=1;count++;bounds.Add(i,w);
            }
            if(count<100||Math.Max(bounds.Width,bounds.Height)<Math.Min(w,h)*.25f)return null;
            return image;
        }

        // Register each hypothesis independently. A missing edge piece can change the silhouette.
        sealed class Fit
        {
            public float cost=1;
            public float[] loss;

            public float ratio,tx,ty;
        }

        static Fit Register(Layer model,Layer image,Box photo,int w,int h,bool local=false)
        {
            var bounds=Box.Empty;
            for(int i=0;i<model.id.Length;i++)if(model.id[i]!=0)bounds.Add(i,Size);
            var fit=new Fit();
            if(bounds.Width<1||bounds.Height<1)return fit;
            float ratio=(float)Math.Max(photo.Width,photo.Height)/Math.Max(bounds.Width,bounds.Height);
            if(Math.Abs(bounds.Width*ratio-photo.Width)+Math.Abs(bounds.Height*ratio-photo.Height)>
                .23f*Math.Max(photo.Width,photo.Height))return fit;
            fit.ratio=ratio;
            fit.tx=(photo.x+photo.r-ratio*(bounds.x+bounds.r))*.5f;
            fit.ty=(photo.y+photo.t-ratio*(bounds.y+bounds.t))*.5f;
            if(local)fit.loss=new float[Size*Size];
            float loss=0;int count=0;
            for(int i=0;i<model.id.Length;i++){
                int x=(int)Math.Round((i%Size)*ratio+fit.tx),y=(int)Math.Round((i/Size)*ratio+fit.ty);
                int j=y*w+x;
                bool seen=x>=0&&x<w&&y>=0&&y<h&&image.id[j]!=0;
                bool expected=model.id[i]!=0;
                if(!seen&&!expected)continue;
                float e=seen!=expected?1:Math.Min(.93f,Difference(model.rgb[i],image.rgb[j])/475f);
                if(local)fit.loss[i]=e;
                loss+=e;
                count++;
            }
            if(count>0)fit.cost=loss/count;
            return fit;
        }

        // Draw the inferred footprint in photo coordinates. For a missing part,
        // mark the empty slot. For a displaced part, outline its estimated current pose.
        byte[] PhotoMask(PartReading reading,Fit fit,int width,int height)
        {
            if(fit.ratio<=0)return null;
            int target=added[reading.target];
            var layer=reference;
            if(reading.variant>1){
                layer=Render(Size,target);
                foreach(int index in Members(reading.target))Draw(layer,index,reading.variant);
            }
            var mask=new bool[width*height];
            int visible=0;
            var footprint=Box.Empty;
            for(int y=0;y<height;y++)for(int x=0;x<width;x++){
                int rx=(int)Math.Round((x-fit.tx)/fit.ratio),ry=(int)Math.Round((y-fit.ty)/fit.ratio);
                if(rx<0||ry<0||rx>=Size||ry>=Size||layer.id[ry*Size+rx]!=target+1)continue;
                mask[y*width+x]=true;visible++;footprint.Add(y*width+x,width);
            }
            if(visible<10)return null;
            reading.x=(float)footprint.x/width;reading.y=1-(float)(footprint.t+1)/height;
            reading.w=(float)footprint.Width/width;reading.h=(float)footprint.Height/height;
            int rim=Math.Max(2,Math.Max(width,height)/85);
            var overlay=new byte[mask.Length*4];
            for(int y=0;y<height;y++)for(int x=0;x<width;x++){
                int k=y*width+x;
                bool inside=mask[k],edge=false;
                int radius=inside?rim:Math.Max(1,rim/2);
                for(int d=1;d<=radius&&!edge;d++){
                    edge=(x>=d&&mask[k-d]!=inside)||(x+d<width&&mask[k+d]!=inside)||
                        (y>=d&&mask[k-d*width]!=inside)||(y+d<height&&mask[k+d*width]!=inside);
                }
                if(!edge&&!inside)continue;
                overlay[k*4]=255;
                overlay[k*4+1]=(byte)(inside?97:255);
                overlay[k*4+2]=(byte)(inside?14:255);
                overlay[k*4+3]=(byte)(edge?250:reading.variant==1?72:23);
            }
            return overlay;
        }

        public PartReading Inspect(byte[] rgb,int w,int h)
        {
            var result=new PartReading{target=focus,total=added.Length};
            Box photo;
            var image=Segment(rgb,w,h,out photo);
            if(image==null){
                result.tip="작품 전체와 단색 배경이 보이게 찍어 주세요. 빈 사진은 누락으로 판단하지 않아요.";
                return result;
            }
            var baseline=Register(reference,image,photo,w,h,true);
            var alternate=new Layer(Size);
            Fit match=baseline;
            float strongest=0;
            bool uncertain=false;
            for(int target=0;target<added.Length;target++){
                int idx=added[target];
                var area=Box.Empty;
                int pixels=reference.Count(idx);
                if(pixels<26)continue;
                result.visible++;
                var context=Render(Size,idx);
                int distinct=0;
                for(int i=0;i<reference.id.Length;i++)if(reference.id[i]==idx+1){
                    area.Add(i,Size);
                    if(context.id[i]==0||Difference(reference.rgb[i],context.rgb[i])>90)distinct++;
                }
                if(distinct<16) {if(target==focus)uncertain=true;result.visible--;continue;}
                float best=baseline.cost,second=1;
                int chosen=0;
                Fit winner=baseline;
                for(int variant=1;variant<=8;variant++) {
                    if(parts.Length==1 && variant<6)continue;
                    alternate.ResetFrom(context);
                    if(variant!=1)foreach(int i in Members(target))Draw(alternate,i,variant);
                    alternate.Outline();
                    var fit=Register(alternate,image,photo,w,h);
                    if(fit.cost<best){
                        second=best;best=fit.cost;chosen=variant;winner=fit;
                    } else second=Math.Min(second,fit.cost);
                }
                // Compare the improvement to the projected area of this particular brick.
                float fraction=(float)pixels/Math.Max(1,reference.id.Length);
                float improvement=(baseline.cost-best)/fraction;
                float margin=(second-best)/fraction;
                float local=0;
                if(baseline.loss!=null){
                    for(int i=0;i<reference.id.Length;i++)if(reference.id[i]==idx+1)local+=baseline.loss[i];
                    local/=pixels;
                }else local=1;
                if(local>.26f || (chosen!=0 && improvement>.045f))uncertain=true;
                if(chosen==0||baseline.cost<.0005f||best>.22f||improvement<.32f||margin<.09f||local<.17f||improvement<=strongest)continue;
                strongest=improvement;match=winner;
                result.target=target;result.variant=chosen;
                result.state=chosen==1?"missing":chosen<=5?"misplaced":"rotated";
                result.tip=chosen==1?"표시한 자리에 부품이 있는지 살펴보세요. 없으면 3D 안내에 맞춰 끼워 주세요.":
                    chosen<=5?"부품이 한 칸 어긋난 모습과 비슷해요. 분리한 뒤 표시한 자리에 맞춰 보세요.":
                    "부품의 방향이 달라 보여요. 분리한 뒤 돌기와 모서리 방향을 3D와 맞춰 주세요.";
                result.x=Math.Max(0,(area.x*winner.ratio+winner.tx-4)/w);
                result.y=Math.Max(0,1-(area.t*winner.ratio+winner.ty+4)/h);
                result.w=Math.Min(1-result.x,(area.Width*winner.ratio+8)/w);
                result.h=Math.Min(1-result.y,(area.Height*winner.ratio+8)/h);
            }
            if(result.variant!=0)result.outline=PhotoMask(result,match,w,h);
            if(result.variant==0){
                if(result.visible==0||reference.Count(added[focus])<26)
                    result.tip="선택한 부품이 가려져 있거나 너무 작아요. 3D에서 위치를 확인해 주세요.";
                else if(baseline.cost>.24f||uncertain)
                    result.tip="부품을 구분하기 어려워요. 기준 그림과 각도를 맞추고 손과 그림자를 치워 주세요.";
                else {
                    result.state="similar";
                    result.tip="사진에서 보이는 부품은 기준과 비슷해요. 가려진 면과 결합 상태는 직접 확인해 주세요.";
                }
            }
            return result;
        }
    }
}
