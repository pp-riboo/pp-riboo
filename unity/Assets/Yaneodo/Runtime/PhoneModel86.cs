using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Runtime.InteropServices;
using UnityEngine;

namespace Yaneodo {
    [Serializable] public sealed class PhoneIndex86 {
        public int version;
        public bool flip;
        public float cutoff;
        public GuideRow81[] items;
        public string[] practice;
    }
    // Keep the RGB that was actually scored. No access to EXIF, original names,
    // photo library locations or the network is needed in this assembly.
    public static class Frame86 {
        public const int Side=384, Pixels=Side*Side;
        public static byte[] Fit(Color32[] src,int w,int h,bool square=false,byte[] reusable=null){
            if(w<24||h<24||w>8192||h>8192||src==null||src.Length!=w*h)throw new InvalidDataException();
            int row=w,offset=0;
            if(square){
                int side=Math.Min(w,h);
                offset=((h-side)/2)*row+(w-side)/2;
                w=h=side;
            }
            var dst=reusable!=null&&reusable.Length==Pixels*3?reusable:new byte[Pixels*3];
            if(reusable!=null&&w!=h)Array.Clear(dst,0,dst.Length);
            double scale=(double)Side/Math.Max(w,h);
            int nw=Math.Max(1,(int)Math.Round(w*scale)),nh=Math.Max(1,(int)Math.Round(h*scale));
            int l=(Side-nw)/2,b=(Side-nh)/2;
            // Area filtering on reduction, and bilinear interpolation on enlargement.
            for(int y=0;y<nh;y++){
                double y0=(double)y*h/nh,y1=(double)(y+1)*h/nh;
                if(scale>1){double mid=.5*(y0+y1);y0=Math.Max(0,mid-.5);y1=Math.Min(h,mid+.5);}
                for(int x=0;x<nw;x++){
                    double x0=(double)x*w/nw,x1=(double)(x+1)*w/nw;
                    if(scale>1){double mid=.5*(x0+x1);x0=Math.Max(0,mid-.5);x1=Math.Min(w,mid+.5);}
                    double r=0,g=0,blue=0,total=0;
                    for(int sy=(int)y0;sy<y1;sy++)for(int sx=(int)x0;sx<x1;sx++){
                        var c=src[offset+(h-sy-1)*row+sx];
                        double f=(Math.Min(sy+1,y1)-Math.Max(sy,y0))*(Math.Min(sx+1,x1)-Math.Max(sx,x0));
                        r+=f*c.r;g+=f*c.g;blue+=f*c.b;total+=f;
                    }
                    int n=((y+b)*Side+x+l)*3;
                    dst[n]=(byte)(r/total+.5);dst[n+1]=(byte)(g/total+.5);dst[n+2]=(byte)(blue/total+.5);
                }
            }
            return dst;
        }
        public static Texture2D FromRGB(byte[] pixels,Texture2D target=null){
            if(pixels==null||pixels.Length!=Pixels*3)throw new InvalidDataException();
            var tex=target??new Texture2D(Side,Side,TextureFormat.RGB24,false);
            var buf=tex.GetRawTextureData<byte>();
            for(int i=0;i<pixels.Length;i+=Side*3)
                Unity.Collections.NativeArray<byte>.Copy(pixels,i,buf,pixels.Length-i-Side*3,Side*3);
            tex.Apply(false,false);tex.wrapMode=TextureWrapMode.Clamp;return tex;
        }
        public static Texture2D FromRGBA(byte[] bytes,Texture2D target=null){
            if(bytes==null)return null;
            var t=target??new Texture2D(Side,Side,TextureFormat.RGBA32,false);
            t.LoadRawTextureData(bytes);t.Apply(false,false);t.wrapMode=TextureWrapMode.Clamp;return t;
        }
    }

    public sealed class PhoneMesh86 {
        public readonly AssemblyScene scene;
        public readonly GuideRow81 entry;
        public readonly byte[] atlas;
        public readonly float[] points;
        public readonly int[] slots,indices,start;
        public PhoneMesh86(AssemblyScene s,GuideRow81 row,byte[] data){
            if(!Reference81.Aligned(row,s)||s.Joined||data==null||data.Length<16||
               BitConverter.ToInt32(data,8)!=s.parts.Length)throw new InvalidDataException();
            scene=s;entry=row;atlas=data;
            slots=(int[])row.slots.Clone();
            for(int i=0;i<slots.Length;++i)if(row.uncertain[i])slots[i]=-slots[i];
            int nv=0,nt=0;
            var lo=new double[]{double.MaxValue,double.MaxValue,double.MaxValue};
            var hi=new double[]{double.MinValue,double.MinValue,double.MinValue};
            foreach(var part in s.parts){
                if(part.v.Length%3!=0||part.t.Length%3!=0)throw new InvalidDataException();
                nv+=part.v.Length;nt+=part.t.Length/3;
                for(int j=0;j<part.v.Length;j++){
                    int k=j%3;double value=k==1?-part.v[j]:part.v[j];
                    lo[k]=Math.Min(lo[k],value);hi[k]=Math.Max(hi[k],value);
                }
            }
            double diag=0;
            for(int i=0;i<3;i++)diag+=(hi[i]-lo[i])*(hi[i]-lo[i]);
            diag=Math.Sqrt(diag);
            if(!(diag>0)||nv>1060000||nt>600000)throw new InvalidDataException();
            start=new int[s.parts.Length];
            points=new float[nv];indices=new int[nt*4];
            int offset=0,face=0;
            for(int i=0;i<s.parts.Length;i++){
                var part=s.parts[i];start[i]=offset;
                for(int j=0;j<part.v.Length;j++){
                    int k=j%3;double value=k==1?-part.v[j]:part.v[j];
                    points[offset+j]=(float)((value-.5*(lo[k]+hi[k]))/diag);
                }
                for(int j=0;j<part.t.Length;j+=3){
                    for(int k=0;k<3;k++)indices[face++]=offset/3+part.t[j+k];
                    indices[face++]=i+1;
                }
                offset+=part.v.Length;
            }
        }
        public PhonePart86 Subject(int i){
            if(i<0||i>=slots.Length||slots[i]<1)throw new InvalidDataException();
            return Any(slots[i]);
        }
        public PhonePart86 Any(int position){
            if(position<1||position>scene.parts.Length)throw new InvalidDataException();
            int k=position-1;
            var part=scene.parts[k];
            var v=new float[part.v.Length];
            Array.Copy(points,start[k],v,0,v.Length);
            return new PhonePart86{xyz=v,indices=part.t,slot=position,rgb=Array.ConvertAll(part.color,c=>c*255f)};
        }
    }
    public sealed class PhonePart86 {
        public int slot;
        public int[] indices;
        public float[] xyz,rgb;
    }
    public sealed class Reading86 {
        public readonly float[] raw;
        public readonly int[] owners=new int[Frame86.Pixels*2],report=new int[8];
        public int State=>report[0];
        public int Index=>report[1];
        public int Seen=>report[2];
        public int Prompt=>report[6];
        public byte[] overlay;
        public bool Alert=>State==2||State==3;
        public bool HasWarning=>Alert||State==6||State==7;
        public bool Ready=>State==1||State==4;
        public Reading86(int count){raw=new float[20+32*count];}
        public int Visible(int slot){
            int n=0;for(int i=0;i<Frame86.Pixels;i++)if(owners[i]==slot)n++;return n;
        }
    }
    public sealed class Suggest86 {
        public string key;
        public float score;
        public byte[] thumbnail;
    }
    public sealed partial class PhoneModel86 {
        const string Lib="riboo84",Folder="Phone86/";
        [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)]
        static extern int read86(byte[] atlas,int na,float[] v,int nv,int[] t,int nt,byte[] mask,int nm,byte[] model,int nc,
            byte[] rgb,int np,int[] slots,int ns,[In,Out]float[] mem,int n,[Out]int[] ids,int ni,[Out]float[] raw,int no,int average);
        [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)]
        static extern int verdict86(float[] p,int n,int[] slots,int m,int prior,float cutoff,[Out]int[] result,int count);
        [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)]
        static extern int guide86(float[] v,int nv,int[] t,int nt,float[] pose,int nc,int[] ids,int ni,float[] rgb,int nr,
            int slot,float progress,[In,Out]float[] mem,int n,[Out]byte[] rgba,int no,[Out]float[] rect,int nd);
        [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)]
        static extern int start86(byte[] mask,int nm,byte[] rgb,int np,[In,Out]float[] mem,int count);
        [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)]
        static extern int rank86(byte[] atlas,int size,[In,Out]float[] mem,int count,[Out]float[] values,int len);
        [DllImport(Lib,CallingConvention=CallingConvention.Cdecl)]
        static extern int follow86(byte[] atlas,int na,float[] v,int nv,int[] t,int nt,byte[] mask,int nm,byte[] rgb,int np,
            float[] prior,int nc,[In,Out]float[] mem,int count,[Out]int[] ids,int ni,[Out]float[] output,int no,int seek);

        readonly float[] scratch=new float[1700000];
        readonly byte[] mask,weights,bundle,modelData;
        readonly Dictionary<string,GuideRow81> table=new Dictionary<string,GuideRow81>();
        readonly Dictionary<string,ArraySegment<byte>> deck=new Dictionary<string,ArraySegment<byte>>();
        readonly bool newer;
        readonly PhoneIndex86 index;
        public readonly string chapter;
        AssemblyLibrary library;
        public static byte[] ReadAsset(string name){
            var asset=Resources.Load<TextAsset>(name);
            if(asset==null)throw new InvalidDataException();
            var b=asset.bytes;Resources.UnloadAsset(asset);return b;
        }
        public static PhoneIndex86 Index(){
            var data=ReadAsset(Folder+"Index");
            var val=JsonUtility.FromJson<PhoneIndex86>(System.Text.Encoding.UTF8.GetString(data));
            if(val==null||val.version!=86||val.items==null||val.items.Length!=123||!(val.cutoff>=.55f&&val.cutoff<1))throw new InvalidDataException();
            var workshop=JsonUtility.FromJson<PhoneIndex86>(System.Text.Encoding.UTF8.GetString(ReadAsset("Kit88/Index")));
            if(workshop==null||workshop.version!=88||workshop.items==null||workshop.items.Length!=543||workshop.practice==null)
                throw new InvalidDataException();
            var rows=new List<GuideRow81>(val.items);
            rows.AddRange(workshop.items);
            var keys=new HashSet<string>(StringComparer.Ordinal);
            foreach(var row in rows)if(row==null||row.stage==null||!keys.Add(row.stage))throw new InvalidDataException();
            var examples=new List<string>(val.practice);examples.AddRange(workshop.practice);
            foreach(var k in examples)if(!keys.Contains(k))throw new InvalidDataException();
            val.items=rows.ToArray();val.practice=examples.ToArray();
            return val;
        }
        // Only call this constructor on the main thread. Subsequent work is independent of Unity.
        public PhoneModel86(string category,PhoneIndex86 idx){
            index=idx;chapter=category;
            bool kit=chapter.StartsWith("kit-",StringComparison.Ordinal);
            if(kit){
                int n;
                if(!int.TryParse(chapter.Substring(4),out n)||n<1||chapter!="kit-"+n.ToString(System.Globalization.CultureInfo.InvariantCulture)||
                   !Array.Exists(idx.items,item=>item.stage.StartsWith(chapter+"-",StringComparison.Ordinal)))throw new InvalidDataException();
            }
            dual88=SystemInfo.processorCount>=2&&SystemInfo.systemMemorySize>=1400;
            newer=kit||chapter=="truck"||chapter=="helicopter";
            if(!newer&&category!="car"&&category!="comet")throw new InvalidDataException();
            mask=ReadAsset(Folder+"Mask");weights=ReadAsset(Folder+"Compare");
            bundle=ReadAsset((kit?"Kit88/":Folder)+category);
            modelData=ReadAsset(kit?"Workshop/"+chapter.Substring(4):newer?Reference81.Folder+"Reference":"AssemblyParts");
            foreach(var entry in index.items)
                if(entry.stage.StartsWith(chapter+"-",StringComparison.Ordinal))table.Add(entry.stage,entry);
            using(var stream=new MemoryStream(bundle,false))
            using(var reader=new BinaryReader(stream)){
                if(reader.ReadInt32()!=table.Count)throw new InvalidDataException();
                for(int i=0;i<table.Count;i++){
                    string key=chapter+"-"+(i+1).ToString("D2",System.Globalization.CultureInfo.InvariantCulture);
                    int len=reader.ReadInt32();
                    if(!table.ContainsKey(key)||len<1||len>510000||stream.Position+len>bundle.Length)throw new InvalidDataException();
                    deck.Add(key,new ArraySegment<byte>(bundle,(int)stream.Position,len));stream.Position+=len;
                }
                if(stream.Position!=stream.Length)throw new InvalidDataException();
            }
        }
        byte[] Inflate(string key){
            var seg=deck[key];int bytes=16+12*(1+table[key].total)+146*3124;
            var result=new byte[bytes];
            using(var input=new MemoryStream(seg.Array,seg.Offset,seg.Count,false))
            using(var gzip=new GZipStream(input,CompressionMode.Decompress)){
                int n=0;
                while(n<bytes){int got=gzip.Read(result,n,bytes-n);if(got<1)throw new InvalidDataException();n+=got;}
                if(gzip.ReadByte()!=-1)throw new InvalidDataException();
            }
            return result;
        }
        public PhoneMesh86 FromReference(string key,AssemblyScene ready){
            return new PhoneMesh86(ready,table[key],Inflate(key));
        }
        public PhoneMesh86 Load(string key,bool prepare=true){
            if(library==null)library=newer?Reference81.Load(modelData):new AssemblyLibrary(modelData);
            var scene=library.Read(key,false);
            var mesh=new PhoneMesh86(scene,table[key],Inflate(key));
            if(prepare)scene.Prepare(-1);
            return mesh;
        }
        public Reading86 Check(PhoneMesh86 a,byte[] rgb,int prior=-1,bool maskPhoto=true){
            var p=new Reading86(a.slots.Length);
            lock(scratch){
                int rc=read86(a.atlas,a.atlas.Length,a.points,a.points.Length,a.indices,a.indices.Length,mask,mask.Length,
                    weights,weights.Length,rgb,rgb.Length,a.slots,a.slots.Length,scratch,scratch.Length,p.owners,p.owners.Length,p.raw,p.raw.Length,index.flip?1:0);
                if(rc<0||verdict86(p.raw,p.raw.Length,a.slots,a.slots.Length,prior,index.cutoff,p.report,8)!=0)throw new InvalidDataException();
                if(maskPhoto&&p.Index>=0&&(p.Alert||p.State==4||p.State==5))
                    p.overlay=Draw(a.Subject(p.Index),p,p.Alert?-1:-2);
            }
            return p;
        }
        // The same pose and the same frozen comparison network, evaluating one
        // explicitly chosen location. This never replaces the whole-step verdict.
        public Reading86 CheckSite87(PhoneMesh86 a,int position,byte[] rgb,bool repeat){
            if(position<1||position>a.scene.parts.Length||Array.IndexOf(a.slots,-position)>=0||
               rgb==null||rgb.Length!=Frame86.Pixels*3)throw new InvalidDataException();
            var p=new Reading86(1);
            var slots=new[]{position};
            lock(scratch){
                int rc=read86(a.atlas,a.atlas.Length,a.points,a.points.Length,a.indices,a.indices.Length,mask,mask.Length,
                    weights,weights.Length,rgb,rgb.Length,slots,1,scratch,scratch.Length,p.owners,p.owners.Length,p.raw,p.raw.Length,index.flip?1:0);
                if(rc<0||verdict86(p.raw,p.raw.Length,slots,1,repeat?0:-1,index.cutoff,p.report,8)!=0)throw new InvalidDataException();
                if((repeat&&p.Index!=0)||(p.Seen>0&&Math.Abs(p.raw[51]-position)>.01f))throw new InvalidDataException();
                if(p.raw[13]>=.60f&&p.raw[15]>=.79f&&p.Visible(position)>=32)
                    p.overlay=Draw(a.Any(position),p,p.Alert?-1f:p.Ready?-2f:1f);
            }
            return p;
        }
        public byte[] Draw(PhonePart86 part,Reading86 p,float progress,byte[] layer=null){
            var rgba=layer??new byte[Frame86.Pixels*4];var bounds=new float[6];
            lock(scratch){
                int n=guide86(part.xyz,part.xyz.Length,part.indices,part.indices.Length,p.raw,p.raw.Length,p.owners,p.owners.Length,part.rgb,3,
                       part.slot,progress,scratch,scratch.Length,rgba,rgba.Length,bounds,6);
                return n>=32?rgba:null;
            }
        }
        public bool Follow(PhoneMesh86 a,byte[] rgb,Reading86 old,Reading86 next,bool seek){
            lock(scratch){
                int n=follow86(a.atlas,a.atlas.Length,a.points,a.points.Length,a.indices,a.indices.Length,mask,mask.Length,rgb,rgb.Length,
                    old.raw,old.raw.Length,scratch,scratch.Length,next.owners,next.owners.Length,next.raw,next.raw.Length,seek?1:0);
                if(n<0)throw new InvalidDataException();
                return n==1;
            }
        }
#if UNITY_EDITOR
        // Coarse rank all steps, then verify up to eight independently with the complete mesh.
        public Suggest86[] ReferenceSearch88(byte[] rgb,Action<int,int> tick=null){
            var candidates=new List<Suggest86>();
            var results=new List<Suggest86>();
            int total=table.Count+Math.Min(8,table.Count),done=0;
            lock(scratch){
                int init=start86(mask,mask.Length,rgb,rgb.Length,scratch,scratch.Length);
                if(init<0)throw new InvalidDataException();
                if(init==0)return results.ToArray();
                var scores=new float[3];
                foreach(string key in deck.Keys){
                    var a=Inflate(key);
                    int n=rank86(a,a.Length,scratch,scratch.Length,scores,3);
                    if(n<0)throw new InvalidDataException();
                    if(n>0)candidates.Add(new Suggest86{key=key,score=scores[0]});
                    tick?.Invoke(++done,total);
                }
            }
            Comparison<Suggest86> order=(a,b)=>a.score==b.score?string.CompareOrdinal(a.key,b.key):b.score.CompareTo(a.score);
            candidates.Sort(order);
            for(int j=0;j<Math.Min(8,candidates.Count);j++){
                var row=candidates[j];var mesh=Load(row.key,false);
                var fit=Check(mesh,rgb,-1,false);
                if(fit.raw[13]>=.54f&&fit.raw[15]>=.69f){
                    row.score=fit.raw[13];results.Add(row);
                }
                tick?.Invoke(++done,total);
            }
            results.Sort(order);
            if(results.Count>3)results.RemoveRange(3,results.Count-3);
            foreach(var guess in results){
                var mesh=Load(guess.key);guess.thumbnail=mesh.scene.Preview(0,true);
            }
            return results.ToArray();
        }
#endif
    }
}
