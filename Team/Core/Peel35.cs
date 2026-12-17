// Pair the nearest surface and the first surface of a different part.
// Inputs are camera-projected triangle vertices (u,v,reciprocal Z) and per-face ownership.
// No file or network operations. Independent of the assembly answer and reference colors.
using System;
using System.IO;
internal static class Peel35 {
    static float Side(float ax,float ay,float bx,float by,float x,float y) {
        return (bx-ax)*(y-ay)-(by-ay)*(x-ax);
    }
    static byte[] Exact(BinaryReader reader,int n) {
        byte[] b=reader.ReadBytes(n);
        if(b.Length!=n) throw new EndOfStreamException();
        return b;
    }
    static void Main() {
        using(var input=new BinaryReader(new BufferedStream(Console.OpenStandardInput(),65536)))
        using(var output=new BinaryWriter(new BufferedStream(Console.OpenStandardOutput(),65536))) {
            while(true) {
                int n;
                try {n=input.ReadInt32();} catch(EndOfStreamException) {return;}
                int m=input.ReadInt32();
                if(n<4||n>1024||m<1||m>750000)return;
                float[] data=new float[9*m];
                int[] owner=new int[m+1];
                Buffer.BlockCopy(Exact(input,36*m),0,data,0,36*m);
                Buffer.BlockCopy(Exact(input,4*m),0,owner,4,4*m);
                int size=n*n;
                float[] depth=new float[size*2];
                int[] faces=new int[size*2];
                for(int j=0;j<m;j++){
                    int h=j*9;
                    float ax=data[h],ay=data[h+1],az=data[h+2];
                    float bx=data[h+3],by=data[h+4],bz=data[h+5];
                    float cx=data[h+6],cy=data[h+7],cz=data[h+8];
                    float den=Side(ax,ay,bx,by,cx,cy);
                    if(Math.Abs(den)<1e-8f)continue;
                    int who=owner[j+1];
                    if(who<=0)return;
                    int x0=Math.Max(0,(int)Math.Floor(Math.Min(ax,Math.Min(bx,cx))));
                    int x1=Math.Min(n-1,(int)Math.Ceiling(Math.Max(ax,Math.Max(bx,cx))));
                    int y0=Math.Max(0,(int)Math.Floor(Math.Min(ay,Math.Min(by,cy))));
                    int y1=Math.Min(n-1,(int)Math.Ceiling(Math.Max(ay,Math.Max(by,cy))));
                    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++) {
                        float u=Side(bx,by,cx,cy,x+.5f,y+.5f)/den;
                        float v=Side(cx,cy,ax,ay,x+.5f,y+.5f)/den;
                        float w=1f-u-v;
                        if(u<-.000015f||v<-.000015f||w<-.000015f)continue;
                        int index=y*n+x;
                        float z=u*az+v*bz+w*cz;
                        int present=owner[faces[index]];
                        if(z>depth[index]) {
                            if(present!=who){
                                depth[index+size]=depth[index];
                                faces[index+size]=faces[index];
                            }
                            depth[index]=z;
                            faces[index]=j+1;
                        }else if(present!=who&&z>depth[index+size]) {
                            depth[index+size]=z;
                            faces[index+size]=j+1;
                        }
                    }
                }
                byte[] buf=new byte[size*8];
                Buffer.BlockCopy(faces,0,buf,0,buf.Length);
                output.Write(buf);
                output.Flush();
            }
        }
    }
}
