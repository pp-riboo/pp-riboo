#include "align84.cpp"
namespace R84 {
struct Hit {float z,otherZ;int id,rear;};
struct AtlasMesh {
    const V* vertices;
    const int* tris;
    int points,faces,parts;
    const float* colors;
    bool setup(const U8*atlas,int len,const float*xyz,int num,const int*tri,int nt){
        if(!atlas||!xyz||!tri||len<16||num%3||nt%4||nt<=0||num<=0||nt>2400000||num>4000000)return false;
        parts=((const int*)atlas)[2];
        if(parts<1||parts>512||len<16+12*(parts+1))return false;
        colors=(const float*)(atlas+16);
        vertices=(const V*)xyz;points=num/3;tris=tri;faces=nt/4;
        for(int j=0;j<nt;j+=4){
            if((unsigned)tri[j]>=(unsigned)points||(unsigned)tri[j+1]>=(unsigned)points||
               (unsigned)tri[j+2]>=(unsigned)points||tri[j+3]<1||tri[j+3]>parts)return false;
        }
        for(int j=0;j<num;j++)if(!(xyz[j]>-.51f&&xyz[j]<.51f))return false;
        return true;
    }
    void paint(const Pose&cam,int side,V*proj,Hit*dst,bool peel=false)const{
        for(int i=0;i<points;i++)proj[i]=cam.uv(vertices[i],float(side));
        for(int i=0;i<side*side;i++)dst[i]={0,0,0,0};
        for(int f=0;f<faces;f++){
            const int*t=tris+4*f;int id=t[3];
            V a=proj[t[0]],b=proj[t[1]],c=proj[t[2]];
            float x1=b.x-a.x,y1=b.y-a.y,x2=c.x-a.x,y2=c.y-a.y;
            float det=x1*y2-y1*x2;
            if(absf(det)<1.e-5f)continue;
            int left=imax(0,int(minf(a.x,minf(b.x,c.x))+.5f));
            int right=imin(side-1,int(maxf(a.x,maxf(b.x,c.x))-.5f));
            int top=imax(0,int(minf(a.y,minf(b.y,c.y))+.5f));
            int bot=imin(side-1,int(maxf(a.y,maxf(b.y,c.y))-.5f));
            if(right<left||bot<top)continue;
            float inv=1.f/det;float bx=y2*inv,by=-x2*inv,cx=-y1*inv,cy=x1*inv;
            float z1=b.z-a.z,z2=c.z-a.z;
            for(int y=top;y<=bot;y++){
                float dy=y+.5f-a.y;
                float u=bx*(left+.5f-a.x)+by*dy,v=cx*(left+.5f-a.x)+cy*dy;
                for(int x=left;x<=right;x++,u+=bx,v+=cx){
                    if(u<-.00005f||v<-.00005f||u+v>1.00005f)continue;
                    auto &h=dst[y*side+x];float z=a.z+u*z1+v*z2;
                    if(z>h.z){
                        if(peel&&h.id!=id){h.otherZ=h.z;h.rear=h.id;}
                        h.z=z;h.id=id;
                    }else if(peel&&id!=h.id&&z>h.otherZ){h.otherZ=z;h.rear=id;}
                }
            }
        }
    }
};
static void unpack(const float *ptr,Pose&p){
    for(int k=0;k<9;k++)p.x[k]=ptr[k];
    p.ox=ptr[9];p.oy=ptr[10];p.scale=ptr[11];p.invz=ptr[12];
}
static void pack(float*ptr,const Pose&p){
    for(int k=0;k<9;k++)ptr[k]=p.x[k];
    ptr[9]=p.ox;ptr[10]=p.oy;ptr[11]=p.scale;ptr[12]=p.invz;
}
static bool safe_pose(const Pose&p){
    for(int k=0;k<9;k++)if(!(absf(p.x[k])<=1.005f))return false;
    return absf(p.ox)<1.f&&absf(p.oy)<1.f&&p.scale<8.f&&p.scale>.005f&&p.invz>.01f&&p.invz<1.55f;
}
static float rate(const Hit*buf,const Object&o,const Feature*palette,float &dice){
    float sum=0,mass=0,n=0;
    for(int i=0;i<16384;i++){
        int k=buf[i].id;
        if(!k)continue;
        auto a=o.im[i];n+=1;
        sum+=a.p*(1.f-.65f*error(a.f,palette[k]));
        mass+=a.p;
    }
    dice=2*mass/(n+o.n);
    return 2*sum/(n+o.n);
}
struct Linear {
    float h[7][8];int n;
    void init(){
        n=0;
        for(int i=0;i<7;i++)for(int k=0;k<8;k++)h[i][k]=0;
    }
    void add(float *j,float y,float w){
        n++;
        for(int i=0;i<7;i++){
            float a=j[i]*w;
            for(int k=i;k<7;k++)h[i][k]+=a*j[k];
            h[i][7]+=a*y;
        }
    }
    Pose solve(Pose p){
        if(n<20)return p;
        const float damping[]={.00016f,.00030f,.00030f,.0013f,.0013f,.00024f,.000055f};
        for(int i=0;i<7;i++){
            h[i][i]+=damping[i]*n+.001f;
            for(int j=i+1;j<7;j++)h[j][i]=h[i][j];
        }
        for(int i=0;i<7;i++){
            float q=1.f/h[i][i];
            for(int j=i;j<8;j++)h[i][j]*=q;
            for(int j=0;j<7;j++)if(i!=j){
                float f=h[j][i];for(int k=i;k<8;k++)h[j][k]-=f*h[i][k];
            }
        }
        for(int i=0;i<7;i++){
            float lim=i<3?.113f:i<5?.047f:i==5?.11f:.18f;
            p=p.moved(i,clamp(h[i][7]*1.22f,-lim,lim));
        }
        return p;
    }
};
static inline float affinity(Pixel p,int id,const Feature*palette){
    return !id?1.f-p.p:p.p*(1.f-.93f*error(p.f,palette[id]));
}
static Pose contour(const Pose&cam,const Hit*buf,const Object&o,const Feature*palette,int radius){
    Linear system;system.init();
    for(int k=0;k<2;k++){
        int step=k?128:1;
        for(int i=0;i<16384-step;i++){
            int ax=k?i/128:i%128;
            if(ax<=radius||ax>=126-radius)continue;
            int l=buf[i].id,r=buf[i+step].id;
            if(l==r)continue;
            bool outer=!l||!r;
            if(!outer&&error(palette[l],palette[r])<.20f)continue;
            int use=(buf[i].z>buf[i+step].z)?i:i+step;
            float iz=buf[use].z;if(iz<=.05f)continue;
            // Fit a one-dimensional boundary along each image axis. Sub-pixel weighted
            // displacement is robust to broad, antialiased or partially occluded edges.
            float best=0,sum=0,shift=0;
            for(int b=-radius;b<=radius;b++){
                const Pixel aa=o.im[i+b*step],bb=o.im[i+(b+1)*step];
                float gap=affinity(aa,l,palette)-affinity(aa,r,palette)+affinity(bb,r,palette)-affinity(bb,l,palette);
                if(gap<=.023f)continue;
                float d=gap*gap/(1.f+2.4f*b*b/(radius*radius));
                best=maxf(best,d);sum+=d;shift+=b*d;
            }
            if(sum<.004f)continue;
            shift/=sum;
            float w=minf(1.f,root(best))*(outer?1.f:.88f)/(1.f+sq(shift/radius));
            float u=((i%128)+(k?.5f:1.f))/128.f-.5f,v=((i/128)+(k?1.f:.5f))/128.f-.5f;
            float x=(u/iz-cam.ox)/cam.scale,y=(v/iz-cam.oy)/cam.scale,z=(1.f/iz-1.f)/cam.invz;
            float f=cam.scale*iz,proj=k?v:u;
            float j[]={f*(k?x:-y), (k?-f*z:0.f)-proj*iz*cam.invz*y, (k?0.f:f*z)+proj*iz*cam.invz*x,
                       k?0.f:iz,k?iz:0.f,f*(k?y:x),-proj*z*iz};
            system.add(j,shift/128.f,w);
        }
    }
    return system.solve(cam);
}
static int refine84(const Object&o,const AtlasMesh&mesh,const float*input,int n,float*mem,float*output,int limit){
    auto palette=(Feature*)mem;
    for(int i=0;i<=mesh.parts;i++)palette[i]=feature(mesh.colors[i*3],mesh.colors[i*3+1],mesh.colors[i*3+2]);
    V*proj=(V*)(mem+2400);Hit*buffer=(Hit*)(proj+mesh.points);
    float ranks[6];int which[6];
    for(int i=0;i<n;i++){
        int j=i;
        for(;j>0&&input[20*i+13]>input[20*which[j-1]+13];j--)which[j]=which[j-1];
        which[j]=i;
    }
    for(int i=0;i<n;i++){
        int ix=which[i];Pose p;unpack(input+ix*20,p);
        Pose chosen=p;float best=-1,dice=0;
        int tries=i<limit?6:1;
        for(int j=0;j<tries;j++){
            if(!safe_pose(p))return -9;
            mesh.paint(p,128,proj,buffer);
            float cover=0,score=rate(buffer,o,palette,cover);
            if(score>best){chosen=p;best=score;dice=cover;}
            if(j+1<tries)p=contour(p,buffer,o,palette,j==0?6:j==1?5:j<4?3:2);
        }
        ranks[i]=best;
        float*row=output+20*i;
        pack(row,chosen);
        row[13]=best;row[14]=input[20*ix+13];row[15]=dice;row[16]=o.n;
        row[17]=float(tries);row[18]=float(ix);row[19]=input[20*ix+19];
    }
    for(int i=0;i<n-1;i++)for(int k=i+1;k<n;k++)if(output[20*k+13]>output[20*i+13]){
        for(int j=0;j<20;j++){float tmp=output[20*i+j];output[20*i+j]=output[20*k+j];output[20*k+j]=tmp;}
    }
    return n;
}
}
using namespace R84;
EX int fine84(const U8*atlas,int len,const float*vertices,int nv,const int*tris,int nt,const U8*rgb,int np,
              const float*mask,int nmask,const float*input,int nin,float*mem,int count,float*output,int size,int limit){
    if(!mem||!input||!mask||!output||!rgb||nin<20||nin>120||nin%20||size<nin||count<220000+nv||np!=49152||nmask!=16384||limit<1||limit>6)return -5;
    AtlasMesh g;if(!g.setup(atlas,len,vertices,nv,tris,nt))return -6;
    Object o;if(!o.prepare(rgb,mask,mem))return 0;
    return refine84(o,g,input,nin/20,mem+120000,output,limit);
}
EX int draw84(const U8*atlas,int len,const float*vertices,int nv,const int*tris,int nt,const float*cam,int np,
              float*mem,int count,int*ids,int size,int side){
    if(!cam||!mem||!ids||np<13||side<16||side>384||count<4*side*side+nv||size<2*side*side)return -5;
    AtlasMesh mesh;if(!mesh.setup(atlas,len,vertices,nv,tris,nt))return -6;
    Pose p;unpack(cam,p);if(!safe_pose(p))return -7;
    auto h=(Hit*)(mem+nv);
    mesh.paint(p,side,(V*)mem,h,true);
    for(int i=0;i<side*side;i++){ids[i]=h[i].id;ids[i+side*side]=h[i].rear;}
    return 0;
}
