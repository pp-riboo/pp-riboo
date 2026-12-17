#include "scan86.cpp"
// Draw the actual part mesh at the recovered camera pose. The separated/exploded
// position is purely explanatory. Final placement is depth-tested against the clean
// model to avoid painting over foreground pieces. Output is bottom-up RGBA for Unity.
namespace R86 {
static inline void paint86(U8*rgba,int i,int r,int g,int b,int a){
    int j=4*((383-i/384)*384+i%384);
    rgba[j]=r;rgba[j+1]=g;rgba[j+2]=b;rgba[j+3]=a;
}
static inline U8 tone(float v){return U8(clamp(v,0,255));}
static bool at(const int*ids,int site,int x,int y){
    return (unsigned)x<384&&(unsigned)y<384&&ids[x+y*384]==site;
}
static int outline86(const int*ids,int site,U8*rgba,int style,float*xout){
    int minx=384,maxx=0,miny=384,maxy=0,n=0;
    for(int i=0;i<147456;i++){
        int y=i/384,x=i%384;
        bool inside=ids[i]==site;
        bool edge=false,halo=false;
        if(inside){
            minx=imin(minx,x);maxx=imax(maxx,x);miny=imin(miny,y);maxy=imax(maxy,y);n++;
        }
        for(int j=0;j<4;j++){
            int dx=j==0?1:j==1?-1:0,dy=j==2?1:j==3?-1:0;
            edge|=inside!=at(ids,site,x+dx,y+dy);
            halo|=inside!=at(ids,site,x+dx*2,y+dy*2);
        }
        int red=style==1?255:style==2?5:0,green=style==1?77:style==2?169:119,blue=style==1?28:style==2?113:244;
        if(edge)paint86(rgba,i,red,green,blue,255);
        else if(halo&&!inside)paint86(rgba,i,255,255,255,230);
        else if(inside)paint86(rgba,i,red,green,blue,style==1?71:53);
        else paint86(rgba,i,0,0,0,0);
    }
    xout[0]=float(minx);xout[1]=float(miny);xout[2]=float(maxx);xout[3]=float(maxy);
    return n;
}
static inline V minus86(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static float light86(V a,V b,V c){
    V e=minus86(b,a),f=minus86(c,a);
    V g={e.y*f.z-e.z*f.y,e.z*f.x-e.x*f.z,e.x*f.y-e.y*f.x};
    if(g.z>0)g={-g.x,-g.y,-g.z};
    float mag=1.f/maxf(.000000001f,root(g.x*g.x+g.y*g.y+g.z*g.z));
    return clamp((-.35f*g.x-.74f*g.y-.57f*g.z)*mag+.16f,0,1.14f);
}
static int animate(const float*v,int nv,const int*t,int nt,const Pose&p,int slot,
   const int*ids,const float*color,float progress,float*mem,U8*rgba,float*h){
    V*pos=(V*)mem;V*proj=(V*)(mem+nv);float*depth=mem+nv*2;
    float cx=(h[0]+h[2]+1)*.5f,cy=(h[1]+h[3]+1)*.5f;
    // Approach from the less crowded edge, with a small perspective lift.
    float dx=clamp((192-cx)*.26f,-35.f,35.f),dy=(cy<94.f?65.f:-65.f);
    float t0=clamp(progress);float move=1.f-t0*t0*(3.f-2.f*t0);
    float inv=1.f/(384*p.scale);
    float xoff=move*(dx*inv),yoff=move*(dy*inv),zoff=-move*.04f;
    h[4]=move*dx;h[5]=move*dy;
    auto verts=(const V*)v;
    for(int i=0;i<nv/3;i++){
        V q=p.rot(verts[i]);
        q.x+=xoff;q.y+=yoff;q.z+=zoff;
        float z=1.f/maxf(.08f,1+q.z*p.invz);
        pos[i]=q;
        proj[i]={384*(.5f+(q.x*p.scale+p.ox)*z),384*(.5f+(q.y*p.scale+p.oy)*z),z};
    }
    for(int i=0;i<147456;i++)depth[i]=0;
    for(int f=0;f<nt;f+=3){
        int i=t[f],j=t[f+1],k=t[f+2];
        if((unsigned)i>=(unsigned)(nv/3)||(unsigned)j>=(unsigned)(nv/3)||(unsigned)k>=(unsigned)(nv/3))return -7;
        V a=proj[i],b=proj[j],c=proj[k];
        float x1=b.x-a.x,y1=b.y-a.y,x2=c.x-a.x,y2=c.y-a.y;
        float area=x1*y2-x2*y1;if(absf(area)<.00001f)continue;
        int l=imax(0,int(minf(a.x,minf(b.x,c.x))+.5f)),r=imin(383,int(maxf(a.x,maxf(b.x,c.x))-.5f));
        int u=imax(0,int(minf(a.y,minf(b.y,c.y))+.5f)),d=imin(383,int(maxf(a.y,maxf(b.y,c.y))-.5f));
        if(d<u||r<l)continue;
        float brightness=light86(pos[i],pos[j],pos[k]);float scale=.54f+.54f*brightness,extra=7.f+11*brightness+20*sq(sq(brightness*.91f));
        int red=tone(color[0]*scale+extra),green=tone(color[1]*scale+extra),blue=tone(color[2]*scale+extra);
        for(int y=u;y<=d;y++)for(int x=l;x<=r;x++){
            int m=y*384+x;float ax=x+.5f-a.x,ay=y+.5f-a.y;
            float m1=(y2*ax-x2*ay)/area,m2=(x1*ay-y1*ax)/area;
            if(m1<-.00001f||m2<-.00001f||m1+m2>1.00001f)continue;
            float z=a.z+m1*(b.z-a.z)+m2*(c.z-a.z);
            if(z<=depth[m])continue;
            float visibility=ids[m]==slot?1.f:clamp(move*7.f);
            if(visibility<.03f)continue;
            depth[m]=z;
            paint86(rgba,m,red,green,blue,ir(visibility*238));
        }
    }
    for(int y=1;y<=382;y++)for(int x=1;x<=382;x++){
        int i=y*384+x;
        if(depth[i]&&(!depth[i-384]||!depth[i+384]||!depth[i-1]||!depth[i+1]))
            paint86(rgba,i,move<.05f?7:238,move<.05f?181:248,move<.05f?131:255,255);
    }
    return 1;
}
}
EX int guide86(const float*point,int nv,const int*index,int nt,const float*camera,int nc,const int*ids,int ni,
               const float*color,int nr,int site,float progress,float*mem,int n,U8*rgba,int no,float*view,int nd){
    if(!mem||!camera||!point||!index||!ids||!color||!rgba||!view||nv<9||nt<3||nv>1150000||nt>1800000||
       nv%3||nt%3||n<2*nv+147456||nc<13||ni<147456||nr!=3||nd<6||site<1||site>512||no!=589824)return -12;
    Pose p;unpack(camera,p);if(!safe_pose(p))return -13;
    int count=R86::outline86(ids,site,rgba,progress< -1.5f?2:progress<0?1:0,view);
    if(count<8||progress<0)return count;
    int rc=R86::animate(point,nv,index,nt,p,site,ids,color,progress,mem,rgba,view);
    return rc<0?rc:count;
}
