#include "part85.cpp"
// Solve position without an image tag, a filename, a step label shortcut or a test mask.
// Coordinate system: CAD metres (x, -UnityY, z), centred by bounds and divided by diagonal.
namespace R84 {
struct C {float r,g,b;};
struct V {float x,y,z;};
struct Feature {float light,red,blue,energy;};
struct Pixel {Feature f;float p;};
struct Cloud { V v;Feature f; };
struct Pose {
    float x[9],ox,oy,scale,invz;
    inline V rot(V p)const{return {x[0]*p.x+x[3]*p.y+x[6]*p.z,x[1]*p.x+x[4]*p.y+x[7]*p.z,x[2]*p.x+x[5]*p.y+x[8]*p.z};}
    inline V uv(V p,float width)const{
        V q=rot(p);
        float z=1.f/(1.f+q.z*invz);
        return {width*(.5f+(q.x*scale+ox)*z),width*(.5f+(q.y*scale+oy)*z),z};
    }
    void twist(int k,float s,float c){
        int l=(k+1)%3;
        for(int j=0;j<9;j+=3){
            float a=x[j+k],b=x[j+l];x[j+k]=a*c-b*s;x[j+l]=a*s+b*c;
        }
    }
    Pose moved(int j,float amount)const {
        Pose q=*this;
        if(j<3)q.twist(j,amount,root(1.f-amount*amount));
        else if(j==3)q.ox+=amount;
        else if(j==4)q.oy+=amount;
        else if(j==5)q.scale*=1.f+amount;
        else q.invz=clamp(q.invz+amount,.05f,1.43f);
        return q;
    }
};
struct Coarse {float value,x,y,s,c,scale,ss;int ref;};
struct Candidate { Pose p;float score,raw,cover,sim,area,rotation;int ref; };
static inline Feature feature(float r,float g,float b){
    float light=(r+g+b)/3.f;
    float scale=1.f/(light+41.f);
    float rg=(r-g)*scale,bg=(b-g)*scale;
    return {light*.0065f,rg,bg,minf(1,absf(rg)+absf(bg))};
}
static float error(Feature a,Feature b){
    float space=(absf(a.red-b.red)+absf(a.blue-b.blue))*.6f;
    float value=absf(a.light-b.light);
    float signal=maxf(a.energy,b.energy);
    return minf(1.f,space+value*(1.f-.52f*signal));
}
struct Object {
    float x,y,r,n;
    Pixel *im;
    bool prepare(const U8*rgb,const float *m,float*memory){
        im=(Pixel*)memory;
        // Identify the main connected surface. Include nearby fragments but avoid
        // letting isolated points change the inferred centre, scale or angle.
        int *id=(int*)(im+16384);int *todo=id+16384;
        for(int i=0;i<16384;i++)id[i]=0;
        int tag=0,primary=0,lowx=0,lowy=0,highx=0,highy=0;
        float win=-1;
        for(int i=0;i<16384;i++){
            if(id[i]||!(m[i]>.43f))continue;
            int u=i%128,v=i/128,l=u,t=v,h=u,b=v;
            tag++;id[i]=tag;int tail=1;todo[0]=i;
            for(int k=0;k<tail;k++){
                int p=todo[k],px=p%128,py=p/128;
                l=imin(l,px);h=imax(h,px);t=imin(t,py);b=imax(b,py);
                for(int yy=imax(py-1,0);yy<=imin(py+1,127);yy++)for(int xx=imax(px-1,0);xx<=imin(px+1,127);xx++){
                    int j=yy*128+xx;
                    if(!id[j]&&m[j]>.43f){todo[tail++]=j;id[j]=tag;}
                }
            }
            float score=tail/(1.f+(sq(l+h-127)+sq(t+b-127))*.000052f);
            if(score>win){win=score;primary=tag;lowx=l;highx=h;lowy=t;highy=b;}
        }
        if(win<36)return false;
        float pad=5+imax(highx-lowx,highy-lowy)*.20f;
        float sx=0,sy=0,total=0,rr=0;
        for(int i=0;i<16384;i++){
            int u=i%128,v=i/128;
            float prob=clamp((m[i]-.13f)/.73f);
            if(u<lowx-pad||v<lowy-pad||u>highx+pad||v>highy+pad)prob=0;
            else if(id[i]!=primary&&id[i]!=0)prob*=.46f;
            float px=u+.5f,py=v+.5f;
            sx+=prob*px;sy+=prob*py;rr+=prob*(px*px+py*py);total+=prob;
            im[i]={feature(rgb[3*i],rgb[3*i+1],rgb[3*i+2]),prob};
        }
        if(total<48||total>15400)return false;
        x=sx/total;y=sy/total;r=root(rr/total-x*x-y*y);n=total;
        return r>=3.6f;
    }
};
static float length84(float s,float n,float factor,float total){
    return 2*s/(n+total/maxf(.001f,factor*factor));
}
static float scan84(const Object&o,const int*idx,int n,const Feature*palette,const U16*labels,const Coarse&t,int stride=1,float*shape=nullptr){
    float sum=0,mask=0;
    float scale=t.scale,cs=t.c*scale,sn=t.s*scale;
    for(int k=0;k<n;k+=stride){
        int i=idx[k];
        float a=float(i%32)-15.5f,b=float(i/32)-15.5f;
        int px=int(t.x+cs*a-sn*b),py=int(t.y+sn*a+cs*b);
        if((unsigned)px>=128||(unsigned)py>=128)continue;
        auto p=o.im[py*128+px];
        mask+=p.p;
        sum+=p.p*(1.f-.68f*error(p.f,palette[labels[i]]));
    }
    if(shape)*shape=length84(mask*stride,n,scale,o.n);
    return length84(sum*stride,n,scale,o.n);
}
static inline const U8*viewptr(const U8*base,int i){return base+i*(52+3072);}
static inline const U16*tags84(const U8*p){return (const U16*)(p+52);}
static Pose convert84(const U8*view,Coarse k){
    const float *m=(const float*)view;
    Pose p;
    for(int i=0;i<9;i++)p.x[i]=m[i];
    p.twist(0,k.s,k.c);
    p.invz=1.f/m[11];p.scale=k.scale*16.f*m[12]*p.invz/128;
    p.ox=k.x/128-.5f+p.scale*(m[9]*k.c-m[10]*k.s);
    p.oy=k.y/128-.5f+p.scale*(m[9]*k.s+m[10]*k.c);
    return p;
}
static int unpack84(const U8*p,Feature*palette,Cloud*cloud){
    const float*m=(const float*)p;
    auto label=tags84(p);
    const U8*depth=p+52+2048;
    int n=0;
    for(int i=0;i<1024;i++)if(label[i]){
        float z=(int(depth[i])-128)/220.f;
        float x=(float(i%32)-15.5f)*(z+m[11])/(16.f*m[12])-m[9];
        float y=(float(i/32)-15.5f)*(z+m[11])/(16.f*m[12])-m[10];
        V v={x*m[0]+y*m[1]+z*m[2],x*m[3]+y*m[4]+z*m[5],x*m[6]+y*m[7]+z*m[8]};
        cloud[n++]={v,palette[label[i]]};
    }
    return n;
}
static float warp84(const Object&o,const Cloud*c,int n,const Pose&p,const Pose&prior,float density){
    float sum=0;
    if(p.scale<.78f*prior.scale||p.scale>1.24f*prior.scale)return -2;
    for(int i=0;i<n;i++){
        V q=p.uv(c[i].v,128);
        int px=int(q.x),py=int(q.y);
        if((unsigned)px>=128||(unsigned)py>=128)continue;
        Pixel a=o.im[py*128+px];
        sum+=a.p*(1-.71f*error(a.f,c[i].f));
    }
    float dr=0;
    for(int j=0;j<9;j++)dr+=sq(p.x[j]-prior.x[j]);
    float f=p.scale/prior.scale,gap=sq(f-1);
    // A one-sided point fit must not reward shrinking into a single matching face.
    return sum/n-.26f*dr-3.85f*gap-.016f*sq(p.invz-prior.invz)-.45f*sq(density*f-1.f);
}
static float angle_gap(const Pose&a,const Pose&b){
    float r=0;for(int i=0;i<9;i++)r+=sq(a.x[i]-b.x[i]);return r;
}
static int solve84(const U8*atlas,int len,const Object&o,Candidate*dest,float*mem){
    if(len<16||atlas[0]!='R'||atlas[1]!='B'||atlas[2]!='A'||atlas[3]!='4')return -1;
    int views=((const int*)atlas)[1],count=((const int*)atlas)[2];
    if(views!=146||count<1||count>512||((const int*)atlas)[3]!=32||len!=16+12*(count+1)+views*(3072+52))return -2;
    Feature*palette=(Feature*)mem;
    Coarse*top=(Coarse*)(mem+2400);
    int*idx=(int*)(mem+4400);
    Cloud*cloud=(Cloud*)(mem+5600);
    const float*colors=(const float*)(atlas+16);
    for(int i=0;i<=count;i++)palette[i]=feature(colors[i*3],colors[i*3+1],colors[i*3+2]);
    const U8*base=atlas+16+12*(count+1);
    for(int j=0;j<views;j++){
        const U8*v=viewptr(base,j);
        int n=0;float x=0,y=0,vv=0;
        auto labels=tags84(v);
        for(int i=0;i<1024;i++)if(labels[i]){
            if(labels[i]>count)return -3;
            float a=float(i%32)-15.5f,b=float(i/32)-15.5f;
            x+=a;y+=b;vv+=a*a+b*b;idx[n++]=i;
        }
        if(n<4)return -4;
        x/=n;y/=n;
        float s=o.r/root(maxf(vv/n-x*x-y*y,.25f));
        float cr=1,sr=0;
        Coarse best{};best.value=-5;
        for(int k=0;k<24;k++){
            Coarse h={0,o.x-s*(x*cr-y*sr),o.y-s*(x*sr+y*cr),sr,cr,s,0,j};
            h.value=scan84(o,idx,n,palette,labels,h,n>260?2:1);
            if(h.value>best.value)best=h;
            float old=cr;cr=cr*.965925826f-sr*.258819045f;sr=sr*.965925826f+old*.258819045f;
        }
        best.value=scan84(o,idx,n,palette,labels,best);
        top[j]=best;
    }
    // A candidate must compete on total silhouette and color before pose refinement.
    for(int j=0;j<22;j++){
        int k=j;for(int u=j+1;u<views;u++)if(top[u].value>top[k].value)k=u;
        Coarse hold=top[j];top[j]=top[k];top[k]=hold;
        auto p=viewptr(base,top[j].ref);auto ids=tags84(p);int n=0;
        for(int i=0;i<1024;i++)if(ids[i])idx[n++]=i;
        for(int lev=0;lev<3;lev++){
            float s=.079f/(1<<lev);
            for(int axis=0;axis<4;axis++){
                Coarse start=top[j];
                for(int sign=-1;sign<=1;sign+=2){
                    Coarse a=start;
                    if(!axis){a.s+=sign*s*start.c;a.c-=sign*s*start.s;float h=root(a.s*a.s+a.c*a.c);a.s/=h;a.c/=h;}
                    else if(axis==1)a.scale*=1.f+sign*s;
                    else if(axis==2)a.x+=sign*s*o.r;
                    else a.y+=sign*s*o.r;
                    a.value=scan84(o,idx,n,palette,ids,a);
                    if(a.value>top[j].value)top[j]=a;
                }
            }
        }
        top[j].value=scan84(o,idx,n,palette,ids,top[j],1,&top[j].ss);
    }
    int filled=0;
    while(filled<6){
        int j=-1;
        for(int q=0;q<22;q++)if(top[q].value>=0&&(j<0||top[q].value>top[j].value))j=q;
        if(j<0)break;
        Coarse b=top[j];top[j].value=-2;
        const U8*header=viewptr(base,b.ref);
        Pose prior=convert84(header,b),p=prior;
        bool duplicate=false;
        for(int t=0;t<filled;t++)if(angle_gap(prior,dest[t].p)<.28f)duplicate=true;
        if(duplicate)continue;
        int n=unpack84(header,palette,cloud);
        float density=root(n*b.scale*b.scale/o.n);
        float win=warp84(o,cloud,n,p,prior,density);
        for(int j=0;j<5;j++){
            float dt=.080f/(1<<(j/2));
            for(int k=0;k<7;k++){
                Pose seed=p;
                float mag=k<3?dt:k<5?dt*o.r/128:k==5?dt*.55f:dt*2.25f;
                for(int sign=-1;sign<=1;sign+=2){
                    Pose candidate=seed.moved(k,mag*sign);
                    float v=warp84(o,cloud,n,candidate,prior,density);
                    if(v>win){win=v;p=candidate;}
                }
            }
        }
        dest[filled++]={p,.60f*b.value+.40f*win,b.value,b.ss,win,density,float(b.s),b.ref};
    }
    return filled;
}
}
EX int pose84(const U8*atlas,int n,const U8*rgb,int len,const float*mask,int pad,float*mem,int count,float*out,int size){
    if(!atlas||!rgb||!mask||!mem||!out||len!=128*128*3||pad!=128*128||count<160000||size<6*20)return -7;
    R84::Object o;
    if(!o.prepare(rgb,mask,mem))return 0;
    R84::Candidate list[6];
    int got=R84::solve84(atlas,n,o,list,mem+120000);
    for(int i=0;i<got;i++){
        auto &r=list[i];auto &p=r.p;float*a=out+20*i;
        for(int k=0;k<9;k++)a[k]=p.x[k];
        a[9]=p.ox;a[10]=p.oy;a[11]=p.scale;a[12]=p.invz;a[13]=r.score;a[14]=r.raw;
        a[15]=r.cover;a[16]=r.sim;a[17]=r.area;a[18]=r.rotation;a[19]=float(r.ref);
    }
    return got;
}
