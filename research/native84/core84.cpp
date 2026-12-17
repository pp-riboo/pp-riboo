// Mobile inference kernels: CPU only, bounded memory and no Android or network APIs.
// Interop expects user-owned buffers that outlive a single synchronous call.
#ifdef _WIN32
extern "C" {int _fltused=0;}
#define EX extern "C" __declspec(dllexport)
#else
#define EX extern "C" __attribute__((visibility("default")))
#endif
using U8=unsigned char;
using U16=unsigned short;
using U32=unsigned int;
static inline int imin(int a,int b){return a<b?a:b;}
static inline int imax(int a,int b){return a>b?a:b;}
static inline float maxf(float a,float b){return a>b?a:b;}
static inline float minf(float a,float b){return a<b?a:b;}
static inline float clamp(float a,float b=0.f,float c=1.f){return maxf(b,minf(c,a));}
static inline float absf(float x){return x<0?-x:x;}
static inline float root(float x){return __builtin_sqrtf(maxf(0,x));}
static inline float sq(float x){return x*x;}
static inline int ir(float x){return int(x+(x<0?-.5f:.5f));}
// Smooth logistic approximation, using exp via range reduction and repeated squaring.
static float prob(float x){
    if(x>13)return 1;
    if(x<-13)return 0;
    float q=1.f-x*(1.f/1024.f)+sq(x)*(1.f/2097152.f);
    for(int i=0;i<10;i++)q*=q;
    return 1.f/(1.f+q);
}
struct Kernel84 {
    int k,stride,ci,co;
    const float *w,*bias;
    bool read(const U8*&p,const U8*end){
        if(end-p<16)return false;
        const int *h=(const int*)p;
        k=h[0];stride=h[1];ci=h[2];co=h[3];p+=16;
        if((k!=3&&k!=1)||(stride!=1&&stride!=2)||ci<1||co<1||ci>128||co>128)return false;
        int count=k*k*ci*co;
        if(end-p<(count+co)*4)return false;
        w=(const float*)p;bias=w+count;p+=(count+co)*4;
        return true;
    }
};
struct Net84 {
    Kernel84 layer[24];int count;
    bool read(const U8*p,int len,int n,char a,char b){
        if(len<8||len>4000000||p[0]!='R'||p[1]!='B'||p[2]!=a||p[3]!=b||n<1||n>24)return false;
        count=((const int*)p)[1];
        if(n!=count)return false;
        const U8*end=p+len;p+=8;
        for(int j=0;j<count;j++)if(!layer[j].read(p,end))return false;
        return p==end;
    }
    bool dims(const int*expected)const{
        for(int j=0;j<count;j++){
            auto l=layer[j];
            if(l.k!=expected[j*4]||l.stride!=expected[j*4+1]||l.ci!=expected[j*4+2]||l.co!=expected[j*4+3])return false;
        }
        return true;
    }
    void conv(int id,const float*__restrict x,float*__restrict y,int dim,bool relu=true)const{
        const auto &a=layer[id];
        int wd=(dim+a.stride-1)/a.stride,co=a.co,cin=a.ci,k=a.k;
        for(int oy=0;oy<wd;oy++)for(int ox=0;ox<wd;ox++){
            float*__restrict v=y+(oy*wd+ox)*co;
            for(int u=0;u<co;u++)v[u]=a.bias[u];
            int y0=oy*a.stride-k/2,x0=ox*a.stride-k/2;
            int start=imax(-x0,0),end=imin(dim-x0,k);
            for(int ky=imax(-y0,0);ky<imin(dim-y0,k);ky++){
                const float*__restrict src=x+((y0+ky)*dim+x0+start)*cin;
                const float*__restrict f=a.w+(ky*k+start)*cin*co;
                for(int i=0;i<(end-start)*cin;i++){
                    float c=src[i];
                    if(c!=0.f){
                        #pragma clang loop vectorize(enable)
                        for(int u=0;u<co;u++)v[u]+=f[u]*c;
                    }
                    f+=co;
                }
            }
            if(relu)for(int u=0;u<co;u++)v[u]=maxf(v[u],0);
        }
    }
};
static void join84(float *dst,const float*lo,const float*hi,int dim,int cl,int ch){
    for(int r=0;r<dim;r++)for(int c=0;c<dim;c++){
        const float*u=lo+((r/2)*(dim/2)+c/2)*cl,*v=hi+(r*dim+c)*ch;
        for(int i=0;i<cl;i++)*dst++=u[i];
        for(int i=0;i<ch;i++)*dst++=v[i];
    }
}
EX int mask84(const U8*weights,int n,const U8*rgb,int np,float*mem,int count,float*out,int nout){
    if(!rgb||!weights||!mem||!out||np!=128*128*3||count<400000||nout!=128*128)return 1;
    const int dims[]={3,1,12,12, 3,1,12,12, 3,2,12,20, 3,1,20,20,
        3,2,20,28,3,1,28,28, 3,2,28,40,3,1,40,40,3,1,40,40,
        3,1,68,24,3,1,24,24,3,1,44,16,3,1,16,16,3,1,28,12,1,1,12,4};
    Net84 net;if(!net.read(weights,n,15,'M','4')||!net.dims(dims))return 2;
    float *x=mem,*y=x+120000,*a=y+120000,*b=a+50000,*c=b+22000,*d=c+8500;
    for(int j=0;j<64;j++)for(int i=0;i<64;i++)for(int h=0;h<3;h++)for(int l=0;l<4;l++){
        x[(j*64+i)*12+h*4+l]=rgb[((j*2+l/2)*128+i*2+l%2)*3+h]*(2.f/255.f)-1.f;
    }
    net.conv(0,x,y,64);net.conv(1,y,a,64);net.conv(2,a,x,64);net.conv(3,x,b,32);
    net.conv(4,b,x,32);net.conv(5,x,c,16);net.conv(6,c,x,16);
    net.conv(7,x,y,8);net.conv(8,y,d,8);
    join84(x,d,c,16,40,28);net.conv(9,x,y,16);net.conv(10,y,d,16);
    join84(x,d,b,32,24,20);net.conv(11,x,y,32);net.conv(12,y,d,32);
    join84(x,d,a,64,16,12);net.conv(13,x,y,64);net.conv(14,y,x,64,false);
    for(int i=0;i<16384;i++)out[i]=prob(x[((i/256)*64+(i%128)/2)*4+((i/128)%2)*2+(i%2)]);
    return 0;
}
