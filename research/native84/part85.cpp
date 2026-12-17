#include "core84.cpp"
static bool trained85(Net84 &net,const U8*weights,int size){
    const int dims[]={3,1,12,16, 3,2,16,24, 3,1,24,24, 3,2,24,36, 3,1,36,40, 3,1,40,40, 3,1,40,28,1,1,28,8};
    return net.read(weights,size,8,'C','5')&&net.dims(dims);
}
static void patch85(const Net84&net,float*mem,float*out){
    float *x=mem,*y=x+10000;
    net.conv(0,x,y,24);net.conv(1,y,x,24);net.conv(2,x,y,12);net.conv(3,y,x,12);
    net.conv(4,x,y,6);net.conv(5,y,x,6);net.conv(6,x,y,6);net.conv(7,y,x,6,false);
    float highest=-1e7f;
    for(int j=0;j<8;j++){
        float v=0;
        for(int i=0;i<36;i++)v+=x[i*8+j];
        out[j]=v/36;highest=maxf(out[j],highest);
    }
    float total=0;
    for(int j=0;j<8;j++){
        float y=prob(out[j]-highest);out[j]=y/(1-y);
        total+=out[j];
    }
    for(int j=0;j<8;j++)out[j]/=total;
}
EX int score85(const U8*weights,int len,const U8*pixels,int np,float*mem,int count,float*out,int nout){
    if(!weights||!pixels||!mem||!out||count<20000||np!=24*24*12||nout!=8)return 1;
    Net84 net;if(!trained85(net,weights,len))return 2;
    for(int i=0;i<np;i++)mem[i]=pixels[i]*(1.f/255.f);
    patch85(net,mem,out);
    return 0;
}
