#include "site85.cpp"
// All public calls are synchronous. The caller owns and reuses every buffer.
// RGB and ID rows go from the top of the square to the bottom, in camera orientation.
// The atlas and geometry must refer to the same step and one-based physical positions.
namespace R86 {
static int prep(const U8*model,int nm,const U8*photo,int np,float*mem,int n){
    if(!model||!photo||np!=384*384*3||!mem||n<435000)return -80;
    U8*low=(U8*)mem;
    for(int y=0;y<128;y++)for(int x=0;x<128;x++){
        const U8*row=photo+3*(y*384+x)*3;
        for(int k=0;k<3;k++){
            int s=0;
            for(int j=0;j<3456;j+=1152)s+=row[k+j]+row[k+j+3]+row[k+j+6];
            low[(128*y+x)*3+k]=(s+4)/9;
        }
    }
    return mask84(model,nm,low,49152,mem+32000,n-32000,mem+12800,16384)?-81:0;
}
static bool valid(float*p){
    return p[13]>=.54f&&p[15]>=.69f;
}
}
EX int scan86(const U8*atlas,int na,const float*v,int nv,const int*t,int nt,
              const U8*mask,int nm,const U8*model,int nc,const U8*rgb,int np,
              const int*slots,int ns,float*mem,int n,int*ids,int ni,float*out,int no){
    // slots = negative if the nominal slot is only approximate. Do not judge these parts.
    if(!slots||!ids||!out||ns<1||ns>512||no!=20+32*ns||ni!=294912||n<630000+nv)return -70;
    for(int i=0;i<no;i++)out[i]=0;
    for(int i=0;i<ni;i++)ids[i]=0;
    int rc=R86::prep(mask,nm,rgb,np,mem,n);if(rc)return rc;
    U8*low=(U8*)mem;float*fg=mem+12800;
    float*coarse=mem+29500;float*fine=mem+29700;
    float*work=mem+32000;int count=n-32000;
    int got=pose84(atlas,na,low,49152,fg,16384,work,count,coarse,120);
    if(got<=0)return got;
    int ready=fine84(atlas,na,v,nv,t,nt,low,49152,fg,16384,coarse,20*got,work,count,fine,120,3);
    if(ready<=0)return ready;
    for(int k=0;k<20;k++)out[k]=fine[k];
    out[17]=ready>1?fine[13]-fine[33]:0.f;
    rc=draw84(atlas,na,v,nv,t,nt,out,20,work,count,ids,ni,384);
    if(rc)return rc;
    U8*patch=(U8*)(mem+30000);
    for(int i=0;i<ns;i++){
        float*row=out+20+i*32;
        int slot=slots[i];
        if(slot==0||slot < -512||slot>512)return -73;
        rc=crop85(atlas,na,rgb,np,ids,ni,fg,16384,slot<0?-slot:slot,patch,6912,row,20);
        if(rc<0)return rc;
        if(!rc)continue;
        if(score85(model,nc,patch,6912,work,count,row+20,8))return -74;
        row[28]=row[21]+row[22]+row[23]+row[24]+row[25];
        row[29]=(slot>0&&row[0]>=32.f&&row[4]>=.015f&&R86::valid(out)&&row[26]+row[27]<.40f)?1:0;
        row[30]=1;
        for(int j=2;j<=5;j++)if(row[20+j]>row[20+int(row[30])])row[30]=float(j);
        row[31]=float(slot);
    }
    return ready;
}
// Prepare foreground once for a user-initiated search, then compare an atlas at a time.
// Ignores extra visible objects outside the central component. Never starts inspection.
EX int start86(const U8*model,int nm,const U8*rgb,int n,float*mem,int count){
    if(count<450000)return -79;
    int rc=R86::prep(model,nm,rgb,n,mem,count);if(rc)return rc;
    Object o;
    if(!o.prepare((U8*)mem,mem+12800,mem+32000))return 0;
    float*h=mem+30000;h[0]=o.x;h[1]=o.y;h[2]=o.r;h[3]=o.n;
    return 1;
}
EX int rank86(const U8*atlas,int size,float*mem,int count,float*out,int len){
    if(!mem||count<450000||!atlas||!out||len<3)return -77;
    const float*h=mem+30000;
    Object o{h[0],h[1],h[2],h[3],(Pixel*)(mem+32000)};
    if(!(o.r>0.f&&o.n>0.f))return -78;
    Candidate list[6];int s=R84::solve84(atlas,size,o,list,mem+155000);
    if(s<=0)return s;
    int b=0;
    for(int k=1;k<s;k++)if(list[k].score>list[b].score)b=k;
    out[0]=list[b].score;out[1]=list[b].cover;out[2]=list[b].raw;
    return s;
}
