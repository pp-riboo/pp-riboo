#include "move86.cpp"
// CPU decision and camera follow-up are shared between the Android client and
// independent host verification. No part ID, filename or prior test truth is used.
EX int read86(const U8*atlas,int na,const float*v,int nv,const int*t,int nt,
              const U8*mask,int nm,const U8*model,int nc,const U8*rgb,int np,
              const int*slots,int ns,float*mem,int n,int*ids,int ni,float*out,int no,int average){
    int ready=scan86(atlas,na,v,nv,t,nt,mask,nm,model,nc,rgb,np,slots,ns,mem,n,ids,ni,out,no);
    if(ready<=0||!average)return ready;
    U8*original=(U8*)(mem+30000);U8*mirror=(U8*)(mem+32000);
    for(int i=0;i<ns;i++){
        float*row=out+20+32*i;
        int slot=slots[i];
        if(slot<1||row[0]<32||row[4]<.015f)continue;
        float u[20],pr[8];
        if(crop85(atlas,na,rgb,np,ids,ni,mem+12800,16384,slot,original,6912,u,20)<=0)continue;
        for(int dir=1;dir<4;dir++){
            for(int y=0;y<24;y++)for(int x=0;x<24;x++){
                const U8*p=original+12*(24*(dir&1?23-y:y)+(dir&2?23-x:x));
                U8*d=mirror+12*(24*y+x);
                for(int z=0;z<12;z++)d[z]=p[z];
            }
            if(score85(model,nc,mirror,6912,mem+36000,n-36000,pr,8))return -75;
            for(int j=0;j<8;j++)row[20+j]+=pr[j];
        }
        for(int j=0;j<8;j++)row[20+j]*=.25f;
        row[28]=row[21]+row[22]+row[23]+row[24]+row[25];
        row[29]=R86::valid(out)&&row[26]+row[27]<.40f?1:0;
        row[30]=1;
        for(int j=2;j<=5;j++)if(row[20+j]>row[20+int(row[30])])row[30]=float(j);
    }
    return ready;
}
// States: 0 hold, 1 no alert, 2 likely difference, 3 same location persists,
// 4 same location now clean + no alerts, 5 site clear but rest uncertain,
// 6 another location flagged, 7 recheck lacks evidence.
// report = state, focus index, assessed sites, clear sites, top evidence index,
// reason (1: fit, 2: hidden, 3: ambiguous evidence, 4: approximate geometry),
// strongest ordinary evidence index for a practice retake, strongest other alert.
EX int verdict86(const float*p,int n,const int*slots,int m,int prior,float cut,int*out,int count){
    if(!p||!slots||!out||m<1||m>512||n!=20+m*32||prior< -1||prior>=m||count<8||
       !(cut>=.55f&&cut<=1.f)||(prior>=0&&slots[prior]<1))return -1;
    for(int j=0;j<8;j++)out[j]=0;
    out[1]=prior;out[4]=out[6]=out[7]=-1;
    if(!R86::valid((float*)p)){out[0]=prior>=0?7:0;out[5]=1;return 0;}
    float best=-1,runner=-1,worst=2,previous=-1;
    bool previousOk=false;
    for(int i=0;i<m;i++){
        const float*r=p+20+32*i;
        if(slots[i]<=0){out[5]=4;continue;}
        if(r[29]<=0||r[0]<32||r[4]<.015f||r[26]+r[27]>=.4f){
            if(out[5]==0)out[5]=2;
            if(out[6]<0)out[6]=i;
            continue;
        }
        out[2]++;
        float score=r[28];
        bool ok=score<=.25f&&r[20]>=.56f&&r[26]+r[27]<.27f;
        if(ok)out[3]++;else if(!out[5])out[5]=3;
        if(score>best){out[4]=i;best=score;}
        if(i==prior){previous=score;previousOk=ok&&r[20]>=.63f;}
        else if(score>runner){runner=score;out[7]=i;}
        if(out[5]!=2&&out[5]!=4&&r[20]<worst){out[6]=i;worst=r[20];}
    }
    if(out[6]<0)out[6]=out[4];
    bool clean=out[3]==m;
    if(prior<0){
        if(best>=cut){out[0]=2;out[1]=out[4];}
        else if(clean)out[0]=1;
    }else if(previous>=cut)out[0]=3;
    else if(runner>=cut)out[0]=6;
    else if(previousOk)out[0]=clean?4:5;
    else out[0]=7;
    return 0;
}
// Lightweight alignment for a live processed frame. A weak fit loses the overlay.
// No inspection is returned. A recheck must take the full independent read86 path.
EX int follow86(const U8*atlas,int na,const float*v,int nv,const int*t,int nt,
                const U8*mask,int nm,const U8*rgb,int np,const float*prior,int nc,
                float*mem,int n,int*ids,int ni,float*out,int no,int seek){
    if(!prior||nc<20||!ids||!out||no<20||ni!=294912||n<630000+nv)return -70;
    int rc=R86::prep(mask,nm,rgb,np,mem,n);if(rc)return rc;
    U8*low=(U8*)mem;float*fg=mem+12800;
    float*coarse=mem+29500;float*fine=mem+29700;
    float*work=mem+32000;int count=n-32000;
    int got=1;
    if(seek||prior[13]<.56f){
        got=pose84(atlas,na,low,49152,fg,16384,work,count,coarse,120);
        if(got<=0)return got;
    }else for(int i=0;i<20;i++)coarse[i]=prior[i];
    int ready=fine84(atlas,na,v,nv,t,nt,low,49152,fg,16384,coarse,20*got,work,count,fine,120,3);
    if(ready<=0)return ready;
    if(fine[13]<.60f||fine[15]<.79f)return 0;
    for(int i=0;i<20;i++)out[i]=fine[i];
    out[17]=ready>1?fine[13]-fine[33]:0;
    rc=draw84(atlas,na,v,nv,t,nt,out,20,work,count,ids,ni,384);
    return rc?rc:1;
}
