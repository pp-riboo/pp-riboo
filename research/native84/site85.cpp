#include "fine84.cpp"
// Extract 24x24 candidate evidence from the projected two surfaces. The same
// routine prepares GPU training samples and reads camera frames in the app.
EX int crop85(const U8*atlas,int len,const U8*rgb,int n,const int*ids,int size,
              const float*fg,int nf,int slot,U8*out,int no,float*aux,int na){
    if(!atlas||len<16||!rgb||n!=384*384*3||!ids||size!=2*384*384||!fg||nf!=16384||!out||no!=24*24*12||!aux||na!=20)return -1;
    int count=((const int*)atlas)[2];
    if(count<1||count>512||slot<1||slot>count||len<16+(count+1)*12)return -2;
    const float*palette=(const float*)(atlas+16);
    int left=384,right=-1,top=384,bottom=-1,area=0;
    for(int i=0;i<384*384;i++)if(ids[i]==slot){
        int x=i%384,y=i/384;
        left=imin(left,x);right=imax(right,x);top=imin(top,y);bottom=imax(bottom,y);area++;
    }
    for(int t=0;t<20;t++)aux[t]=0;
    aux[0]=float(area);
    if(area<8)return 0;
    float cx=.5f*(left+right+1),cy=.5f*(top+bottom+1);
    float span=maxf(26.f,1.52f*imax(right-left+1,bottom-top+1));
    aux[1]=cx;aux[2]=cy;aux[3]=span;
    float mass=0,bg=0,front=0,covered=0,behind=0,surface=0,excess=0,context=0,rest=0;
    float absent=0,visible=0,alt=0,same=0,match=0,extra=0,ext=0;
    for(int k=0;k<576;k++){
        U8*p=out+12*k;
        for(int j=0;j<12;j++)p[j]=0;
        float u=cx+((2*(k%24)+1.5f)/48-.5f)*span,v=cy+((2*(k/24)+1.5f)/48-.5f)*span;
        if(u<0||v<0||u>=384||v>=384)continue;
        int a=imax(int(u-.5f),0),b=imax(int(v-.5f),0);
        float du=clamp(u-.5f-a),dv=clamp(v-.5f-b);
        int offset=3*(384*b+a),dx=a<383?3:0,dy=b<383?1152:0;
        for(int j=0;j<3;j++){
            const U8*q=rgb+offset+j;
            p[j]=(U8)ir((q[0]*(1-du)+q[dx]*du)*(1-dv)+(q[dy]*(1-du)+q[dy+dx]*du)*dv);
        }
        int pos=int(v)*384+int(u),f=ids[pos],r=f==slot?ids[384*384+pos]:0;
        if(f<0||f>count||r<0||r>count)return -3;
        if(f)for(int j=0;j<3;j++)p[3+j]=(U8)ir(clamp(palette[3*f+j],0,255));
        if(r)for(int j=0;j<3;j++)p[6+j]=(U8)ir(clamp(palette[3*r+j],0,255));
        p[9]=f?255:0;p[10]=r?255:0;p[11]=f==slot?255:0;
        Feature a1=feature(p[0],p[1],p[2]);
        Feature a2=feature(p[3],p[4],p[5]),a3=feature(p[6],p[7],p[8]);
        float pr=fg[(int(v)/3)*128+int(u)/3];
        float nominal=1.f-pr*(1.f-error(a1,a2));
        if(f==slot){
            float revealed=r?1.f-pr*(1.f-error(a1,a3)):pr;
            mass++;bg+=1-pr;front+=nominal;covered+=!!r;behind+=revealed;
            float gap=r?error(a2,a3):1.f;
            surface+=gap;excess+=maxf(0.f,nominal-revealed);
            absent+=nominal>revealed+.19f;match+=absf(nominal-revealed)<.09f;
            visible+=nominal+.19f<revealed;same+=nominal<.23f;
            if(gap>.25f){alt+=nominal-revealed;ext++;}
        }else if(f){context+=nominal;rest++;}
        else extra+=pr;
    }
    if(!mass)return 0;
    aux[4]=mass/576;aux[5]=bg/mass;aux[6]=front/mass;aux[7]=covered/mass;
    aux[8]=behind/mass;aux[9]=surface/mass;aux[10]=excess/mass;aux[11]=absent/mass;
    aux[12]=visible/mass;aux[13]=same/mass;aux[14]=alt/maxf(1,ext);aux[15]=match/mass;
    aux[16]=context/maxf(rest,1);aux[17]=rest/576;aux[18]=ext/mass;aux[19]=extra/maxf(1,576-mass-rest);
    return area;
}
