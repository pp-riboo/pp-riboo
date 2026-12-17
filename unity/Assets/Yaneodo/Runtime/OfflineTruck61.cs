using System;
using UnityEngine;

namespace Yaneodo {
    internal static class OfflineTruck61 {
        const int Width=128, Height=96, Pixels=Width*Height, Record=1+4*Pixels;

        static bool Foreground(Color32 p, Color32 bg) =>
            Math.Max(Math.Abs(p.r-bg.r),Math.Max(Math.Abs(p.g-bg.g),Math.Abs(p.b-bg.b)))>35;

        // Work at a bounded resolution with a top-left image origin.
        static Color32[] Downsample(Texture2D image,out int w,out int h) {
            var source=image.GetPixels32();
            float factor=Mathf.Min(1,640f/Math.Max(image.width,image.height));
            w=Math.Max(1,Mathf.RoundToInt(image.width*factor));
            h=Math.Max(1,Mathf.RoundToInt(image.height*factor));
            var frame=new Color32[w*h];
            for(int y=0;y<h;y++) for(int x=0;x<w;x++)
                frame[y*w+x]=source[(image.height-1-y*image.height/h)*image.width+x*image.width/w];
            return frame;
        }

        static RectInt Locate(Color32[] frame,int w,int h,out bool[] fg) {
            var border=new int[3,256]; int count=0;
            for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
                if(y!=0 && y!=h-1 && x!=0 && x!=w-1)continue;
                var p=frame[y*w+x];border[0,p.r]++;border[1,p.g]++;border[2,p.b]++;count++;
            }
            byte Median(int channel) {
                int n=0;for(int i=0;i<256;i++){n+=border[channel,i];if(2*n>=count)return (byte)i;}return 255;
            }
            var bg=new Color32(Median(0),Median(1),Median(2),255);
            fg=new bool[frame.Length];var visited=new bool[frame.Length];var queue=new int[frame.Length];
            for(int i=0;i<fg.Length;i++)fg[i]=Foreground(frame[i],bg);
            int best=0;var rect=new RectInt();
            for(int i=0;i<fg.Length;i++) {
                if(!fg[i]||visited[i])continue;
                int head=0,tail=1,left=w,top=h,right=0,bottom=0;queue[0]=i;visited[i]=true;
                while(head<tail){
                    int at=queue[head++],x=at%w,y=at/w;
                    left=Math.Min(left,x);right=Math.Max(right,x);top=Math.Min(top,y);bottom=Math.Max(bottom,y);
                    for(int yy=Math.Max(0,y-1);yy<=Math.Min(h-1,y+1);yy++)
                        for(int xx=Math.Max(0,x-1);xx<=Math.Min(w-1,x+1);xx++){
                            int j=yy*w+xx;if(visited[j]||!fg[j])continue;
                            visited[j]=true;queue[tail++]=j;
                        }
                }
                if(tail>best){best=tail;rect=new RectInt(left,top,right-left+1,bottom-top+1);}
            }
            return best<160 || rect.width<15 || rect.height<12 || best<.17f*rect.width*rect.height?new RectInt():rect;
        }

        internal static Assist39 Check(Texture2D image,int step) {
            var result=new Assist39{model_key="truck31146-step-"+step,model_version="truck-step61",source="model",
                category="uncertain",reason="기기 내 검사 · 밝은 단색 배경에서 해당 부위를 가까이 찍어 주세요."};
            if(image==null||!image.isReadable)return result;
            var source=Downsample(image,out int w,out int h);
            var rect=Locate(source,w,h,out var mask);
            if(rect.width==0)return result;
            var rgb=new byte[3*Pixels];
            for(int y=0;y<Height;y++)for(int x=0;x<Width;x++){
                int j=(rect.y+(int)((y+.5f)*rect.height/Height))*w+rect.x+(int)((x+.5f)*rect.width/Width);
                var p=mask[j]?source[j]:new Color32(241,241,241,255);
                int k=3*(y*Width+x);rgb[k]=p.r;rgb[k+1]=p.g;rgb[k+2]=p.b;
            }
            var data=Resources.Load<TextAsset>("Offline31146/bank"+step)?.bytes;
            if(data==null || data.Length%Record!=0)return result;
            float[] scores={float.PositiveInfinity,float.PositiveInfinity,float.PositiveInfinity};
            var bounds=new Bounds2D[3];
            for(int off=0;off<data.Length;off+=Record){
                int state=data[off],total=0,site=0,count=0,minX=Width,minY=Height,maxX=-1,maxY=-1;
                for(int i=0;i<Pixels;i++){
                    int k=i*3, p=off+1+k;
                    int d=Math.Abs(rgb[k]-data[p])+Math.Abs(rgb[k+1]-data[p+1])+Math.Abs(rgb[k+2]-data[p+2]);
                    total+=d;int tag=data[off+1+3*Pixels+i];
                    if(tag==0)continue;site+=d;count++;
                    if(tag!=(state==2?2:1))continue;
                    minX=Math.Min(minX,i%Width);maxX=Math.Max(maxX,i%Width);
                    minY=Math.Min(minY,i/Width);maxY=Math.Max(maxY,i/Width);
                }
                if(count==0||maxX<0)continue;
                float score=.45f*total/(3*Pixels)+.55f*site/(3*count);
                if(score>=scores[state])continue;
                scores[state]=score;
                bounds[state]=new Bounds2D{x=(rect.x+minX*rect.width/(float)Width)/w,y=(rect.y+minY*rect.height/(float)Height)/h,
                    width=(maxX-minX+1)*rect.width/(float)(Width*w),height=(maxY-minY+1)*rect.height/(float)(Height*h)};
            }
            int best=Array.IndexOf(scores,Mathf.Min(scores));
            if(scores[best]>20)return result;
            for(int i=0;i<3;i++)if(i!=best && scores[i]-scores[best]<1.6f)return result;
            return SiteResult(step,best,bounds[best],false);
        }

        internal static Assist39 SiteResult(int step,int best,Bounds2D box,bool real) {
            var result=new Assist39{model_key="truck31146-step-"+step,model_version="truck-step61",source="model",category="uncertain",
                reason="검사할 부위를 맞추기 어려워요. 주변 차체까지 보이게 다른 각도로 찍어 주세요."};
            if(best<0 || best>2 || box==null)return result;
            result.category=new[]{"normal","missing","misplaced"}[best];result.bbox=box;
            result.reason=(real?"실사진 부위 비교 · ":"기기 내 공개 3D 비교 · ")+(best==0?"표시한 부위가 정상 상태와 일치해요.":best==2?"긴 회색 판의 끝을 두 삼각 타일 사이에 맞춰 주세요.":step==11?"양옆의 연회색 삼각 타일 자리를 확인해 주세요.":"보닛 옆의 매끄러운 빨간 덮개 자리를 확인해 주세요.");
            if(best!=0)result.correction=new TruckCorrection{model_key="truck31146-repair-"+step,basis="reviewed_site_comparison",
                slot=best==2?"plate11":step==11?"wedge11":"hood40",animation_key=best==2?"seat-long-plate":"assemble",
                part_ids=best==2?new[]{"s11-long-plate"}:step==11?new[]{"s11-gray-left","s11-gray-right"}:new[]{"s40-side-cover"}};
            return result;
        }
    }
}
