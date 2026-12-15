using System;

namespace Yaneodo
{
    [Serializable] public sealed class StepProfile
    {
        public string key;
        public bool paper;
        public float aspect;
        public int[] cells;
        public float[] colors, crop;
    }

    [Serializable] public sealed class StepProfiles { public StepProfile[] items; }

    // A photograph can suggest visible differences, never certify completion.
    public sealed class ShapeReading
    {
        public string state, title, tip;
        public int quadrant=-1;
        public float x, y, width, height;
    }

    public static class StepPhotoCheck
    {
        static int Median(int[,] bins, int channel, int n)
        {
            int total = 0;
            for (int i = 0; i < 256; i++) {
                total += bins[channel, i];
                if (total * 2 >= n) return i;
            }
            return 255;
        }

        static ShapeReading Hold(string tip) => new ShapeReading {
            state="hold", title="다시 찍어 볼까요?", tip=tip
        };

        // Input is a bounded RGB24 readback in Unity's bottom-to-top order.
        // All geometry reported to the UI is in top-left image coordinates.
        public static ShapeReading Inspect(StepProfile reference, byte[] rgb, int w, int h)
        {
            if (reference == null || reference.cells?.Length != 80 || reference.colors?.Length != 3 ||
                reference.aspect <= 0 || rgb == null || w < 32 || h < 32 || w > 256 || h > 256 ||
                rgb.Length != w*h*3) return Hold("단계 자료와 사진 크기를 확인하고 다시 시도해 주세요.");

            var bins = new int[3,256];
            int n=0;
            for (int i=0;i<w*h;i++) {
                if (i%w>=2 && i%w<w-2 && i/w>=2 && i/w<h-2) continue;
                for (int c=0;c<3;c++) bins[c,rgb[i*3+c]]++;
                n++;
            }
            int br=Median(bins,0,n), bg=Median(bins,1,n), bb=Median(bins,2,n);
            var mask=new bool[w*h];
            int rim=0, foreground=0;
            for (int i=0;i<w*h;i++) {
                int p=((h-1-i/w)*w+i%w)*3;
                int delta=Math.Max(Math.Abs(rgb[p]-br),Math.Max(Math.Abs(rgb[p+1]-bg),Math.Abs(rgb[p+2]-bb)));
                if (delta<34) continue;
                mask[i]=true;
                foreground++;
                if (i%w<2 || i%w>=w-2 || i/w<2 || i/w>=h-2) rim++;
            }
            if (rim>n*.09) return Hold("테두리에 다른 물체가 보이거나 배경이 복잡해요. 단색 바닥에서 작품만 찍어 주세요.");

            int largest=0, second=0;
            var queue=new int[w*h];
            var points=new int[w*h];
            for (int start=0;start<mask.Length;start++) {
                if (!mask[start]) continue;
                int head=0, tail=1;
                queue[0]=start; mask[start]=false;
                while (head<tail) {
                    int a=queue[head++], col=a%w, row=a/w;
                    for (int j=Math.Max(0,row-1);j<=Math.Min(h-1,row+1);j++)
                        for (int k=Math.Max(0,col-1);k<=Math.Min(w-1,col+1);k++) {
                            int next=j*w+k;
                            if (!mask[next]) continue;
                            mask[next]=false;
                            queue[tail++]=next;
                        }
                }
                if (tail<=largest) { second=Math.Max(second,tail); continue; }
                second=largest; largest=tail;
                Array.Copy(queue,points,tail);
            }
            if (largest<w*h*.022)
                return Hold("작품이 작거나 배경과 색이 비슷해요. 대비되는 바닥에서 더 가까이 찍어 주세요.");
            if (second>largest*.22 || largest<foreground*.68)
                return Hold("여러 물체가 보여요. 손과 여분 부품을 치우고 이번 단계의 작품만 찍어 주세요.");

            int left=w, top=h, right=0, bottom=0;
            for (int i=0;i<largest;i++) {
                int x=points[i]%w, y=points[i]/w;
                left=Math.Min(left,x); right=Math.Max(right,x);
                top=Math.Min(top,y); bottom=Math.Max(bottom,y);
            }
            int width=right-left+1, height=bottom-top+1;
            if (left<=1 || top<=1 || right>=w-2 || bottom>=h-2)
                return Hold("작품이 화면 끝에 닿았어요. 네 방향에 여백을 두고 다시 찍어 주세요.");
            if (width<16 || height<16 || largest<width*height*.12)
                return Hold("외곽을 구분하기 어려워요. 작품을 크게 놓고 설명서와 같은 방향에서 찍어 주세요.");

            // Require sharp transitions as well as a separated background.
            int edges=0;
            for (int i=0;i<largest;i++) {
                int x=points[i]%w, y=points[i]/w;
                int p=((h-1-y)*w+x)*3;
                int delta=0;
                for (int c=0;c<3;c++) {
                    delta=Math.Max(delta,Math.Abs(rgb[p+c]-rgb[p+c+3]));
                    delta=Math.Max(delta,Math.Abs(rgb[p+c]-rgb[p+c+w*3]));
                }
                if (delta>=27) edges++;
            }
            if (edges<(width+height)*.22)
                return Hold("윤곽이 흐려요. 초점을 맞추고 카메라를 잠시 멈춰서 찍어 주세요.");
            var cells=new int[80];
            var colors=new int[3];
            for (int i=0;i<largest;i++) {
                int x=points[i]%w, y=points[i]/w;
                cells[(y-top)*8/height*10+(x-left)*10/width]++;
                int p=((h-1-y)*w+x)*3;
                int r=rgb[p], g=rgb[p+1], b=rgb[p+2];
                bool red=r>75 && r>g+34 && r>b+27;
                if (red) colors[0]++;
                if (b>75 && b>r+28 && g>r+12) colors[1]++;
                if (!red && r>105 && g>75 && r>b+55 && g>b+30 && 2*b<r) colors[2]++;
            }
            float overlap=0, union=0;
            var gaps=new float[4];
            for (int i=0;i<80;i++) {
                int col=i%10, row=i/10;
                int dx=((col+1)*width+9)/10-(col*width+9)/10;
                int dy=((row+1)*height+7)/8-(row*height+7)/8;
                float actual=(float)cells[i]/(dx*dy), target=reference.cells[i]/100f;
                overlap+=Math.Min(actual,target);
                union+=Math.Max(actual,target);
                gaps[(col<5?0:1)+(row<4?0:2)]+=Math.Abs(actual-target);
            }
            double ratio=Math.Abs(Math.Log((double)width/height/reference.aspect));
            float similarity=overlap/union;
            if (ratio>.47 || similarity<.48f)
                return Hold("가로세로 비율이나 윤곽이 많이 달라요. 선택한 단계와 촬영 방향을 확인해 주세요.");

            // Guard bands for coaching only. No score is a calibrated probability.
            var result=new ShapeReading {state="review", x=(float)left/w, y=(float)top/h,
                width=(float)width/w, height=(float)height/h};
            if (!reference.paper) {
                for (int c=0;c<3;c++) {
                    float expected=reference.colors[c], actual=(float)colors[c]/largest;
                    if (expected<.065f || actual>=expected*.28f) continue;
                    string shade=c==0?"빨간색":c==1?"파란색": "노란색";
                    result.title=shade+" 부분을 확인해요";
                    result.tip="그림보다 "+shade+"이 적게 보여요. 가려진 곳과 부품 색을 확인한 뒤 밝은 곳에서 다시 찍어 주세요.";
                    return result;
                }
            }
            if (similarity<.76f || ratio>.24) {
                int q=Array.IndexOf(gaps,Math.Max(Math.Max(gaps[0],gaps[1]),Math.Max(gaps[2],gaps[3])));
                result.quadrant=q;
                result.width*=.5f; result.height*=.5f;
                if (q%2==1) result.x+=result.width;
                if (q>=2) result.y+=result.height;
                result.title=new[]{"왼쪽 위","오른쪽 위","왼쪽 아래","오른쪽 아래"}[q]+"를 비교해 보세요";
                result.tip="표시한 곳에서 윤곽 차이가 커요. 각도를 맞추고 "+(reference.paper?"접은 모서리를 맞춰 보세요.":"튀어나오거나 빈 부분을 확인해 보세요.");
                return result;
            }
            result.state="similar";
            result.title="전체 윤곽이 비슷해요";
            result.tip=reference.paper?"종이의 바깥 모양이 비슷해요. 접힌 선과 앞뒷면은 단계 설명과 직접 대조해 주세요.":
                "보이는 바깥 모양이 비슷해요. 작은 부품과 가려진 곳은 설명서에서 다시 확인해 주세요.";
            return result;
        }
    }
}
