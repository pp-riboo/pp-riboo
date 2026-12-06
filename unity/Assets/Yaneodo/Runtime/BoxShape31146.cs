using System.IO;
using UnityEngine;

namespace Yaneodo
{
    internal sealed class BoxShape31146
    {
        readonly float[] kernels1, bias1, kernels2, bias2, output;
        readonly float intercept, threshold;

        BoxShape31146(BinaryReader reader)
        {
            threshold = reader.ReadSingle();
            kernels1 = Read(reader, 8*25);
            bias1 = Read(reader, 8);
            kernels2 = Read(reader, 12*8*9);
            bias2 = Read(reader, 12);
            output = Read(reader, 180);
            intercept = reader.ReadSingle();
        }

        public static BoxShape31146 Load()
        {
            var asset = Resources.Load<TextAsset>("Box31146Shape");
            if (asset == null) return null;
            using var reader = new BinaryReader(new MemoryStream(asset.bytes));
            return reader.BaseStream.Length == 5068 && reader.ReadUInt32() == 0x32435842
                ? new BoxShape31146(reader) : null;
        }

        static float[] Read(BinaryReader reader, int count)
        {
            var values = new float[count];
            for (int i = 0; i < count; i++) values[i] = reader.ReadSingle();
            return values;
        }

        static void Gray(Color32[] pixels, int w, int h, RectInt region, float[] values)
        {
            float sum = 0, square = 0;
            for (int y = 0; y < 36; y++)
            for (int x = 0; x < 48; x++)
            {
                float value = 0;
                for (int sy = 0; sy < 2; sy++)
                for (int sx = 0; sx < 2; sx++)
                {
                    int row = region.y + (int)((2*y+sy+.5f)*region.height/72);
                    int col = region.x + (int)((2*x+sx+.5f)*region.width/96);
                    var p = pixels[(h-1-row)*w+col];
                    value += .299f*p.r + .587f*p.g + .114f*p.b;
                }
                value /= 1020;
                values[y*48+x] = value;
                sum += value;
                square += value*value;
            }
            float mean = sum/values.Length;
            float sd = Mathf.Sqrt(Mathf.Max(.0064f, square/values.Length-mean*mean));
            for (int i = 0; i < values.Length; i++) values[i] = (values[i]-mean)/sd;
        }

        static void Convolve(float[] input, int w, int h, int channels, float[] kernel,
            float[] bias, int size, float[] result)
        {
            int outW=(w-size)/2+1, outH=(h-size)/2+1;
            for (int c=0; c<bias.Length; c++)
            for (int y=0; y<outH; y++)
            for (int x=0; x<outW; x++)
            {
                float acc=bias[c];
                int k=c*channels*size*size;
                for (int ch=0; ch<channels; ch++)
                for (int dy=0; dy<size; dy++)
                {
                    int pos=(ch*h+2*y+dy)*w+2*x;
                    for (int dx=0; dx<size; dx++) acc+=input[pos+dx]*kernel[k++];
                }
                result[(c*outH+y)*outW+x]=Mathf.Max(0,acc);
            }
        }

        public bool Accept(Color32[] pixels, int width, int height, RectInt[] regions)
        {
            var input=new float[48*36];
            var first=new float[8*22*16];
            var second=new float[12*10*7];
            foreach (var region in regions)
            {
                Gray(pixels,width,height,region,input);
                Convolve(input,48,36,1,kernels1,bias1,5,first);
                Convolve(first,22,16,8,kernels2,bias2,3,second);
                float logit=intercept;
                for (int c=0; c<12; c++)
                for (int y=0; y<3; y++)
                for (int x=0; x<5; x++)
                {
                    int i=(c*7+2*y)*10+2*x;
                    float pooled=(second[i]+second[i+1]+second[i+10]+second[i+11])*.25f;
                    logit+=output[(c*3+y)*5+x]*pooled;
                }
                if (logit>=threshold) return true;
            }
            return false;
        }
    }
}
