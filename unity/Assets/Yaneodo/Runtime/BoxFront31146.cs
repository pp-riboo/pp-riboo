using System;
using System.IO;
using UnityEngine;

namespace Yaneodo
{
    // Scores one catalogue product. A visual match is always confirmed by the user.
    internal static class BoxFront31146
    {
        const int Width = 20, Height = 15, Channels = 3, Hidden = 32;
        const int Inputs = Width * Height * Channels;
        static float[] weights, bias, output;
        static float threshold, intercept;
        static BoxShape31146 shape;

        static bool Load()
        {
            if (weights != null) return true;
            var asset = Resources.Load<TextAsset>("Box31146");
            if (asset == null) return false;
            using var reader = new BinaryReader(new MemoryStream(asset.bytes));
            if (reader.BaseStream.Length != 8 + 4 * (Hidden * Inputs + 2 * Hidden + 1)
                || reader.ReadUInt32() != 0x31584F42) return false;
            threshold = reader.ReadSingle();
            weights = Read(reader, Hidden * Inputs);
            bias = Read(reader, Hidden);
            output = Read(reader, Hidden);
            intercept = reader.ReadSingle();
            return true;
        }

        static float[] Read(BinaryReader reader, int count)
        {
            var values = new float[count];
            for (int i = 0; i < count; ++i) values[i] = reader.ReadSingle();
            return values;
        }

        static float Score(Color32[] image, int width, int height, int left, int top,
            int cropWidth, int cropHeight, float[] input)
        {
            float sum = 0, sumSq = 0;
            for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                int red = 0, green = 0, blue = 0;
                for (int sy = 0; sy < 4; sy++)
                {
                    int row = top + (int)((4*y + sy + .5f)*cropHeight/(4*Height));
                    int start = (height-1-row)*width + left;
                    for (int sx = 0; sx < 4; sx++)
                    {
                        int col = (int)((4*x + sx + .5f)*cropWidth/(4*Width));
                        var pixel = image[start + col];
                        red += pixel.r; green += pixel.g; blue += pixel.b;
                    }
                }
                int offset = (y*Width+x)*Channels;
                input[offset] = red/4080f;
                input[offset+1] = green/4080f;
                input[offset+2] = blue/4080f;
            }
            foreach (float value in input) { sum += value; sumSq += value*value; }
            float mean = sum / Inputs;
            float deviation = Mathf.Sqrt(Mathf.Max(.0064f, sumSq/Inputs-mean*mean));
            for (int i = 0; i < Inputs; i++) input[i] = (input[i]-mean)/deviation;
            float score = intercept;
            for (int j = 0; j < Hidden; j++)
            {
                float activation = bias[j];
                for (int i = 0; i < Inputs; i++) activation += weights[j*Inputs+i]*input[i];
                score += Mathf.Max(0, activation)*output[j];
            }
            return score;
        }

        public static bool Suggest(Texture2D photo)
        {
            if (photo == null || !photo.isReadable || !Load()) return false;
            int w = photo.width, h = photo.height;
            if (Math.Min(w,h) < 40) return false;
            var pixels = photo.GetPixels32();
            var input = new float[Inputs];
            var regions = new RectInt[1 + Windows.Length];
            regions[0] = new RectInt(0,0,w,h);
            for (int i=0; i<Windows.Length; i++)
            {
                var window=Windows[i];
                float cw=Math.Max(1,Math.Min(w,h*4/3)*window.x);
                float ch=Math.Max(1,Math.Min(h,w*3/4)*window.x);
                regions[i+1]=new RectInt((int)((w-cw)*window.y),(int)((h-ch)*window.z),
                    Math.Max(1,(int)cw),Math.Max(1,(int)ch));
            }
            foreach (var region in regions)
            {
                if (Score(pixels,w,h,region.x,region.y,region.width,region.height,input)<threshold) continue;
                if (shape == null) shape=BoxShape31146.Load();
                return shape != null && shape.Accept(pixels,w,h,regions);
            }
            return false;
        }

        static readonly Vector3[] Windows = {
            new Vector3(.95f,.5f,.5f), new Vector3(.74f,.5f,.5f),
            new Vector3(.74f,.15f,.25f), new Vector3(.74f,.85f,.25f),
            new Vector3(.74f,.15f,.75f), new Vector3(.74f,.85f,.75f)
        };
    }
}
