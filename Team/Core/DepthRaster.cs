using System;
using System.IO;

// Orthographic rasterizer for already projected triangles. No file or network IO.
internal static class DepthRaster
{
    static float Edge(float ax, float ay, float bx, float by, float x, float y)
    {
        return (bx - ax) * (y - ay) - (by - ay) * (x - ax);
    }

    static void Main()
    {
        using (var input = new BinaryReader(new BufferedStream(Console.OpenStandardInput())))
        using (var output = new BinaryWriter(new BufferedStream(Console.OpenStandardOutput())))
        {
            while (true)
            {
                int size;
                try { size = input.ReadInt32(); }
                catch (EndOfStreamException) { return; }
                int count = input.ReadInt32();
                if (size < 1 || size > 1024 || count < 1 || count > 500000) return;
                byte[] background = input.ReadBytes(3);
                float[] depth = new float[size * size];
                byte[] image = new byte[size * size * 3];
                for (int p = 0; p < depth.Length; p++) {
                    depth[p] = float.NegativeInfinity;
                    for (int k = 0; k < 3; k++) image[3*p+k] = background[k];
                }
                byte[] buffer = input.ReadBytes(36 * count);
                if (buffer.Length != 36 * count) return;
                float[] vertices = new float[9 * count];
                Buffer.BlockCopy(buffer, 0, vertices, 0, buffer.Length);
                byte[] color = input.ReadBytes(3 * count);
                if (color.Length != 3 * count) return;
                for (int i = 0; i < count; i++) {
                    int n = 9*i;
                    float x0=vertices[n], y0=vertices[n+1], z0=vertices[n+2];
                    float x1=vertices[n+3], y1=vertices[n+4], z1=vertices[n+5];
                    float x2=vertices[n+6], y2=vertices[n+7], z2=vertices[n+8];
                    float area = Edge(x0,y0,x1,y1,x2,y2);
                    if (Math.Abs(area) < 0.00001f) continue;
                    int xmin=Math.Max(0,(int)Math.Floor(Math.Min(x0,Math.Min(x1,x2))));
                    int xmax=Math.Min(size-1,(int)Math.Ceiling(Math.Max(x0,Math.Max(x1,x2))));
                    int ymin=Math.Max(0,(int)Math.Floor(Math.Min(y0,Math.Min(y1,y2))));
                    int ymax=Math.Min(size-1,(int)Math.Ceiling(Math.Max(y0,Math.Max(y1,y2))));
                    for (int y = ymin; y <= ymax; y++)
                    for (int x = xmin; x <= xmax; x++) {
                        float u=Edge(x1,y1,x2,y2,x+.5f,y+.5f)/area;
                        float v=Edge(x2,y2,x0,y0,x+.5f,y+.5f)/area;
                        float w=1-u-v;
                        if (Math.Min(w,Math.Min(u,v)) < -.000015f) continue;
                        float z=u*z0+v*z1+w*z2;
                        int p=y*size+x;
                        if (z <= depth[p]) continue;
                        depth[p]=z;
                        for (int k=0;k<3;k++) image[3*p+k]=color[3*i+k];
                    }
                }
                output.Write(image);
                output.Flush();
            }
        }
    }
}
