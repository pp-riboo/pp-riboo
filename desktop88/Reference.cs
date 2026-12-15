// Portable adaptation of the v88 Unity runtime for the Windows framework compiler.
using System;
using System.Collections;
using System.IO;
using System.IO.Compression;
using System.Threading.Tasks;



namespace Yaneodo
{
    [Serializable] public sealed class GuideMap81 {
        public string binding;
        public int count;
        public GuideRow81[] items;
    }
    [Serializable] public sealed class GuideRow81 {
        public string stage;
        public int[] slots;
        public string[] ids,parts;
        public bool[] uncertain;
        public int total,manual;
        public bool joined;
    }
    [Serializable] public sealed class Ticket81 { public int version; public string ticket; }
    [Serializable] public sealed class Check81 {
        public int version,slot,index,support,expected,page,matched,proposals,near,tilt,yaw;
        public int[] which;
        public bool automatic,confidence;
        public float x,y;
        public string stage,mode,state,part,design,guide,overlay,basis,bindings;
    }
    public static class Reference81
    {
        public const string Folder="Guided81/";
        public static AssemblyLibrary Load(byte[] data) {
            using(var input=new MemoryStream(data))
            using(var stream=new GZipStream(input,CompressionMode.Decompress))
            using(var output=new MemoryStream()){
                stream.CopyTo(output);
                if(output.Length>30000000)throw new InvalidDataException();
                return new AssemblyLibrary(output.ToArray());
            }
        }
        public static bool Aligned(GuideRow81 item,AssemblyScene step) {
            if(item==null||step==null||step.key!=item.stage||step.parts.Length!=item.total||
               item.ids==null||item.parts==null||item.slots==null||item.uncertain==null||
               step.added.Length!=item.slots.Length||item.parts.Length!=item.slots.Length||
               item.uncertain.Length!=item.slots.Length||item.ids.Length!=item.slots.Length)return false;
            for(int i=0;i<item.slots.Length;++i)
                if(item.slots[i]!=step.added[i]+1||step.Number(i)!=item.parts[i])return false;
            return true;
        }
    }
}
