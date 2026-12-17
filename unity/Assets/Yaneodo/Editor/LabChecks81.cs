using System;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;
namespace Yaneodo.Editor
{
    public static class LabChecks81
    {
        static void Check(bool value){if(!value)throw new InvalidDataException("LAB81 check failed");}
        public static void Run(){
            LabChecks87.Run();LabChecks88.Run();
            var book=JsonUtility.FromJson<GuideMap81>(Resources.Load<TextAsset>("Guided81/Bindings").text);
            var bytes=Resources.Load<TextAsset>("Guided81/Reference").bytes;
            var g=Reference81.Load(bytes);
            string digest;
            using(var sha=System.Security.Cryptography.SHA256.Create())digest=BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-","").ToLowerInvariant();
            Check(book.items.Length==96&&digest==book.binding);
            var normal=new AssemblyLibrary(Resources.Load<TextAsset>("AssemblyParts").bytes);
            int locations=0,targets=0,proxies=0;
            foreach(var row in book.items){
                var step=g.Read(row.stage,false);
                Check(Reference81.Aligned(row,step));
                Check(normal.Read(row.stage).parts.Length==row.total);
                locations+=step.parts.Length;targets+=row.slots.Length;
                foreach(bool proxy in row.uncertain)if(proxy)proxies++;
                if(row.stage=="truck-14"||row.stage=="truck-11"||row.stage=="truck-40"){
                    step.Prepare(0);
                    Check(step.Preview(0,true).Length==224*224*3);
                    var alt=step.OtherView81(0);
                    Check(alt!=null&&alt.key==step.key&&(alt.yaw!=step.yaw||alt.pitch!=step.pitch));
                    Check(alt.Covered81(alt.focus)>0);
                    var empty=step.Inspect(new byte[224*224*3],224,224);Check(empty.state=="hold");
                    for(int i=0;i<step.added.Length;i++){
                        var a=new Check81 {version=81,bindings=book.binding,stage=row.stage,part=row.ids[i],
                            slot=row.slots[i],index=i,mode="first",design=row.parts[i],confidence=true,
                            state="REVIEW",page=row.manual,expected=row.slots.Length,guide="",overlay="geometry",which=new int[0]};
                        Check(Reference81.Valid(a,book,row,"first",""));
                        a.index=(i+1)%row.slots.Length;Check(!Reference81.Valid(a,book,row,"first",""));
                        a.index=i;a.automatic=true;Check(!Reference81.Valid(a,book,row,"first",""));
                        a.automatic=false;a.mode="again";a.state="CLEARED";
                        Check(!Reference81.Valid(a,book,row,"again","wrong"));
                        Check(Reference81.Valid(a,book,row,"again",row.ids[i]));
                    }
                }
            }
            for(int i=0;i<3;i++)Check(Resources.Load<TextAsset>("Guided81/Demo"+i).bytes.Length>3000);
            Check(targets==466&&locations==3415);
            Debug.Log("LAB81_EDITOR_OK steps=96 positions="+locations+" focus="+targets+" ignoredProxy="+proxies+" identity=ok incomplete=hold");
        }
    }
}
