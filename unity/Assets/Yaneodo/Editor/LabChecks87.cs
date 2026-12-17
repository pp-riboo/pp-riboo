using System;
using System.IO;
using UnityEngine;
using UnityEditor;

namespace Yaneodo.Editor {
    public static class LabChecks87 {
        static void Assert(bool ok,string message){if(!ok)throw new InvalidDataException("LAB81 PHONE87 "+message);}
        static byte[] Frame(string key,int i){
            var image=new Texture2D(2,2,TextureFormat.RGB24,false);
            var data=PhoneModel86.ReadAsset("Phone86/Examples/"+key+"_"+i);
            Assert(image.LoadImage(data)&&image.width==384&&image.height==384,"png");
            var bytes=Frame86.Fit(image.GetPixels32(),image.width,image.height);
            UnityEngine.Object.DestroyImmediate(image);
            return bytes;
        }
        public static void Run(){
            var shader=Resources.Load<Shader>("Fold87/Sheet87");
            Assert(shader!=null,"shader not imported");
            foreach(var message in ShaderUtil.GetShaderMessages(shader))
                if(message.severity==UnityEditor.Rendering.ShaderCompilerMessageSeverity.Error)
                    throw new InvalidDataException("LAB81 PHONE87 fold shader "+message.message);
            var plan=PhoneModel86.Index();
            var table=JsonUtility.FromJson<SlotTable87>(System.Text.Encoding.UTF8.GetString(PhoneModel86.ReadAsset("Phone86/Origin")));
            int traced=0,all=0;
            int stages=0,slots=0,examples=0;
            foreach(string family in new[]{"truck","helicopter","car","comet"}){
                var model=new PhoneModel86(family,plan);
                foreach(var row in plan.items){
                    if(!row.stage.StartsWith(family+"-",StringComparison.Ordinal))continue;
                    var mesh=model.Load(row.stage,false);
                    Assert(Reference81.Aligned(row,mesh.scene),"part / mesh mapping "+row.stage);stages++;
                    slots+=row.slots.Length;
                    var map=Array.Find(table.records,v=>v.key==row.stage);
                    Assert(map.source.Length==mesh.scene.parts.Length,"map length");
                    for(int k=0;k<map.source.Length;k++){
                        all++;
                        if(!map.known[k]||map.source[k].Length==0)continue;
                        var origin=Array.Find(plan.items,r=>r.stage==map.source[k]);
                        int slot=map.offset[k];
                        Assert(slot>=0&&!origin.uncertain[slot]&&origin.parts[slot]==mesh.scene.parts[k].name.Replace(".dat",""),"part origin");
                        traced++;
                    }
                    if(Array.IndexOf(plan.practice,row.stage)<0)continue;
                    var rgb=Frame(row.stage,0);
                    var a=model.Check(mesh,rgb);
                    var missing=Frame(row.stage,1);
                    var b=model.Check(mesh,missing);
                    var after=Frame(row.stage,2);
                    var c=model.Check(mesh,after,b.Index);
                    var unchanged=model.Check(mesh,missing,b.Index);
                    var blank=model.Check(mesh,new byte[384*384*3],b.Index);
                    Debug.Log("LAB81 PHONE87 "+row.stage+" check "+a.State+" "+b.State+" "+c.State+" "+unchanged.State+" "+blank.State);
                    Assert(a.State==1&&b.State==2&&b.Index>=0&&c.Index==b.Index&&c.State==4,"guidance "+row.stage);
                    Assert(unchanged.State==3&&blank.State==7,"recheck "+row.stage);
                    var target=mesh.Subject(b.Index);
                    var one=model.CheckSite87(mesh,target.slot,missing,false);
                    var fixedSite=model.CheckSite87(mesh,target.slot,after,true);
                    Assert(one.State==2&&one.Index==0&&one.raw[51]==target.slot,"isolated inspection "+row.stage);
                    Assert(fixedSite.State==4&&fixedSite.Index==0&&fixedSite.raw[51]==target.slot,"isolated recheck "+row.stage);
                    Assert(model.CheckSite87(mesh,target.slot,new byte[384*384*3],true).State==7,"isolated blank "+row.stage);
                    Assert(b.overlay!=null&&c.overlay!=null&&target.slot==row.slots[c.Index],"stage identity");
                    var first=model.Draw(target,b,0);var last=model.Draw(target,b,1);
                    Assert(first!=null&&last!=null&&Array.FindIndex(first,x=>x>0)>=0&&Array.FindIndex(last,x=>x>0)>=0,"placement");
                    var camera=new Reading86(row.slots.Length);
                    Assert(model.Follow(mesh,missing,b,camera,false),"pose follow "+row.stage);
                    Assert(!model.Follow(mesh,new byte[384*384*3],b,camera,true),"hide on failure");
                    if(row.stage=="truck-14"){
                        int history=Array.FindIndex(mesh.scene.parts,q=>q.name.Replace(".dat","")=="3832");
                        Assert(history>=0&&map.source[history]=="truck-11","plate identity");
                        var oldCheck=model.CheckSite87(mesh,history+1,missing,false);
                        Assert(oldCheck.raw[51]==history+1&&oldCheck.Visible(history+1)>0,"previous position");
                        var choices=model.Search(rgb);Assert(choices.Length>0&&choices.Length<=3,"search");
                        Debug.Log("LAB81 PHONE87 best "+choices[0].key);
                    }
                    examples++;
                }
            }
            var test=new CaptureGuard87();
            var testPixels=new Color32[48*32];
            for(int i=0;i<testPixels.Length;i++)testPixels[i]=new Color32((byte)i,(byte)(i*2),137,255);
            var full=Frame86.Fit(testPixels,48,32);var crop=Frame86.Fit(testPixels,48,32,true);
            test.Add(CaptureGuard87.Source(testPixels,48,32),full);
            Assert(test.Contains(CaptureGuard87.Source(testPixels,48,32),crop),"crop bypass");
            testPixels[0]=new Color32(52,170,90,255);
            Assert(!test.Contains(CaptureGuard87.Source(testPixels,48,32),crop),"unrelated photo");
            Assert(test.Contains("",full),"same pixels");
            test.Clear();Assert(!test.Contains("",full),"scope");
            Debug.Log("LAB81 PHONE87 point checks 8 + earlier stage + source duplicate guard");
            var data=PhoneModel86.ReadAsset("Fold87/Book");
            var book=JsonUtility.FromJson<Basics87>(System.Text.Encoding.UTF8.GetString(data));
            Assert(book.items.Length==10,"ten basic folds");
            var paper=new GameObject("Paper verification");
            var hinges=paper.AddComponent<PaperHinges87>();int motions=0;
            foreach(var gs in book.items){
                foreach(var movement in gs.steps){
                    hinges.Load(movement,Color.blue);
                    var shape=paper.GetComponent<MeshFilter>().sharedMesh;
                    Assert(shape.vertexCount>0&&shape.vertexCount%3==0,"fold triangles");
                    var verts=shape.vertices;
                    for(int frame=0;frame<=64;frame++){
                        hinges.UpdatePose(frame/64f);
                        var live=shape.vertices;
                        for(int j=0;j<verts.Length;j++){
                            int next=j%3==2?j-2:j+1;
                            float start=Vector3.Distance(verts[j],verts[next]);
                            float end=Vector3.Distance(live[j],live[next]);
                            Assert(Mathf.Abs(start-end)<.000003f,"rigidity");
                        }
                    }
                    hinges.Viewpoint(Vector3.back);hinges.Viewpoint(Vector3.forward);motions++;
                }
            }
            UnityEngine.Object.DestroyImmediate(paper);
            Debug.Log("LAB81 PHONE87 paper moves "+motions+" edge tests "+(65*motions));
            Assert(motions==45,"fold count");
            Assert(all==4284&&traced==4004,"history");
            Assert(stages==123&&slots==557&&examples==8,"coverage");
            Debug.Log("LAB81 PHONE87 success "+stages+" steps "+slots+" slots "+examples+" examples");
        }
    }
}
