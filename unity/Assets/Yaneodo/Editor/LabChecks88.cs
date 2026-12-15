using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEditor;
namespace Yaneodo.Editor {
    public static class LabChecks88 {
        static void Assert(bool condition,string issue){
            if(!condition)throw new InvalidDataException("LAB81 KIT88 "+issue);
        }
        static byte[] Input(string key,int n){
            var png=PhoneModel86.ReadAsset((key.StartsWith("kit-")?"Kit88":"Phone86")+"/Examples/"+key+"_"+n);
            var t=new Texture2D(2,2,TextureFormat.RGB24,false);
            Assert(t.LoadImage(png)&&t.width==384&&t.height==384,"test image");
            byte[] result=Frame86.Fit(t.GetPixels32(),t.width,t.height);
            UnityEngine.Object.DestroyImmediate(t);return result;
        }
        static void Compare(Suggest86[] first,Suggest86[] second){
            Assert(first.Length==second.Length,"candidate count");
            for(int i=0;i<first.Length;i++)
                Assert(first[i].key==second[i].key&&Math.Abs(first[i].score-second[i].score)<.00001,"candidate equivalence");
        }
        public static void Run(){
            var plan=PhoneModel86.Index();
            Assert(!ReferenceNotes88.IsExample(null)&&!ReferenceNotes88.IsExample("nomatch"),"provenance");
            foreach(string id in plan.practice)for(int i=0;i<3;i++){
                var png=PhoneModel86.ReadAsset((id.StartsWith("kit-")?"Kit88":"Phone86")+"/Examples/"+id+"_"+i);
                var tex=new Texture2D(2,2,TextureFormat.RGB24,false);
                Assert(tex.LoadImage(png),"exercise asset");
                var raw=tex.GetPixels32();
                Assert(ReferenceNotes88.IsExample(CaptureGuard87.Source(raw,tex.width,tex.height)),"exercise source");
                raw[0].r^=1;
                Assert(!ReferenceNotes88.IsExample(CaptureGuard87.Source(raw,tex.width,tex.height)),"different image");
                UnityEngine.Object.DestroyImmediate(tex);
            }
            int reused=0,additional=0;
            var origins=JsonUtility.FromJson<SlotTable87>(System.Text.Encoding.UTF8.GetString(PhoneModel86.ReadAsset("Kit88/Origin")));
            int steps=0,added=0,total=0,joined=0,samples=0,compared=0;
            var kits=new HashSet<string>(StringComparer.Ordinal);
            Assert(plan.items.Length==666&&plan.practice.Length==25&&origins.records.Length==543,"manifest count");
            foreach(var row in plan.items)if(row.stage.StartsWith("kit-"))kits.Add(row.stage.Substring(0,row.stage.LastIndexOf('-')));
            foreach(string kit in kits){
                var model=new PhoneModel86(kit,plan);
                bool checkedSample=false;
                foreach(var row in plan.items){
                    if(!row.stage.StartsWith(kit+"-",StringComparison.Ordinal))continue;
                    var shape=model.Load(row.stage,false);
                    Assert(Reference81.Aligned(row,shape.scene),"3D data "+row.stage);
                    var map=Array.Find(origins.records,k=>k.key==row.stage);
                    Assert(map.source.Length==shape.scene.parts.Length&&map.known.Length==map.source.Length&&map.offset.Length==map.source.Length,"map length");
                    int reusedNow=0;
                    foreach(int s in row.slots)if(map.source[s-1]!=row.stage)reusedNow++;
                    Assert(ReferenceNotes88.Reused(row.stage)==reusedNow,"assembly references");
                    if(reusedNow>0){reused++;if(!row.joined)additional++;}
                    steps++;added+=shape.slots.Length;total+=map.source.Length;if(row.joined)joined++;
                    for(int i=0;i<map.source.Length;i++){
                        var origin=Array.Find(plan.items,k=>k.stage==map.source[i]);
                        int j=map.offset[i];
                        Assert(origin!=null&&origin.stage.StartsWith(kit+"-",StringComparison.Ordinal)&&map.known[i]&&j>=0&&j<origin.parts.Length&&
                            origin.parts[j]+".dat"==shape.scene.parts[i].name,"source "+row.stage);
                    }
                    if(Array.IndexOf(plan.practice,row.stage)<0)continue;
                    checkedSample=true;
                    var entry=model.Load(row.stage);
                    var a=Input(row.stage,0);
                    var b=Input(row.stage,1);
                    var c=Input(row.stage,2);
                    var normal=model.Check(entry,a);var miss=model.Check(entry,b);
                    Assert(normal.State==1&&miss.State==2&&miss.overlay!=null&&miss.Index>=0,"illustration "+row.stage);
                    var restored=model.Check(entry,c,miss.Index);
                    Assert(restored.State==4&&restored.Index==miss.Index&&restored.overlay!=null,"repair "+row.stage);
                    Assert(model.Check(entry,b,miss.Index).State==3&&model.Check(entry,new byte[Frame86.Pixels*3],miss.Index).State==7,"retake "+row.stage);
                    var marker=entry.Subject(miss.Index);
                    Assert(model.CheckSite87(entry,marker.slot,b,false).State==2&&model.CheckSite87(entry,marker.slot,c,true).State==4,"point "+row.stage);
                    Assert(model.Draw(marker,miss,0)!=null&&model.Draw(marker,miss,1)!=null,"placement "+row.stage);
                    var next=new Reading86(row.slots.Length);
                    Assert(model.Follow(entry,b,miss,next,false)&&!model.Follow(entry,new byte[Frame86.Pixels*3],miss,next,true),"camera "+row.stage);
                    var orig=model.ReferenceSearch88(b);
                    var parallel=model.Search(b);
                    Compare(orig,parallel);compared++;
                    int done=0;
                    Assert(model.Search(b,(n,t)=>done=n,()=>done>2).Length==0,"cancel "+row.stage);
                    if(samples==0)Compare(orig,model.Search(b,null,null,true));
                    samples++;
                }
                Assert(checkedSample,"no sample "+kit);
            }
            foreach(string k in new[]{"truck-14","helicopter-10","car-08","comet-04"}){
                var model=new PhoneModel86(k.Substring(0,k.LastIndexOf('-')),plan);
                byte[] rgb=Input(k,1);
                Compare(model.ReferenceSearch88(rgb),model.Search(rgb));compared++;
            }
            Assert(reused==37&&additional==7&&kits.Count==17&&steps==543&&total==14021&&added==1894&&samples==17&&joined==33&&compared==21,"totals");
            Debug.Log("LAB81 KIT88 steps="+steps+" new slots="+added+" histories="+total+" examples="+samples+" same ranks="+compared+" joins="+joined);
        }
    }
}
