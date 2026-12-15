using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace Yaneodo {
    public sealed partial class PhoneModel86 {
        readonly bool dual88;
        // Share only the read-only catalogue, images, weights and assembly index.
        // Each worker owns its native workspace and each Load makes new instances.
        PhoneModel86(PhoneModel86 source) {
            chapter=source.chapter;index=source.index;mask=source.mask;weights=source.weights;
            newer=source.newer;bundle=source.bundle;modelData=source.modelData;
            table=source.table;deck=source.deck;library=source.library;
        }
        int Start88(byte[] pixels) {
            int ok=start86(mask,mask.Length,pixels,pixels.Length,scratch,scratch.Length);
            if(ok<0)throw new InvalidDataException();
            return ok;
        }
        Suggest86 Coarse88(string key,float[] temp){
            var a=Inflate(key);
            int ok=rank86(a,a.Length,scratch,scratch.Length,temp,3);
            if(ok<0)throw new InvalidDataException();
            return ok>0?new Suggest86{key=key,score=temp[0]}:null;
        }
        public Suggest86[] Search(byte[] rgb,Action<int,int> tick=null,Func<bool> cancelled=null,bool serial=false){
            lock(scratch){
                if(cancelled!=null&&cancelled()||Start88(rgb)==0)return Array.Empty<Suggest86>();
                if(library==null)library=newer?Reference81.Load(modelData):new AssemblyLibrary(modelData);
                bool parallel=!serial&&dual88&&table.Count>=12;
                int threads=parallel?2:1;
                var workers=parallel?new[]{this,new PhoneModel86(this)}:new[]{this};
                // The native start operation stores offsets and values only, never pointers.
                if(parallel)Array.Copy(scratch,workers[1].scratch,155000);
                int total=table.Count+Math.Min(8,table.Count);
                int done=0;
                var keys=new List<string>(deck.Keys);
                var rank=new Suggest86[table.Count];
                var options=new ParallelOptions{MaxDegreeOfParallelism=threads};
                Parallel.For(0,threads,options,i=>{
                    float[] temp=new float[3];
                    for(int j=i;j<keys.Count;j+=threads){
                        if(cancelled!=null&&cancelled())return;
                        rank[j]=workers[i].Coarse88(keys[j],temp);
                        tick?.Invoke(Interlocked.Increment(ref done),total);
                    }
                });
                if(cancelled!=null&&cancelled())return Array.Empty<Suggest86>();
                Comparison<Suggest86> byScore=(a,b)=>a.score==b.score?string.CompareOrdinal(a.key,b.key):b.score.CompareTo(a.score);
                var candidates=new List<Suggest86>();
                foreach(var row in rank)if(row!=null)candidates.Add(row);
                candidates.Sort(byScore);
                var best=new Suggest86[Math.Min(8,candidates.Count)];
                // Check has its own native lock. Do not wait on another thread for
                // worker zero while holding the outer scratch lock.
                if(cancelled!=null&&cancelled())return Array.Empty<Suggest86>();
                Func<int,Suggest86> refine=j=>{
                    var w=workers[j%threads];var row=candidates[j];
                    var fit=w.Check(w.Load(row.key,false),rgb,-1,false);
                    tick?.Invoke(Interlocked.Increment(ref done),total);
                    return fit.raw[13]>=.54f&&fit.raw[15]>=.69f?new Suggest86{key=row.key,score=fit.raw[13]}:null;
                };
                Task second=null;
                if(parallel)second=Task.Run(()=>{
                    for(int j=1;j<best.Length;j+=2){
                        if(cancelled!=null&&cancelled())return;
                        best[j]=refine(j);
                    }
                });
                try{
                    for(int j=0;j<best.Length;j+=threads){
                        if(cancelled!=null&&cancelled())break;
                        best[j]=refine(j);
                    }
                }finally{if(second!=null)second.GetAwaiter().GetResult();}
                if(cancelled!=null&&cancelled())return Array.Empty<Suggest86>();
                var results=new List<Suggest86>();
                foreach(var row in best)if(row!=null)results.Add(row);
                results.Sort(byScore);
                if(results.Count>3)results.RemoveRange(3,results.Count-3);
                foreach(var row in results){
                    if(cancelled!=null&&cancelled())return Array.Empty<Suggest86>();
                    row.thumbnail=Load(row.key).scene.Preview(0,true);
                }
                return results.ToArray();
            }
        }
    }
    public sealed partial class GuideExperience {
        volatile bool stopFind88;
        void CancelSearch88(){
            if(!local86||!search86||progressTotal86<1||!busy)return;
            var box=new Rect(96,height*.5f+115,198,47);
            Card(box,pale);
            Label(box.x,box.y,box.width,box.height,stopFind88?"멈추는 중":"검색 멈추기",16,teal,true,mid86);
            if(!stopFind88&&GUI.Button(box,GUIContent.none,GUIStyle.none))stopFind88=true;
        }
    }
}
