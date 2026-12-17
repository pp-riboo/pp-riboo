using System;
using System.Collections.Generic;
using UnityEngine;

namespace Yaneodo {
    // Small catalogue illustrations. The step renderer and photo references use the original models.
    internal sealed class GuideIcons {
        readonly Dictionary<string,Texture2D> cache=new Dictionary<string,Texture2D>();
        public void Release(){
            foreach(var image in cache.Values)UnityEngine.Object.Destroy(image);
            cache.Clear();
        }
        public Texture2D Get(string key){
            if(cache.TryGetValue(key,out var result))return result;
            var drawing=new Drawing(key.StartsWith("paper-",StringComparison.Ordinal)?256:128);
            drawing.Draw(key);
            result=drawing.Bake();
            cache.Add(key,result);
            return result;
        }

        // Fill each polygon in a 100 x 100 design space once, when its icon first becomes visible.
        sealed class Drawing {
            readonly int size;
            readonly Color32[] pixels;
            readonly int[] crossings=new int[64];
            public Drawing(int n){size=n;pixels=new Color32[n*n];}
            public Texture2D Bake(){
                var icon=new Texture2D(size,size,TextureFormat.RGBA32,true);
                icon.wrapMode=TextureWrapMode.Clamp;
                icon.filterMode=FilterMode.Trilinear;
                icon.SetPixels32(pixels);
                icon.Apply(true,true);
                return icon;
            }
            void Face(int rgb,params int[] xy){
                Color32 fill=rgb<0?new Color32(255,255,255,0):new Color32((byte)(rgb>>16),(byte)(rgb>>8),(byte)rgb,255);
                for(int y=0;y<size;y++){
                    float row=(y+.5f)*100/size;
                    int count=0;
                    for(int i=0,j=xy.Length-2;i<xy.Length;j=i,i+=2){
                        if((xy[i+1]>row)==(xy[j+1]>row))continue;
                        float x=xy[i]+(xy[j]-xy[i])*(row-xy[i+1])/(xy[j+1]-xy[i+1]);
                        int col=Mathf.Clamp(Mathf.RoundToInt(x*size/100),0,size);
                        int p=count++;
                        while(p>0&&crossings[p-1]>col){crossings[p]=crossings[p-1];p--;}
                        crossings[p]=col;
                    }
                    int offset=(size-1-y)*size;
                    for(int i=0;i<count-1;i+=2)
                        for(int x=crossings[i];x<crossings[i+1];x++)pixels[offset+x]=fill;
                }
            }
            void Disc(int c,int x,int y,int r){
                int[] points=new int[48];
                for(int i=0;i<24;i++){
                    float a=i*Mathf.PI/12;
                    points[2*i]=x+Mathf.RoundToInt(r*Mathf.Cos(a));
                    points[2*i+1]=y+Mathf.RoundToInt(r*Mathf.Sin(a));
                }
                Face(c,points);
            }
            public void Draw(string key){
                const int w=0xffffff,deep=0x243354;
                switch(key){
                case "heart": case "like":
                    Face(w,50,90,14,56,7,45,6,33,10,21,20,13,32,10,43,13,50,20,57,13,68,10,80,13,90,21,94,33,93,45,86,56);
                    if(key=="heart")Face(-1,50,78,21,50,16,42,15,33,18,26,24,21,32,19,41,22,50,32,59,22,68,19,76,21,82,26,85,33,84,42,79,50);
                    break;
                case "search":
                    Face(w,57,65,65,57,94,86,86,94);Disc(w,42,42,36);Disc(-1,42,42,26);break;
                case "back":Face(w,61,8,70,17,37,50,70,83,61,92,19,50);break;
                case "next":Face(w,39,8,30,17,63,50,30,83,39,92,81,50);break;
                case "camera":
                    Face(w,4,31,10,24,30,24,38,12,62,12,70,24,90,24,96,31,96,81,89,88,11,88,4,81);
                    Face(-1,13,34,35,34,43,21,57,21,65,34,87,34,87,79,13,79);
                    Disc(w,50,54,20);Disc(-1,50,54,12);break;
                case "grid":
                    for(int i=0;i<4;i++){int x=9+46*(i%2),y=9+46*(i/2);Face(w,x,y,x+36,y,x+36,y+36,x,y+36);}break;
                case "list":
                    for(int i=0;i<3;i++){int y=15+i*29;Disc(w,14,y+6,7);Face(w,32,y,94,y,94,y+12,32,y+12);}break;
                case "expand":
                    Face(w,8,42,8,8,42,8,42,18,18,18,18,42);Face(w,58,8,92,8,92,42,82,42,82,18,58,18);
                    Face(w,8,58,18,58,18,82,42,82,42,92,8,92);Face(w,58,82,82,82,82,58,92,58,92,92,58,92);break;
                case "paper-plane":
                    Face(0x244bc1,4,43,97,9,69,85,46,64,31,83,28,55);
                    Face(0x73b7ff,4,43,97,9,28,56);
                    Face(0x386ce5,36,59,97,9,69,85);
                    Face(0xa6d9ff,28,56,97,9,36,59,31,83);break;
                case "paper-house":
                    Face(0xffc782,18,44,82,44,82,87,18,87);
                    Face(0xffa051,50,44,82,44,82,87,50,87);
                    Face(0xff624d,4,49,50,8,96,49);Face(0xd84343,50,8,96,49,50,49);
                    Face(0xffedd2,18,49,50,49,18,78);break;
                case "paper-kite":
                    Face(0x10796c,50,4,85,35,50,97,15,35);
                    Face(0x79dec1,50,4,50,41,15,35);Face(0x3fb6a3,50,4,85,35,50,41);
                    Face(0x1a9f91,15,35,50,41,50,97);break;
                case "paper-letter":case "paper-envelope":
                    int c=key=="paper-letter"?0xc74681:0x4c59c5;
                    int a=key=="paper-letter"?0xf286ad:0x959efa;
                    int b=key=="paper-letter"?0xffbad0:0xbfc7ff;
                    Face(c,5,20,95,20,95,81,5,81);Face(a,5,81,50,43,95,81);
                    Face(b,5,20,95,20,50,59);Face(a,5,20,50,20,50,59);break;
                case "paper-fox":case "paper-puppy":case "paper-cat":
                    bool dog=key=="paper-puppy",fox=key=="paper-fox";
                    int fur=dog?0xd28b4b:fox?0xee6c28:0x8982e3;
                    int shade=dog?0x965633:fox?0xc14618:0x6555bb;
                    Face(fur,15,37,50,23,85,37,86,62,61,87,39,87,14,62);
                    Face(shade,50,23,85,37,86,62,61,87,50,87);
                    if(dog){Face(shade,1,46,25,19,35,27,10,67);Face(0x76462e,65,27,75,19,99,46,90,67);}
                    else{Face(fur,14,51,12,8,46,27);Face(shade,86,51,88,8,54,27);}
                    Face(0xffedda,23,71,50,56,77,71,61,87,39,87);
                    Disc(deep,34,52,3);Disc(deep,66,52,3);Face(deep,44,65,56,65,50,72);break;
                case "paper-tulip":
                    Face(0xe63360,6,23,30,32,50,6,70,32,94,23,76,83,24,83);
                    Face(0xff96b7,6,23,76,83,24,83);Face(0xff527c,94,23,76,83,24,83);break;
                case "paper-boat":
                    Face(0x519afa,16,64,52,6,52,64);Face(0x88caff,57,26,86,64,57,64);
                    Face(0x2444a4,2,60,98,60,79,85,21,85);Face(0x336de4,2,60,79,85,21,85);break;
                case "paper-heart":
                    Face(0xfc5069,5,32,23,14,37,14,50,26,63,14,77,14,95,32,95,48,50,91,5,48);
                    Face(0xd72550,50,26,63,14,77,14,95,32,95,48,50,91);
                    Face(0xff96ab,5,32,23,14,37,14,50,26,5,48);break;
                case "paper-tree":
                    Face(0x955338,42,66,58,66,58,95,42,95);
                    Face(0x178465,6,78,50,9,94,78);Face(0x32b087,50,5,81,54,19,54);
                    Face(0x69d0a5,50,5,50,54,19,54);Face(0x27a87e,19,54,50,54,6,78);break;
                case "paper-cup":
                    Face(0x1c95bd,8,18,92,18,79,86,21,86);Face(0x116897,8,18,79,86,21,86);Face(0x72dbec,8,18,92,18,50,59);break;
                case "paper-pencil":
                    Face(0xf6a52f,10,89,19,57,68,8,92,32,43,81);Face(0xffdb62,19,57,68,8,80,20,31,69);
                    Face(0xffe3c4,10,89,19,57,43,81);Face(deep,10,89,14,74,25,85);break;
                case "paper-window":
                    Face(0x317ad7,11,12,89,12,89,88,11,88);Face(0x89c8fc,15,16,46,16,46,84,15,84);
                    Face(0x56a9f8,54,16,85,16,85,84,54,84);Face(0x2461bc,11,47,89,47,89,53,11,53);break;
                case "paper-tent":
                    Face(0xf09b29,3,84,46,13,96,84);Face(0xffcc5e,3,84,46,13,45,84);Face(0x954328,26,84,46,51,64,84);break;
                case "paper-crown":
                    Face(0xf79b23,5,17,30,41,50,9,70,41,95,17,83,81,17,81);Face(0xffcf54,5,17,50,62,95,17,86,67,14,67);
                    Face(0xffec91,14,67,86,67,83,81,17,81);break;
                case "paper-jewel":
                    Face(0x7950d8,5,37,25,14,75,14,95,37,50,91);Face(0xbd9cff,5,37,25,14,75,14,95,37);
                    Face(0x9c77fa,30,37,50,14,70,37,50,91);Face(0x5333a5,70,37,95,37,50,91);break;
                case "paper-shield":
                    Face(0x2d8e9d,11,10,89,10,80,68,50,93,20,68);Face(0x185e84,50,10,89,10,80,68,50,93);
                    Face(0x62c8d2,11,10,89,10,50,38);break;
                case "paper-stand":
                    Face(0x246b78,22,24,79,24,96,76,5,76);Face(0x58c0b1,22,24,79,24,64,76,5,76);
                    Face(0xa7ebdf,22,24,64,76,5,76);break;
                }
            }
        }
    }
}
