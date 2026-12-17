Shader "Yaneodo/Sheet87" {
 Properties { _Color("Paper", Color) = (.16,.40,.8,1) _Facing("Facing", Float) = 1 }
 SubShader {
  Tags { "RenderType"="Opaque" }
  Pass {
   Cull Off ZTest LEqual ZWrite On
   CGPROGRAM
   #pragma target 3.0
   #pragma vertex vert
   #pragma fragment frag
   #include "UnityCG.cginc"
   float4 _Color;
   float _Facing;
   struct Input {
    float4 position:POSITION;
    float3 normal:NORMAL;
    float3 edge:TEXCOORD0;
    float3 layer:TEXCOORD1;
   };
   struct Output {
    float4 pos:SV_POSITION;
    float3 n:TEXCOORD0;
    float3 edge:TEXCOORD1;
    float lift:TEXCOORD2;
    float tint:TEXCOORD3;
   };
   Output vert(Input v){
    Output o;
    o.pos=UnityObjectToClipPos(v.position);
    o.n=mul((float3x3)UNITY_MATRIX_V,UnityObjectToWorldNormal(v.normal));
    o.edge=v.edge;
    o.lift=v.layer.x;
    o.tint=v.layer.z;
    float bias=v.layer.y*_Facing*0.000003*o.pos.w;
    #if defined(UNITY_REVERSED_Z)
    o.pos.z+=bias;
    #else
    o.pos.z-=bias;
    #endif
    return o;
   }
   fixed4 frag(Output i,fixed facing:VFACE):SV_Target {
    float3 n=normalize(i.n);
    float3 px=i.edge/max(fwidth(i.edge),.00001);
    float boundary=min(min(px.x,px.y),px.z);
    float strokeWidth=1-smoothstep(.6,1.95,boundary);
    float shade=.76+.24*abs(dot(n,normalize(float3(-.3,.5,1))));
    float3 back=lerp(_Color.rgb,float3(.985,.99,1),.86);
    float3 tone=(facing>0?back:_Color.rgb);
    if(i.tint>0)tone=_Color.rgb*i.tint;
    if(i.tint<0)tone=lerp(_Color.rgb,float3(1,1,1),.68);
    if(i.tint< -1.5)tone=float3(.07,.09,.17);
    if(i.tint< -2.5)return fixed4(.98,.095,.035,1);
    float3 border=lerp(float3(.10,.18,.30),float3(.045,.22,.50),i.lift);
    float highlight=.045*(1-smoothstep(1.,12.,boundary));
    return fixed4(lerp(tone*shade+highlight,border,strokeWidth*(i.tint==0?.87:.52)),1);
   }
   ENDCG
  }
 }
}
