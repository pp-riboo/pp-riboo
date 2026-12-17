Shader "Yaneodo/FoldPreview" {
 Properties { _Color ("Paper", Color) = (.3,.6,.9,1) }
 SubShader {
  Tags { "RenderType"="Opaque" }
  Pass {
   Cull Off ZWrite On ZTest LEqual
   CGPROGRAM
   #pragma vertex vert
   #pragma fragment frag
   #pragma target 3.0
   #include "UnityCG.cginc"
   float4 _Color;
   float _Settled;
   struct Input {
    float4 vertex:POSITION;
    float3 normal:NORMAL;
    float3 edge:TEXCOORD0;
    float3 crease:TEXCOORD1;
   };
   struct Output {
    float4 pos:SV_POSITION;
    float3 n:TEXCOORD0;
    float3 edge:TEXCOORD1;
    float2 crease:TEXCOORD2;
   };
   Output vert(Input v) {
    Output o;
    o.pos=UnityObjectToClipPos(v.vertex);
    o.n=mul((float3x3)UNITY_MATRIX_V,UnityObjectToWorldNormal(v.normal));
    o.edge=v.edge;
    o.crease=v.crease.xy;
    // Separate coplanar layers only in the depth buffer, keeping shared creases watertight.
    float bias=v.crease.z*0.000003*o.pos.w;
    #if defined(UNITY_REVERSED_Z)
    o.pos.z+=bias;
    #else
    o.pos.z-=bias;
    #endif
    return o;
   }
   fixed4 frag(Output i, fixed facing:VFACE):SV_Target {
    if(i.crease.x<-.5) return fixed4(.09,.12,.19,1);
    // Distance from real polygon edges in pixels. Fan diagonals are masked in the mesh.
    float3 px=i.edge/max(fwidth(i.edge),.00001);
    float edge=1-smoothstep(.55,2.0,min(min(px.x,px.y),px.z));
    float3 normal=normalize(i.n);
    float light=.77+.23*abs(dot(normal,normalize(float3(-.32,.5,1))));
    float3 ink=float3(.08,.14,.24);
    float3 back=lerp(_Color.rgb,float3(1,.99,.96),lerp(.75,.21,_Settled));
    float3 base=(facing>0?_Color.rgb:back)*light;
    base=lerp(base,ink,.52*edge);
    float d=i.crease.x/max(fwidth(i.crease.x),.000001);
    float dash=1-smoothstep(.29,.35,abs(frac(i.crease.y*120)-.5));
    float creaseMask=(1-_Settled)*(1-smoothstep(1.6,3.2,d))*dash;
    return fixed4(lerp(base,float3(.07,.20,.48),creaseMask),1);
   }
   ENDCG
  }
 }
}
