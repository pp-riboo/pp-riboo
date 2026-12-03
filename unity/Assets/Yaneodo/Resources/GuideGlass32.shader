Shader "Yaneodo/GuideGlass32" {
 Properties { _Color("ABS color",Color)=(1,1,1,1) _Gloss("Gloss",Range(0,1))=.65 }
 SubShader { Tags {"Queue"="Transparent" "RenderType"="Transparent"} Blend SrcAlpha OneMinusSrcAlpha ZWrite Off Cull Off Pass {
 CGPROGRAM
 #pragma vertex vert
 #pragma fragment frag
 #include "UnityCG.cginc"
 struct appdata {float4 vertex:POSITION;float3 normal:NORMAL;};
 struct v2f {float4 pos:SV_POSITION;float3 world:TEXCOORD0;float3 normal:TEXCOORD1;};
 float4 _Color;float _Gloss;
 v2f vert(appdata v){v2f o;o.pos=UnityObjectToClipPos(v.vertex);o.world=mul(unity_ObjectToWorld,v.vertex).xyz;o.normal=UnityObjectToWorldNormal(v.normal);return o;}
 float4 frag(v2f i):SV_Target {
  float3 v=normalize(_WorldSpaceCameraPos-i.world),n=normalize(i.normal);
  if(dot(n,v)<0)n=-n;
  float3 key=normalize(mul(unity_ObjectToWorld,float4(-.09,.13,-.12,1)).xyz-i.world),fill=normalize(float3(.8,.25,.45));
  float diffuse=.62+.34*saturate(dot(n,key))+.12*saturate(dot(n,fill));
  float3 h=normalize(key+v);float spec=pow(saturate(dot(n,h)),lerp(16,65,_Gloss))*.55*_Gloss;
  float soft=pow(saturate(dot(n,normalize(fill+v))),18)*.12*_Gloss;
  float rim=pow(1-saturate(dot(n,v)),4)*.055;
  return float4(saturate(_Color.rgb*diffuse+spec+soft+rim),.48+pow(1-saturate(dot(n,v)),3)*.4);
 }
 ENDCG
 }}
}
