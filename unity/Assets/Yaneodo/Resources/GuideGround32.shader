Shader "Yaneodo/GuideGround32" {
 Properties {_Color("Stage",Color)=(.945,.953,.96,1)}
 SubShader {Tags {"RenderType"="Opaque"} Cull Off Pass {CGPROGRAM
 #pragma vertex vert
 #pragma fragment frag
 #include "UnityCG.cginc"
 float4 _Color;struct v2f {float4 pos:SV_POSITION;float2 uv:TEXCOORD0;};
 v2f vert(appdata_base v){v2f o;o.pos=UnityObjectToClipPos(v.vertex);o.uv=v.texcoord.xy;return o;}
 fixed4 frag(v2f i):SV_Target {float2 d=(i.uv-.5)*float2(1.1,.8);float shadow=exp(-dot(d,d)*75)*.19;return fixed4(_Color.rgb-shadow,1);}
 ENDCG}}}
