Shader "Yaneodo/Paper39" {Properties {_Color("Paper",Color)=(.5,.7,.9,1)} SubShader {Tags {"RenderType"="Opaque"} Cull Off Pass {CGPROGRAM
#pragma vertex vert
#pragma fragment frag
#include "UnityCG.cginc"
fixed4 _Color;struct v2f {float4 pos:SV_POSITION;float3 normal:TEXCOORD0;};v2f vert(appdata_base v){v2f o;o.pos=UnityObjectToClipPos(v.vertex);o.normal=UnityObjectToWorldNormal(v.normal);return o;}
fixed4 frag(v2f i,fixed facing:VFACE):SV_Target {float light=.8+.2*abs(dot(normalize(i.normal),normalize(float3(.3,.4,1))));return fixed4((facing>0?_Color.rgb:fixed3(.98,.96,.88))*light,1);}
ENDCG}}}
