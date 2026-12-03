Shader "Yaneodo/GuideLit" {
 Properties { _Color ("Color", Color) = (1,1,1,1) }
 SubShader { Tags { "RenderType"="Opaque" } Cull Off Pass {
  CGPROGRAM
  #pragma vertex vert
  #pragma fragment frag
  #include "UnityCG.cginc"
  struct appdata { float4 vertex:POSITION; float3 normal:NORMAL; };
  struct v2f { float4 pos:SV_POSITION; float3 surface:TEXCOORD0; };
  fixed4 _Color;
  v2f vert(appdata v) {v2f o;o.pos=UnityObjectToClipPos(v.vertex);o.surface=v.vertex.xyz;return o;}
  // LDraw faces may have opposite winding or duplicated vertices. Derive an
  // unsigned face normal so coplanar triangles receive consistent lighting.
  fixed4 frag(v2f i):SV_Target {float3 n=normalize(UnityObjectToWorldNormal(cross(ddx(i.surface),ddy(i.surface))));float light=.58+.42*abs(dot(n,normalize(float3(-.4,.7,-.65))));return fixed4(_Color.rgb*light,1);}
  ENDCG
 } }
}
