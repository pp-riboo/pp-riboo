Shader "Hidden/Riboo/CameraOrientation90"
{
    Properties { _MainTex ("Camera", 2D) = "white" {} }
    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass
        {
            CGPROGRAM
            #pragma vertex vert_img
            #pragma fragment frag
            #include "UnityCG.cginc"
            sampler2D _MainTex;
            float4 _TransformX, _TransformY;
            fixed4 frag(v2f_img i) : SV_Target
            {
                float3 uv = float3(i.uv, 1);
                float2 source = float2(dot(_TransformX.xyz,uv),dot(_TransformY.xyz,uv));
                return fixed4(tex2D(_MainTex,source).rgb,1);
            }
            ENDCG
        }
    }
}
