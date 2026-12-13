// RE3 csde6f8914 writes signed 8-bit magnitudes with a shared exponent.
// cs4e928452 expands the compressed RGB before applying the game's BRDF.
#ifdef PACK
Texture2D<float4> Result : register(t0);
RWTexture2D<uint> Packed : register(u0);
[numthreads(8,8,1)]
void main(uint2 p : SV_DispatchThreadID) {
    uint w,h;
    Packed.GetDimensions(w,h);
    if (p.x >= w || p.y >= h) return;
    float3 rgb = clamp(Result[p].rgb, 0, 65504);
    float peak = max(rgb.r,max(rgb.g,rgb.b));
    rgb /= 1 + peak;
    uint e = (uint)clamp(ceil(log2(max(peak/(1+peak),1e-8))) + 15,0,31);
    uint3 m = (uint3)min(round(rgb * exp2(23.0 - e)),255.0);
    Packed[p] = m.x | (m.y << 9) | (m.z << 18) | (e << 27);
}
#else
cbuffer Camera : register(b0) {
    row_major float4x4 InverseVP;
    row_major float4x4 PreviousVP;
    float4 Eye;
    float4 Size; // RT width, height, projection handedness, unused
};
Texture2D<float> Depth : register(t0);
Texture2D<float4> Base : register(t1);
Texture2D<float4> Normal : register(t2);
Texture2D<uint> Raw : register(t3);
Texture2D<uint> Ray : register(t4);
RWTexture2D<float> LinearZ : register(u0);
RWTexture2D<float4> Motion : register(u1);
RWTexture2D<float4> Surface : register(u2);
RWTexture2D<float4> Albedo : register(u3);
RWTexture2D<float4> Noisy : register(u4);
[numthreads(8,8,1)]
void main(uint2 p : SV_DispatchThreadID) {
    if (any(p >= Size.xy)) return;
    uint w,h;
    Depth.GetDimensions(w,h);
    uint2 q = min(uint2((p+0.5)*float2(w,h)/Size.xy),uint2(w-1,h-1));
    float2 uv = (q+0.5)/float2(w,h);
    float d = Depth[q];
    float4 world = mul(float4(uv*float2(2,-2)+float2(-1,1),d,1),InverseVP);
    bool valid = d > 0 && world.w > 1e-7;
    float clipW = valid ? rcp(world.w) : 0;
    float4 prev = mul(float4(world.xyz*clipW,1),PreviousVP);
    LinearZ[p] = clipW * Size.z;
    float2 oldUV = prev.xy/max(prev.w,1e-5)*float2(0.5,-0.5)+0.5;
    Motion[p] = valid ? float4(clamp(oldUV-uv,-2,2),(prev.w-clipW)*Size.z,0) : 0;
    float4 nr = Normal[q], bc = Base[q];
    Surface[p] = nr;
    float3 n = float3(nr.xy*2-1,0);
    n.z = 1-abs(n.x)-abs(n.y);
    if (n.z < 0) n.xy = (1-abs(n.yx))*sign(n.xy);
    float nv = saturate(dot(normalize(n),normalize(Eye.xyz-world.xyz*clipW)));
    float3 f0 = max(0.04,bc.rgb*(nr.w > 0.667 ? bc.a : 0));
    float4 r = nr.z*float4(-1,-0.0275,-0.572,0.022)+float4(1,0.0425,1.04,-0.04);
    float2 ab = float2(-1.04,1.04)*(min(r.x*r.x,exp2(-9.28*nv))*r.x+r.y)+r.zw;
    Albedo[p] = float4(saturate(f0*ab.x+ab.y),1);
    uint bits = Raw[p];
    uint3 m = uint3(bits,bits>>9,bits>>18);
    float3 rgb = (m & 255u)*exp2(float(bits>>27)-23);
    rgb *= 1.0 - 2.0*float3((m>>8)&1u);
    rgb = max(rgb,0);
    float distanceHit = f16tof32(Ray[p]>>16);
    Noisy[p] = float4(min(rgb/max(1-max(rgb.x,max(rgb.y,rgb.z)),0.0001),65504),
                      min(abs(distanceHit),65504));
}
#endif
