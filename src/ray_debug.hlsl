// Display the actual denoiser signal after FSR, without feeding the view into FSR history.
cbuffer DebugParams : register(b0) { float4 SizeMode; };
Texture2D<float4> Before : register(t0);
Texture2D<float4> After : register(t1);
RWTexture2D<float3> Output : register(u0);
[numthreads(8,8,1)]
void main(uint2 p : SV_DispatchThreadID) {
    if (any(p >= SizeMode.xy)) return;
    uint w,h;
    Before.GetDimensions(w,h);
    uint2 q = min(uint2((p+0.5)*float2(w,h)/SizeMode.xy),uint2(w-1,h-1));
    After.GetDimensions(w,h);
    uint2 r = min(uint2((p+0.5)*float2(w,h)/SizeMode.xy),uint2(w-1,h-1));
    float3 a = Before[q].rgb, b = After[r].rgb;
    if (SizeMode.z == 3) {
        float2 xy = a.xy*2-1;
        float3 n = float3(xy,1-abs(xy.x)-abs(xy.y));
        if (n.z < 0) n.xy = (1-abs(n.yx))*float2(n.x>=0?1:-1,n.y>=0?1:-1);
        Output[p] = normalize(n)*0.5+0.5;
        return;
    }
    // RE3 stores exposure-scaled radiance. Apply diagnostic gain only after FSR.
    float3 v = SizeMode.z == 0 ? a : SizeMode.z == 1 ? b : 8*abs(a-b);
    Output[p] = min(max(v,0)*exp2(SizeMode.w),65504.0);
}
