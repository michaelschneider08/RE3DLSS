// RE3 csde6f8914 writes signed 8-bit magnitudes with a shared exponent.
// cs4e928452 expands the compressed RGB before applying the game's BRDF.
float3 UnpackSH(uint bits) {
    uint3 m = uint3(bits,bits>>9,bits>>18);
    return (m & 255u)*exp2(float(bits>>27)-23)*(1.0-2.0*float3((m>>8)&1u));
}
float3 DecodeOct(float2 uv) {
    float3 n = float3(uv*2-1,0);
    n.z = 1-abs(n.x)-abs(n.y);
    if (n.z < 0) n.xy = (1-abs(n.yx))*float2(n.x>=0?1:-1,n.y>=0?1:-1);
    return normalize(n);
}
// RE3 cs4e928452 lines 278-301: cosine-convolved first-order SH and scaled Co/Cg.
float3 DecodeGI(float3 sh, float4 c, float3 n) {
    float y = max(0,2*(1.0233267*dot(sh,n.xzy)+0.8862269*c.x));
    float2 chroma = c.yz*(0.2820948*y/max(c.x+1e-6,1e-6));
    return max(0,y+0.5*float3(chroma.x-chroma.y,chroma.y,-chroma.x-chroma.y));
}
// Limit the inverse of RE3's compressed radiance near saturation. A single
// rounded channel at 1.0 used to expand to 10000 before temporal filtering.
float Peak(float3 c) { return max(c.x,max(c.y,c.z)); }
float3 SafeRadiance(float3 c) {
    if (!all(isfinite(c))) return 0;
    c = max(c,0);
    return c * (1.0/max(1.0, Peak(c)/256.0));
}
float3 Compress(float3 c) {
    c = SafeRadiance(c);
    return c / (1.0 + Peak(c));
}
#ifdef PACK
Texture2D<float4> Result : register(t0);
#ifdef GI
Texture2D<uint> OriginalSH : register(t1);
Texture2D<float4> OriginalCoCg : register(t2);
Texture2D<float4> Normals : register(t3);
Texture2D<float> LinearDepth : register(t4);
Texture2D<float4> Velocity : register(t5);
Texture2D<float4> History : register(t6);
RWTexture2D<float4> PackedCoCg : register(u1);
RWTexture2D<float4> NextHistory : register(u2);
cbuffer GIParams : register(b0) {
    float Spatial : packoffset(c0.x);
    float Fast : packoffset(c0.y);
    float Blend : packoffset(c9.w);
};

// Sample only indirect radiance. Reject depth breaks, off-axis surfaces,
// material changes and extreme radiance differences before averaging.
float3 SpatialGI(int2 p, int2 size, float3 center, float z) {
    if (Spatial <= 0 || abs(z) < 0.001) return center;
    float4 surface = Normals[p];
    float3 n = DecodeOct(surface.xy);
    float3 sum = center;
    float weights = 1;
    float3 luma = float3(0.25,0.5,0.25);
    float y = dot(center,luma);
    float dz = max(0.01,abs(z)*0.02);
    const int2 offsets[8] = {int2(2,0),int2(-2,0),int2(0,2),int2(0,-2),
                             int2(-4,-4),int2(4,-4),int2(-4,4),int2(4,4)};
    [loop] for (int i=0;i<(Fast > 0 ? 4 : 8);++i) {
        int2 q = clamp(p+offsets[i],0,size-1);
        float4 other = Normals[q];
        float3 light = SafeRadiance(Result[q].rgb);
        float v = dot(light,luma);
        float weight = saturate(1-abs(LinearDepth[q]-z)/dz);
        weight *= saturate(1-12*(1-dot(n,DecodeOct(other.xy))));
        weight *= saturate(1-4*abs(other.w-surface.w));
        weight *= saturate(1-abs(y-v)/(0.003+0.75*(y+v)));
        weight *= i<4 ? 1.0 : 0.5;
        sum += light*weight;
        weights += weight;
    }
    return lerp(center,sum/weights,Spatial);
}

// Reproject in signal pixels, reject newly visible surfaces and clamp the
// previous light to the current neighborhood before blending. Alpha holds Z.
float3 Stabilize(uint2 p, uint2 size, int2 guide, int2 guideSize, float3 current, float z) {
    if (Blend <= 0 || abs(z) < 0.001 || abs(z) > 65000) return current;
    float3 mv = Velocity[guide].xyz;
    if (!all(isfinite(mv))) return current;
    float2 shift = mv.xy * size;
    float2 prev = float2(p) + shift;
    if (any(prev < 0) || any(prev > float2(size-1))) return current;
    int2 base = int2(floor(prev));
    float2 f = frac(prev);
    float expected = z + mv.z;
    float tolerance = max(0.015, abs(expected)*0.015);
    float3 sum = 0;
    float total = 0;
    [unroll] for (int j=0;j<2;j++) [unroll] for (int i=0;i<2;i++) {
        float4 old = History[min(base+int2(i,j),int2(size)-1)];
        if (!all(isfinite(old))) old = float4(0,0,0,expected+2*tolerance);
        float weight = (i ? f.x : 1-f.x)*(j ? f.y : 1-f.y);
        weight *= saturate(1-abs(old.w-expected)/tolerance);
        sum += old.rgb*weight;
        total += weight;
    }
    if (total < 0.2) return current;
    float3 lo = current, hi = current;
    [unroll] for (int k=0;k<4;k++) {
        int2 offset = k==0 ? int2(-1,0) : k==1 ? int2(1,0) : k==2 ? int2(0,-1) : int2(0,1);
        int2 q = clamp(guide+offset,0,guideSize-1);
        float3 v = SafeRadiance(Result[q].rgb);
        if (abs(LinearDepth[q]-z) < tolerance) {
            lo = min(lo,v);
            hi = max(hi,v);
        }
    }
    float3 margin = current*0.08 + 0.0001;
    float3 bounded = clamp(sum/total,max(0,lo-margin),hi+margin);
    return lerp(current,bounded,Blend*total/(1+0.05*length(shift)));
}
uint PackSH(float3 v) {
    float3 a = abs(v);
    uint e = (uint)clamp(ceil(log2(max(1e-8,max(a.x,max(a.y,a.z)))))+15,0,31);
    uint3 m = (uint3)min(round(a*exp2(23.0-e)),255.0);
    m |= uint3(v.x<0?256:0,v.y<0?256:0,v.z<0?256:0);
    return m.x | (m.y<<9) | (m.z<<18) | (e<<27);
}
#endif
RWTexture2D<uint> Packed : register(u0);
[numthreads(8,8,1)]
void main(uint2 p : SV_DispatchThreadID) {
    uint w,h;
    Packed.GetDimensions(w,h);
    if (p.x >= w || p.y >= h) return;
    // Keep RE3's packed signals and temporal history at their original extent.
    uint rw,rh;
    Result.GetDimensions(rw,rh);
    int2 extent = int2(rw,rh);
    float2 pos = (p+0.5)*float2(rw,rh)/float2(w,h)-0.5;
    int2 guide = clamp(int2(floor(pos+0.5)),0,extent-1);
    float3 rgb;
    if (rw == w && rh == h) {
        rgb = Result[p].rgb;
    } else {
        int2 a = int2(floor(pos));
        int2 b = min(a+1,extent-1);
        a = max(a,0);
        float2 f = frac(pos);
        // Interpolate in bounded space. Linear HDR interpolation spreads
        // a tiny specular highlight into surrounding dark pixels.
        rgb = lerp(lerp(Compress(Result[a].rgb),Compress(Result[int2(b.x,a.y)].rgb),f.x),
                   lerp(Compress(Result[int2(a.x,b.y)].rgb),Compress(Result[b].rgb),f.x),f.y);
        rgb /= max(1.0-Peak(rgb),1.0/257.0);
    }
    rgb = SafeRadiance(rgb);
#ifdef GI
    float z = LinearDepth[guide];
    rgb = SpatialGI(guide,extent,rgb,z);
    rgb = SafeRadiance(Stabilize(p,uint2(w,h),guide,extent,rgb,z));
    NextHistory[p] = float4(rgb,clamp(z,-65504,65504));
#endif
    float peak = max(rgb.r,max(rgb.g,rgb.b));
    rgb /= 1 + peak;
#ifdef GI
    float4 c = OriginalCoCg[p];
    float3 sh = UnpackSH(OriginalSH[p]);
    float3 n = DecodeOct(Normals[guide].xy);
    float y = dot(rgb,float3(0.25,0.5,0.25));
    float oldY = 2*(1.0233267*dot(sh,n.xzy)+0.8862269*c.x);
    // Preserve the directional lobe where well conditioned. Rebuild DC at dark edges.
    float scale = oldY > 1e-5 ? min(4.0,y/oldY) : 0;
    uint bits = PackSH(sh*scale);
    float dc = max(0,(0.5*y-1.0233267*dot(UnpackSH(bits),n.xzy))/0.8862269);
    float2 coCg = float2(rgb.r-rgb.b,2*(rgb.g-y))*(dc+1e-6)/max(0.2820948*y,1e-7);
    Packed[p] = bits;
    PackedCoCg[p] = float4(dc,coCg,c.w);
#else
    uint e = (uint)clamp(ceil(log2(max(peak/(1+peak),1e-8))) + 15,0,31);
    uint3 m = (uint3)min(round(rgb * exp2(23.0 - e)),255.0);
    Packed[p] = m.x | (m.y << 9) | (m.z << 18) | (e << 27);
#endif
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
#ifdef GI
Texture2D<float4> CoCg : register(t4);
#else
Texture2D<uint> Ray : register(t4);
#endif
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
    uint sw,sh;
    Raw.GetDimensions(sw,sh);
    uint2 signal = min(uint2((p+0.5)*float2(sw,sh)/Size.xy),uint2(sw-1,sh-1));
    float d = Depth[q];
    float4 world = mul(float4(uv*float2(2,-2)+float2(-1,1),d,1),InverseVP);
    bool valid = d > 0 && all(isfinite(world)) && world.w > 1e-7;
    float clipW = valid ? rcp(world.w) : 0;
    float4 prev = mul(float4(world.xyz*clipW,1),PreviousVP);
    LinearZ[p] = clipW * Size.z;
    float2 oldUV = prev.xy/max(prev.w,1e-5)*float2(0.5,-0.5)+0.5;
    Motion[p] = valid && prev.w > 1e-5 && all(isfinite(prev)) ? float4(clamp(oldUV-uv,-2,2),(prev.w-clipW)*Size.z,0) : 0;
    float4 nr = Normal[q], bc = Base[q];
    Surface[p] = nr;
    float3 n = DecodeOct(nr.xy);
#ifdef GI
    Albedo[p] = float4(bc.rgb*(1-(nr.w > 0.667 ? bc.a : 0)),1);
    float3 rgb = DecodeGI(UnpackSH(Raw[signal]),CoCg[signal],n);
    // The game's filtered diffuse history has no independent hit distance.
    float distanceHit = 65504.0;
#else
    float3 eyeDir = Eye.xyz-world.xyz*clipW;
    float nv = saturate(dot(n,eyeDir)*rsqrt(max(dot(eyeDir,eyeDir),1e-10)));
    float3 f0 = max(0.04,bc.rgb*(nr.w > 0.667 ? bc.a : 0));
    float4 r = nr.z*float4(-1,-0.0275,-0.572,0.022)+float4(1,0.0425,1.04,-0.04);
    float2 ab = float2(-1.04,1.04)*(min(r.x*r.x,exp2(-9.28*nv))*r.x+r.y)+r.zw;
    Albedo[p] = float4(saturate(f0*ab.x+ab.y),1);
    float3 rgb = max(UnpackSH(Raw[signal]),0);
    float distanceHit = f16tof32(Ray[signal]>>16);
#endif
    float3 light = valid ? SafeRadiance(rgb/max(1-Peak(rgb),1.0/257.0)) : 0;
    Noisy[p] = float4(light,isfinite(distanceHit) ? min(abs(distanceHit),65504) : 65504);
}
#endif
