// Called inside the dispatch hook. Hold g_resMutex then g_rtMutex, as in the TAA pass.
struct RayState {
    Texture raw, ray, backup, packed, result, guides[5], packedCoCg, backupCoCg;
    Texture history[2];
    int latest = -1;
    uint32_t depthWidth = 0, depthHeight = 0;
    pipeline_layout layout[3] = {};
    pipeline pipe[3] = {};
    // The last completed TAA replacement identifies the next RT -> TAA interval.
    // REFramework may register Present but never deliver it under Proton.
    uint64_t dispatches = 0;
    uint64_t captured = ~0ull, last = ~0ull;
    float eye[3] = {};
    std::string status = "Waiting for ray tracing";
} rays, giRays;

bool rayResetPending = false;
unsigned RayExtent(unsigned size) {
    return g_set.fastRays && size >= 512 ? (size+1)/2 : size;
}

void DestroySignal(device* dev, RayState& rays) {
    for (auto& t : rays.history) Retire(t);
    Retire(rays.packedCoCg);
    Retire(rays.backupCoCg);
    for (auto& t : rays.guides) Retire(t);
    for (auto t : {&rays.raw,&rays.ray,&rays.backup,&rays.packed,&rays.result}) Retire(*t);
    for (auto p : rays.pipe) if (p.handle) dev->destroy_pipeline(p);
    for (auto l : rays.layout) if (l.handle) dev->destroy_pipeline_layout(l);
    rays = RayState();
}

void DestroyRays(device* dev) {
    DestroySignal(dev,rays);
    DestroySignal(dev,giRays);
}

bool RayPipeline(device* dev, RayState& rays, int pass) {
    const bool gi = &rays == &giRays;
    if (rays.pipe[pass].handle) return true;
    constant_range c = {};
    c.count = 40;
    c.visibility = shader_stage::all_compute;
    descriptor_range srv = {};
    srv.count = pass == 2 ? 2 : pass ? (gi ? 7 : 1) : 5;
    srv.visibility = shader_stage::all_compute;
    srv.type = descriptor_type::shader_resource_view;
    descriptor_range uav = srv;
    uav.count = pass == 2 ? 1 : pass ? (gi ? 3 : 1) : 5;
    uav.type = descriptor_type::unordered_access_view;
    const pipeline_layout_param params[] = {pipeline_layout_param(c),pipeline_layout_param(srv),pipeline_layout_param(uav)};
    shader_desc cs = {};
    cs.code = pass ? kPackRayCs : kRedstoneCs;
    cs.code_size = pass ? sizeof(kPackRayCs) : sizeof(kRedstoneCs);
    if (gi) {
        cs.code = pass ? kPackGiCs : kGiCs;
        cs.code_size = pass ? sizeof(kPackGiCs) : sizeof(kGiCs);
    }
    if (pass == 2) {
        cs.code = kRayDebugCs;
        cs.code_size = sizeof(kRayDebugCs);
    }
    pipeline_subobject sub = {pipeline_subobject_type::compute_shader,1,&cs};
    auto& layout = rays.layout[pass];
    if (!layout.handle && !dev->create_pipeline_layout(3,params,&layout)) return false;
    return dev->create_pipeline(layout,1,&sub,&rays.pipe[pass]);
}

// Prepare each signal independently. Only replace the game inputs after a successful dispatch.
struct RaySwap {
    resource target;
    resource_usage state;
    Texture *backup, *packed;
};

bool FilterSignal(command_list* cl, const ListState& s, RayState& rays, RaySwap* swaps) {
    const bool gi = &rays == &giRays;
    device* dev = cl->get_device();
    auto get = [&](unsigned reg, bool uav = false) { return ComputeView(dev,s.compute,reg,uav); };
    constexpr auto read = resource_usage::shader_resource_non_pixel;
    constexpr auto write = resource_usage::unordered_access;
    constexpr auto src = resource_usage::copy_source;
    constexpr auto dst = resource_usage::copy_dest;
    auto& status = rays.status;
    if ((!gi && rays.captured != g_replaced) || rays.last == g_replaced) return false;
    rays.captured = ~0ull;
    resource target = get(kUpSignal+(gi ? 0 : 2)), depth = get(0), base = get(kUpBase), normal = get(kUpNormal);
    resource chroma = gi ? get(kUpSignal+1) : resource{0};
    if (!target.handle || !depth.handle || !base.handle || !normal.handle || (gi && !chroma.handle))
        return status = "Missing RT inputs", false;
    RtWatch(target);
    if (gi) RtWatch(chroma);
    auto state = g_rt.states[target.handle];
    if ((state & read) == 0 || (gi && (g_rt.states[chroma.handle] & read) == 0))
        return status = "Waiting for signal state", false;
    const auto td = dev->get_resource_desc(target), dd = dev->get_resource_desc(depth);
    const auto bd = dev->get_resource_desc(base), nd = dev->get_resource_desc(normal);
    const unsigned w = gi ? td.texture.width : rays.raw.w, h = gi ? td.texture.height : rays.raw.h;
    if (gi) {
        const auto cd = dev->get_resource_desc(chroma);
        if (!w || !h || cd.texture.width != w || cd.texture.height != h || cd.texture.format != format::r16g16b16a16_float)
            return status = "Unexpected GI chroma format", false;
        if (!fsr::PrepareRay(true,RayExtent(w),RayExtent(h),status)) return false;
    }
    if (td.texture.width != w || td.texture.height != h || td.texture.format != format::r32_uint ||
        !dd.texture.width || !dd.texture.height || bd.texture.width != dd.texture.width ||
        nd.texture.width != dd.texture.width || bd.texture.height != dd.texture.height ||
        nd.texture.height != dd.texture.height) return status = "Unexpected RT dimensions", false;
    float scene[kSceneInfoFloats] = {};
    std::string how;
    fsr::RayInputs in = {};
    if (!ReadSceneInfoFrom(dev,s.compute,scene,&how) || !RtMatrices(scene,in.view,in.proj))
        return status = "Missing RT camera", false;
    in.diffuse = gi;
    in.stability = std::fmin(1.f,std::fmax(0.f,g_set.giStability));
    in.w = RayExtent(w);
    in.h = RayExtent(h);
    in.frame = static_cast<unsigned>(g_replaced);
    in.jx = JitterX(scene,in.w);
    in.jy = JitterY(scene,in.h);
    in.proj[8] = in.proj[9] = 0;
    // RE3 can keep 1920x1080 signal textures even for a 1280x720 G-buffer.
    // The guide shader maps signal centers to depth texels in normalized UVs.
    in.reset = rays.depthWidth != dd.texture.width || rays.depthHeight != dd.texture.height ||
               rays.last == ~0ull || rays.last + 1 != g_replaced || CameraCut(scene) || rays.result.w != in.w || rays.result.h != in.h;
    float constants[40] = {};
    memcpy(constants,scene+56,64);
    memcpy(constants+16,scene+kPrevViewProj,64);
    for (int i=0; i<3; ++i) {
        constants[32+i] = scene[31+4*i];
        in.delta[i] = in.reset ? 0.f : rays.eye[i]-constants[32+i];
    }
    constants[36] = float(in.w);
    constants[37] = float(in.h);
    constants[38] = in.proj[11] < 0 ? -1.f : 1.f;
    resource_view inputs[] = {RtView(dev,depth,format::r32_float_x8_uint,false),
        RtView(dev,base,RtSrvFormat(bd.texture.format),false),RtView(dev,normal,RtSrvFormat(nd.texture.format),false),
        gi ? RtView(dev,target,format::r32_uint,false) : rays.raw.srv,
        gi ? RtView(dev,chroma,format::r16g16b16a16_float,false) : rays.ray.srv};
    for (auto v : inputs) if (!v.handle) return status = "Cannot read RT inputs", false;
    if (!RayPipeline(dev,rays,0) || !RayPipeline(dev,rays,1)) return status = "Ray shader setup failed", false;
    auto ensure = [&](Texture& t, format fmt, bool reduced = false) {
        if (!Ensure(dev,t,reduced ? in.w : w,reduced ? in.h : h,fmt,resource_usage::shader_resource | write | src,write,"FSR ray")) return false;
        // Texture's second view is retired together with the resource.
        if (!t.rtv.handle) dev->create_resource_view(t.res,write,resource_view_desc(fmt),&t.rtv);
        return t.srv.handle && t.rtv.handle;
    };
    constexpr auto half4 = format::r16g16b16a16_float;
    resource_view outputs[5];
    for (int i=0; i<5; ++i) {
        if (!ensure(rays.guides[i],i ? half4 : format::r32_float,true)) return status = "Guide allocation failed", false;
        outputs[i] = rays.guides[i].rtv;
    }
    if (!ensure(rays.result,half4,true) || !ensure(rays.packed,format::r32_uint) ||
        !Ensure(dev,rays.backup,w,h,format::r32_uint,src|dst,dst,"reflection backup"))
        return status = "Ray output allocation failed", false;
    if (gi && (!ensure(rays.packedCoCg,half4) || !Ensure(dev,rays.backupCoCg,w,h,half4,src|dst,dst,"GI backup")))
        return status = "GI output allocation failed", false;
    // GI pack also writes the next history. Keep the read/write images distinct.
    const float smoothing = std::fmin(0.9f,std::fmax(0.f,g_set.giSmoothing));
    const int next = rays.latest == 0 ? 1 : 0;
    if (gi) {
        for (auto& t : rays.history)
            if (!ensure(t,half4)) return status = "GI history allocation failed", false;
        // The pack shader can reuse c0.x after the guide shader has run.
        constants[39] = (in.reset || rays.latest < 0) ? 0.f : smoothing;
    }
    auto run = [&](int pass, resource_view* srvs, resource_view* uavs) {
        auto layout = rays.layout[pass];
        cl->bind_pipeline(pipeline_stage::all_compute,rays.pipe[pass]);
        cl->push_constants(shader_stage::all_compute,layout,0,0,40,constants);
        descriptor_table_update u = {};
        u.count = pass ? (gi ? 7 : 1) : 5;
        u.type = descriptor_type::shader_resource_view;
        u.descriptors = srvs;
        cl->push_descriptors(shader_stage::all_compute,layout,1,u);
        u.count = pass ? (gi ? 3 : 1) : 5;
        u.type = descriptor_type::unordered_access_view;
        u.descriptors = uavs;
        cl->push_descriptors(shader_stage::all_compute,layout,2,u);
        cl->dispatch(((pass ? w : in.w)+7)/8,((pass ? h : in.h)+7)/8,1);
    };
    for (auto& t : rays.guides) Transition(cl,t,write);
    run(0,inputs,outputs);
    for (auto& t : rays.guides) Transition(cl,t,read);
    Transition(cl,rays.result,write);
    auto native = [](Texture& t) { return reinterpret_cast<ID3D12Resource*>(t.res.handle); };
    in.depth = native(rays.guides[0]);
    in.motion = native(rays.guides[1]);
    in.normal = native(rays.guides[2]);
    in.albedo = native(rays.guides[3]);
    in.noisy = native(rays.guides[4]);
    in.output = native(rays.result);
    if (!fsr::Denoise(reinterpret_cast<ID3D12GraphicsCommandList*>(cl->get_native()),in,status)) {
        Restore(cl,s);
        return false;
    }
    Transition(cl,rays.result,read);
    Transition(cl,rays.packed,write);
    if (gi) {
        Transition(cl,rays.history[1-next],read);
        Transition(cl,rays.history[next],write);
    }
    resource_view packInputs[] = {rays.result.srv,inputs[3],inputs[4],rays.guides[2].srv,
                                  rays.guides[0].srv,rays.guides[1].srv,rays.history[1-next].srv};
    resource_view packOutputs[] = {rays.packed.rtv,rays.packedCoCg.rtv,rays.history[next].rtv};
    if (gi) Transition(cl,rays.packedCoCg,write);
    if (gi) constants[0] = std::fmin(1.f,std::fmax(0.f,g_set.giSpatial));
    if (gi) constants[1] = in.w != w || in.h != h ? 1.f : 0.f;
    run(1,packInputs,packOutputs);
    if (gi) {
        Transition(cl,rays.packedCoCg,src);
        Transition(cl,rays.history[next],read);
        rays.latest = next;
    }
    Transition(cl,rays.packed,src);
    Restore(cl,s);
    swaps[0] = {target,state,&rays.backup,&rays.packed};
    if (gi) swaps[1] = {chroma,g_rt.states[chroma.handle],&rays.backupCoCg,&rays.packedCoCg};
    memcpy(rays.eye,constants+32,sizeof(rays.eye));
    rays.depthWidth = dd.texture.width;
    rays.depthHeight = dd.texture.height;
    if (in.reset) Log("FSR Ray Regeneration: filtering %s at %ux%u, depth %ux%u (history reset)",
                      gi ? "diffuse GI" : "reflections", in.w, in.h,rays.depthWidth,rays.depthHeight);
    rays.last = g_replaced;
    ++rays.dispatches;
    if (rays.dispatches == 2 || rays.dispatches == 120 || rays.dispatches % 1800 == 0)
        Log("Redstone %s: %llu dispatches, render %llu, present %llu, reset %d",
            gi ? "GI" : "reflections", rays.dispatches, g_replaced, g_presentCount.load(), int(in.reset));
    if (in.reset || status.rfind("Filtering",0) != 0)
        status = "Filtering at " + std::to_string(in.w) + "x" + std::to_string(in.h);
    return true;
}

bool RayPass(command_list* cl, const ListState& s, uint32_t id, uint32_t x, uint32_t y, uint32_t z) {
    if (id != kRtShadeSpecular && id != kRtShadeDiffuse && id != kRtUpscale) return false;
    std::lock_guard<std::mutex> resources(g_resMutex);
    if (!g_set.enabled || g_active != Tech::Fsr || !g_replaced) return false;
    std::lock_guard<std::mutex> rt(g_rtMutex);
    if (rayResetPending) {
        fsr::ResetRayContexts();
        for (auto* signal : {&giRays, &rays}) {
            signal->last = signal->captured = ~0ull;
            signal->latest = -1;
            signal->status = "Waiting for ray tracing";
        }
        rayResetPending = false;
        Log("Redstone histories reset at render %llu", g_replaced);
    }
    if (!g_set.redstone) return false;
    device* dev = cl->get_device();
    auto get = [&](unsigned reg, bool uav = false) { return ComputeView(dev,s.compute,reg,uav); };
    constexpr auto read = resource_usage::shader_resource_non_pixel;
    constexpr auto write = resource_usage::unordered_access;
    constexpr auto src = resource_usage::copy_source;
    constexpr auto dst = resource_usage::copy_dest;
    auto& status = rays.status;
    if (id == kRtShadeDiffuse) {
        if (g_set.rayGI) {
            RtWatch(get(0,true));
            RtWatch(get(1,true));
        }
        return false;
    }
    if (id == kRtShadeSpecular) {
        rays.captured = ~0ull;
        if (!g_set.raySpec) return false;
        resource color = get(0,true), direction = get(1,true);
        if (!color.handle || !direction.handle) return status = "Missing reflection UAVs", false;
        auto a = dev->get_resource_desc(color), b = dev->get_resource_desc(direction);
        unsigned w = a.texture.width, h = a.texture.height;
        if (!w || !h || a.texture.format != format::r32_uint || b.texture.format != format::r32_uint ||
            b.texture.width != w || b.texture.height != h) return status = "Unexpected reflection format", false;
        RtWatch(color);
        if (!fsr::PrepareRay(false,RayExtent(w),RayExtent(h),status)) return false;
        for (Texture* t : {&rays.raw,&rays.ray})
            if (!Ensure(dev,*t,w,h,format::r32_uint,resource_usage::shader_resource | dst,dst,"raw ray") ||
                !t->srv.handle) return status = "Ray capture allocation failed", false;
        // u0 is reused as filtered history before composition. Snapshot immediately after shading.
        cl->dispatch(x,y,z);
        auto capture = [&](resource r, Texture& t) {
            Transition(cl,t,dst);
            cl->barrier(r,write,src);
            cl->copy_resource(r,t.res);
            cl->barrier(r,src,write);
            Transition(cl,t,read);
        };
        capture(color,rays.raw);
        capture(direction,rays.ray);
        rays.captured = g_replaced;
        return true;
    }
    RaySwap swaps[3] = {};
    unsigned count = 0;
    if (g_set.rayGI && FilterSignal(cl,s,giRays,swaps)) count += 2;
    if (g_set.raySpec && FilterSignal(cl,s,rays,swaps+count)) ++count;
    if (!count) return false;
    // A split comparison still runs both histories over the full image.
    for (unsigned i=0; i<count; ++i) {
        auto [target,state,backup,packed] = swaps[i];
        Transition(cl,*backup,dst);
        cl->barrier(target,state,src);
        cl->copy_resource(target,backup->res);
        cl->barrier(target,src,dst);
        if (g_set.rayDebug == 1) {
            const auto left = static_cast<uint32_t>(g_set.raySplit*packed->w);
            subresource_box box = {left,0,0,packed->w,packed->h,1};
            cl->copy_texture_region(packed->res,0,&box,target,0,&box);
        } else cl->copy_resource(packed->res,target);
        cl->barrier(target,dst,state);
    }
    cl->dispatch(x,y,z);
    for (unsigned i=0; i<count; ++i) {
        auto [target,state,backup,packed] = swaps[i];
        Transition(cl,*backup,src);
        cl->barrier(target,state,dst);
        cl->copy_resource(backup->res,target);
        cl->barrier(target,dst,state);
    }
    return true;
}

void ShowRayDebug(command_list* cl, Texture& output, int view) {
    // Never display a previous render's buffers, including on a failed dispatch.
    const bool normals = view == 8;
    auto& signal = (view < 5 || (normals && giRays.last == g_replaced)) ? giRays : rays;
    device* dev = cl->get_device();
    if (signal.last != g_replaced || !RayPipeline(dev,signal,2)) return;
    auto uav = RtView(dev,output.res,output.fmt,true);
    if (!uav.handle) return;
    auto layout = signal.layout[2];
    float params[] = {float(output.w),float(output.h),normals ? 3.f : float((view-2)%3),g_set.rayDebugGain};
    resource_view inputs[] = {signal.guides[normals ? 2 : 4].srv,
                              signal.latest >= 0 ? signal.history[signal.latest].srv : signal.result.srv};
    constexpr auto write = resource_usage::unordered_access;
    cl->barrier(output.res,write,write);
    cl->bind_pipeline(pipeline_stage::all_compute,signal.pipe[2]);
    cl->push_constants(shader_stage::all_compute,layout,0,0,4,params);
    descriptor_table_update u = {};
    u.count = 2;
    u.type = descriptor_type::shader_resource_view;
    u.descriptors = inputs;
    cl->push_descriptors(shader_stage::all_compute,layout,1,u);
    u.count = 1;
    u.type = descriptor_type::unordered_access_view;
    u.descriptors = &uav;
    cl->push_descriptors(shader_stage::all_compute,layout,2,u);
    cl->dispatch((output.w+7)/8,(output.h+7)/8,1);
    cl->barrier(output.res,write,write);
}
