// Called inside the dispatch hook. Hold g_resMutex then g_rtMutex, as in the TAA pass.
struct RayState {
    Texture raw, ray, backup, packed, result, guides[5];
    pipeline_layout layout[2] = {};
    pipeline pipe[2] = {};
    uint64_t captured = ~0ull, last = ~0ull;
    float eye[3] = {};
    std::string status = "Waiting for ray tracing";
} rays;

void DestroyRays(device* dev) {
    for (auto& t : rays.guides) Retire(t);
    for (auto t : {&rays.raw,&rays.ray,&rays.backup,&rays.packed,&rays.result}) Retire(*t);
    for (auto p : rays.pipe) if (p.handle) dev->destroy_pipeline(p);
    for (auto l : rays.layout) if (l.handle) dev->destroy_pipeline_layout(l);
    rays = RayState();
}

bool RayPipeline(device* dev, int pass) {
    if (rays.pipe[pass].handle) return true;
    constant_range c = {};
    c.count = 40;
    c.visibility = shader_stage::all_compute;
    descriptor_range srv = {};
    srv.count = pass ? 1 : 5;
    srv.visibility = shader_stage::all_compute;
    srv.type = descriptor_type::shader_resource_view;
    descriptor_range uav = srv;
    uav.type = descriptor_type::unordered_access_view;
    const pipeline_layout_param params[] = {pipeline_layout_param(c),pipeline_layout_param(srv),pipeline_layout_param(uav)};
    shader_desc cs = {};
    cs.code = pass ? kPackRayCs : kRedstoneCs;
    cs.code_size = pass ? sizeof(kPackRayCs) : sizeof(kRedstoneCs);
    pipeline_subobject sub = {pipeline_subobject_type::compute_shader,1,&cs};
    auto& layout = rays.layout[pass];
    if (!layout.handle && !dev->create_pipeline_layout(3,params,&layout)) return false;
    return dev->create_pipeline(layout,1,&sub,&rays.pipe[pass]);
}

bool RayPass(command_list* cl, const ListState& s, uint32_t id, uint32_t x, uint32_t y, uint32_t z) {
    if (!g_set.enabled || !g_set.redstone || (id != kRtShadeSpecular && id != kRtUpscale)) return false;
    std::lock_guard<std::mutex> resources(g_resMutex);
    if (g_active != Tech::Fsr || !g_lastRun || g_frame > g_lastRun + 1) return false;
    std::lock_guard<std::mutex> rt(g_rtMutex);
    device* dev = cl->get_device();
    auto get = [&](unsigned reg, bool uav = false) { return ComputeView(dev,s.compute,reg,uav); };
    constexpr auto read = resource_usage::shader_resource_non_pixel;
    constexpr auto write = resource_usage::unordered_access;
    constexpr auto src = resource_usage::copy_source;
    constexpr auto dst = resource_usage::copy_dest;
    auto& status = rays.status;
    if (id == kRtShadeSpecular) {
        rays.captured = ~0ull;
        resource color = get(0,true), direction = get(1,true);
        if (!color.handle || !direction.handle) return status = "Missing reflection UAVs", false;
        auto a = dev->get_resource_desc(color), b = dev->get_resource_desc(direction);
        unsigned w = a.texture.width, h = a.texture.height;
        if (!w || !h || a.texture.format != format::r32_uint || b.texture.format != format::r32_uint ||
            b.texture.width != w || b.texture.height != h) return status = "Unexpected reflection format", false;
        RtWatch(color);
        if (!fsr::PrepareRay(w,h,status)) return false;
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
        rays.captured = g_frame;
        return true;
    }
    if (rays.captured != g_frame || rays.last == g_frame) return false;
    rays.captured = ~0ull;
    const unsigned w = rays.raw.w, h = rays.raw.h;
    resource target = get(kUpSignal+2), depth = get(0), base = get(kUpBase), normal = get(kUpNormal);
    if (!target.handle || !depth.handle || !base.handle || !normal.handle) return status = "Missing RT inputs", false;
    RtWatch(target);
    auto state = g_rt.states[target.handle];
    if ((state & read) == 0) return status = "Waiting for reflection state", false;
    const auto td = dev->get_resource_desc(target), dd = dev->get_resource_desc(depth);
    const auto bd = dev->get_resource_desc(base), nd = dev->get_resource_desc(normal);
    if (td.texture.width != w || td.texture.height != h || td.texture.format != format::r32_uint ||
        dd.texture.width < w || dd.texture.height < h || bd.texture.width != dd.texture.width ||
        nd.texture.width != dd.texture.width || bd.texture.height != dd.texture.height ||
        nd.texture.height != dd.texture.height) return status = "Unexpected RT dimensions", false;
    float scene[kSceneInfoFloats] = {};
    std::string how;
    fsr::RayInputs in = {};
    if (!ReadSceneInfoFrom(dev,s.compute,scene,&how) || !RtMatrices(scene,in.view,in.proj))
        return status = "Missing RT camera", false;
    in.w = w;
    in.h = h;
    in.frame = static_cast<unsigned>(g_frame);
    in.jx = JitterX(scene,w);
    in.jy = JitterY(scene,h);
    in.proj[8] = in.proj[9] = 0;
    in.reset = rays.last == ~0ull || rays.last + 1 != g_frame || CameraCut(scene) || rays.result.w != w || rays.result.h != h;
    float constants[40] = {};
    memcpy(constants,scene+56,64);
    memcpy(constants+16,scene+kPrevViewProj,64);
    for (int i=0; i<3; ++i) {
        constants[32+i] = scene[31+4*i];
        in.delta[i] = in.reset ? 0.f : rays.eye[i]-constants[32+i];
    }
    constants[36] = float(w);
    constants[37] = float(h);
    constants[38] = in.proj[11] < 0 ? -1.f : 1.f;
    resource_view inputs[] = {RtView(dev,depth,format::r32_float_x8_uint,false),
        RtView(dev,base,RtSrvFormat(bd.texture.format),false),RtView(dev,normal,RtSrvFormat(nd.texture.format),false),
        rays.raw.srv,rays.ray.srv};
    for (auto v : inputs) if (!v.handle) return status = "Cannot read RT inputs", false;
    if (!RayPipeline(dev,0) || !RayPipeline(dev,1)) return status = "Ray shader setup failed", false;
    auto ensure = [&](Texture& t, format fmt) {
        if (!Ensure(dev,t,w,h,fmt,resource_usage::shader_resource | write | src,write,"FSR ray")) return false;
        // Texture's second view is retired together with the resource.
        if (!t.rtv.handle) dev->create_resource_view(t.res,write,resource_view_desc(fmt),&t.rtv);
        return t.srv.handle && t.rtv.handle;
    };
    constexpr auto half4 = format::r16g16b16a16_float;
    resource_view outputs[5];
    for (int i=0; i<5; ++i) {
        if (!ensure(rays.guides[i],i ? half4 : format::r32_float)) return status = "Guide allocation failed", false;
        outputs[i] = rays.guides[i].rtv;
    }
    if (!ensure(rays.result,half4) || !ensure(rays.packed,format::r32_uint) ||
        !Ensure(dev,rays.backup,w,h,format::r32_uint,src|dst,dst,"reflection backup"))
        return status = "Ray output allocation failed", false;
    auto run = [&](int pass, resource_view* srvs, resource_view* uavs) {
        auto layout = rays.layout[pass];
        cl->bind_pipeline(pipeline_stage::all_compute,rays.pipe[pass]);
        cl->push_constants(shader_stage::all_compute,layout,0,0,40,constants);
        descriptor_table_update u = {};
        u.count = pass ? 1 : 5;
        u.type = descriptor_type::shader_resource_view;
        u.descriptors = srvs;
        cl->push_descriptors(shader_stage::all_compute,layout,1,u);
        u.type = descriptor_type::unordered_access_view;
        u.descriptors = uavs;
        cl->push_descriptors(shader_stage::all_compute,layout,2,u);
        cl->dispatch((w+7)/8,(h+7)/8,1);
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
    run(1,&rays.result.srv,&rays.packed.rtv);
    Transition(cl,rays.packed,src);
    Restore(cl,s);
    // Substitute t7 for this dispatch only. The game needs its original history next frame.
    Transition(cl,rays.backup,dst);
    cl->barrier(target,state,src);
    cl->copy_resource(target,rays.backup.res);
    cl->barrier(target,src,dst);
    cl->copy_resource(rays.packed.res,target);
    cl->barrier(target,dst,state);
    cl->dispatch(x,y,z);
    Transition(cl,rays.backup,src);
    cl->barrier(target,state,dst);
    cl->copy_resource(rays.backup.res,target);
    cl->barrier(target,dst,state);
    memcpy(rays.eye,constants+32,sizeof(rays.eye));
    if (in.reset) Log("FSR Ray Regeneration: filtering reflections at %ux%u (history reset)", w, h);
    rays.last = g_frame;
    status = "Filtering reflections at " + std::to_string(w) + "x" + std::to_string(h);
    return true;
}
