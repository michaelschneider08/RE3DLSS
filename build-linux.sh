#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ -f "$root/src/redstone.hlsl" ]] || root="$HOME/Projects/RE3DLSS"
cd "${RE3DLSS_ROOT:-$root}"
sdk=${XWIN_ROOT:-"$PWD/bin/toolchain/sdk"}
obj=bin/linux-obj
mkdir -p "$obj"
dxc=${DXC:-"$PWD/bin/toolchain/dxc/bin/dxc"}
[[ -x "$dxc" ]] || dxc=dxc

"$dxc" -T vs_6_0 -E VsMain -Vn kBlitVs -Fh "$obj/blit_vs.h" src/blit.hlsl
"$dxc" -T ps_6_0 -E PsMain -Vn kBlitPs -Fh "$obj/blit_ps.h" src/blit.hlsl
"$dxc" -T cs_6_0 -E main -Vn kUiAlphaCs -Fh "$obj/ui_alpha_cs.h" src/ui_alpha.hlsl
"$dxc" -T cs_6_0 -E main -Vn kHudComposeCs -Fh "$obj/hud_compose_cs.h" src/hud_compose.hlsl
"$dxc" -T cs_6_0 -E main -Vn kGuideCs -Fh "$obj/guide_cs.h" src/guide.hlsl
"$dxc" -T cs_6_0 -E main -Vn kRedstoneCs -Fh "$obj/redstone_cs.h" src/redstone.hlsl
"$dxc" -T cs_6_0 -DGI=1 -E main -Vn kGiCs -Fh "$obj/gi_cs.h" src/redstone.hlsl
"$dxc" -T cs_6_0 -DGI=1 -DPACK=1 -E main -Vn kPackGiCs -Fh "$obj/pack_gi_cs.h" src/redstone.hlsl
"$dxc" -T cs_6_0 -E main -Vn kRayDebugCs -Fh "$obj/ray_debug_cs.h" src/ray_debug.hlsl
"$dxc" -T cs_6_0 -E main -Vn kPackRayCs -Fh "$obj/pack_ray_cs.h" -DPACK=1 src/redstone.hlsl
"$dxc" -T cs_6_0 -E main -Vn kGuideViewCs -Fh "$obj/guide_view_cs.h" src/guide_view.hlsl
"$dxc" -T cs_6_0 -E main -Vn kRcasCs -Fh "$obj/rcas_cs.h" src/rcas.hlsl
"$dxc" -T cs_6_0 -E main -Vn kMvFixCs -Fh "$obj/mvfix_cs.h" src/mvfix.hlsl

echo "Shaders compiled"
if [[ ! -d "$sdk/crt/include" ]]; then
    echo "Missing Microsoft headers. Run xwin splat --output $sdk" >&2
    exit 1
fi
# Streamline includes Softpub.h with a different case than the Windows SDK.
printf '%s\n' '#include <softpub.h>' > "$obj/Softpub.h"
opts=(--target=x86_64-pc-windows-msvc /nologo /c /MT /O2 /DNOMINMAX /DRD_NO_RESHADE /D_CRT_SECURE_NO_WARNINGS
    -Isrc/rdx -I"$obj" -Isrc -Ithird_party/imgui -Ithird_party/reshade/include
    -Ithird_party/dlss/include -Ithird_party/streamline/include
    -Ithird_party/fidelityfx/{api,upscalers,framegeneration}/include
    -imsvc "$sdk/crt/include" -imsvc "$sdk/sdk/include/um" -imsvc "$sdk/sdk/include/ucrt"
    -imsvc "$sdk/sdk/include/shared" -imsvc "$sdk/sdk/include/winrt")
clang-cl "${opts[@]}" src/rdx/rdx_slots.c /Fo"$obj/rdx_slots.obj"
objects=("$obj/rdx_slots.obj")
for file in src/*.cpp src/rdx/*.cpp; do
    target="$obj/$(basename "$file" .cpp).obj"
    clang-cl "${opts[@]}" /std:c++17 /EHsc "$file" /Fo"$target"
    objects+=("$target")
done
lld-link /dll /machine:x64 /out:bin/RE3DLSS.dll /opt:ref  \
    /libpath:"$sdk/crt/lib/x86_64" /libpath:"$sdk/sdk/lib/um/x86_64" /libpath:"$sdk/sdk/lib/ucrt/x86_64" \
    "${objects[@]}" user32.lib advapi32.lib ole32.lib d3d12.lib dxgi.lib wintrust.lib crypt32.lib third_party/dlss/lib/nvsdk_ngx_s.lib
echo "Built $PWD/bin/RE3DLSS.dll"
