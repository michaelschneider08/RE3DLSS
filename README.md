# RE3DLSS 2.0.3

REFramework plugin for **Resident Evil 3** (DirectX 12) that replaces the game's TAA
with **NVIDIA DLSS** or **AMD FSR 3.1 / FSR 4**, and adds **DLSS or FSR frame generation** and
**DLSS Ray Reconstruction** for the ray-traced reflections and lighting. The game
only has FSR 1 (a spatial upscaler); this gives it native anti-aliasing (DLAA) and upscaling from
Quality to Performance, with the game's bloom, tonemapping (and RenoDX HDR) and sharpening on top of the upscaled
image.

DLSS: NVIDIA RTX graphics card (frame generation: RTX 40/50). FSR 3.1: any DirectX 12 graphics
card; FSR 4: Radeon cards that support it (AMD's runtime picks). Needs **REFramework**, which comes with it (a nightly build: the stable
release v1.5.9.1 crashes with frame generation). **ReShade isn't needed any more** (2.0): RE3DLSS hooks the game's DirectX 12
calls itself. ReShade can stay installed for other add-ons such as RenoDX HDR, which still work
with it.

## Experimental AMD FSR Ray Regeneration (Redstone)

This branch adds opt-in diffuse GI and reflection denoising. Build the plugin from this branch.
The upstream release DLL does not include this feature.

1. Use a supported Radeon RX 9000 series GPU and driver. Copy
   `amd_fidelityfx_denoiser_dx12.dll` from the [AMD FSR SDK 2.4.0](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/tree/7539ae8b6568ad29ed78a753404351daf3b5cca7/Kits/FidelityFX/signedbin)
   beside `re3.exe` with the other FSR DLLs. The build script includes it in installs
   and packages when present in `third_party/fidelityfx/bin`.
2. Enable TAA and ray tracing in RE3. Choose FSR in RE3DLSS, then enable
   **FSR Ray Regeneration (experimental)** under Ray tracing. The saved setting
   is `FSRRayRegeneration`, off by default.
3. Under the master toggle, select **Diffuse GI stabilization** and/or
   **Reflections**. Both default on when the master is enabled. Each reports its own
   filtering resolution. Missing inputs or unsupported contexts leave that signal alone.
   **Fast Ray Regeneration** (default on, `FSRFastRays=1`) reduces each denoiser
   dimension of at least 512 pixels by half. A 1920×1080 signal runs at 960×540
   and is interpolated back before composition. This can soften reflections
   and fine light boundaries. It leaves the display and FSR upscaler sizes unchanged.
   Disable it for the original denoising resolution. Changing these toggles
   resets both histories and exits debug views at the next ray tracing pass.
4. For flickering indirect light, start with **GI stability** at 0.75. Increase for
   steadier lighting or decrease if you see trailing. **GI smoothing** adds a second, depth-checked temporal
   blend after AMD filtering. It defaults to 0.50. **GI spatial smoothing** averages nearby
   lighting samples on similar surfaces to reduce blotches. It defaults to 0.45.
   Set both smoothing sliders to zero to compare AMD alone.
   Turn off Reflections to isolate GI.
5. **Redstone debug view** can split the scene (game left, Redstone right), show
   either lighting signal before and after AMD filtering, or amplify its absolute
   difference by 8. The difference shows changes, not a quality score. The selected
   signal must be enabled and running. Debug views reset when the game restarts.
   Move **Split position** across a fixed detail to compare the same surface.
   Use **Off** to filter the whole screen. Each frame count should advance in gameplay. If a view looks black, select
   **Surface normals (check inputs)** to check the G-buffer, then adjust
   **Debug exposure (stops)** on a signal view. Exposure applies only to the
   visualization. The log records dispatch counts alongside rendered and presented
   frames so dropped REFramework presentation callbacks can be diagnosed.

Reflections use raw specular radiance and hit distance. GI uses RE3's filtered
SH and CoCg as input to AMD's indirect diffuse denoiser, targeting residual noise.
The plugin re-encodes the filtered light, retains the occlusion channel, and
restores game history after composition. The game's own filtering still costs
GPU time. The GI conversion is approximate. The game supplies no separate hit
distance in these buffers, so GI uses a far-distance proxy. Camera reprojection
does not account for independent object motion. Check for ghosting and changes
in brightness. Run `python tests/redstone.py` for offline checks.

### Render presets on Proton

The DLL sends the preset to Lua at startup and on selection. Lua polls every 30
frames. On systems without Present callbacks the plugin measures the final
output draw for the display size. In gameplay the status should show both the
actual input and output dimensions below 100%. At 2560×1440, Performance targets
1280×720. Check **Status → Full-resolution output frames** while playing.
The count should advance below native resolution when RE3 records the final
full-size draw. Native AA bypasses this draw. Choose Native or the game's own slider to restore the prior behavior.

## What's new in 2.0

- **2.0.3**: works with REFramework's stable release v1.5.9.1 too, and REFramework now comes
  with RE3DLSS.
  - **REFramework included** (nightly build 01467, `dinput8.dll`): the stable release v1.5.9.1
    crashes the game as soon as frame generation starts (its own overlay keeps room for only
    three back buffers, frame generation's swapchain has six; fixed in REFramework's nightly
    builds). If an older REFramework is installed later, RE3DLSS keeps frame generation off and
    says why in its menu instead of crashing.
  - **RE3DLSS's settings show in REFramework's menu with the stable release**: they were only shown
    with REFramework's newer plugin API, though v1.5.9.1 has everything they need.
  - **Stuck on "waiting for TAA" with ReShade installed**: when REFramework loaded RE3DLSS at the
    same moment ReShade hooked DirectX 12, ReShade could overwrite RE3DLSS's hook and the game's
    graphics device went unseen. RE3DLSS now checks its hook before the game creates the device
    and hooks again on top of ReShade's.
- **2.0.2**: crash fixes, tested in every combination of ReShade on/off, DLSS / Ray
  Reconstruction / DLSS frame generation and FSR / FSR frame generation, with resolution changes.
  - **Crash right after starting without ReShade and with frame generation off** (any graphics
    card): RE3DLSS's hooks on the game's swapchain, REFramework's and Steam's overlay's called each
    other in a loop. The game's own swapchain is now left alone and REFramework hands RE3DLSS its
    frames.
  - **Crash creating Ray Reconstruction with ReShade and DLSS frame generation**: NVIDIA's runtime
    now always gets the same kind of DirectX 12 objects from DLSS as from frame generation.
  - **Crash changing the resolution with FSR frame generation**: it reused the previous
    frame's textures, which the resize had freed.
  - Two fixes found in RE4DLSS 2.0.0: buffers that other code (such as a driver library)
    creates are found, and with ReShade installed DLSS no longer mixes ReShade's objects
    with the ones underneath.
  - Crashes are logged in `RE3DLSS.log` with where they happened, also outside RE3DLSS, and
    `RE3DLSS-crash.dmp` is now written properly (it was empty before).
  - Known: the game can crash when quitting; this also happens without RE3DLSS installed.
- **2.0.1**: steadier with swapchain resizes (switching into exclusive full screen, changing the
  resolution): the picture could drop to the render resolution afterwards. `D3D12CreateDevice` is
  also hooked in the function itself, for setups that hold its address early (found with
  VillageDLSS 2.0.0).
- **No ReShade needed.** RE3DLSS is now one REFramework plugin (`reframework\plugins\RE3DLSS.dll`)
  with its own DirectX 12 hooks; everything it does is unchanged. With ReShade installed (for
  RenoDX HDR, for example), the two work together.
- **Settings in REFramework's menu** (Insert), saved in `RE3DLSS.ini`; 1.x's settings come over.
- The separate `RE3DLSS_Reflex.dll` plugin is gone (it's part of `RE3DLSS.dll`).

## What it does

- **DLSS or FSR 3/4 in place of TAA** (F9 to switch on and off): DLSS Super Resolution 310.9.16,
  or AMD FSR (SDK 2.4.0: FSR 4 where the GPU supports it, FSR 3.1 elsewhere), takes the game's own
  colour, depth, motion vectors and camera jitter.
- **Upscaler**: Auto (default: DLSS on RTX cards, FSR otherwise), DLSS, or FSR 3.1 / FSR 4.
- **Render resolution**: Native (100%: DLAA, or FSR's native anti-aliasing), Quality (67%),
  Balanced (58%) or Performance (50%) set the game's render scale (its Image Quality setting) while
  upscaling is on, and keep it there if the in-game slider moves. "Game's Image Quality slider"
  leaves it to the menu. This needs REFramework: the bundled script
  `reframework\autorun\RE3DLSS.lua` sets the render scale.
- **Upscaling**: below 100%, DLSS/FSR render the full output resolution, and the game's
  bloom, tonemapping/colour grading (and RenoDX's HDR, if installed) and sharpening run on it at full resolution. The HUD is drawn as usual. The game's sharpening (its Sharpness setting) runs on the upscaled image; the Advanced tab
  can switch that off.
- **Frame generation**: Off (default), DLSS 2x / 3x / 4x / Dynamic (NVIDIA Streamline 2.14.16,
  RTX 40/50; 3x and 4x need an RTX 50; with NVIDIA Reflex), or FSR 2x (any DirectX 12 card). It
  uses the game's depth, motion vectors and camera, works with either upscaler (and with the
  game's own TAA), and gets the picture without the HUD so the HUD doesn't warp. Exclusive full
  screen works. Switching it on, or between DLSS and FSR, takes a game
  restart.
- **Lower latency with DLSS frame generation** (1.3.5): Reflex's wait now happens right before
  the game reads input (keyboard and mouse, controllers), through REFramework (since 2.0 inside
  RE3DLSS.dll itself), instead of after the game had already read the frame's input. In testing it
  cut the time from input to the finished frame from about 25 ms to about 15 ms (frame generation 2x)
  at the same frame rate. **NVIDIA Reflex**: On, or On + Boost (keeps the GPU's clocks up).
- **Sharper textures at lower render sizes** (on by default): a mip bias of log2(render scale) on
  the game's material textures, as NVIDIA recommends. It follows the render resolution as it changes, without a restart.
- **DLSS model**: Automatic (default: K, M at Performance, L at Ultra Performance, as NVIDIA recommends), or K, J, L or M (DLSS 4.5) at every resolution, or NVIDIA's default.
- **Game exposure** (on by default, Advanced tab): DLSS and FSR 3.1 get the picture's real exposure (the game's colour is already exposed) instead of
  estimating it themselves: steadier brightness and less ghosting when the lighting changes. FSR 4 measures its own
  (1.3.0 gave it the game's too, which crashed games on Radeon cards).
- **Effect mask** (on by default, Advanced tab): the mask the game's own anti-aliasing uses for particles, fire, sparks and other effects goes to DLSS and FSR 3.1,
  which then trust the current frame more there: less ghosting and smearing on effects.
- **Motion vectors without the camera jitter** (on by default, Advanced tab; 1.3.3): the game's motion vectors
  include each frame's camera jitter; DLSS, Ray Reconstruction, FSR and frame generation now get them without it.
  With the jitter, DLSS left soft blocky patches on still faces at Performance, and Ray Reconstruction could
  flicker on characters. A second switch keeps frame generation on the game's own motion vectors.
- **Full-resolution reflections** (off by default, Settings tab): the bundled REFramework script
  makes the game ray trace its reflections at the full render resolution instead of a reduced one:
  sharper reflections, especially with Ray Reconstruction, at a GPU cost.
- **Sharpening** (Settings tab, off by default): extra contrast-adaptive sharpening of the upscaled
  image (AMD's RCAS): at output resolution after FSR, DLSS or Ray Reconstruction. The plugin disables FSR's internal sharpening while this pass runs.
- **Ray Reconstruction** (DLSS only, off by default): with the game's ray tracing on,
  NVIDIA's DLSS Ray Reconstruction 310.9.16 replaces DLSS Super Resolution. It upscales and cleans up
  the noise in the ray-traced reflections and lighting, with guides built from the game's
  G-buffer and camera. **Ray Reconstruction model**:
  NVIDIA's default, D, E or F; an override in the NVIDIA App takes precedence. By default (Auto,
  1.3.4) the add-on looks at how finely the game ray traces: at the render resolution (as with a
  Graphics Enhancement script's higher ray tracing quality) the game's frame-to-frame denoising is
  skipped and Ray Reconstruction does it; at the game's own, smaller size the rays are too sparse
  for that, so the game's denoiser stays and Ray Reconstruction cleans up after it. The Advanced tab
  can choose either always, or skip all of the game's denoiser.
  Advanced also shows the surface pictures Ray
  Reconstruction gets (colour, reflectivity, normals, roughness). Without ray tracing it uses
  Super Resolution.

Settings are in REFramework's menu (Insert key) under **RE3DLSS**: what's running at the top, then
Settings, Status and Advanced tabs. They're saved in `RE3DLSS.ini` next to `re3.exe` (2.0 copies
1.x's settings from `ReShade.ini`'s `[RE3DLSS]` section the first time).

## Install

**Updating from 1.x**: uninstall RE3DLSS 1.x first (in Fluffy Mod Manager, or delete
`RE3DLSS.addon64` and `reframework\plugins\RE3DLSS_Reflex.dll`). While `RE3DLSS.addon64` is still
there, 2.0 stays off and says so in its menu section, so the two never run together.

**With Fluffy Mod Manager**: put `RE3DLSS-2.0.3.zip` in Fluffy Mod Manager's `Games\RE3R\Mods`
folder (or drag it onto the manager) and enable it. It installs into the game folder:

- `reframework\plugins\RE3DLSS.dll` (the plugin: everything RE3DLSS does, including Reflex's
  lower-latency timing)
- `dinput8.dll` (REFramework, nightly build 01467: see step 1 below)
- `nvngx_dlss.dll` and `nvngx_dlssd.dll` (NVIDIA's DLSS and Ray Reconstruction runtimes, 310.9.16)
- `streamline\` (NVIDIA's frame generation runtime, Streamline 2.14.16, with copies of
  `nvngx_dlss.dll` and `nvngx_dlssd.dll`)
- `amd_fidelityfx_loader_dx12.dll`, `amd_fidelityfx_upscaler_dx12.dll` and
  `amd_fidelityfx_framegeneration_dx12.dll` (AMD's FSR runtime, SDK 2.4.0)
- `reframework\autorun\RE3DLSS.lua` (sets the render scale for the render resolution dropdown)
- `RE3DLSS-README.md`, `RE3DLSS-THIRD_PARTY_NOTICES.txt`, `RE3DLSS-licenses\`

**By hand**: copy the contents of the zip's `RE3DLSS` folder into the game folder (where
`re3.exe` is), leaving out `modinfo.ini`.

Then:

1. REFramework comes with RE3DLSS (`dinput8.dll` next to `re3.exe`, nightly build 01467; it
   replaces a REFramework already installed there). RE3DLSS loads as its plugin. Any REFramework with
   plugin API 1.10 or later runs RE3DLSS, but frame generation needs one built on 2025-03-08 or
   later: the stable release v1.5.9.1 keeps room for only three back buffers while frame
   generation's swapchain has six, so its own overlay crashes the game ("Fatal D3D error (7)").
   With such a REFramework RE3DLSS keeps frame generation off and says why in its menu.
2. In the game, keep Anti-Aliasing on TAA (DLSS/FSR replace that pass) and FidelityFX Super
   Resolution off.
3. Open REFramework's menu (Insert), RE3DLSS: upscaling is on by default (DLSS on RTX cards, FSR
   otherwise); pick a render resolution and, if you like, frame generation.

If the NVIDIA App has a DLSS model override for the game, it takes precedence over the model here.

## Notes

- 2.0 tested at 3840x2160 in exclusive full screen on an NVIDIA RTX card, with ReShade + RenoDX HDR
  still installed: DLSS Ray Reconstruction (DLAA, Quality, Balanced, Performance), DLSS frame
  generation 2x, Reflex at input, the settings in REFramework's menu. The hook layer is the same as
  RE2DLSS 2.0.0's, also tested there without ReShade. 2.0.2 also tested (NVIDIA card) in every combination of ReShade on/off with DLSS, DLSS
  frame generation, FSR and FSR frame generation, with resolution changes.
- 2.0 is new code under the hood (its own DirectX 12 hooks in place of ReShade's): if something
  that worked in 1.3.5 doesn't, `RE3DLSS.log` next to `re3.exe` is the place to look, and 1.3.5
  can still be installed instead.
- Works with REFramework: REFramework hooks NVIDIA's frame generation DLL in a way that would hang
  the game at launch; the add-on steps around that hook while the game's swapchain is created.
- FSR 3.1/4 and FSR frame generation through this add-on are untested on Radeon cards so far.
- AMD Radeon (DirectX 12): 1.3.4 finds the camera constants on Radeon systems too (fix contributed by a Radeon user, RE7DLSS pull request #3); before, some Radeon systems reported "camera constants (SceneInfo) not found" and the add-on stayed off. Not tested on Radeon here.
- A few frames during loading may show the game's own upscaling; that's expected.
- The render scale the dropdown sets is the game's Image Quality setting, so the game saves it in
  `re3_config.ini`. With upscaling off (F9) or the dropdown on "Game's Image Quality slider", the
  script puts the game's previous value back.
- `RE3DLSS.log` next to `re3.exe` records what the add-on did and why it fell back, if it did;
  `streamline\sl.log` is NVIDIA's frame generation log.

## Building

`build.ps1` builds `bin\RE3DLSS.dll` (the REFramework plugin) with Visual Studio 2022's C++ tools
(MSVC): `-Install` copies it, the NVIDIA and AMD runtimes and the REFramework script into the game
folder (switching off a 1.x install there);
`-Package` makes the Fluffy Mod Manager zip in `bin\release`. The runtimes aren't in the
repository: put NVIDIA's signed `nvngx_dlss.dll` and `nvngx_dlssd.dll` 310.9.16 in `third_party\bin`, the Streamline
2.14.16 release's `bin\x64` in `third_party\streamline\bin\x64`, and AMD's signed FSR SDK 2.4.0 DLLs
(`Kits\FidelityFX\signedbin`) in `third_party\fidelityfx\bin`. `src\rdx` is the DirectX 12 hook
layer that serves ReShade's add-on API in place of ReShade (from RE2DLSS 2.0.0, whose
`probe\FINDINGS.md` explains why a REFramework plugin can do this). `docs\FINDINGS.md` describes how the
game renders and what the add-on changes (forked from RE2DLSS and VillageDLSS; their analyses are in `docs\RE2-FINDINGS.md` and
`docs\VILLAGE-FINDINGS.md`); `docs\FRAMEGEN.md` covers FSR and frame
generation.

## Licence

MIT (see `LICENSE`). Third-party code and NVIDIA's and AMD's runtimes: `THIRD_PARTY_NOTICES.txt`.
