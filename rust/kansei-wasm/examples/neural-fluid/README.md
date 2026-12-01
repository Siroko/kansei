# Neural fluid

A pool of rippling water in the middle of the Sponza atrium, with a glass Stanford dragon beside
it and metal, ice, glass and clay pieces in and around it, lit only by a network. Kansei
simulates the water and moves the bodies but draws no light: it renders what the network reads
(positions, normals, surface ids, albedo, the water's surface, the sun's place and size), and a
U-Net trained on Cycles renders of random scenes in the same atrium draws every light in the
frame (sunlight, bounce light, shadows, caustics, reflections, refractions) in WGSL compute.

The page toggles between the network's frame (**neural**), what Kansei rendered for it
(**unlit input**) and, on a still, the **Cycles reference** of the same moment. The HUD shows the
frame interval and the network's and the packing pass's GPU time.

RESULTS_PLACEHOLDER

## What runs each frame

1. **The water** (`src/water.rs`): a height field a centimetre apart over the pool's inside,
   stepped at 240 Hz by the wave equation with damping, pushed by the bodies (each one's sphere
   of equal volume: as it goes deeper the surface over it drops by the volume it displaced,
   spread smoothly over its footprint) and by drops falling on it, reflected by the pool's walls.
   A pass writes the surface's vertices from the heights.
2. **Two layers** (`src/world.rs`), each into a `GBuffer` of its own at the network's resolution:
   the opaque scene (the pool's mosaic, the basin's stone, Sponza, the bodies) and the water's
   surface alone. Their materials write world position and surface id, normal and roughness,
   albedo (the mosaic's and stone's patterns, Sponza's textures with the plants' alpha masks)
   and glass's index of refraction: no light.
3. **Packing** (`src/inputs.rs`): one compute pass turns the two layers and the height field into
   44 input channels, normalised by the statistics the network was trained with: the opaque
   point's position, normal, surface (one-hot: tiles, stone, clay, metal, glass), albedo,
   roughness and glass's index; the water's mask and normal where the view ray meets it first,
   the ray's path through the water, the water's depth over the opaque point and the height
   field's normal there; where the line from an underwater point to the sun meets the water, the
   height field's height and normal there, its curvature at two scales and the line's length
   under water; the view direction; the direction and distance to the sun from the opaque point
   and from the water's surface, and its radius. Through the water the opaque point is not the
   one straight behind the pixel but where the refracted view ray lands: the pass marches that
   ray in screen space against the opaque layer's positions (bisecting the last step), reads the
   opaque channels there, and says whether it landed and how far the point moved. All positions,
   directions and ids: no light is computed.
4. **The network** (`src/unet.rs`): a five-level U-Net (widths 24, 32, 48, 64, 96; 516k
   parameters, 8.0 GMAC at 512 × 288) in WGSL compute: 3 × 3 convolutions as 4 × 4 weight blocks
   on vec4 channel groups (generated with every accumulator in a register), stride 2 down,
   bilinear upsampling and the skip concatenated up, a 1 × 1 head to log radiance. Its output is
   linear radiance at the network's resolution.
5. **The view** (`src/view.rs`): upscaled to the screen, exposed, the fitted ACES curve, sRGB.

The network runs at 288 rows (`?res=`), as many columns as the canvas's aspect needs; it was
trained at 512 × 288.

## The scene's assets

- **Sponza** (Crytek's, as the Khronos glTF sample assets carry it in `Models/Sponza/glTF`) is
  never in this repository: the page fetches it from the Khronos repository at load time (about
  50 MB; `?sponza=<base URL>` points elsewhere, `?sponza=0` leaves it out), the native runner
  reads it from a folder (`--sponza <dir>`). The Khronos copy lists the Cryengine Limited License
  Agreement; Morgan McGuire's archive lists the same model under CC BY 3.0 (Frank Meinl, Crytek).
  Kansei draws it as it is (262k triangles in 103 parts, 25 base colour textures).
- **The dragon**: Kansei draws the low-poly the other examples load (Sketchfab's "Stanford
  Dragon PBR" by hackmans, CC BY 4.0, 19,332 triangles, `assets/dragon_low.bin`); the reference
  renders use the scan it was made from (Stanford 3D Scanning Repository, `dragon_vrip.ply`, 871k
  triangles; Stanford's terms: free for research, not for commercial use without their
  permission), fitted to the low-poly by `training/dragon.py` and kept out of the repository.
  The low-poly's surface lies 0.17% of the dragon's length from the scan on average (0.5% at
  the 99th percentile); thin horns, teeth and claws differ by up to 6%.
- **The sky** of the reference renders: Poly Haven's `kloppenheim_06_puresky` (CC0), fetched on
  the PC, never in the repository; the network learns it as part of the scene.

## Running it

Build with `wasm-pack build --target web --release` here, serve this folder, open `www/`.

| URL parameter | Effect |
|---|---|
| `mode=neural\|unlit\|reference` | the view to start with |
| `still=<name>` | start on a still (`www/stills/stills.json` lists them) |
| `res=<rows>` | the network's rows (288 by default) |
| `sponza=<base URL>` | where Sponza's glTF is (the Khronos repository by default; `0` for none) |
| `orbit=0` | no slow swing before the first drag |
| `perf=1` | Kansei's performance overlay (or the backquote key) |

Controls: drag to orbit, wheel or pinch to zoom, right or shift drag (two fingers) to pan, all
within the range the training cameras covered (`scene::random_view`: from the nave's +x end
within 34°, the point looked at moved up to 1.5 m along the nave), the camera inside the nave. Moving the pointer across the water (Kansei's `MouseVectors`)
drags a fingertip through it (`water::Finger`: a sphere that pushes the water as the bodies do,
dipped in while the pointer moves over the pool, wading after it at up to 1.2 m/s, lifted out
when the pointer rests or leaves).

The native runner (`src/bin/native.rs`, `cargo run --release --bin native -- --sponza <dir>`
here) opens the same scene in a window (`N`, `U`, `R` switch the view; the arrows step through
the stills; `L`, live; space pauses) and has the training pipeline's and the measurements'
modes: `--dump`, `--sequence`, `--eval`, `--bench` (see its header).

## Training it

Everything heavy ran on a Windows PC (RTX 5090): `training/pc/` has the scripts that drive it
over ssh (`sync.sh`, `setup.ps1` for the Python environment, `launch.ps1` to start a step
detached, `refs.ps1` for the renders, `evaluate.ps1`, `cargo.cmd`).

1. `native --dump data/train --episodes 1350 --frames 6 --sponza <dir>`: 1,350 random scenes in
   the atrium (`Script::random`: up to four bodies in the water and two to nine round the basin,
   on the floor or on stone plinths, each ice or glass, metal or clay, of any shape and size, a
   Stanford dragon in 45% of them; the sun along the nave or overhead, sharp or soft; calm water
   to heavy rain), each run for a few seconds, six frames a little apart from random cameras in
   the nave: 8,100 frames of inputs, water heights and scene JSON. `native --sequence data/seq`
   writes the held-out test sequence: the example's own scene (`Script::demo`), which training
   never sees.
2. `training/blender/render_refs.py` (Blender 5.1, Cycles): each frame rebuilt from its JSON and
   the meshes Kansei exported (the same triangles, camera and light; the Position pass agrees
   with Kansei's to 0.7 mm median), rendered at 512 × 288 with high bounce limits (32 in all, 8
   diffuse) so the sunlit floor and banners light the arcades. Water and glass cast shadow
   caustics by manifold next event estimation (MNEE) onto every diffuse surface; without it the
   underwater floor would get no direct light. 256 samples with OIDN for the training set
   (within 49 to 54 dB PSNR of 1,024 samples), 2,048 for the test sequence.
3. `training/train.py prepare` (frames whose mean displayed value is under 0.12 are left out:
   a sun the scene blocks teaches nothing), then `train`: L1 on log(1 + radiance) plus half that
   on its image gradients (the neural light experiment's arm B recipe), water, metal and glass
   pixels weighted 2.5; AdamW, one-cycle, bf16.
4. `training/export.py` writes `www/weights/neural_fluid.nfw`; `training/stills.py` the page's
   stills; `native --eval` and `training/evaluate.py` the scores below; `training/parity.py`
   checks the engine's network against PyTorch's on the same weights.

## Porting it to TypeScript

The weights file (`.nfw`: a JSON header, then half floats in PyTorch's layout) and the WGSL are
engine-independent: `unet.rs`'s kernels and `inputs.rs`'s packing pass take only buffers and
textures, and `view.rs`'s pass a few textures. A port needs the two layers drawn into the TS
engine's GBuffers with the same outputs (`world.rs`'s two materials and Sponza's textured
parts), the water simulation (`water.rs`'s WGSL as it is), and the CPU side of `unet.rs`
(repacking the weights into 4 × 4 blocks, the plan of dispatches); `training/parity.py` checks a
port against PyTorch as it checks this one.
