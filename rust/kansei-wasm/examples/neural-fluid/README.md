# Neural fluid

A pool of rippling water with metal, glass and clay bodies moving through it, lit only by a
network. Kansei simulates the water and moves the bodies but draws no light: it renders what the
network reads (positions, normals, surface ids, albedo, the water's surface, the light's place
and size), and a U-Net trained on Cycles renders of random pools draws every light in the frame
(direct light, shadows, caustics, reflections, refractions) in WGSL compute.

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
   the opaque scene (pool tiles, deck, bodies) and the water's surface alone. Their materials
   write world position and surface id, normal and roughness, albedo: no light.
3. **Packing** (`src/inputs.rs`): one compute pass turns the two layers and the height field into
   36 input channels, normalised by the statistics the network was trained with: the opaque
   point's position, normal, mask, surface (one-hot: tiles, deck, clay, metal, glass), albedo
   and roughness; the water's mask and normal where the view ray meets it first, the ray's path
   through the water, the water's depth over the opaque point and the height field's normal
   there; the view direction; the direction and distance to the light from the opaque point and
   from the water's surface, and the light's radius. All positions, directions and ids.
4. **The network** (`src/unet.rs`): a five-level U-Net (widths 24, 32, 48, 64, 96; 515k
   parameters, 7.7 GMAC at 512 × 288) in WGSL compute: 3 × 3 convolutions as 4 × 4 weight blocks
   on vec4 channel groups, stride 2 down, bilinear upsampling and the skip concatenated up, a
   1 × 1 head to log radiance. Its output is linear radiance at the network's resolution.
5. **The view** (`src/view.rs`): upscaled to the screen, exposed, the fitted ACES curve, sRGB.

The network runs at 288 rows (`?res=`), as many columns as the canvas's aspect needs; it was
trained at 512 × 288.

## Running it

Build with `wasm-pack build --target web --release` here, serve this folder, open `www/`.

| URL parameter | Effect |
|---|---|
| `mode=neural\|unlit\|reference` | the view to start with |
| `still=<name>` | start on a still (`www/stills/stills.json` lists them) |
| `res=<rows>` | the network's rows (288 by default) |
| `orbit=0` | no slow orbit before the first drag |
| `perf=1` | Kansei's performance overlay (or the backquote key) |

Controls: drag to orbit, wheel or pinch to zoom (within the range the network was trained on).

The native runner (`src/bin/native.rs`, `cargo run --release --bin native` here) opens the same
scene in a window (`N`, `U`, `R` switch the view; the arrows step through the stills; `L`, live;
space pauses) and has the training pipeline's and the measurements' modes: `--dump`,
`--sequence`, `--eval`, `--bench` (see its header).

## Training it

Everything heavy ran on a Windows PC (RTX 5090): `training/pc/` has the scripts that drive it
over ssh (`sync.sh`, `setup.ps1` for the Python environment, `launch.ps1` to start a step
detached, `refs.ps1` for the renders, `cargo.cmd`).

1. `native --dump data/train --episodes 1200 --frames 6`: 1,200 random pools
   (`Script::random`: up to two metal, two glass and four clay bodies of any shape, size and
   motion, a light anywhere over the pool of radius 2 to 25 cm, from calm water to heavy rain),
   each run for a few seconds, six frames a little apart from random cameras: 7,200 frames of
   inputs, water heights and scene JSON. `native --sequence data/seq` writes the held-out test
   sequence: the example's own scene (`Script::demo`), which training never sees.
2. `training/blender/render_refs.py` (Blender 5.1, Cycles): each frame rebuilt from its JSON and
   the meshes Kansei exported (the same triangles, camera and light; the Position pass agrees
   with Kansei's to 0.7 mm median), rendered at 512 × 288. Water and glass cast shadow caustics
   by manifold next event estimation (MNEE) onto every diffuse surface; without it the
   underwater floor would get no direct light. 256 samples with OIDN for the training set
   (within 49 to 54 dB PSNR of 1,024 samples), 2,048 for the test sequence.
3. `training/train.py prepare`, then `train`: L1 on log(1 + radiance) plus half that on its image
   gradients (the neural light experiment's arm B recipe), water, metal and glass pixels
   weighted 2.5; AdamW, one-cycle, bf16.
4. `training/export.py` writes `www/weights/neural_fluid.nfw`; `training/stills.py` the page's
   stills; `native --eval` and `training/evaluate.py` the scores below; `training/parity.py`
   checks the engine's network against PyTorch's on the same weights.

## Porting it to TypeScript

The weights file (`.nfw`: a JSON header, then half floats in PyTorch's layout) and the WGSL are
engine-independent: `unet.rs`'s kernels and `inputs.rs`'s packing pass take only buffers and
textures, and `view.rs`'s pass a few textures. A port needs the two layers drawn into the TS
engine's GBuffers with the same outputs (`world.rs`'s two materials), the water simulation
(`water.rs`'s WGSL as it is), and the CPU side of `unet.rs` (repacking the weights into 4 × 4
blocks, the plan of dispatches); `training/parity.py` checks a port against PyTorch as it checks
this one.
