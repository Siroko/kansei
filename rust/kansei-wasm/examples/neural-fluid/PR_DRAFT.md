## Neural fluid: a pool in the Sponza atrium lit only by a network

A new Rust example, `rust/kansei-wasm/examples/neural-fluid` (WASM page + native runner): a pool of
rippling water at the centre of the Sponza atrium, with a glass Stanford dragon beside it and
metal, ice, glass and clay pieces in and around it. Kansei simulates the water and moves the
bodies but computes no light. It renders only the network's inputs: positions, normals, surface
ids, albedo, the water's surface and the sun's position and size. A U-Net in WGSL compute, trained
on Cycles renders, draws every light in the frame.

### Status: parked, not for merge

This draft was written for a PR that was never opened. The README's results section is still a
placeholder, the weights and stills are not committed, and no benchmarks were run.

### Results so far (held-out 60-frame sequence, 2048 spp Cycles, after the display transform)

| inputs | PSNR | FLIP | water PSNR / FLIP | metal PSNR / FLIP | glass PSNR / FLIP |
|---|---|---|---|---|---|
| straight view ray (40 channels) | 22.7 | 0.121 | 19.1 / 0.268 | 11.5 / 0.483 | 14.4 / 0.443 |
| bent view ray (44 channels) | 22.5 | 0.123 | 20.0 / 0.230 | 11.9 / 0.472 | 14.2 / 0.444 |

Both runs: 516,747 parameters, 100k iterations on 7,337 frames (256 spp). The WGSL network matches
PyTorch to 0.02 in radiance. The atrium's sunlight, shadows and bounce light come through. With the
bent-ray inputs the pool's mosaic shows through the water, warped by the waves. Still missing:
caustics, the bodies' shadows on the pool floor, mirror reflections on metal (it comes out as a
brown blur) and the glass dragon (a grey ghost). By the brief's stop rule, no classic rendering was
added back. The weights (1.04 MB) and comparison images were kept off the repository.

### What is in the PR

- `src/`: the scene and its random variants (`scene.rs`), the height-field water (`water.rs`),
  the two input layers and their materials (`world.rs`), Sponza at run time (`sponza.rs`), the
  packing pass (`inputs.rs`), the U-Net in WGSL (`unet.rs`), the view (`view.rs`), the page
  (`web.rs`, `www/`), the native runner (`src/bin/native.rs`: window, `--dump`, `--sequence`,
  `--eval`, `--bench`).
- `training/`: the Blender/Cycles reference renderer, the dragon's low/high alignment, PyTorch
  training, export, evaluation, parity and figure scripts, and the PC driver scripts.
- `www/weights/neural_fluid.nfw` and `www/stills/` were planned but are not committed.
- `assets/dragon_low.bin`: the low-poly dragon's geometry (from the repo's CC BY 4.0 glb).
- `examples/index.html`: a row under Fluid. `rust/Cargo.toml`: the crate in `exclude`.

No engine change. The example uses `Renderer::render_scene_offscreen` (public, `#[doc(hidden)]`)
to draw its two input layers.

### Assets and licences (none of the heavy ones committed)

- Sponza: the Khronos glTF sample copy (Crytek), fetched at run time from the Khronos repository
  (native: `--sponza <dir>`). The Khronos copy lists the Cryengine Limited License Agreement;
  McGuire's archive lists the same model as CC BY 3.0. **Owner's call** whether that is fine
  for a public demo and for training data.
- Stanford dragon: the low-poly Kansei draws is the CC BY 4.0 Sketchfab model already in the repo.
  The references render the Stanford scan (871k triangles; Stanford's non-commercial terms). It
  stayed on the PC and is not committed, but the shipped weights were trained on those renders.
  **Owner's call.**
- Sky: Poly Haven `kloppenheim_06_puresky` (CC0), PC only.

### TypeScript port

Not in this PR. The TS engine already has what the example takes from the engine:
`Renderer.renderToGBuffer` (Rust's `render_scene_offscreen`), `GBuffer`, `GLTFLoader` for
Sponza, `CameraControls` with pan and `MouseVectors`. What a port needs:

- **Shared WGSL.** The water step and vertex pass (`water.rs`), the two layers' materials
  (`world.rs`, composed with `GBUFFER_OUT_WGSL` and some constants spliced in), the packing pass
  (`inputs.rs`) and the view (`view.rs`) are plain WGSL strings. Move them to `.wgsl` files in a
  folder under `examples/` that the crate `include_str!`s and the page fetches, as `outdoor-gi`
  does with `examples/forest/`, so the two engines run the same shaders.
- **The U-Net shader is generated** (`unet.rs` writes one convolution kernel per output-group
  count, with every accumulator unrolled into registers). Either port the generator (about 100
  lines of string building) or write its output to `.wgsl` files with a test that keeps them in
  sync. The weights file (`NFW1`: a JSON header with the layers and input statistics, then
  half floats in PyTorch's order) and the per-channel normalisation stay as they are; the
  reorder into 4 × 4 blocks happens at load (`unet.rs`) and would be ported with it.
- **CPU side:** the scene's variants (`scene.rs`: the bodies' paths, the view, the sun), the
  height field's parameters and bodies' displaced volume (`water.rs`), the pointer's fingertip
  (`Finger`), and the per-frame uniforms. About 1,000 lines of Rust, with no dependency the TS
  engine lacks.
- **Tests:** the `#[test]`s that pin constants against the Python side (`constants.py`,
  `data.py`, `display.py`) would move to `tests/` like the other ported tests, so a retrained
  network cannot silently get a different packing in TS.
