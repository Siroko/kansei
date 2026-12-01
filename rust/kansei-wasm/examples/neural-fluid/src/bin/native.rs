//! The native runner.
//!
//! ```text
//! cargo run --release --bin native -- [--weights www/weights/neural_fluid.nfw] [--stills www/stills] [--res 288] [--sponza <dir>]
//! cargo run --release --bin native -- --dump <dir> [--episodes N] [--start E] [--frames K] [--seed S]
//! cargo run --release --bin native -- --sequence <dir> [--seconds 12] [--fps 5] [--from 0]
//! cargo run --release --bin native -- --eval <sequence dir> --out <dir> [--weights <file>]
//! cargo run --release --bin native -- --repack <dump dir> [--from 0] [--count N]
//! cargo run --release --bin native -- --bench [--weights <file>] [--sizes 512x288,768x432,1024x576] [--display 1920x1080] [--frames 200]
//! ```
//!
//! Every mode takes `--sponza <dir>`: the Khronos glTF sample assets' `Models/Sponza/glTF`, the
//! atrium the pool stands in (without it, a plain floor).
//!
//! With no mode it opens a window: the live scene, drag to orbit, wheel to zoom; `N`, `U` and
//! `R` show the network's frame, its unlit inputs and (on a still) the Cycles reference; the
//! arrow keys step through the stills, `L` goes back to the live scene, space pauses.
//!
//! `--dump` writes the training set's inputs (headless): for each episode a random pool
//! (`Script::random`), its water run for a few seconds, then `K` frames a little apart, each
//! from a random camera: the packed inputs (half floats, channel by channel), the water's heights
//! and the frame's JSON (camera, light, bodies) for `training/blender/render_refs.py`, and once
//! the meshes Blender builds the scene from.
//!
//! `--sequence` writes the held-out test sequence the same way: the example's own scene
//! (`Script::demo`, which training never sees), the camera on a slow orbit.
//!
//! `--eval` restores each frame of a dumped sequence (bodies, light, camera, heights) and runs
//! the whole runtime path on it (inputs, packing, the WGSL network), writing the radiance as
//! `<name>.rad.f16` for `training/evaluate.py`.
//!
//! `--repack` restores each frame of a dump (as `--eval` does) and writes its packed inputs
//! again, for when the packing changes: the Cycles renders stay valid, since the scene does not.
//!
//! `--bench` times the frame headless at each network size: the water's steps, both layers,
//! the packing, the network and the upscale to `--display`, blocks of frames alternating
//! between the sizes; it prints the GPU time of each pass and the frame's GPU span (the
//! renderer's profiler; on Apple GPUs passes overlap, so the span is the number to read) and the
//! frame's wall time (the CPU waiting for the GPU every frame).

use std::io::Write;
use std::path::{Path, PathBuf};

use kansei_core::cameras::Camera;
use kansei_core::renderers::{Renderer, RendererConfig};
use kansei_core::math::Vec4;
use kansei_wasm_neural_fluid::inputs::{CHANNELS, GROUPS};
use kansei_wasm_neural_fluid::scene::*;
use kansei_wasm_neural_fluid::sponza::Sponza;
use kansei_wasm_neural_fluid::unet::Network;
use kansei_wasm_neural_fluid::view::Mode;
use kansei_wasm_neural_fluid::{camera, f16_bits, world, Lab, NeuralFluid, Still};

fn arg<T: std::str::FromStr>(name: &str) -> Option<T> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok())
}

fn headless(width: u32, height: u32) -> Renderer {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).expect("no adapter");
    let info = adapter.get_info();
    eprintln!("adapter: {} ({:?})", info.name, info.backend);
    let mut renderer = Renderer::new(RendererConfig { width, height, sample_count: 1, clear_color: Vec4::new(0.0, 0.0, 0.0, 0.0), ..Default::default() });
    pollster::block_on(renderer.initialize_headless(&adapter));
    renderer
}

/// The packed inputs, read back as half floats, channel after channel (`[channel][y][x]`).
fn read_inputs(renderer: &Renderer, lab: &Lab) -> Vec<u16> {
    let (w, h) = (lab.inputs.width as usize, lab.inputs.height as usize);
    let raw: Vec<f32> = renderer.read_back_buffer_sync(&lab.inputs.tensor, (GROUPS * w * h * 16) as u64);
    let mut out = vec![0u16; CHANNELS * w * h];
    for g in 0..GROUPS {
        for p in 0..w * h {
            for c in 0..4 {
                out[(4 * g + c) * w * h + p] = f16_bits(raw[(g * w * h + p) * 4 + c]);
            }
        }
    }
    out
}

fn write(path: &Path, bytes: &[u8]) {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())));
    f.write_all(bytes).unwrap();
}

/// Render `frame`'s inputs and write them, the water's heights and the frame's JSON into
/// `dir/frames` as `<name>.in.f16`, `<name>.h.f32` and `<name>.json`.
fn dump_frame(renderer: &mut Renderer, lab: &mut Lab, cam: &mut Camera, dir: &Path, name: &str, frame: &Frame, script: &Script, episode: i64, index: usize) {
    lab.render_inputs(renderer, cam, frame);
    let (w, h) = (lab.inputs.width, lab.inputs.height);
    let inputs = read_inputs(renderer, lab);
    write(&dir.join("frames").join(format!("{name}.in.f16")), bytemuck::cast_slice(&inputs));
    let heights: Vec<f32> = renderer.read_back_buffer_sync(lab.water.heights(), (GRID[0] * GRID[1] * 4) as u64);
    write(&dir.join("frames").join(format!("{name}.h.f32")), bytemuck::cast_slice(&heights));
    let record = serde_json::json!({
        "name": name,
        "episode": episode,
        "index": index,
        "width": w,
        "height": h,
        "channels": CHANNELS,
        "fov_y": FOV_Y,
        "near": NEAR,
        "far": FAR,
        "camera_matrix": frame.view.camera_matrix().to_cols_array(),
        "grid": GRID,
        "pool_half": POOL_HALF,
        "frame": frame,
        "drops": script.drops,
    });
    write(&dir.join("frames").join(format!("{name}.json")), serde_json::to_string_pretty(&record).unwrap().as_bytes());
}

/// The water run on for `seconds` with `script`'s bodies, at 30 steps of the frame loop a second.
fn run(lab: &mut Lab, renderer: &Renderer, script: &Script, seconds: f32) {
    let mut left = seconds;
    while left > 1e-4 {
        let dt = left.min(1.0 / 30.0);
        lab.water.advance(renderer.device(), renderer.queue(), script, dt);
        left -= dt;
    }
}

/// The camera of the held-out sequence at time `t`: low, from the nave's +x end looking along it
/// to the dragon, swinging a little from side to side, rising and falling.
pub fn sequence_view(t: f32) -> View {
    View::orbit(0.2 * (0.1 * t).sin(), 0.42 + 0.14 * (0.15 * t).sin(), 5.0 + 0.6 * (0.12 * t).cos()).in_nave()
}

/// The held-out test sequence: the example's own scene (`Script::demo`), its water run for 4 s,
/// then `--seconds` of it at `--fps`, the camera on `sequence_view`.
fn sequence() {
    let dir = PathBuf::from(arg::<String>("--sequence").expect("--sequence <dir>"));
    let seconds = arg("--seconds").unwrap_or(12.0f32);
    let fps = arg("--fps").unwrap_or(5.0f32);
    let start = arg("--from").unwrap_or(0.0f32);
    std::fs::create_dir_all(dir.join("frames")).unwrap();
    let (w, h) = (NET_WIDTH, NET_HEIGHT);
    let mut renderer = headless(w, h);
    let (sponza, sponza_dir) = load_sponza();
    let mut lab = Lab::new(&renderer, w, h, sponza);
    world::export_meshes(&dir.join("meshes"), lab.world.sponza().map(|s| (s, sponza_dir.as_path()))).unwrap();
    lab.inputs.set_normalisation(renderer.queue(), &[0.0; CHANNELS], &[1.0; CHANNELS]);
    let mut cam = camera(w as f32 / h as f32);
    let script = Script::demo();
    let warmup = 4.0;
    lab.water.reset(renderer.queue(), start - warmup, &script.bodies(start - warmup), 2024);
    run(&mut lab, &renderer, &script, warmup);
    let count = (seconds * fps).round() as usize;
    for k in 0..count {
        if k > 0 {
            run(&mut lab, &renderer, &script, 1.0 / fps);
        }
        let t = lab.water.time;
        let frame = script.frame(t, sequence_view(t));
        dump_frame(&mut renderer, &mut lab, &mut cam, &dir, &format!("s{k:04}"), &frame, &script, -1, k);
    }
    eprintln!("{count} frames of the sequence");
    std::mem::forget(renderer);
    std::process::exit(0);
}

fn dump() {
    let dir = PathBuf::from(arg::<String>("--dump").expect("--dump <dir>"));
    let episodes = arg("--episodes").unwrap_or(1usize);
    let start = arg("--start").unwrap_or(0usize);
    let frames = arg("--frames").unwrap_or(6usize);
    let seed = arg("--seed").unwrap_or(1u64);
    std::fs::create_dir_all(dir.join("frames")).unwrap();
    let (w, h) = (NET_WIDTH, NET_HEIGHT);
    let mut renderer = headless(w, h);
    let (sponza, sponza_dir) = load_sponza();
    let mut lab = Lab::new(&renderer, w, h, sponza);
    world::export_meshes(&dir.join("meshes"), lab.world.sponza().map(|s| (s, sponza_dir.as_path()))).unwrap();
    lab.inputs.set_normalisation(renderer.queue(), &[0.0; CHANNELS], &[1.0; CHANNELS]);
    let mut cam = camera(w as f32 / h as f32);
    let t0 = std::time::Instant::now();
    for e in start..start + episodes {
        let mut rng = Rng::new(seed.wrapping_mul(0x1000_0000_01B3) ^ e as u64);
        let script = Script::random(&mut rng);
        let t = rng.range(0.0, 30.0);
        lab.water.reset(renderer.queue(), t, &script.bodies(t), rng.next_u64());
        // let the bodies stir the water for a while first
        let warmup = rng.range(1.0, 8.0);
        run(&mut lab, &renderer, &script, warmup);
        for k in 0..frames {
            if k > 0 {
                let gap = rng.range(0.25, 1.5);
                run(&mut lab, &renderer, &script, gap);
            }
            let frame = script.frame(lab.water.time, random_view(&mut rng));
            dump_frame(&mut renderer, &mut lab, &mut cam, &dir, &format!("e{e:06}_{k:02}"), &frame, &script, e as i64, k);
        }
        if (e - start + 1) % 10 == 0 || e + 1 == start + episodes {
            eprintln!("episode {} of {} ({:.1} s)", e - start + 1, episodes, t0.elapsed().as_secs_f32());
        }
    }
    std::mem::forget(renderer);
    std::process::exit(0);
}

/// Sponza from `--sponza <dir>` (the Khronos glTF sample's `Models/Sponza/glTF`), or none: the
/// pool on a plain floor.
fn load_sponza() -> (Option<Sponza>, PathBuf) {
    let Some(dir) = arg::<String>("--sponza").map(PathBuf::from) else {
        eprintln!("no --sponza <dir>: the pool on a plain floor");
        return (None, PathBuf::new());
    };
    let t = std::time::Instant::now();
    match Sponza::load_dir(&dir) {
        Ok(s) => {
            eprintln!("Sponza: {} parts, {} triangles, {} textures ({:.1} s)", s.parts.len(), s.triangles(), s.textures.len(), t.elapsed().as_secs_f32());
            (Some(s), dir)
        }
        Err(e) => panic!("Sponza: {e}"),
    }
}

fn load_network() -> Option<Network> {
    let path = arg::<String>("--weights").unwrap_or_else(|| "www/weights/neural_fluid.nfw".into());
    match std::fs::read(&path) {
        Ok(bytes) => match Network::parse(&bytes) {
            Ok(n) => {
                eprintln!("weights: {path} ({} parameters' worth of layers, trained {} iterations)", n.header.layers.len(), n.header.iterations);
                Some(n)
            }
            Err(e) => panic!("{path}: {e}"),
        },
        Err(e) => {
            eprintln!("no weights ({path}: {e}): the unlit inputs only");
            None
        }
    }
}

fn offscreen(renderer: &Renderer, width: u32, height: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let texture = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("Native/Target"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    (texture, view)
}

fn load_still(dir: &Path, name: &str) -> Still {
    let json = std::fs::read(dir.join(format!("{name}.json"))).unwrap();
    let heights = std::fs::read(dir.join(format!("{name}.h.f32"))).or_else(|_| std::fs::read(dir.join(format!("{name}.h.bin")))).unwrap();
    let mut still = Still::from_dump(&json, &heights).unwrap();
    if let Ok(img) = image::open(dir.join(format!("{name}.png"))) {
        let rgba = img.to_rgba8();
        still.reference = Some((rgba.width(), rgba.height(), rgba.into_raw()));
    }
    still
}

fn eval() {
    let dir = PathBuf::from(arg::<String>("--eval").expect("--eval <sequence dir>"));
    let out = PathBuf::from(arg::<String>("--out").expect("--out <dir>"));
    std::fs::create_dir_all(&out).unwrap();
    let network = load_network().expect("--eval needs weights");
    let (w, h) = (NET_WIDTH, NET_HEIGHT);
    let mut renderer = headless(w, h);
    let mut app = NeuralFluid::new(&renderer, wgpu::TextureFormat::Rgba8Unorm, Some(network), w, h, load_sponza().0);
    let (_target, target_view) = offscreen(&renderer, w, h);
    let frames = dir.join("frames");
    let mut names: Vec<String> = std::fs::read_dir(&frames).unwrap().filter_map(|e| e.ok()?.file_name().into_string().ok()?.strip_suffix(".json").map(String::from)).collect();
    names.sort();
    for name in &names {
        app.set_still(&renderer, Some(load_still(&frames, name)));
        let view = app.still().unwrap().frame.view;
        app.render(&mut renderer, view, &target_view);
        let radiance = app.read_radiance(&renderer).unwrap();
        write(&out.join(format!("{name}.rad.f16")), bytemuck::cast_slice(&radiance));
    }
    eprintln!("{} frames evaluated into {}", names.len(), out.display());
    std::mem::forget(renderer);
    std::process::exit(0);
}

fn repack() {
    let dir = PathBuf::from(arg::<String>("--repack").expect("--repack <dump dir>"));
    let (w, h) = (NET_WIDTH, NET_HEIGHT);
    let mut renderer = headless(w, h);
    let mut lab = Lab::new(&renderer, w, h, load_sponza().0);
    lab.inputs.set_normalisation(renderer.queue(), &[0.0; CHANNELS], &[1.0; CHANNELS]);
    let mut cam = camera(w as f32 / h as f32);
    let frames = dir.join("frames");
    let mut names: Vec<String> = std::fs::read_dir(&frames).unwrap().filter_map(|e| e.ok()?.file_name().into_string().ok()?.strip_suffix(".json").map(String::from)).collect();
    names.sort();
    let from = arg("--from").unwrap_or(0usize).min(names.len());
    let count = arg("--count").unwrap_or(names.len());
    let names = &names[from..(from + count).min(names.len())];
    let t0 = std::time::Instant::now();
    for (k, name) in names.iter().enumerate() {
        let still = load_still(&frames, name);
        lab.water.set_heights(renderer.queue(), &still.heights);
        lab.water.write_vertices(renderer.device(), renderer.queue());
        lab.render_inputs(&mut renderer, &mut cam, &still.frame);
        let inputs = read_inputs(&renderer, &lab);
        write(&frames.join(format!("{name}.in.f16")), bytemuck::cast_slice(&inputs));
        let path = frames.join(format!("{name}.json"));
        let mut record: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        record["channels"] = CHANNELS.into();
        write(&path, serde_json::to_string_pretty(&record).unwrap().as_bytes());
        if (k + 1) % 500 == 0 || k + 1 == names.len() {
            eprintln!("repacked {} of {} ({:.1} s)", k + 1, names.len(), t0.elapsed().as_secs_f32());
        }
    }
    std::mem::forget(renderer);
    std::process::exit(0);
}

fn size_arg(s: &str) -> (u32, u32) {
    let (w, h) = s.split_once('x').expect("WxH");
    (w.parse().unwrap(), h.parse().unwrap())
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// The passes `--bench` reports (the GBuffer pass runs twice a frame: the two layers).
const BENCH_PASSES: [&str; 4] = ["Renderer/GBufferOpaquePass", "NeuralFluid/Pack", "NeuralFluid/UNet", "NeuralFluid/View"];

fn bench() {
    let sizes: Vec<(u32, u32)> = arg::<String>("--sizes").unwrap_or_else(|| "512x288,768x432,1024x576".into()).split(',').map(size_arg).collect();
    let display = size_arg(&arg::<String>("--display").unwrap_or_else(|| "1920x1080".into()));
    let frames = arg("--frames").unwrap_or(200usize);
    let rounds = arg("--rounds").unwrap_or(4usize);
    let network = load_network();
    let mut renderer = headless(display.0, display.1);
    let info = renderer.adapter_info().clone();
    renderer.set_profiling(true);
    let (_target, target_view) = offscreen(&renderer, display.0, display.1);
    let mut apps: Vec<NeuralFluid> = sizes.iter().map(|&(w, h)| NeuralFluid::new(&renderer, wgpu::TextureFormat::Rgba8Unorm, network.clone(), w, h, load_sponza().0)).collect();
    let mut wall: Vec<Vec<f64>> = vec![Vec::new(); sizes.len()];
    let mut passes: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); BENCH_PASSES.len()]; sizes.len()];
    let mut spans: Vec<Vec<f64>> = vec![Vec::new(); sizes.len()];
    let warmup = 20;
    let mut t = 0.0f32;
    for round in 0..rounds {
        for (k, app) in apps.iter_mut().enumerate() {
            for f in 0..warmup + frames {
                if f == warmup {
                    let _ = renderer.take_profile();
                }
                let start = std::time::Instant::now();
                t += 1.0 / 60.0;
                app.advance(&renderer, 1.0 / 60.0);
                let view = View::orbit(0.9 + 0.05 * t, 0.8, 3.7);
                app.render(&mut renderer, view, &target_view);
                renderer.end_profiled_frame();
                let _ = renderer.device().poll(wgpu::PollType::wait_indefinitely());
                if f >= warmup {
                    wall[k].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
            // (the profile is already a frame's average)
            let profile = renderer.take_profile();
            if round == 0 && k == 0 {
                eprintln!("{}", profile.report());
            }
            for (i, label) in BENCH_PASSES.iter().enumerate() {
                if let Some(p) = profile.gpu.iter().find(|p| p.label == *label) {
                    passes[k][i].push(p.busy_ms * p.count.max(1.0));
                }
            }
            spans[k].push(profile.gpu_span_ms);
        }
        eprintln!("  round {} of {rounds}", round + 1);
    }
    println!("\n## Neural fluid, {} ({:?}), display {}x{}, {rounds} rounds of {frames} frames a size (medians of the rounds)", info.name, info.backend, display.0, display.1);
    let macs: Vec<String> = apps.iter().map(|a| a.unet.as_ref().map_or("—".into(), |u| format!("{:.1} GMAC", u.macs as f64 / 1e9))).collect();
    println!("| | {} |", sizes.iter().map(|(w, h)| format!("{w}x{h}")).collect::<Vec<_>>().join(" | "));
    println!("|---|{}", "---|".repeat(sizes.len()));
    println!("| network | {} |", macs.join(" | "));
    println!("| frame, wall | {} |", wall.iter().map(|t| format!("{:.2} ms", median(t))).collect::<Vec<_>>().join(" | "));
    println!("| frame, GPU span | {} |", spans.iter().map(|t| format!("{:.2} ms", median(t))).collect::<Vec<_>>().join(" | "));
    for (i, label) in BENCH_PASSES.iter().enumerate() {
        println!("| {label} (GPU) | {} |", passes.iter().map(|p| if p[i].is_empty() { "—".into() } else { format!("{:.3} ms", median(&p[i])) }).collect::<Vec<_>>().join(" | "));
    }
    std::mem::forget(renderer);
    std::process::exit(0);
}

mod window {
    use std::sync::Arc;

    use winit::application::ApplicationHandler;
    use winit::event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent};
    use winit::event_loop::ActiveEventLoop;
    use winit::keyboard::{Key, NamedKey};
    use winit::window::{Window, WindowId};

    use super::*;

    struct Running {
        window: Arc<Window>,
        renderer: Renderer,
        app: NeuralFluid,
        azimuth: f32,
        elevation: f32,
        distance: f32,
        stills: Vec<String>,
        still: Option<usize>,
        last: std::time::Instant,
        frames: u32,
        since: std::time::Instant,
    }

    #[derive(Default)]
    pub struct App {
        running: Option<Running>,
        dragging: bool,
        mouse: Option<(f64, f64)>,
    }

    fn net_size(w: u32, h: u32) -> (u32, u32) {
        let rows = arg("--res").unwrap_or(NET_HEIGHT);
        (((rows as f32 * w.max(1) as f32 / h.max(1) as f32).round() as u32).max(16), rows)
    }

    fn stills_dir() -> PathBuf {
        PathBuf::from(arg::<String>("--stills").unwrap_or_else(|| "www/stills".into()))
    }

    impl ApplicationHandler for App {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            if self.running.is_some() {
                return;
            }
            let attributes = Window::default_attributes().with_title("Kansei \u{2014} Neural fluid").with_inner_size(winit::dpi::LogicalSize::new(1280, 720));
            let window = Arc::new(el.create_window(attributes).unwrap());
            let size = window.inner_size();
            let mut renderer = Renderer::new(RendererConfig { width: size.width, height: size.height, sample_count: 1, clear_color: Vec4::new(0.0, 0.0, 0.0, 0.0), ..Default::default() });
            pollster::block_on(renderer.initialize_with_target(window.clone()));
            let info = renderer.adapter_info();
            println!("adapter: {} ({:?})", info.name, info.backend);
            renderer.set_profiling(true);
            let (w, h) = net_size(size.width, size.height);
            let app = NeuralFluid::new(&renderer, renderer.presentation_format(), load_network(), w, h, load_sponza().0);
            let stills: Vec<String> = std::fs::read(stills_dir().join("stills.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            let now = std::time::Instant::now();
            self.running = Some(Running { window, renderer, app, azimuth: std::f32::consts::FRAC_PI_2, elevation: 0.42, distance: 5.0, stills, still: None, last: now, frames: 0, since: now });
        }

        fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
            let Some(r) = &mut self.running else { return };
            match event {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::Resized(s) => {
                    r.renderer.resize(s.width.max(1), s.height.max(1));
                    let (w, h) = net_size(s.width, s.height);
                    r.app.set_size(&r.renderer, w, h);
                }
                WindowEvent::MouseInput { button: MouseButton::Left, state, .. } => self.dragging = state == ElementState::Pressed,
                WindowEvent::CursorMoved { position, .. } => {
                    if let (true, Some((x, y))) = (self.dragging, self.mouse) {
                        r.azimuth -= (position.x - x) as f32 * 0.005;
                        r.elevation = (r.elevation + (position.y - y) as f32 * 0.005).clamp(ELEVATION[0], ELEVATION[1]);
                    }
                    self.mouse = Some((position.x, position.y));
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let d = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y * 0.2,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.01,
                    };
                    r.distance = (r.distance - d).clamp(DISTANCE[0], DISTANCE[1]);
                }
                WindowEvent::KeyboardInput { event: KeyEvent { logical_key, state: ElementState::Pressed, .. }, .. } => {
                    let step = |r: &mut Running, d: isize| {
                        if r.stills.is_empty() {
                            return;
                        }
                        let n = r.stills.len() as isize;
                        let k = r.still.map_or(if d > 0 { 0 } else { n - 1 }, |k| (k as isize + d).rem_euclid(n)) as usize;
                        r.still = Some(k);
                        let s = load_still(&stills_dir(), &r.stills[k]);
                        r.app.set_still(&r.renderer, Some(s));
                    };
                    match logical_key.as_ref() {
                        Key::Character("n") => r.app.mode = Mode::Neural,
                        Key::Character("u") => r.app.mode = Mode::Unlit,
                        Key::Character("r") => r.app.mode = Mode::Reference,
                        Key::Character("l") => {
                            r.still = None;
                            r.app.set_still(&r.renderer, None);
                        }
                        Key::Named(NamedKey::Space) => r.app.paused = !r.app.paused,
                        Key::Named(NamedKey::ArrowRight) => step(r, 1),
                        Key::Named(NamedKey::ArrowLeft) => step(r, -1),
                        Key::Named(NamedKey::Escape) => el.exit(),
                        _ => {}
                    }
                }
                WindowEvent::RedrawRequested => {
                    let now = std::time::Instant::now();
                    let dt = (now - r.last).as_secs_f32().min(1.0 / 20.0);
                    r.last = now;
                    r.app.advance(&r.renderer, dt);
                    let t = ORBIT_TARGET;
                    let (az, el, d) = (r.azimuth, r.elevation, r.distance);
                    let view = View { position: [t[0] + d * az.sin() * el.cos(), t[1] + d * el.sin(), t[2] + d * az.cos() * el.cos()], target: t }.in_nave();
                    if let Some(surface) = r.renderer.acquire_surface_texture() {
                        let out = surface.texture.create_view(&Default::default());
                        r.app.render(&mut r.renderer, view, &out);
                        r.renderer.queue().present(surface);
                        r.renderer.end_profiled_frame();
                    }
                    r.frames += 1;
                    let elapsed = (now - r.since).as_secs_f64();
                    if elapsed >= 0.5 {
                        let profile = r.renderer.take_profile();
                        let net: f64 = profile.gpu.iter().filter(|p| p.label == "NeuralFluid/UNet").map(|p| p.busy_ms).sum::<f64>() / profile.gpu_frames.max(1) as f64;
                        let state = r.still.map_or("live".to_string(), |k| format!("still {}", r.stills[k]));
                        r.window.set_title(&format!("Kansei \u{2014} Neural fluid \u{2014} {} \u{00b7} {state} \u{00b7} {:.1} ms a frame \u{00b7} network {net:.2} ms (GPU)", r.app.mode.name(), elapsed * 1000.0 / r.frames as f64));
                        r.frames = 0;
                        r.since = now;
                    }
                    r.window.request_redraw();
                }
                _ => {}
            }
        }
    }
}

fn main() {
    env_logger::init();
    if std::env::args().any(|a| a == "--dump") {
        return dump();
    }
    if std::env::args().any(|a| a == "--sequence") {
        return sequence();
    }
    if std::env::args().any(|a| a == "--eval") {
        return eval();
    }
    if std::env::args().any(|a| a == "--repack") {
        return repack();
    }
    if std::env::args().any(|a| a == "--bench") {
        return bench();
    }
    let el = winit::event_loop::EventLoop::new().unwrap();
    el.set_control_flow(winit::event_loop::ControlFlow::Poll);
    el.run_app(&mut window::App::default()).unwrap();
}
