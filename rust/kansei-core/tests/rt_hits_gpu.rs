//! What a ray finds away from the screen, on a real GPU, against the CPU's own sums: a panel seen in
//! a mirror floor lit by a small lamp (`RtLamps`) as bright as the lamp makes it, and dark without;
//! a thin sheet lit from behind by its translucency; a metal floor's reflection in the metal's
//! colour (`kansei_gbuffer_out_metal`), and the sun's highlight on a satin one
//! (`RtShadowsEffect::mirror_roughness`); and clear glass over fine bars nearer the pixel's mean with
//! several paths a pixel (`RtGlass::clear_samples`). Skipped (passes) when no adapter is available.

use glam::{Vec3 as GVec3, Vec4Swizzles};
use kansei_core::cameras::Camera;
use kansei_core::geometries::{BoxGeometry, PlaneGeometry, SphereGeometry};
use kansei_core::gi::{SceneVoxelGiOptions, VoxelGiQuality};
use kansei_core::materials::{Material, MaterialOptions, GBUFFER_OUT_WGSL};
use kansei_core::math::Vec3;
use kansei_core::lights::{DirectionalLight, Light};
use kansei_core::objects::{Renderable, Scene, SceneNode};
use kansei_core::postprocessing::PostProcessingEffect;
use kansei_core::renderers::{GBuffer, Renderer, RendererConfig};
use kansei_core::rt::{RtGlass, RtGridOptions, RtLamps, RtLocalLight, RtReflectionsEffect, RtReflectionsOptions, RtReflectionsView, RtShadowsEffect, RtSurface, SceneRtGridOptions, RT_SHADOWS_GBUFFER_WGSL};

const W: u32 = 160;
const H: u32 = 120;
const ALBEDO: f32 = 0.6;
/// The panel, upright, facing the camera: its middle, half its width and height.
const PANEL: GVec3 = GVec3::new(0.0, 0.5, -0.9);
const PANEL_HALF: (f32, f32) = (0.7, 0.45);
const LAMP: f32 = 2.0;
/// In front of the panel and behind it, as far.
const FRONT: GVec3 = GVec3::new(0.1, 0.6, -0.3);
const BEHIND: GVec3 = GVec3::new(0.1, 0.6, -1.5);

fn renderer() -> Option<Renderer> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())).ok()?;
    let mut renderer = Renderer::new(RendererConfig { width: W, height: H, sample_count: 1, ..Default::default() });
    pollster::block_on(renderer.initialize_headless(&adapter));
    Some(renderer)
}

/// A black surface whose GBuffer is `out`, WGSL given `n`, its normal.
fn material(out: &str) -> Material {
    let code = format!(
        r#"{GBUFFER_OUT_WGSL}
{RT_SHADOWS_GBUFFER_WGSL}
@group(1) @binding(0) var<uniform> view_matrix: mat4x4<f32>;
@group(1) @binding(1) var<uniform> projection_matrix: mat4x4<f32>;
@group(2) @binding(0) var<uniform> normal_matrix: mat4x4<f32>;
@group(2) @binding(1) var<uniform> world_matrix: mat4x4<f32>;
struct VOut {{ @builtin(position) clip: vec4<f32>, @location(0) normal: vec3<f32> }};
@vertex
fn vertex_main(@location(0) position: vec4<f32>, @location(1) normal: vec3<f32>) -> VOut {{
    var out: VOut;
    out.clip = projection_matrix * view_matrix * world_matrix * position;
    out.normal = (normal_matrix * vec4<f32>(normal, 0.0)).xyz;
    return out;
}}
@fragment
fn fragment_main(in: VOut) -> KanseiGBufferOut {{
    let n = normalize(in.normal);
    let black = vec3<f32>(0.0);
    return {out};
}}
"#
    );
    Material::new("Hits", &code, vec![], MaterialOptions { mrt_output_count: Some(4), ..Default::default() })
}

const MATTE: &str = "kansei_gbuffer_out(black, black, n, black)";
const MIRROR: &str = "kansei_gbuffer_out_specular(black, black, n, black, 1.0, 0.0)";

const EYE: GVec3 = GVec3::new(0.0, 1.6, 3.0);

fn camera() -> Camera {
    let mut camera = Camera::new(50.0, 0.1, 50.0, W as f32 / H as f32);
    camera.set_position(EYE.x, EYE.y, EYE.z);
    camera.look_at(&Vec3::new(0.0, 0.0, -0.4));
    camera.update_projection_matrix();
    camera
}

fn f16_value(h: u16) -> f32 {
    let exponent = ((h >> 10) & 0x1f) as i32;
    let mantissa = (h & 0x3ff) as f32;
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    match exponent {
        0 => sign * mantissa * 2f32.powi(-24),
        _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
    }
}

fn read_rgba16(renderer: &Renderer, texture: &wgpu::Texture) -> Vec<[f32; 4]> {
    let row = (W * 8).next_multiple_of(256);
    let buffer = renderer.device().create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut encoder = renderer.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
        texture.size(),
    );
    renderer.queue().submit(Some(encoder.finish()));
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = renderer.device().poll(wgpu::PollType::wait_indefinitely());
    let bytes = buffer.slice(..).get_mapped_range().unwrap();
    let mut out = Vec::with_capacity((W * H) as usize);
    for y in 0..H {
        for x in 0..W {
            let o = (y * row + x * 8) as usize;
            out.push(std::array::from_fn(|c| f16_value(u16::from_le_bytes([bytes[o + 2 * c], bytes[o + 2 * c + 1]]))));
        }
    }
    out
}

/// The image of `view` after `frames` frames: a `floor`, the `others`, the rays' hits lit by `lamps`.
fn image(floor: &str, others: Vec<Renderable>, lamps: Option<Vec<RtLocalLight>>, view: RtReflectionsView, glass: Option<RtGlass>, frames: usize, all: bool) -> Option<Vec<[f32; 4]>> {
    let mut renderer = renderer()?;
    renderer.enable_voxel_gi(SceneVoxelGiOptions { quality: VoxelGiQuality::Low, bounds_min: [-2.0, -0.5, -2.0], bounds_max: [2.0, 1.5, 2.0], ..Default::default() });
    renderer.enable_rt_grid(SceneRtGridOptions { grid: RtGridOptions { dims: [64, 32, 64], cell: 4.0 / 64.0, fixed_origin: Some(GVec3::new(-2.0, -0.5, -2.0)), ..Default::default() }, ..Default::default() });
    let mut scene = Scene::new();
    let mut ground = Renderable::new(BoxGeometry::new(6.0, 0.2, 6.0), material(floor)).with_rt(RtSurface::new([0.02; 3]));
    ground.object.set_position(0.0, -0.1, 0.0);
    scene.add(SceneNode::Renderable(ground));
    for r in others {
        scene.add(SceneNode::Renderable(r));
    }
    let gbuffer = GBuffer::new(renderer.device(), W, H, 1);
    let mut camera = camera();
    let output = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let output_view = output.create_view(&Default::default());
    let mut effect = RtReflectionsEffect::with_volume(renderer.voxel_gi().unwrap().volume(), renderer.rt_grid().unwrap().handle(), RtReflectionsOptions { max_distance: 10.0, ..Default::default() });
    effect.view = view;
    effect.hit_indirect = false;
    effect.set_glass(glass);
    let mut held = RtLamps::new(renderer.device());
    if let Some(lamps) = &lamps {
        held.update(renderer.queue(), lamps, GVec3::new(-2.0, -0.5, -2.0), GVec3::new(2.0, 1.5, 2.0));
        effect.set_lamps(Some(held.buffer()));
    }
    let mut sum = vec![[0.0; 4]; (W * H) as usize];
    for _ in 0..frames {
        renderer.render_scene_offscreen(&mut scene, &mut camera, &gbuffer);
        effect.set_spot_lights(Some(renderer.spot_lights_buffer()));
        let mut encoder = renderer.device().create_command_encoder(&Default::default());
        effect.render(renderer.device(), renderer.queue(), &mut encoder, &gbuffer, &gbuffer.color_view, &gbuffer.depth_view, &output_view, &camera, W, H);
        renderer.queue().submit(Some(encoder.finish()));
        if all {
            sum.iter_mut().zip(read_rgba16(&renderer, &output)).for_each(|(s, c)| *s = std::array::from_fn(|k| s[k] + c[k] / frames as f32));
        }
    }
    Some(if all { sum } else { read_rgba16(&renderer, &output) })
}

fn panel(surface: RtSurface) -> Renderable {
    let mut panel = Renderable::new(PlaneGeometry::new(2.0 * PANEL_HALF.0, 2.0 * PANEL_HALF.1), material(MATTE)).with_rt(surface);
    panel.object.set_position(PANEL.x, PANEL.y, PANEL.z);
    panel
}

/// Each pixel where the floor mirrors the panel, well inside its edges: the point it shows, and the
/// cosine at which the floor is seen.
fn mirrored() -> Vec<(usize, GVec3, f32)> {
    let camera = camera();
    let inv = (camera.projection_matrix.to_glam() * camera.view_matrix.to_glam()).inverse();
    let mut out = Vec::new();
    for i in 0..(W * H) as usize {
        let (x, y) = ((i as u32 % W) as f32, (i as u32 / W) as f32);
        let far = inv * glam::Vec4::new((x + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y + 0.5) / H as f32 * 2.0, 1.0, 1.0);
        let d = (far.xyz() / far.w - EYE).normalize();
        if d.y >= 0.0 {
            continue;
        }
        let floor = EYE - d * (EYE.y / d.y);
        // (the panel itself, not the floor, where it stands in front)
        let r = GVec3::new(d.x, -d.y, d.z);
        let t = (PANEL.z - floor.z) / r.z;
        let at = floor + r * t;
        if floor.z > PANEL.z + 0.05 && t > 0.0 && (at.x - PANEL.x).abs() < PANEL_HALF.0 - 0.06 && (at.y - PANEL.y).abs() < PANEL_HALF.1 - 0.06 {
            out.push((i, at, -d.y));
        }
    }
    out
}

/// The light a white panel sends back at `p` from the lamp at `lamp`, on the side it is on.
fn sent(lamp: GVec3, p: GVec3) -> f32 {
    let d = lamp - p;
    let d2 = d.length_squared();
    let window = 1.0 - (d2 / 9.0).powi(2);
    LAMP * window * window * (d.z.abs() / d2.sqrt()) / d2 / std::f32::consts::PI
}

fn lamp(at: GVec3) -> Option<Vec<RtLocalLight>> {
    Some(vec![RtLocalLight::bulb(at, [LAMP; 3], 0.005).with_range(3.0)])
}

/// The most and the mean that `image` is off `expect` at the panel's mirrored pixels, as a share.
fn off(image: &[[f32; 4]], expect: impl Fn(GVec3) -> f32) -> (usize, f32, f32) {
    let at = mirrored();
    let errors: Vec<f32> = at.iter().map(|(i, p, _)| (image[*i][0] / expect(*p) - 1.0).abs()).collect();
    (at.len(), errors.iter().sum::<f32>() / at.len() as f32, errors.iter().fold(0.0, |a, b| a.max(*b)))
}

#[test]
fn a_mirror_shows_what_a_small_lamp_lights() {
    let grey = || vec![panel(RtSurface::new([ALBEDO; 3]))];
    let Some(lit) = image(MIRROR, grey(), lamp(FRONT), RtReflectionsView::Mirror, None, 16, false) else { return eprintln!("no GPU adapter: skipping") };
    let (pixels, mean, worst) = off(&lit, |p| ALBEDO * sent(FRONT, p));
    eprintln!("{pixels} mirrored pixels off the lamp's light by {mean:.4} on average, {worst:.4} at most");
    assert!(pixels > 300 && mean < 0.02 && worst < 0.1);
    let dark = image(MIRROR, grey(), None, RtReflectionsView::Mirror, None, 16, false).unwrap();
    assert!(mirrored().iter().all(|(i, ..)| dark[*i][0] < 1e-3), "dark without the lamps");
    // a board between the lamp and the panel: its two strongest lamps have their shadow rays
    let mut board = Renderable::new(BoxGeometry::new(1.8, 1.2, 0.02), material(MATTE)).with_rt(RtSurface::new([0.0; 3]));
    board.object.set_position(0.0, 0.9, -0.5);
    let shaded = image(MIRROR, vec![panel(RtSurface::new([ALBEDO; 3])), board], lamp(FRONT), RtReflectionsView::Mirror, None, 16, false).unwrap();
    assert!(mirrored().iter().all(|(i, ..)| shaded[*i][0] < 1e-3), "and in the board's shadow");
}

#[test]
fn a_thin_sheet_is_lit_from_behind_by_its_translucency() {
    // (kept to a fifteenth)
    let share = 6.0 / 15.0;
    let sheet = || vec![panel(RtSurface::new([ALBEDO; 3]).with_translucency(share))];
    let Some(behind) = image(MIRROR, sheet(), lamp(BEHIND), RtReflectionsView::Mirror, None, 16, false) else { return eprintln!("no GPU adapter: skipping") };
    let front = image(MIRROR, sheet(), lamp(FRONT), RtReflectionsView::Mirror, None, 16, false).unwrap();
    let (_, mean, worst) = off(&behind, |p| share * ALBEDO * sent(BEHIND, p));
    let (_, mean_front, worst_front) = off(&front, |p| (1.0 - share) * ALBEDO * sent(FRONT, p));
    eprintln!("lit from behind off by {mean:.4} ({worst:.4} at most), from the front by {mean_front:.4} ({worst_front:.4})");
    assert!(mean < 0.02 && worst < 0.1 && mean_front < 0.02 && worst_front < 0.1);
    let opaque = image(MIRROR, vec![panel(RtSurface::new([ALBEDO; 3]))], lamp(BEHIND), RtReflectionsView::Mirror, None, 16, false).unwrap();
    assert!(mirrored().iter().all(|(i, ..)| opaque[*i][0] < 1e-3), "an opaque one is dark");
}

#[test]
fn a_metal_floor_reflects_in_its_colour() {
    let base = [0.9, 0.5, 0.2];
    let metal = "kansei_gbuffer_out_metal(black, black, n, vec3<f32>(0.9, 0.5, 0.2), 1.0, 0.0)";
    let grey = vec![panel(RtSurface::new([ALBEDO; 3]))];
    let Some(lit) = image(metal, grey, lamp(FRONT), RtReflectionsView::Lit, None, 16, false) else { return eprintln!("no GPU adapter: skipping") };
    let mut worst = 0.0f32;
    for (i, p, cosine) in mirrored() {
        for c in 0..3 {
            // Schlick's Fresnel of its colour
            let f = base[c] + (1.0 - base[c]) * (1.0f32 - cosine).powi(5);
            worst = worst.max((lit[i][c] / (f * ALBEDO * sent(FRONT, p)) - 1.0).abs());
        }
    }
    eprintln!("the metal's reflection off its colour by {worst:.4} at most");
    assert!(worst < 0.1);
}

/// Fine white bars seen through a clear glass ball, drawn as `glass` says.
fn bars_through_a_ball(glass: RtGlass, frames: usize, all: bool) -> Option<Vec<[f32; 4]>> {
    let mut parts: Vec<Renderable> = (0..24)
        .map(|k| {
            let mut bar = Renderable::new(BoxGeometry::new(0.02, 0.9, 0.02), material(MATTE)).with_rt(RtSurface::new([0.9; 3]));
            bar.object.set_position(-0.46 + 0.04 * k as f32, 0.5, -0.9);
            bar
        })
        .collect();
    let mut ball = Renderable::new(SphereGeometry::new(0.35, 64, 48), material("kansei_gbuffer_out_glass(n, vec3<f32>(1.0), 1.5, 0.0)")).with_rt(RtSurface::glass([1.0; 3]));
    ball.object.set_position(0.0, 0.5, 0.2);
    parts.push(ball);
    image(MATTE, parts, lamp(FRONT + GVec3::new(0.0, 0.5, 0.0)), RtReflectionsView::Lit, Some(glass), frames, all)
}

/// The pixels well inside that ball's outline.
fn ball_pixels() -> Vec<usize> {
    (0..(W * H) as usize).filter(|&i| ((i as f32 % W as f32) - 79.5).hypot((i as u32 / W) as f32 - 46.0) < 14.0).collect()
}

#[test]
fn the_checkerboard_traces_half_of_the_glass_and_fills_the_rest_from_it() {
    let Some(full) = bars_through_a_ball(RtGlass::default(), 1, false) else { return eprintln!("no GPU adapter: skipping") };
    let checker = bars_through_a_ball(RtGlass { checkerboard: true, ..Default::default() }, 1, false).unwrap();
    let ball = ball_pixels();
    // the pixels of one colour of the board: the very light the full pass traces there
    let off = |odd: u32| ball.iter().filter(|&&i| (i as u32 % W + i as u32 / W) % 2 == odd && full[i] != checker[i]).count();
    let (even, odd) = (off(0), off(1));
    let light = |image: &[[f32; 4]]| ball.iter().map(|&i| image[i][0]).sum::<f32>() / ball.len() as f32;
    eprintln!("of {} pixels, off the full pass's: {even} on one colour of the board, {odd} on the other; light {:.4} and {:.4}", ball.len(), light(&full), light(&checker));
    assert_eq!(even.min(odd), 0, "traced");
    assert!(even.max(odd) > ball.len() / 8, "filled in");
    assert!((light(&checker) / light(&full) - 1.0).abs() < 0.05, "as much light");
}

#[test]
fn several_paths_a_pixel_smooth_what_clear_glass_bends() {
    let run = |clear_samples: u32, frames: usize, all: bool| bars_through_a_ball(RtGlass { clear_samples, ..Default::default() }, frames, all);
    let Some(mean) = run(8, 48, true) else { return eprintln!("no GPU adapter: skipping") };
    let one = run(1, 1, false).unwrap();
    let four = run(4, 1, false).unwrap();
    let ball = ball_pixels();
    let error = |image: &[[f32; 4]]| (ball.iter().map(|&i| (image[i][0] - mean[i][0]).powi(2)).sum::<f32>() / ball.len() as f32).sqrt();
    let light = |image: &[[f32; 4]]| ball.iter().map(|&i| image[i][0]).sum::<f32>() / ball.len() as f32;
    eprintln!("one frame off the pixels' mean by {:.4} with a path a pixel, {:.4} with four; light {:.4}, {:.4}, {:.4}", error(&one), error(&four), light(&one), light(&four), light(&mean));
    assert!(light(&mean) > 0.01, "the bars show in the ball");
    assert!(error(&four) < 0.7 * error(&one), "nearer it");
    assert!((light(&four) / light(&mean) - 1.0).abs() < 0.05, "as much light");
}

/// GGX with Smith's visibility and Schlick's Fresnel, times the cosine.
fn ggx(n: GVec3, v: GVec3, l: GVec3, roughness: f32, f0: f32) -> f32 {
    let h = (v + l).normalize();
    let (nl, nv, nh, vh) = (n.dot(l).max(0.0), n.dot(v), n.dot(h), v.dot(h));
    let a2 = roughness.powi(4);
    let d = a2 / (std::f32::consts::PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
    let lambda = |c: f32| (c * c * (1.0 - a2) + a2).sqrt();
    d * 0.5 / (nl * lambda(nv) + nv * lambda(nl)) * (f0 + (1.0 - f0) * (1.0 - vh).powi(5)) * nl
}

#[test]
fn a_satin_metal_takes_the_suns_highlight_in_its_colour() {
    const SUN: f32 = 2.0;
    const ROUGHNESS: f32 = 0.5;
    let base = [0.9, 0.5, 0.2];
    let to_sun = GVec3::new(0.0, 0.6, -0.8);
    let highlight = |mirror_roughness: f32| -> Option<Vec<[f32; 4]>> {
        let mut renderer = renderer()?;
        renderer.enable_rt_grid(SceneRtGridOptions { grid: RtGridOptions { dims: [64, 32, 64], cell: 4.0 / 64.0, fixed_origin: Some(GVec3::new(-2.0, -0.5, -2.0)), ..Default::default() }, ..Default::default() });
        let mut scene = Scene::new();
        let metal = material("kansei_gbuffer_out_rt_lit_metal(black, black, n, vec3<f32>(0.9, 0.5, 0.2), 1.0, 0.5)");
        let mut ground = Renderable::new(BoxGeometry::new(6.0, 0.2, 6.0), metal).with_rt(RtSurface::new([0.02; 3]));
        ground.object.set_position(0.0, -0.1, 0.0);
        scene.add(SceneNode::Renderable(ground));
        scene.add(SceneNode::Light(Light::Directional(DirectionalLight::new(Vec3::new(-to_sun.x, -to_sun.y, -to_sun.z), Vec3::new(1.0, 1.0, 1.0), SUN))));
        let gbuffer = GBuffer::new(renderer.device(), W, H, 1);
        let mut camera = camera();
        let output = renderer.device().create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = output.create_view(&Default::default());
        let mut effect = RtShadowsEffect::new(renderer.rt_grid().unwrap().handle());
        effect.mirror_roughness = mirror_roughness;
        effect.sun_angle = 0.0;
        effect.contact_length = 0.0;
        effect.update_lights(scene.lights());
        for _ in 0..4 {
            renderer.render_scene_offscreen(&mut scene, &mut camera, &gbuffer);
            let mut encoder = renderer.device().create_command_encoder(&Default::default());
            effect.render(renderer.device(), renderer.queue(), &mut encoder, &gbuffer, &gbuffer.color_view, &gbuffer.depth_view, &view, &camera, W, H);
            renderer.queue().submit(Some(encoder.finish()));
        }
        Some(read_rgba16(&renderer, &output))
    };
    let Some(lit) = highlight(0.2) else { return eprintln!("no GPU adapter: skipping") };
    let camera = camera();
    let inv = (camera.projection_matrix.to_glam() * camera.view_matrix.to_glam()).inverse();
    let (mut pixels, mut worst, mut brightest) = (0, 0.0f32, 0.0f32);
    for (i, c) in lit.iter().enumerate() {
        let (x, y) = ((i as u32 % W) as f32, (i as u32 / W) as f32);
        let far = inv * glam::Vec4::new((x + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y + 0.5) / H as f32 * 2.0, 1.0, 1.0);
        let d = (far.xyz() / far.w - EYE).normalize();
        let p = EYE - d * (EYE.y / d.y);
        if d.y >= 0.0 || p.x.abs() > 1.8 || p.z.abs() > 1.8 {
            continue;
        }
        pixels += 1;
        for k in 0..3 {
            let expect = SUN * ggx(GVec3::Y, -d, to_sun, ROUGHNESS, base[k]);
            brightest = brightest.max(expect);
            worst = worst.max((c[k] - expect).abs());
        }
    }
    eprintln!("the highlight off by {worst:.4} at most over {pixels} pixels, its brightest {brightest:.3}");
    assert!(pixels > 2000 && brightest > 0.5 && worst < 0.03 * brightest);
    let without = highlight(0.0).unwrap();
    assert!(without.iter().all(|c| c[0] < 1e-3), "by default it is left to the reflections");
}
