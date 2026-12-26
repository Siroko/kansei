//! Ray-traced shadows on a real GPU: a floor whose material leaves its direct light to
//! `RtShadowsEffect` (`kansei_gbuffer_out_rt_lit`) under a box and a slanted sun. Every floor pixel
//! whose ray toward the sun the CPU finds hitting the box is black in the visibility view, and
//! every one whose ray misses it is white; the lit view adds the sun's Lambert light to the lit
//! pixels and none to the shadowed ones; with the denoiser and contact rays on, the shadow is
//! still where the CPU puts it. A slab of glass a little above the floor casts none: the grid's
//! rays and the screen-space contact rays pass through it. Through the grid's cells and, where the adapter has ray queries,
//! through hardware ray queries (`RtBackend::Hardware`). A box moving over the floor (`dynamic`,
//! in the grid's moving layer) casts, frame after frame, through the denoiser, the shadow it casts
//! from the static layer rebuilt every frame (`SceneRtGrid::set_moving_layer(false)`). Under a wide
//! sun, `RtShadowsEffect::moving_rays` brings a moving shadow and a wide penumbra at rest closer to
//! what they converge to, and leans neither. Skipped (passes) when no adapter is available.

use glam::{Vec3 as GVec3, Vec4Swizzles};
use kansei_core::cameras::Camera;
use kansei_core::geometries::BoxGeometry;
use kansei_core::lights::{DirectionalLight, Light};
use kansei_core::materials::{Binding, Material, MaterialOptions, ShaderStages, GBUFFER_OUT_WGSL};
use kansei_core::math::Vec3;
use kansei_core::objects::{Renderable, Scene, SceneNode};
use kansei_core::postprocessing::PostProcessingEffect;
use kansei_core::renderers::{GBuffer, Renderer, RendererConfig};
use kansei_core::rt::{RtBackend, RtGridOptions, RtShadowsEffect, RtShadowsView, RtSurface, SceneRtGridOptions, RT_SHADOWS_GBUFFER_WGSL};

const W: u32 = 160;
const H: u32 = 120;
const ALBEDO: f32 = 0.8;
/// The sun's illuminance (lux) and the way its light travels.
const SUN: f32 = 2.0;
const SUN_DIR: GVec3 = GVec3::new(0.4, -1.0, 1.2);

/// A headless renderer on the fast adapter of `WGPU_BACKEND`'s backend (the discrete GPU beside an
/// integrated one, with its ray queries where it has them), named on stderr.
fn renderer() -> Option<Renderer> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).ok()?;
    let info = adapter.get_info();
    eprintln!("{} ({:?})", info.name, info.backend);
    let mut renderer = Renderer::new(RendererConfig { width: W, height: H, sample_count: 1, ..Default::default() });
    pollster::block_on(renderer.initialize_headless(&adapter));
    Some(renderer)
}

/// Clear glass (`kansei_gbuffer_out_glass`), which `RtShadowsEffect` leaves unlit.
fn glass_material() -> Material {
    let code = format!(
        r#"{GBUFFER_OUT_WGSL}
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
    return kansei_gbuffer_out_glass(normalize(in.normal), vec3<f32>(0.9), 1.5, 0.0);
}}
"#
    );
    Material::new("Glass", &code, Vec::new(), MaterialOptions { mrt_output_count: Some(4), ..Default::default() })
}

/// A surface lit by `RtShadowsEffect` alone: no colour of its own, its albedo for the effect.
fn material() -> Material {
    let code = format!(
        r#"{GBUFFER_OUT_WGSL}
{RT_SHADOWS_GBUFFER_WGSL}
struct Surface {{ albedo: vec4<f32> }};
@group(0) @binding(0) var<uniform> surface: Surface;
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
    return kansei_gbuffer_out_rt_lit(vec3<f32>(0.0), vec3<f32>(0.0), normalize(in.normal), surface.albedo.rgb, 1.0, 0.04, false);
}}
"#
    );
    let mut m = Material::new("RtLit", &code, vec![Binding::uniform(0, ShaderStages::FRAGMENT)], MaterialOptions { mrt_output_count: Some(4), ..Default::default() });
    m.set_uniform_bindable(0, "RtLit", &[ALBEDO, ALBEDO, ALBEDO, 1.0]);
    m
}

const EYE: GVec3 = GVec3::new(0.0, 2.2, 2.6);

fn camera() -> Camera {
    let mut camera = Camera::new(50.0, 0.1, 50.0, W as f32 / H as f32);
    camera.set_position(EYE.x, EYE.y, EYE.z);
    camera.look_at(&Vec3::new(0.0, 0.0, -0.5));
    camera.update_projection_matrix();
    camera
}

const BOX_CENTRE: GVec3 = GVec3::new(-0.2, 0.55, -0.6);
const BOX_HALF: f32 = 0.25;
/// The glass: 13 cm above the floor, so the contact rays from under it meet it on screen.
const GLASS_CENTRE: GVec3 = GVec3::new(0.6, 0.15, 0.8);
const GLASS_HALF: GVec3 = GVec3::new(0.35, 0.02, 0.3);

/// Where the box is hit by a ray, if it is: the slab test against the box grown by `grow`.
fn hits_box(o: GVec3, d: GVec3, grow: f32) -> Option<f32> {
    hits(BOX_CENTRE, GVec3::splat(BOX_HALF + grow), o, d)
}

/// Where a box of `half` extents about `centre` is hit by a ray, if it is.
fn hits(centre: GVec3, half: GVec3, o: GVec3, d: GVec3) -> Option<f32> {
    let lo = centre - half;
    let hi = centre + half;
    let inv = d.recip();
    let (a, b) = ((lo - o) * inv, (hi - o) * inv);
    let (near, far) = (a.min(b).max_element(), a.max(b).min_element());
    (near <= far && far > 0.0).then_some(near.max(0.0))
}

/// What the floor's pixels see of the sun, as the CPU finds it: Some(false) where the ray toward
/// it hits the box (well inside it), Some(true) where it misses it (well clear), None near the
/// shadow's edge and off the floor. `margin` (m) is how far from the edge a pixel must be.
fn expected(camera: &Camera, margin: f32) -> Vec<Option<bool>> {
    let inv = (camera.projection_matrix.to_glam() * camera.view_matrix.to_glam()).inverse();
    let to_sun = -SUN_DIR.normalize();
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let ndc = glam::Vec4::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0, 1.0, 1.0);
            let far = inv * ndc;
            let d = (far.xyz() / far.w - EYE).normalize();
            // the floor's top at y = 0, unless the box is in front of it
            let t = -EYE.y / d.y;
            let p = EYE + d * t;
            let glass = hits(GLASS_CENTRE, GLASS_HALF + 0.03, EYE, d).is_some_and(|b| b < t);
            if d.y >= 0.0 || p.x.abs() > 1.8 || p.z.abs() > 1.8 || glass || hits_box(EYE, d, 0.05).is_some_and(|b| b < t) {
                out.push(None);
                continue;
            }
            out.push(match (hits_box(p, to_sun, -margin), hits_box(p, to_sun, margin)) {
                (Some(_), _) => Some(false),
                (None, None) => Some(true),
                _ => None,
            });
        }
    }
    out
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

/// The floor pixels expected lit whose ray toward the sun passes through the glass within the
/// contact rays' reach.
fn under_glass(camera: &Camera, expect: &[Option<bool>]) -> Vec<usize> {
    let inv = (camera.projection_matrix.to_glam() * camera.view_matrix.to_glam()).inverse();
    let to_sun = -SUN_DIR.normalize();
    (0..(W * H) as usize)
        .filter(|&i| {
            if expect[i] != Some(true) {
                return false;
            }
            let (x, y) = ((i as u32 % W) as f32, (i as u32 / W) as f32);
            let ndc = glam::Vec4::new((x + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y + 0.5) / H as f32 * 2.0, 1.0, 1.0);
            let far = inv * ndc;
            let d = (far.xyz() / far.w - EYE).normalize();
            let p = EYE + d * (-EYE.y / d.y);
            hits(GLASS_CENTRE, GLASS_HALF - 0.03, p, to_sun).is_some_and(|t| t < 0.24)
        })
        .collect()
}

/// Pixels the CPU expects lit and shadowed, and of each how many `test` passes.
fn tally(expect: &[Option<bool>], image: &[[f32; 4]], lit: impl Fn([f32; 4]) -> bool, dark: impl Fn([f32; 4]) -> bool) -> (u32, u32, u32, u32) {
    let (mut lit_n, mut lit_ok, mut dark_n, mut dark_ok) = (0, 0, 0, 0);
    for (e, c) in expect.iter().zip(image) {
        match e {
            Some(true) => {
                lit_n += 1;
                lit_ok += lit(*c) as u32;
            }
            Some(false) => {
                dark_n += 1;
                dark_ok += dark(*c) as u32;
            }
            None => {}
        }
    }
    (lit_n, lit_ok, dark_n, dark_ok)
}

fn shadows_match_the_cpu(backend: RtBackend) {
    let Some(mut renderer) = renderer() else { return eprintln!("no GPU adapter: skipping") };
    renderer.enable_rt_grid(SceneRtGridOptions { grid: RtGridOptions { dims: [64, 32, 64], cell: 4.0 / 64.0, fixed_origin: Some(glam::Vec3::new(-2.0, -0.5, -2.0)), backend, ..Default::default() }, ..Default::default() });
    let mut scene = Scene::new();
    let mut floor = Renderable::new(BoxGeometry::new(4.0, 0.2, 4.0), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    floor.object.set_position(0.0, -0.1, 0.0);
    scene.add(SceneNode::Renderable(floor));
    let mut blocker = Renderable::new(BoxGeometry::new(2.0 * BOX_HALF, 2.0 * BOX_HALF, 2.0 * BOX_HALF), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    blocker.object.set_position(BOX_CENTRE.x, BOX_CENTRE.y, BOX_CENTRE.z);
    scene.add(SceneNode::Renderable(blocker));
    let mut glass = Renderable::new(BoxGeometry::new(2.0 * GLASS_HALF.x, 2.0 * GLASS_HALF.y, 2.0 * GLASS_HALF.z), glass_material()).with_rt(RtSurface::glass([0.9; 3]));
    glass.object.set_position(GLASS_CENTRE.x, GLASS_CENTRE.y, GLASS_CENTRE.z);
    scene.add(SceneNode::Renderable(glass));
    scene.add(SceneNode::Light(Light::Directional(DirectionalLight::new(Vec3::new(SUN_DIR.x, SUN_DIR.y, SUN_DIR.z), Vec3::new(1.0, 1.0, 1.0), SUN))));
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
    let handle = renderer.rt_grid().unwrap().handle();
    eprintln!("asked for {backend:?}, traced with {:?}", handle.backend());
    let mut effect = RtShadowsEffect::new(handle);
    effect.update_lights(scene.lights());
    let mut run = |renderer: &mut Renderer, effect: &mut RtShadowsEffect, frames: usize| {
        for _ in 0..frames {
            renderer.render_scene_offscreen(&mut scene, &mut camera, &gbuffer);
            let mut encoder = renderer.device().create_command_encoder(&Default::default());
            effect.render(renderer.device(), renderer.queue(), &mut encoder, &gbuffer, &gbuffer.color_view, &gbuffer.depth_view, &output_view, &camera, W, H);
            renderer.queue().submit(Some(encoder.finish()));
        }
        read_rgba16(renderer, &output)
    };

    // exact: every pixel traced, a sun of a tenth of a degree, no wavelet, no contact rays
    effect.half_resolution = false;
    effect.iterations = 0;
    effect.contact_length = 0.0;
    effect.sun_angle = 0.002;
    effect.view = RtShadowsView::Visibility;
    let expect = expected(&self::camera(), 0.03);
    let vis = run(&mut renderer, &mut effect, 4);
    let (lit_n, lit_ok, dark_n, dark_ok) = tally(&expect, &vis, |c| c[0] > 0.99, |c| c[0] < 0.01);
    eprintln!("visibility: {lit_ok} of {lit_n} lit pixels white, {dark_ok} of {dark_n} shadowed ones black");
    assert!(lit_n > 2000 && dark_n > 200, "the view frames the shadow ({lit_n} lit, {dark_n} shadowed)");
    assert_eq!((lit_ok, dark_ok), (lit_n, dark_n), "every pixel's visibility is the CPU's");

    // the lit view: the sun's Lambert light (albedo / pi x E x cos) where it reaches, none in the
    // shadow; the material's own colour is black
    effect.view = RtShadowsView::Lit;
    let lit = run(&mut renderer, &mut effect, 2);
    let lambert = ALBEDO / std::f32::consts::PI * SUN * SUN_DIR.normalize().y.abs();
    // GGX at roughness 1 adds a little
    let (lit_n, lit_ok, dark_n, dark_ok) = tally(&expect, &lit, |c| c[0] > lambert * 0.98 && c[0] < lambert * 1.25, |c| c[0] < 1e-3);
    eprintln!("lit: {lit_ok} of {lit_n} lit pixels at the sun's light ({lambert:.3}), {dark_ok} of {dark_n} shadowed ones black");
    assert_eq!((lit_ok, dark_ok), (lit_n, dark_n), "the lit view adds the sun's light where it reaches and only there");

    // the defaults (half resolution, accumulated, filtered, a softer sun, contact rays): the shadow
    // still where the CPU puts it, away from its penumbra
    let defaults = RtShadowsEffect::new(renderer.rt_grid().unwrap().handle());
    (effect.half_resolution, effect.iterations, effect.contact_length, effect.sun_angle) = (defaults.half_resolution, defaults.iterations, defaults.contact_length, defaults.sun_angle);
    effect.view = RtShadowsView::Visibility;
    effect.reset_history();
    let expect = expected(&self::camera(), 0.12);
    let vis = run(&mut renderer, &mut effect, 24);
    let (lit_n, lit_ok, dark_n, dark_ok) = tally(&expect, &vis, |c| c[0] > 0.9, |c| c[0] < 0.1);
    eprintln!("defaults: {lit_ok} of {lit_n} lit pixels white, {dark_ok} of {dark_n} shadowed ones black");
    let under = under_glass(&self::camera(), &expect);
    let under_white = under.iter().filter(|&&i| vis[i][0] > 0.9).count();
    eprintln!("under the glass: {under_white} of {} white", under.len());
    assert!(under.len() > 100 && under_white == under.len(), "the glass casts no shadow");
    assert!(lit_ok as f32 >= 0.995 * lit_n as f32 && dark_ok as f32 >= 0.995 * dark_n as f32, "the denoised shadow is the CPU's");
}

#[test]
fn shadows_through_the_grid_match_the_cpu() {
    shadows_match_the_cpu(RtBackend::Software);
}

#[test]
fn shadows_through_hardware_ray_queries_match_the_cpu() {
    shadows_match_the_cpu(RtBackend::Hardware);
}

/// The lit view after `frames` frames of a box sliding and turning over the floor, the box
/// `dynamic`, its triangles in the grid's moving layer or (`moving_layer` false) in its static
/// layer, rebuilt every frame as the grid did before it had layers; and the frames that rebuilt the
/// static layer.
fn moving_box_frames(backend: RtBackend, moving_layer: bool, frames: usize) -> Option<(Vec<[f32; 4]>, usize)> {
    let mut renderer = renderer()?;
    renderer.enable_rt_grid(SceneRtGridOptions { grid: RtGridOptions { dims: [64, 32, 64], cell: 4.0 / 64.0, fixed_origin: Some(glam::Vec3::new(-2.0, -0.5, -2.0)), backend, ..Default::default() }, ..Default::default() });
    renderer.rt_grid_mut().unwrap().set_moving_layer(moving_layer);
    let mut scene = Scene::new();
    let mut floor = Renderable::new(BoxGeometry::new(4.0, 0.2, 4.0), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    floor.object.set_position(0.0, -0.1, 0.0);
    scene.add(SceneNode::Renderable(floor));
    let mut still = Renderable::new(BoxGeometry::new(2.0 * BOX_HALF, 2.0 * BOX_HALF, 2.0 * BOX_HALF), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    still.object.set_position(BOX_CENTRE.x, BOX_CENTRE.y, BOX_CENTRE.z);
    scene.add(SceneNode::Renderable(still));
    let mut glass = Renderable::new(BoxGeometry::new(2.0 * GLASS_HALF.x, 2.0 * GLASS_HALF.y, 2.0 * GLASS_HALF.z), glass_material()).with_rt(RtSurface::glass([0.9; 3]));
    glass.object.set_position(GLASS_CENTRE.x, GLASS_CENTRE.y, GLASS_CENTRE.z);
    scene.add(SceneNode::Renderable(glass));
    let mut mover = Renderable::new(BoxGeometry::new(0.3, 0.3, 0.3), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    mover.dynamic = true;
    let mover = scene.add(SceneNode::Renderable(mover));
    scene.add(SceneNode::Light(Light::Directional(DirectionalLight::new(Vec3::new(SUN_DIR.x, SUN_DIR.y, SUN_DIR.z), Vec3::new(1.0, 1.0, 1.0), SUN))));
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
    // the defaults: half resolution, accumulated, filtered, a soft sun, contact rays
    let mut effect = RtShadowsEffect::new(renderer.rt_grid().unwrap().handle());
    effect.view = RtShadowsView::Lit;
    effect.update_lights(scene.lights());
    let mut rebuilt = 0;
    for f in 0..frames {
        let t = f as f32 / 30.0;
        let r = scene.get_renderable_mut(mover).unwrap();
        r.object.set_position(0.5 + 0.6 * (t * 1.7).sin(), 0.35 + 0.1 * (t * 2.3).sin(), 0.3 * (t * 1.1).cos());
        r.object.rotation.y = t * 0.9;
        renderer.render_scene_offscreen(&mut scene, &mut camera, &gbuffer);
        rebuilt += renderer.rt_grid().unwrap().stats().rebuilt as usize;
        let mut encoder = renderer.device().create_command_encoder(&Default::default());
        effect.render(renderer.device(), renderer.queue(), &mut encoder, &gbuffer, &gbuffer.color_view, &gbuffer.depth_view, &output_view, &camera, W, H);
        renderer.queue().submit(Some(encoder.finish()));
    }
    Some((read_rgba16(&renderer, &output), rebuilt))
}

fn a_moving_box_casts_the_same_shadow_from_the_moving_layer(backend: RtBackend) {
    const FRAMES: usize = 40;
    let Some((layered, static_rebuilds)) = moving_box_frames(backend, true, FRAMES) else { return eprintln!("no GPU adapter: skipping") };
    let (one, every) = moving_box_frames(backend, false, FRAMES).unwrap();
    assert_eq!(every, FRAMES, "without the moving layer the box rebuilds the grid every frame");
    assert!(static_rebuilds <= 2, "with it the static layer stands ({static_rebuilds} rebuilds)");
    let differ = layered.iter().zip(&one).filter(|(a, b)| a != b).count();
    let worst = layered.iter().zip(&one).map(|(a, b)| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max)).fold(0.0, f32::max);
    let shadowed = one.iter().filter(|c| c[0] < 1e-3).count();
    eprintln!("{backend:?}: {differ} of {} pixels differ (most by {worst}), {shadowed} in shadow", layered.len());
    assert!(shadowed > 500, "the boxes cast shadows ({shadowed} pixels)");
    assert_eq!(differ, 0, "the same image, pixel for pixel");
}

#[test]
fn a_moving_box_casts_the_same_shadow_from_the_grid_moving_layer() {
    a_moving_box_casts_the_same_shadow_from_the_moving_layer(RtBackend::Software);
}

#[test]
fn a_moving_box_casts_the_same_shadow_through_hardware_ray_queries() {
    a_moving_box_casts_the_same_shadow_from_the_moving_layer(RtBackend::Hardware);
}

/// The visibility of a wide sun over a floor under a box that comes to its place in the last of
/// `frames` frames (`moves`) or stands there all along, with what `set` does to the effect; or
/// (`all`) its mean over the frames.
fn wide_sun(moves: bool, frames: usize, all: bool, set: impl Fn(&mut RtShadowsEffect)) -> Option<Vec<f32>> {
    under_a_box(GVec3::new(0.3, 0.5, 0.3), if moves { 0.01 } else { 0.0 }, frames, all, set)
}

/// `wide_sun` under a box of `size` that comes `step` metres a frame (0: it stands there).
fn under_a_box(size: GVec3, step: f32, frames: usize, all: bool, set: impl Fn(&mut RtShadowsEffect)) -> Option<Vec<f32>> {
    under_a_box_at(size, step != 0.0, |left| 0.3 - step * left as f32, frames, all, [0.0; 2], set)
}

/// `under_a_box`, the box at `x(frames left)`, the view drawn `jitter` pixels aside.
fn under_a_box_at(size: GVec3, moves: bool, x: impl Fn(usize) -> f32, frames: usize, all: bool, jitter: [f32; 2], set: impl Fn(&mut RtShadowsEffect)) -> Option<Vec<f32>> {
    let mut renderer = renderer()?;
    renderer.enable_rt_grid(SceneRtGridOptions { grid: RtGridOptions { dims: [64, 32, 64], cell: 4.0 / 64.0, fixed_origin: Some(glam::Vec3::new(-2.0, -0.5, -2.0)), ..Default::default() }, ..Default::default() });
    let mut scene = Scene::new();
    let mut floor = Renderable::new(BoxGeometry::new(4.0, 0.2, 4.0), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    floor.object.set_position(0.0, -0.1, 0.0);
    scene.add(SceneNode::Renderable(floor));
    let mut mover = Renderable::new(BoxGeometry::new(size.x, size.y, size.z), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    mover.dynamic = moves;
    let mover = scene.add(SceneNode::Renderable(mover));
    scene.add(SceneNode::Light(Light::Directional(DirectionalLight::new(Vec3::new(SUN_DIR.x, SUN_DIR.y, SUN_DIR.z), Vec3::new(1.0, 1.0, 1.0), SUN))));
    let gbuffer = GBuffer::new(renderer.device(), W, H, 1);
    let mut camera = camera();
    camera.jitter = [jitter[0] * 2.0 / W as f32, jitter[1] * 2.0 / H as f32];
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
    let mut effect = RtShadowsEffect::new(renderer.rt_grid().unwrap().handle());
    effect.view = RtShadowsView::Visibility;
    effect.sun_angle = 0.06;
    effect.contact_length = 0.0;
    set(&mut effect);
    effect.update_lights(scene.lights());
    let mut sum = vec![0.0; (W * H) as usize];
    for f in 0..frames {
        let r = scene.get_renderable_mut(mover).unwrap();
        r.object.set_position(x(frames - 1 - f), 0.7, -0.5);
        renderer.render_scene_offscreen(&mut scene, &mut camera, &gbuffer);
        let mut encoder = renderer.device().create_command_encoder(&Default::default());
        effect.render(renderer.device(), renderer.queue(), &mut encoder, &gbuffer, &gbuffer.color_view, &gbuffer.depth_view, &output_view, &camera, W, H);
        renderer.queue().submit(Some(encoder.finish()));
        if all {
            sum.iter_mut().zip(read_rgba16(&renderer, &output)).for_each(|(s, c)| *s += c[0] / frames as f32);
        }
    }
    Some(if all { sum } else { read_rgba16(&renderer, &output).iter().map(|c| c[0]).collect() })
}

#[test]
fn more_rays_where_shadows_change_leave_less_grain_and_no_lean() {
    // the plain rays' own mean: no history, no filter, one ray
    let Some(settled) = wide_sun(false, 400, true, |e| (e.temporal_alpha, e.iterations) = (1.0, 0)) else { return eprintln!("no GPU adapter: skipping") };
    let inside = |i: usize| i >= W as usize && i + (W as usize) < settled.len() && !(i % W as usize).is_multiple_of(W as usize - 1);
    let penumbra: Vec<usize> = (0..settled.len()).filter(|&i| settled[i] > 0.05 && settled[i] < 0.95 && inside(i)).collect();
    assert!(penumbra.len() > 300, "a wide penumbra ({} pixels)", penumbra.len());
    let mean = |f: &dyn Fn(usize) -> f32| penumbra.iter().map(|&i| f(i)).sum::<f32>() / penumbra.len() as f32;
    let w = W as usize;
    let measure = |image: &[f32]| {
        let d = |i: usize| image[i] - settled[i];
        // what is left beside its neighbours' mean, and all of it: the lag and the lean too
        let grain = mean(&|i| (d(i) - 0.25 * (d(i - 1) + d(i + 1) + d(i - w) + d(i + w))).powi(2)).sqrt();
        (grain, mean(&|i| d(i) * d(i)).sqrt(), mean(&d))
    };
    let runs = [("moving", true, 30, (1.0, 0.7)), ("at rest", false, 60, (0.5, 0.5))].map(|(what, moves, frames, most)| {
        let one = measure(&wide_sun(moves, frames, false, |_| {}).unwrap());
        let four = measure(&wide_sun(moves, frames, false, |e| (e.moving_rays, e.iterations) = (4, 3)).unwrap());
        eprintln!("{what}: grain, distance and lean from the settled penumbra {one:.4?} with one ray, {four:.4?} with four where it changes");
        (what, most, one, four)
    });
    for (what, most, one, four) in runs {
        assert!(four.0 < most.0 * one.0, "{what}: less grain");
        assert!(four.1 < most.1 * one.1, "{what}: closer to it");
        assert!(four.2.abs() < one.2.abs().max(0.01), "{what}: no lean");
    }
}

/// A shadow a few texels across that moves a texel and more a frame, under a narrow sun, is as dark as
/// the same one standing: the history of the light that was there leaves none of it inside.
#[test]
fn a_small_moving_shadow_is_as_dark_as_a_standing_one() {
    let size = GVec3::new(0.22, 0.05, 0.5);
    let narrow = |e: &mut RtShadowsEffect| (e.sun_angle, e.half_resolution, e.moving_rays, e.iterations) = (0.00465, false, 2, 3);
    let Some(standing) = under_a_box(size, 0.0, 60, false, narrow) else { return eprintln!("no GPU adapter: skipping") };
    let moving = under_a_box(size, 0.03, 30, false, narrow).unwrap();
    // the floor without its shadow, to know it from the background and the box
    let bare = under_a_box(GVec3::splat(1e-3), 0.0, 4, false, narrow).unwrap();
    // the shadow's pixels two and more from its edge, and the light's
    let (w, h) = (W as usize, H as usize);
    let whole = |dark: bool| -> Vec<usize> {
        let is = |i: usize| bare[i] > 0.98 && if dark { standing[i] < 0.02 } else { standing[i] > 0.98 };
        (0..standing.len()).filter(|&i| (2..w - 2).contains(&(i % w)) && (2..h - 2).contains(&(i / w)) && (0..25).all(|k| is(i + (k / 5) * w + k % 5 - 2 * w - 2))).collect()
    };
    let mean = |at: &[usize]| at.iter().map(|&i| moving[i]).sum::<f32>() / at.len() as f32;
    let (dark, light) = (whole(true), whole(false));
    let (d, l) = (mean(&dark), mean(&light));
    eprintln!("moving: {d:.3} of the light inside the shadow ({} pixels), {l:.3} outside", dark.len());
    assert!((40..2000).contains(&dark.len()), "a small shadow ({} pixels inside)", dark.len());
    assert!(d < 0.03, "it stays dark while it moves ({d})");
    assert!(l > 0.99, "and the floor beside it light ({l})");
}

/// Where the light has settled the rays are left out most frames (`settled_frames`): the picture of a
/// still scene and of a moving shadow stays, and a shadow that appears where nothing announced it is
/// whole when the last block's turn has come.
#[test]
fn settled_light_keeps_its_picture_without_its_rays() {
    let with = |settled: u32| move |e: &mut RtShadowsEffect| (e.half_resolution, e.iterations, e.moving_rays, e.settled_frames) = (false, 3, 4, settled);
    let size = GVec3::new(0.3, 0.5, 0.3);
    let Some(still) = under_a_box(size, 0.0, 60, false, with(1)) else { return eprintln!("no GPU adapter: skipping") };
    let off = |a: &[f32], b: &[f32]| (a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / a.len() as f32, a.iter().zip(b).filter(|(a, b)| (**a - **b).abs() > 0.15).count());
    let (mean, far) = off(&still, &under_a_box(size, 0.0, 60, false, with(4)).unwrap());
    eprintln!("still: {mean:.5} off on average, {far} pixels by more than 0.15");
    assert!(mean < 0.002 && far < 20, "a still shadow is the same ({mean}, {far})");
    let (mean, far) = off(&under_a_box(size, 0.02, 40, false, with(1)).unwrap(), &under_a_box(size, 0.02, 40, false, with(4)).unwrap());
    eprintln!("moving: {mean:.5} off on average, {far} pixels by more than 0.15");
    assert!(mean < 0.004 && far < 60, "and a moving one ({mean}, {far})");

    // a box that jumps, `since` frames after: how much of its new shadow is there
    let dark: Vec<usize> = (0..still.len()).filter(|&i| still[i] < 0.02).collect();
    let bare = under_a_box(GVec3::splat(1e-3), 0.0, 4, false, with(1)).unwrap();
    let dark: Vec<usize> = dark.into_iter().filter(|&i| bare[i] > 0.98).collect();
    let there = |settled: u32, since: usize| {
        let v = under_a_box_at(size, true, |left| if left < since { 0.3 } else { -1.2 }, 40, false, [0.0; 2], with(settled)).unwrap();
        dark.iter().filter(|&&i| v[i] < 0.5).count() as f32 / dark.len() as f32
    };
    let (every, first, last) = (there(1, 1), there(4, 1), there(4, 5));
    eprintln!("a shadow that jumps ({} pixels): {every:.2} of it at once with every ray, {first:.2} with a quarter, {last:.2} four frames later", dark.len());
    assert!(dark.len() > 100 && every > 0.95, "every ray shows it at once ({every})");
    assert!(first < 0.8, "with a quarter some blocks had no rays that frame ({first})");
    assert!(last > 0.98, "and it is whole once each had its turn ({last})");
}

/// A floor is as light in a frame drawn half a pixel aside (`TemporalAAEffect`'s jitter) as in one that
/// isn't: its rays start off the floor itself, not off where its pixels would be without the jitter, which
/// is under it by more than a ray's start is over it.
#[test]
fn a_floor_doesnt_shadow_itself_whatever_the_jitter() {
    for half in [false, true] {
        let set = |e: &mut RtShadowsEffect| (e.sun_angle, e.half_resolution, e.iterations) = (0.00465, half, 0);
        let bare = |jitter: [f32; 2]| under_a_box_at(GVec3::splat(1e-3), false, |_| 0.3, 1, false, jitter, set);
        let Some(steady) = bare([0.0; 2]) else { return eprintln!("no GPU adapter: skipping") };
        // (two pixels and more inside the floor: its edge is another one's pixel when the view moves)
        let (w, h) = (W as usize, H as usize);
        let floor: Vec<usize> = (0..steady.len()).filter(|&i| (2..w - 2).contains(&(i % w)) && (2..h - 2).contains(&(i / w)) && (0..25).all(|k| steady[i + (k / 5) * w + k % 5 - 2 * w - 2] > 0.98)).collect();
        assert!(floor.len() > 5000, "the view shows the floor ({} pixels)", floor.len());
        for jitter in [[0.45, 0.45], [-0.45, 0.45], [0.45, -0.45], [-0.45, -0.45]] {
            let v = bare(jitter).unwrap();
            let dark = floor.iter().filter(|&&i| v[i] < 0.98).count();
            eprintln!("half resolution {half}, {jitter:?} pixels aside: {dark} of {} pixels of the floor shadowed", floor.len());
            assert_eq!(dark, 0, "{jitter:?} pixels aside");
        }
    }
}
