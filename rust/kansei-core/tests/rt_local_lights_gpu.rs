//! Many small lights with ray-traced shadows (`RtLocalLightsEffect`) on a real GPU: a floor lit by
//! a grid of coloured lamps under boxes that hide some of them. The floor's light is what the CPU
//! sums, lamp by lamp, each with its own ray to the boxes, away from the penumbrae; with every lamp
//! seen the image is exact and holds still from frame to frame; dark lamps cost nothing and light
//! nothing; a ball of clear glass gathers a lamp's light under it; and the diffuse GI leaves out
//! what a surface made `RtSurface::with_lamp` emits, and takes the bounce of what the lamps light
//! (`RtLamps`). Through the grid's cells
//! and, where the adapter has them, hardware ray queries. Skipped (passes) when no adapter is
//! available.

use glam::{Vec3 as GVec3, Vec4Swizzles};
use kansei_core::buffers::{BufferType, ComputeBuffer, InstanceAttribute, VertexFormat};
use kansei_core::cameras::Camera;
use kansei_core::geometries::{BoxGeometry, InstancedGeometry};
use kansei_core::gi::SceneVoxelGiOptions;
use kansei_core::materials::{Binding, Material, MaterialOptions, ShaderStages, GBUFFER_OUT_WGSL};
use kansei_core::math::Vec3;
use kansei_core::objects::{Renderable, Scene, SceneNode};
use kansei_core::postprocessing::PostProcessingEffect;
use kansei_core::renderers::{GBuffer, Renderer, RendererConfig};
use kansei_core::rt::{
    pack_emission, RtBackend, RtDiffuseGiEffect, RtDiffuseGiOptions, RtGiDenoise, RtGiView, RtGlassSphere, RtGridOptions, RtLamps, RtLocalLight, RtLocalLightsEffect, RtPlacement, RtSurface, SceneRtGridOptions, RT_SHADOWS_GBUFFER_WGSL,
};

const W: u32 = 192;
const H: u32 = 144;
const ALBEDO: f32 = 0.8;
const EYE: GVec3 = GVec3::new(0.0, 2.6, 2.0);
/// The boxes on the floor (centre, half).
const BOXES: [(GVec3, GVec3); 3] = [
    (GVec3::new(-0.5, 0.2, -0.2), GVec3::new(0.12, 0.2, 0.12)),
    (GVec3::new(0.45, 0.15, 0.1), GVec3::new(0.2, 0.15, 0.08)),
    (GVec3::new(0.1, 0.1, -0.7), GVec3::new(0.1, 0.1, 0.1)),
];

fn material() -> Material {
    let code = format!(
        r#"{GBUFFER_OUT_WGSL}
{RT_SHADOWS_GBUFFER_WGSL}
@group(0) @binding(0) var<uniform> albedo: vec4<f32>;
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
    // (a specular factor of 0: Lambert alone, which the CPU sums)
    return kansei_gbuffer_with_specular(kansei_gbuffer_out_rt_lit(vec3<f32>(0.0), vec3<f32>(0.0), normalize(in.normal), albedo.rgb, 1.0, 0.04, false), 0.0);
}}
"#
    );
    let mut m = Material::new("RtLit", &code, vec![Binding::uniform(0, ShaderStages::FRAGMENT)], MaterialOptions { mrt_output_count: Some(4), ..Default::default() });
    m.set_uniform_bindable(0, "RtLit", &[ALBEDO, ALBEDO, ALBEDO, 1.0]);
    m
}

/// 48 lamps in 8 columns and 6 rows over the floor, of six colours, their heights and strengths
/// uneven.
fn lamps() -> Vec<RtLocalLight> {
    (0..48)
        .map(|k| {
            let (x, z) = ((k % 8) as f32, (k / 8) as f32);
            let hue = [[1.0, 0.6, 0.3], [0.3, 0.6, 1.0], [1.0, 0.2, 0.2], [0.3, 1.0, 0.4], [1.0, 1.0, 1.0], [0.8, 0.3, 1.0]][k % 6];
            let cd = 0.03 + 0.02 * ((k * 7 % 5) as f32);
            RtLocalLight::bulb(GVec3::new(-1.05 + 0.3 * x, 0.25 + 0.05 * ((k * 3 % 7) as f32), -1.0 + 0.3 * z), hue.map(|c| c * cd), 0.004).with_range(1.2)
        })
        .collect()
}

fn hits(centre: GVec3, half: GVec3, o: GVec3, d: GVec3) -> Option<f32> {
    let inv = d.recip();
    let (a, b) = ((centre - half - o) * inv, (centre + half - o) * inv);
    let (near, far) = (a.min(b).max_element(), a.max(b).min_element());
    (near <= far && far > 0.0).then_some(near.max(0.0))
}

/// The floor's light at `p` from `lamps`, each hidden by a box grown by `grow` or not.
fn light(lamps: &[RtLocalLight], p: GVec3, grow: f32) -> GVec3 {
    let mut sum = GVec3::ZERO;
    for l in lamps {
        let d = l.position - p;
        let dist = d.length();
        if dist >= l.range || BOXES.iter().any(|(c, h)| hits(*c, *h + GVec3::splat(grow), p, d / dist).is_some_and(|t| t < dist)) {
            continue;
        }
        let window = 1.0 - (dist / l.range).powi(4);
        sum += GVec3::from(l.color) * (window * window / (dist * dist) * (d.y / dist));
    }
    sum * ALBEDO / std::f32::consts::PI
}

/// What each floor pixel should be: None off the floor, near a box, or where a lamp's penumbra
/// may be (the boxes grown or shrunk change its light).
fn expected(camera: &Camera, lamps: &[RtLocalLight]) -> Vec<Option<GVec3>> {
    let inv = (camera.projection_matrix.to_glam() * camera.view_matrix.to_glam()).inverse();
    let mut out = Vec::new();
    for y in 0..H {
        for x in 0..W {
            let ndc = glam::Vec4::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0, 1.0, 1.0);
            let far = inv * ndc;
            let d = (far.xyz() / far.w - EYE).normalize();
            let t = -EYE.y / d.y;
            let p = EYE + d * t;
            if d.y >= 0.0 || p.x.abs() > 1.2 || p.z.abs() > 1.2 || BOXES.iter().any(|(c, h)| hits(*c, *h + 0.06, EYE, d).is_some_and(|b| b < t)) {
                out.push(None);
                continue;
            }
            let (wide, thin) = (light(lamps, p, 0.03), light(lamps, p, -0.03));
            out.push((wide - thin).abs().max_element().le(&(0.02 * thin.max_element())).then_some(thin));
        }
    }
    out
}

fn f16_value(h: u16) -> f32 {
    let (exponent, mantissa) = (((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    if exponent == 0 { sign * mantissa * 2f32.powi(-24) } else { sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15) }
}

struct Rig {
    renderer: Renderer,
    scene: Scene,
    camera: Camera,
    gbuffer: GBuffer,
    output: wgpu::Texture,
}

impl Rig {
    /// The floor, with the boxes or without, on the fast adapter.
    fn new(backend: RtBackend, boxes: bool) -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() })).ok()?;
        let mut renderer = Renderer::new(RendererConfig { width: W, height: H, sample_count: 1, ..Default::default() });
        pollster::block_on(renderer.initialize_headless(&adapter));
        renderer.enable_rt_grid(SceneRtGridOptions { grid: RtGridOptions { dims: [64, 32, 64], cell: 3.0 / 64.0, fixed_origin: Some(GVec3::new(-1.5, -0.3, -1.5)), backend, ..Default::default() }, ..Default::default() });
        let mut scene = Scene::new();
        let mut add = |centre: GVec3, size: GVec3| {
            let mut r = Renderable::new(BoxGeometry::new(size.x, size.y, size.z), material()).with_rt(RtSurface::new([ALBEDO; 3]));
            r.object.set_position(centre.x, centre.y, centre.z);
            scene.add(SceneNode::Renderable(r));
        };
        add(GVec3::new(0.0, -0.1, 0.0), GVec3::new(2.8, 0.2, 2.8));
        if boxes {
            BOXES.iter().for_each(|(c, h)| add(*c, *h * 2.0));
        }
        let mut camera = Camera::new(50.0, 0.1, 50.0, W as f32 / H as f32);
        camera.set_position(EYE.x, EYE.y, EYE.z);
        camera.look_at(&Vec3::new(0.0, 0.0, -0.1));
        camera.update_projection_matrix();
        let gbuffer = GBuffer::new(renderer.device(), W, H, 1);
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
        Some(Self { renderer, scene, camera, gbuffer, output })
    }

    fn effect(&self) -> RtLocalLightsEffect {
        RtLocalLightsEffect::new(self.renderer.rt_grid().unwrap().handle())
    }

    fn run(&mut self, effect: &mut impl PostProcessingEffect, frames: usize) -> Vec<GVec3> {
        let view = self.output.create_view(&Default::default());
        for _ in 0..frames {
            self.renderer.render_scene_offscreen(&mut self.scene, &mut self.camera, &self.gbuffer);
            let mut encoder = self.renderer.device().create_command_encoder(&Default::default());
            effect.render(self.renderer.device(), self.renderer.queue(), &mut encoder, &self.gbuffer, &self.gbuffer.color_view, &self.gbuffer.depth_view, &view, &self.camera, W, H);
            self.renderer.queue().submit(Some(encoder.finish()));
        }
        let device = self.renderer.device();
        let row = (W * 8).next_multiple_of(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * H) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.output.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(H) } },
            self.output.size(),
        );
        self.renderer.queue().submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let bytes = buffer.slice(..).get_mapped_range().unwrap();
        (0..H as usize)
            .flat_map(|y| (0..W as usize).map(move |x| y * row as usize + x * 8))
            .map(|o| GVec3::from_array(std::array::from_fn(|c| f16_value(u16::from_le_bytes([bytes[o + 2 * c], bytes[o + 2 * c + 1]])))))
            .collect()
    }
}

/// The mean and the 99th percentile of the relative error over the pixels `expected` holds.
fn error(expect: &[Option<GVec3>], image: &[GVec3]) -> (usize, f32, f32) {
    let mut e: Vec<f32> = expect.iter().zip(image).filter_map(|(e, c)| e.map(|e| (*c - e).abs().max_element() / e.max_element().max(1e-3))).collect();
    e.sort_by(f32::total_cmp);
    (e.len(), e.iter().sum::<f32>() / e.len() as f32, e[e.len() * 99 / 100])
}

fn the_cpus_light(backend: RtBackend) {
    let Some(mut rig) = Rig::new(backend, true) else { return eprintln!("no GPU adapter: skipping") };
    let lamps = lamps();
    let mut effect = rig.effect();
    effect.set_lights(&lamps);
    let expect = expected(&rig.camera, &lamps);
    let image = rig.run(&mut effect, 48);
    let (n, mean, p99) = error(&expect, &image);
    eprintln!("48 lamps, 3 boxes: {n} pixels, error {:.2} % mean, {:.2} % at the 99th percentile", mean * 100.0, p99 * 100.0);
    assert!(n > 3000, "enough of the floor is clear of the penumbrae: {n}");
    assert!(mean < 0.02 && p99 < 0.09, "the denoised light is the CPU's: {mean} {p99}");
}

#[test]
fn many_lamps_through_the_grid_give_the_cpus_light() {
    the_cpus_light(RtBackend::Software);
}

#[test]
fn many_lamps_through_hardware_ray_queries_give_the_cpus_light() {
    the_cpus_light(RtBackend::Hardware);
}

#[test]
fn lamps_all_seen_are_exact_and_still() {
    let Some(mut rig) = Rig::new(RtBackend::Auto, false) else { return eprintln!("no GPU adapter: skipping") };
    let lamps = lamps();
    let mut effect = rig.effect();
    // (dark ones beside them change nothing)
    let dark = lamps.iter().map(|l| RtLocalLight { color: [0.0; 3], ..*l });
    let all: Vec<_> = lamps.iter().copied().chain(dark).collect();
    effect.set_lights(&all);
    assert_eq!(effect.light_count(), lamps.len());
    let first = rig.run(&mut effect, 1);
    // (no boxes: the CPU's light with them far away)
    let inv = (rig.camera.projection_matrix.to_glam() * rig.camera.view_matrix.to_glam()).inverse();
    let mut worst = 0.0f32;
    for y in (8..H - 8).step_by(4) {
        for x in (8..W - 8).step_by(4) {
            let ndc = glam::Vec4::new((x as f32 + 0.5) / W as f32 * 2.0 - 1.0, 1.0 - (y as f32 + 0.5) / H as f32 * 2.0, 1.0, 1.0);
            let far = inv * ndc;
            let d = (far.xyz() / far.w - EYE).normalize();
            let p = EYE + d * (-EYE.y / d.y);
            if p.x.abs() > 1.2 || p.z.abs() > 1.2 {
                continue;
            }
            let mut sum = GVec3::ZERO;
            for l in &lamps {
                let to = l.position - p;
                let dist = to.length();
                if dist < l.range {
                    sum += GVec3::from(l.color) * ((1.0 - (dist / l.range).powi(4)).powi(2) / (dist * dist) * (to.y / dist));
                }
            }
            sum *= ALBEDO / std::f32::consts::PI;
            worst = worst.max((first[(y * W + x) as usize] - sum).abs().max_element() / sum.max_element());
        }
    }
    eprintln!("every lamp seen: {:.3} % off at worst after one frame", worst * 100.0);
    assert!(worst < 0.01, "one frame is exact: {worst}");
    let later = rig.run(&mut effect, 7);
    let change = first.iter().zip(&later).map(|(a, b)| (*a - *b).abs().max_element()).fold(0.0, f32::max);
    assert!(change < 2e-3, "and holds still: {change}");
}

#[test]
fn a_glass_ball_gathers_a_lamps_light_under_it() {
    let Some(mut rig) = Rig::new(RtBackend::Auto, false) else { return eprintln!("no GPU adapter: skipping") };
    let (r, at) = (0.1, GVec3::new(0.0, 0.0, 0.0));
    let lamp = RtLocalLight::bulb(GVec3::new(0.0, 1.5, 0.0), [1.0; 3], 0.01);
    let mut effect = rig.effect();
    effect.set_lights([&lamp]);
    let open = rig.run(&mut effect, 1);
    // resting so that its focus, 1.46 radii under its centre, is about on the floor
    effect.set_glass_spheres(1.52, &[RtGlassSphere { centre: at + GVec3::Y * 1.45 * r, radius: r, tint: [1.0; 3] }]);
    let ball = rig.run(&mut effect, 1);
    let view = rig.camera.projection_matrix.to_glam() * rig.camera.view_matrix.to_glam();
    let ratio = |x: f32| {
        let c = view * GVec3::new(x, 0.0, 0.0).extend(1.0);
        let px = ((c.x / c.w * 0.5 + 0.5) * W as f32) as usize;
        let py = ((0.5 - c.y / c.w * 0.5) * H as f32) as usize;
        ball[py * W as usize + px].x / open[py * W as usize + px].x
    };
    let (focus, ring, past) = (ratio(0.0), ratio(0.07), ratio(0.3));
    eprintln!("under a glass ball: {focus:.2} of the open light in its focus, {ring:.2} in the ring, {past:.3} past it");
    assert!(focus > 3.0 && ring < 0.7 && (past - 1.0).abs() < 0.01, "{focus} {ring} {past}");
}

/// A glowing box over the floor lights it through the diffuse GI's rays, and no longer once it is a
/// lamp.
#[test]
fn the_gi_leaves_out_what_a_lamp_emits() {
    let light = |lamp: bool| -> Option<f32> {
        let mut rig = Rig::new(RtBackend::Auto, false)?;
        rig.renderer.enable_voxel_gi(SceneVoxelGiOptions::default());
        // one instance, its record its radiance
        let device = rig.renderer.device();
        let records = wgpu::util::DeviceExt::create_buffer_init(device, &wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&[pack_emission([40.0; 3])]),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
        });
        let records = ComputeBuffer::from_external("Glow", records, BufferType::Storage).with_vertex_layout(4, vec![InstanceAttribute { shader_location: 3, offset: 0, format: VertexFormat::Uint32 }]);
        let surface = RtSurface::new([0.5; 3]).with_record_surface(None, Some(0));
        let mut glow = Renderable::new(InstancedGeometry::new(BoxGeometry::new(0.3, 0.3, 0.3), 1, vec![records]), material()).with_rt(if lamp { surface.with_lamp() } else { surface });
        glow.rt_placement = Some(RtPlacement::Wgsl("fn kansei_rt_place(record: u32, p: vec3f) -> vec3f { return p; }".into()));
        glow.object.set_position(0.0, 0.5, 0.0);
        rig.scene.add(SceneNode::Renderable(glow));
        let gi = rig.renderer.voxel_gi().unwrap().volume();
        let mut effect = RtDiffuseGiEffect::with_volume(gi, rig.renderer.rt_grid().unwrap().handle(), RtDiffuseGiOptions { max_distance: 3.0, ambient: 0.0, ..Default::default() });
        effect.view = RtGiView::Signal;
        let image = rig.run(&mut effect, 32);
        Some(image.iter().map(|c| c.x).sum::<f32>() / image.len() as f32)
    };
    let (Some(glows), Some(lamp)) = (light(false), light(true)) else { return eprintln!("no GPU adapter: skipping") };
    eprintln!("the GI from a glowing box: {glows:.3}, from a lamp: {lamp:.4}");
    assert!(glows > 0.1 && lamp < 0.02 * glows, "{glows} {lamp}");
}

/// A wall a lamp lights sends its light on to the floor before it, through the diffuse GI's rays, as
/// much as the CPU sums over the wall (the rays' own mean, before the denoiser).
#[test]
fn the_gi_takes_the_bounce_of_what_a_lamp_lights() {
    let Some(mut rig) = Rig::new(RtBackend::Auto, false) else { return eprintln!("no GPU adapter: skipping") };
    rig.renderer.enable_voxel_gi(SceneVoxelGiOptions::default());
    // its face at z = -0.9
    let mut wall = Renderable::new(BoxGeometry::new(2.0, 0.8, 0.2), material()).with_rt(RtSurface::new([ALBEDO; 3]));
    wall.object.set_position(0.0, 0.4, -1.0);
    rig.scene.add(SceneNode::Renderable(wall));
    let lamp = RtLocalLight::bulb(GVec3::new(0.0, 0.5, -0.4), [3.0; 3], 0.005);
    let mut lamps = RtLamps::new(rig.renderer.device());
    lamps.update(rig.renderer.queue(), &[lamp], GVec3::new(-1.5, -0.3, -1.5), GVec3::new(1.5, 1.2, 1.5));
    let mut signal = |lit: bool| {
        let gi = rig.renderer.voxel_gi().unwrap().volume();
        let options = RtDiffuseGiOptions { max_distance: 3.0, ambient: 0.0, denoise: RtGiDenoise::Off, ..Default::default() };
        let mut effect = RtDiffuseGiEffect::with_volume(gi, rig.renderer.rt_grid().unwrap().handle(), options);
        effect.view = RtGiView::Signal;
        effect.set_lamps(lit.then_some(lamps.buffer()));
        let mut mean = vec![GVec3::ZERO; (W * H) as usize];
        for _ in 0..200 {
            mean.iter_mut().zip(rig.run(&mut effect, 1)).for_each(|(m, c)| *m += c / 200.0);
        }
        mean
    };
    let (dark, lit) = (signal(false), signal(true));
    let view = rig.camera.projection_matrix.to_glam() * rig.camera.view_matrix.to_glam();
    // the irradiance over pi at a point of the floor, summed over the wall's patches
    let bounce = |p: GVec3| {
        let (nx, ny) = (100, 40);
        let mut sum = 0.0;
        for k in 0..nx * ny {
            let q = GVec3::new(-1.0 + ((k % nx) as f32 + 0.5) * 2.0 / nx as f32, ((k / nx) as f32 + 0.5) * 0.8 / ny as f32, -0.9);
            let to = lamp.position - q;
            let window = 1.0 - (to.length() / lamp.range).powi(4);
            let radiance = ALBEDO / std::f32::consts::PI * lamp.color[0] * window * window * to.z / to.length().powi(3);
            let d = q - p;
            sum += radiance * (d.y / d.length()) * (-d.z / d.length()) / d.length_squared();
        }
        sum * (2.0 / nx as f32) * (0.8 / ny as f32) / std::f32::consts::PI
    };
    let (mut sum, mut expect, mut none) = (0.0, 0.0, 0.0);
    for k in 0..81 {
        let p = GVec3::new(-0.4 + 0.1 * (k % 9) as f32, 0.0, -0.6 + 0.1 * (k / 9) as f32);
        let c = view * p.extend(1.0);
        let i = ((0.5 - c.y / c.w * 0.5) * H as f32) as usize * W as usize + ((c.x / c.w * 0.5 + 0.5) * W as f32) as usize;
        sum += lit[i].x;
        none += dark[i].x;
        expect += bounce(p);
    }
    eprintln!("the wall's bounce on the floor: {:.4}, summed {:.4}; without the lamps {:.5}", sum / 81.0, expect / 81.0, none / 81.0);
    assert!((sum / expect - 1.0).abs() < 0.04, "as much as the wall sends");
    assert!(none < 0.01 * sum, "none without the lamps");
}
