//! What reaches the screen: one full-screen pass, upscaling from the network's resolution.
//!
//! - **neural**: the network's radiance, exposed, the fitted ACES curve, sRGB
//!   (`training/nf/display.py` is the same, for the metrics);
//! - **unlit**: what Kansei rendered for the network: the opaque layer's albedo (sky dark) with
//!   the water's surface normals over it, no light at all;
//! - **reference**: a still frame's Cycles render (already display-encoded).

use bytemuck::{Pod, Zeroable};

/// The display exposure (`training/nf/display.py`'s `EXPOSURE`).
pub const EXPOSURE: f32 = 0.8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Neural,
    Unlit,
    Reference,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Mode::Neural => "neural",
            Mode::Unlit => "unlit",
            Mode::Reference => "reference",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "neural" => Some(Mode::Neural),
            "unlit" | "input" => Some(Mode::Unlit),
            "reference" | "cycles" => Some(Mode::Reference),
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewParams {
    mode: u32,
    exposure: f32,
    encode_srgb: u32,
    _pad: u32,
}

const VIEW_WGSL: &str = r#"
struct View { mode: u32, exposure: f32, encode_srgb: u32, pad: u32 };
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var radiance: texture_2d<f32>;
@group(0) @binding(2) var reference: texture_2d<f32>;
@group(0) @binding(3) var albedo: texture_2d<f32>;
@group(0) @binding(4) var opaque: texture_2d<f32>;
@group(0) @binding(5) var water_position: texture_2d<f32>;
@group(0) @binding(6) var water_normal: texture_2d<f32>;
@group(0) @binding(7) var linear: sampler;

struct VOut { @builtin(position) clip: vec4f, @location(0) uv: vec2f };

@vertex
fn vertex_main(@builtin(vertex_index) i: u32) -> VOut {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    var out: VOut;
    out.clip = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2f(p.x, 1.0 - p.y);
    return out;
}

fn aces(x: vec3f) -> vec3f {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

fn srgb(x: vec3f) -> vec3f {
    return select(1.055 * pow(x, vec3f(1.0 / 2.4)) - 0.055, 12.92 * x, x <= vec3f(0.0031308));
}

fn linear_from_srgb(x: vec3f) -> vec3f {
    return select(pow((x + 0.055) / 1.055, vec3f(2.4)), x / 12.92, x <= vec3f(0.04045));
}

@fragment
fn fragment_main(in: VOut) -> @location(0) vec4f {
    var display: vec3f;
    if (view.mode == 0u) {
        let r = max(textureSampleLevel(radiance, linear, in.uv, 0.0).rgb, vec3f(0.0));
        display = srgb(aces(r * view.exposure));
    } else if (view.mode == 2u) {
        display = textureSampleLevel(reference, linear, in.uv, 0.0).rgb;
    } else {
        // the inputs: albedo, the sky dark, the water's normals over the opaque layer
        let size = vec2f(textureDimensions(albedo));
        let c = vec2i(clamp(in.uv * size, vec2f(0.0), size - 1.0));
        let id = textureLoad(opaque, c, 0).w;
        var base = select(vec3f(0.03, 0.035, 0.045), textureLoad(albedo, c, 0).rgb, id > 0.5);
        let w = textureLoad(water_position, c, 0);
        let n = textureLoad(water_normal, c, 0).xyz;
        let o = textureLoad(opaque, c, 0).xyz;
        let in_front = w.w > 0.5 && (id < 0.5 || w.y > o.y - 1e-3);
        if (in_front) {
            base = mix(base, vec3f(0.5) + vec3f(n.x, 0.0, n.z) * 6.0, 0.35);
        }
        display = srgb(clamp(base, vec3f(0.0), vec3f(1.0)));
    }
    if (view.encode_srgb == 0u) {
        // an sRGB target encodes on write
        display = linear_from_srgb(display);
    }
    return vec4f(display, 1.0);
}
"#;

/// The full-screen pass into targets of one format.
pub struct Viewer {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    sampler: wgpu::Sampler,
    format: wgpu::TextureFormat,
    /// The still's reference (display-encoded), or a 1 × 1 black one.
    reference: wgpu::TextureView,
    group: Option<wgpu::BindGroup>,
}

impl Viewer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("NeuralFluid/View"), source: wgpu::ShaderSource::Wgsl(VIEW_WGSL.into()) });
        let texture = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("NeuralFluid/View"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                texture(1, true),
                texture(2, true),
                texture(3, false),
                texture(4, false),
                texture(5, false),
                texture(6, false),
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("NeuralFluid/View"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("NeuralFluid/View"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vertex_main"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fragment_main"), targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })], compilation_options: Default::default() }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let params = device.create_buffer(&wgpu::BufferDescriptor { label: Some("NeuralFluid/View"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor { label: Some("NeuralFluid/View"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let reference = Self::reference_texture(device, queue, 1, 1, &[0, 0, 0, 255]);
        Self { pipeline, layout, params, sampler, format, reference, group: None }
    }

    fn reference_texture(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32, rgba: &[u8]) -> wgpu::TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("NeuralFluid/Reference"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            rgba,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * width), rows_per_image: Some(height) },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        texture.create_view(&Default::default())
    }

    /// Show this reference (display-encoded RGBA8) in the reference mode.
    pub fn set_reference(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32, rgba: &[u8]) {
        self.reference = Self::reference_texture(device, queue, width, height, rgba);
        self.group = None;
    }

    /// Forget the bind group (the inputs or the network were made again).
    pub fn invalidate(&mut self) {
        self.group = None;
    }

    pub fn encode(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView, mode: Mode, radiance: &wgpu::TextureView, inputs: &crate::inputs::Inputs) {
        if self.group.is_none() {
            let view = |v| wgpu::BindingResource::TextureView(v);
            self.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("NeuralFluid/View"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: view(radiance) },
                    wgpu::BindGroupEntry { binding: 2, resource: view(&self.reference) },
                    wgpu::BindGroupEntry { binding: 3, resource: view(&inputs.opaque.albedo_view) },
                    wgpu::BindGroupEntry { binding: 4, resource: view(&inputs.opaque.color_view) },
                    wgpu::BindGroupEntry { binding: 5, resource: view(&inputs.water.color_view) },
                    wgpu::BindGroupEntry { binding: 6, resource: view(&inputs.water.normal_view) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            }));
        }
        let mode = match mode {
            Mode::Neural => 0,
            Mode::Unlit => 1,
            Mode::Reference => 2,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&ViewParams { mode, exposure: EXPOSURE, encode_srgb: (!self.format.is_srgb()) as u32, _pad: 0 }));
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("NeuralFluid/View"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: kansei_core::profiling::gpu_pass("NeuralFluid/View").as_ref().map(kansei_core::profiling::PassStamp::render),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, self.group.as_ref().unwrap(), &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn exposure_matches_the_python_display() {
        let py = include_str!("../training/nf/display.py");
        let line = py.lines().find(|l| l.starts_with("EXPOSURE = ")).expect("EXPOSURE in display.py");
        assert_eq!(line["EXPOSURE = ".len()..].trim().parse::<f32>().unwrap(), super::EXPOSURE);
    }

    #[test]
    fn view_wgsl_is_valid() {
        let module = naga::front::wgsl::parse_str(super::VIEW_WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(super::VIEW_WGSL)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("valid WGSL");
    }
}
