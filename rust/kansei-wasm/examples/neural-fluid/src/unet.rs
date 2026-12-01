//! The network in WGSL compute: the U-Net `training/nf/model.py` defines, run on the packed
//! inputs (`inputs::Inputs::tensor`) into a radiance texture.
//!
//! Tensors are storage buffers of `vec4<f32>`, four channels a group, laid out `[group][y][x]`.
//! A 3 × 3 convolution's weights are 4 × 4 blocks (`mat4x4<f32>`, column c the input channel c's
//! weights to the group's four outputs), `[out group][in group][tap]`, so an invocation adds
//! `block * input` sixteen multiply-adds at a time; each computes `og` output groups of one
//! pixel, reusing every input it loads. Down the encoder a stride-2 convolution halves the size
//! (rounding up, as PyTorch's padding 1 does); up the decoder a pass upsamples bilinearly to the
//! skip's size (PyTorch's `align_corners=False`), and the next convolution reads it and the skip
//! as one concatenated input. The 1 × 1 head writes `exp(y) - 1` (radiance) into an
//! `rgba16float` texture.
//!
//! The weights file (`.nfw`, `training/export.py`): `NFW1`, a little-endian u32 header length,
//! the JSON header (layers, input statistics), padding to 4 bytes, then half floats: each layer's
//! weights in PyTorch's `[out][in][ky][kx]` order and its biases, at the offsets the header gives.
//! A TypeScript port can read it as it is.

use serde::Deserialize;

use crate::inputs::CHANNELS;

#[derive(Debug, Clone, Deserialize)]
pub struct LayerInfo {
    pub name: String,
    pub cin: usize,
    pub cout: usize,
    pub k: usize,
    pub stride: u32,
    pub relu: bool,
    /// Offsets (in half floats) of the weights and biases in the data.
    pub w: usize,
    pub b: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Header {
    pub widths: Vec<usize>,
    pub cin: usize,
    pub cout: usize,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub layers: Vec<LayerInfo>,
    pub target_scale: f32,
    #[serde(default)]
    pub iterations: usize,
}

/// A loaded network: its header and its weights and biases as f32.
#[derive(Clone)]
pub struct Network {
    pub header: Header,
    data: Vec<f32>,
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => if man == 0.0 { sign * f32::INFINITY } else { f32::NAN },
        e => sign * (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    }
}

impl Network {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 8 || &bytes[..4] != b"NFW1" {
            return Err("not an NFW1 weights file".into());
        }
        let len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let header: Header = serde_json::from_slice(&bytes[8..8 + len]).map_err(|e| e.to_string())?;
        let start = (8 + len).div_ceil(4) * 4;
        let data = bytes[start..].chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        if header.cin != CHANNELS || header.mean.len() != CHANNELS || header.std.len() != CHANNELS {
            return Err(format!("the network reads {} channels, the inputs have {CHANNELS}", header.cin));
        }
        Ok(Self { header, data })
    }

    pub fn mean(&self) -> &[f32] {
        &self.header.mean
    }

    pub fn inv_std(&self) -> Vec<f32> {
        self.header.std.iter().map(|s| 1.0 / s).collect()
    }

    /// One layer's weights as 4 × 4 blocks `[out group][in group][tap]` (column-major, column c
    /// the input channel c), outputs padded to whole groups with zeros.
    fn blocks(&self, l: &LayerInfo) -> Vec<f32> {
        let (gin, gout, taps) = (l.cin.div_ceil(4), l.cout.div_ceil(4), l.k * l.k);
        let mut out = vec![0.0f32; gout * gin * taps * 16];
        for o in 0..l.cout {
            for i in 0..l.cin {
                for t in 0..taps {
                    let w = self.data[l.w + (o * l.cin + i) * taps + t];
                    let block = ((o / 4) * gin + i / 4) * taps + t;
                    out[block * 16 + (i % 4) * 4 + o % 4] = w;
                }
            }
        }
        out
    }

    fn bias(&self, l: &LayerInfo) -> Vec<f32> {
        let mut out = vec![0.0f32; l.cout.div_ceil(4) * 4];
        out[..l.cout].copy_from_slice(&self.data[l.b..l.b + l.cout]);
        out
    }

    /// Multiply-accumulates of one frame at `width × height`.
    pub fn macs(&self, width: u32, height: u32) -> u64 {
        let levels = sizes(&self.header.widths, width, height);
        let mut total = 0u64;
        for (k, l) in self.header.layers.iter().enumerate() {
            let (w, h) = level_size(&levels, k, self.header.widths.len());
            total += (w * h) as u64 * (l.cin * l.cout * l.k * l.k) as u64;
        }
        total
    }
}

/// Each level's size: the input's, then halved (rounding up) per level.
fn sizes(widths: &[usize], width: u32, height: u32) -> Vec<(u32, u32)> {
    let mut s = vec![(width, height)];
    for _ in 1..widths.len() {
        let (w, h) = *s.last().unwrap();
        s.push((w.div_ceil(2), h.div_ceil(2)));
    }
    s
}

/// The output size of layer `k` (in `Network::header.layers`' order: the encoder's two a level,
/// the decoder's two a level up from the bottom, the head).
fn level_size(levels: &[(u32, u32)], k: usize, n: usize) -> (u32, u32) {
    if k < 2 * n {
        levels[k / 2]
    } else if k < 2 * n + 2 * (n - 1) {
        levels[n - 2 - (k - 2 * n) / 2]
    } else {
        levels[0]
    }
}

const UNET_WGSL: &str = r#"
struct Layer {
    in_size: vec2u,
    out_size: vec2u,
    groups_a: u32,
    groups_b: u32,
    groups_out: u32,
    stride: u32,
    weights: u32,
    bias: u32,
    relu: u32,
    target_scale: f32,
};
@group(0) @binding(0) var<uniform> layer: Layer;
@group(0) @binding(1) var<storage, read> a: array<vec4f>;
// the skip, concatenated after `a` (both at the output's size)
@group(0) @binding(2) var<storage, read> b: array<vec4f>;
@group(0) @binding(3) var<storage, read> weights: array<mat4x4f>;
@group(0) @binding(4) var<storage, read> bias: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> y: array<vec4f>;
@group(0) @binding(6) var radiance: texture_storage_2d<rgba16float, write>;

KANSEI_CONV
// Bilinear upsampling of `a` (in_size) to out_size, as PyTorch's align_corners=False.
@compute @workgroup_size(8, 8, 1)
fn upsample(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= layer.out_size.x || id.y >= layer.out_size.y) {
        return;
    }
    let scale = vec2f(layer.in_size) / vec2f(layer.out_size);
    let src = max((vec2f(id.xy) + 0.5) * scale - 0.5, vec2f(0.0));
    let i0 = vec2u(floor(src));
    let i1 = min(i0 + 1u, layer.in_size - 1u);
    let f = src - floor(src);
    let base = id.z * layer.in_size.x * layer.in_size.y;
    let w = layer.in_size.x;
    let top = mix(a[base + i0.y * w + i0.x], a[base + i0.y * w + i1.x], f.x);
    let bottom = mix(a[base + i1.y * w + i0.x], a[base + i1.y * w + i1.x], f.x);
    y[id.z * layer.out_size.x * layer.out_size.y + id.y * layer.out_size.x + id.x] = mix(top, bottom, f.y);
}

// The 1 x 1 head: log radiance to radiance.
@compute @workgroup_size(8, 8, 1)
fn head(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= layer.out_size.x || id.y >= layer.out_size.y) {
        return;
    }
    let plane = layer.out_size.x * layer.out_size.y;
    let p = id.y * layer.out_size.x + id.x;
    var acc = bias[layer.bias];
    for (var g = 0u; g < layer.groups_a; g++) {
        acc += weights[layer.weights + g] * a[g * plane + p];
    }
    let rgb = (exp(clamp(acc.rgb, vec3f(0.0), vec3f(12.0))) - 1.0) / layer.target_scale;
    textureStore(radiance, vec2i(id.xy), vec4f(rgb, 1.0));
}
"#;


/// The 3 × 3 convolution, generated for `og` output groups and `px` pixels (along x) an
/// invocation, every accumulator a variable of its own (registers, not an indexed array): each
/// weight block loaded serves `px` pixels, each input loaded `og` groups.
fn conv_wgsl(og: u32, px: u32) -> String {
    let mut c = String::new();
    let each = |f: &dyn Fn(u32, u32) -> String| -> String { (0..og).flat_map(|o| (0..px).map(move |j| (o, j))).map(|(o, j)| f(o, j)).collect() };
    c += "@compute @workgroup_size(8, 8, 1)\nfn conv(@builtin(global_invocation_id) id: vec3u) {\n";
    c += &format!("    let x0 = id.x * {px}u;\n");
    c += "    if (x0 >= layer.out_size.x || id.y >= layer.out_size.y) {\n        return;\n    }\n";
    c += &format!("    let g0 = id.z * {og}u;\n");
    c += "    let gin = layer.groups_a + layer.groups_b;\n    let in_plane = layer.in_size.x * layer.in_size.y;\n    let w_in = i32(layer.in_size.x);\n";
    c += &each(&|o, j| format!("    var acc{o}_{j} = bias[layer.bias + g0 + {o}u];\n"));
    c += "    for (var t = 0u; t < 9u; t++) {\n";
    c += "        let sy = i32(id.y * layer.stride + t / 3u) - 1;\n";
    c += "        if (sy < 0 || sy >= i32(layer.in_size.y)) {\n            continue;\n        }\n";
    c += "        let row = u32(sy) * layer.in_size.x;\n";
    for j in 0..px {
        c += &format!("        let sx{j} = i32((x0 + {j}u) * layer.stride + t % 3u) - 1;\n");
        c += &format!("        let ok{j} = sx{j} >= 0 && sx{j} < w_in;\n");
        c += &format!("        let p{j} = row + u32(clamp(sx{j}, 0, w_in - 1));\n");
    }
    for (src, first) in [("a", "0u"), ("b", "layer.groups_a")] {
        let count = if src == "a" { "layer.groups_a" } else { "layer.groups_b" };
        c += &format!("        for (var g = 0u; g < {count}; g++) {{\n");
        c += "            let base = g * in_plane;\n";
        for j in 0..px {
            c += &format!("            let v{j} = select(vec4f(0.0), {src}[base + p{j}], ok{j});\n");
        }
        for o in 0..og {
            c += &format!("            let m{o} = weights[layer.weights + ((g0 + {o}u) * gin + {first} + g) * 9u + t];\n");
        }
        c += &each(&|o, j| format!("            acc{o}_{j} += m{o} * v{j};\n"));
        c += "        }\n";
    }
    c += "    }\n";
    c += "    let out_plane = layer.out_size.x * layer.out_size.y;\n    let q = id.y * layer.out_size.x + x0;\n";
    c += "    let lo = select(vec4f(-3.4e38), vec4f(0.0), layer.relu != 0u);\n";
    for j in 0..px {
        c += &format!("    if (x0 + {j}u < layer.out_size.x) {{\n");
        for o in 0..og {
            c += &format!("        y[(g0 + {o}u) * out_plane + q + {j}u] = max(acc{o}_{j}, lo);\n");
        }
        c += "    }\n";
    }
    c += "}\n";
    c
}

/// Pixels an invocation of the convolution computes.
const PX: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LayerParams {
    in_size: [u32; 2],
    out_size: [u32; 2],
    groups_a: u32,
    groups_b: u32,
    groups_out: u32,
    stride: u32,
    weights: u32,
    bias: u32,
    relu: u32,
    target_scale: f32,
}

const SLOT: u64 = 256;

enum Kind {
    Conv { og: u32 },
    Upsample,
    Head,
}

struct Step {
    kind: Kind,
    group: wgpu::BindGroup,
    workgroups: [u32; 3],
}

/// The network's GPU side at one resolution: its weights, its tensors and the dispatches of a
/// frame, in order.
pub struct UNet {
    pub width: u32,
    pub height: u32,
    pub macs: u64,
    steps: Vec<Step>,
    pipelines: Vec<(u32, wgpu::ComputePipeline)>,
    upsample: wgpu::ComputePipeline,
    head: wgpu::ComputePipeline,
    /// The output: linear radiance at the network's resolution.
    pub radiance: wgpu::Texture,
    pub radiance_view: wgpu::TextureView,
    _buffers: Vec<wgpu::Buffer>,
}

fn out_groups_per_invocation(groups: u32) -> u32 {
    [4, 2, 1].into_iter().find(|og| groups % og == 0).unwrap()
}

fn wgsl(og: u32) -> String {
    UNET_WGSL.replace("KANSEI_CONV", &conv_wgsl(og, PX))
}

impl UNet {
    /// The network on `input` (`GROUPS × height × width` vec4s, `inputs::Inputs::tensor`).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, net: &Network, input: &wgpu::Buffer, width: u32, height: u32) -> Self {
        let h = &net.header;
        let n = h.widths.len();
        assert_eq!(h.layers.len(), 2 * n + 2 * (n - 1) + 1, "a U-Net of {n} levels");
        let levels = sizes(&h.widths, width, height);
        let storage = |label: &str, bytes: u64, usage: wgpu::BufferUsages| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes.max(16), usage: wgpu::BufferUsages::STORAGE | usage, mapped_at_creation: false });

        // weights and biases, every layer's after the previous one's
        let (mut weights, mut biases, mut offsets) = (Vec::new(), Vec::new(), Vec::new());
        for l in &h.layers {
            offsets.push(((weights.len() / 16) as u32, (biases.len() / 4) as u32));
            weights.extend(net.blocks(l));
            biases.extend(net.bias(l));
        }
        let weights_buffer = storage("NeuralFluid/Weights", (weights.len() * 4) as u64, wgpu::BufferUsages::COPY_DST);
        queue.write_buffer(&weights_buffer, 0, bytemuck::cast_slice(&weights));
        let bias_buffer = storage("NeuralFluid/Biases", (biases.len() * 4) as u64, wgpu::BufferUsages::COPY_DST);
        queue.write_buffer(&bias_buffer, 0, bytemuck::cast_slice(&biases));

        let radiance = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("NeuralFluid/Radiance"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let radiance_view = radiance.create_view(&Default::default());

        let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
        let buffer = |read_only: bool| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("NeuralFluid/UNet"),
            entries: &[
                entry(0, wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }),
                entry(1, buffer(true)),
                entry(2, buffer(true)),
                entry(3, buffer(true)),
                entry(4, buffer(true)),
                entry(5, buffer(false)),
                entry(6, wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: wgpu::TextureFormat::Rgba16Float, view_dimension: wgpu::TextureViewDimension::D2 }),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("NeuralFluid/UNet"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = |og: u32, entry_point: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("NeuralFluid/UNet"), source: wgpu::ShaderSource::Wgsl(wgsl(og).into()) });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some(&format!("NeuralFluid/UNet/{entry_point}{og}")), layout: Some(&pipeline_layout), module: &module, entry_point: Some(entry_point), compilation_options: Default::default(), cache: None })
        };

        // the frame's dispatches: (kind, a, b, output, params)
        struct Plan {
            kind: Kind,
            a: usize,
            b: Option<usize>,
            y: usize,
            params: LayerParams,
            workgroups: [u32; 3],
        }
        // tensors: 0 is the input; the rest are made as the plan needs them
        let mut tensors: Vec<(u64, Option<wgpu::Buffer>)> = vec![(0, None)];
        let mut tensor = |groups: u32, (w, h): (u32, u32)| {
            tensors.push((groups as u64 * w as u64 * h as u64 * 16, None));
            tensors.len() - 1
        };
        let mut plan = Vec::new();
        let conv = |l: &LayerInfo, offset: (u32, u32), a: usize, b: Option<(usize, u32)>, in_size: (u32, u32), out_size: (u32, u32), y: usize| {
            let groups_out = l.cout.div_ceil(4) as u32;
            let groups_b = b.map_or(0, |(_, g)| g);
            let og = out_groups_per_invocation(groups_out);
            Plan {
                kind: Kind::Conv { og },
                a,
                b: b.map(|(t, _)| t),
                y,
                params: LayerParams {
                    in_size: [in_size.0, in_size.1],
                    out_size: [out_size.0, out_size.1],
                    groups_a: l.cin.div_ceil(4) as u32 - groups_b,
                    groups_b,
                    groups_out,
                    stride: l.stride,
                    weights: offset.0,
                    bias: offset.1,
                    relu: l.relu as u32,
                    target_scale: h.target_scale,
                },
                workgroups: [out_size.0.div_ceil(8 * PX), out_size.1.div_ceil(8), groups_out / og],
            }
        };
        let mut skips = Vec::new();
        let (mut x, mut x_size) = (0usize, levels[0]);
        for level in 0..n {
            let (la, lb) = (&h.layers[2 * level], &h.layers[2 * level + 1]);
            let g = la.cout.div_ceil(4) as u32;
            let t1 = tensor(g, levels[level]);
            plan.push(conv(la, offsets[2 * level], x, None, x_size, levels[level], t1));
            let t2 = tensor(g, levels[level]);
            plan.push(conv(lb, offsets[2 * level + 1], t1, None, levels[level], levels[level], t2));
            skips.push((t2, g));
            x = t2;
            x_size = levels[level];
        }
        for (k, level) in (0..n - 1).rev().enumerate() {
            let (la, lb) = (&h.layers[2 * n + 2 * k], &h.layers[2 * n + 2 * k + 1]);
            let below = la.cin.div_ceil(4) as u32 - skips[level].1;
            let up = tensor(below, levels[level]);
            plan.push(Plan {
                kind: Kind::Upsample,
                a: x,
                b: None,
                y: up,
                params: LayerParams { in_size: [x_size.0, x_size.1], out_size: [levels[level].0, levels[level].1], groups_a: below, groups_b: 0, groups_out: below, stride: 1, weights: 0, bias: 0, relu: 0, target_scale: 1.0 },
                workgroups: [levels[level].0.div_ceil(8), levels[level].1.div_ceil(8), below],
            });
            let g = la.cout.div_ceil(4) as u32;
            let t1 = tensor(g, levels[level]);
            plan.push(conv(la, offsets[2 * n + 2 * k], up, Some(skips[level]), levels[level], levels[level], t1));
            let t2 = tensor(g, levels[level]);
            plan.push(conv(lb, offsets[2 * n + 2 * k + 1], t1, None, levels[level], levels[level], t2));
            x = t2;
            x_size = levels[level];
        }
        let head = h.layers.last().unwrap();
        let (hw, hb) = *offsets.last().unwrap();
        plan.push(Plan {
            kind: Kind::Head,
            a: x,
            b: None,
            y: x,
            params: LayerParams { in_size: [width, height], out_size: [width, height], groups_a: head.cin.div_ceil(4) as u32, groups_b: 0, groups_out: 1, stride: 1, weights: hw, bias: hb, relu: 0, target_scale: h.target_scale },
            workgroups: [width.div_ceil(8), height.div_ceil(8), 1],
        });

        for (k, (bytes, buffer)) in tensors.iter_mut().enumerate() {
            if k > 0 {
                *buffer = Some(storage(&format!("NeuralFluid/Tensor{k}"), *bytes, wgpu::BufferUsages::COPY_SRC));
            }
        }
        let tensor_buffer = |k: usize| if k == 0 { input } else { tensors[k].1.as_ref().unwrap() };
        let params = device.create_buffer(&wgpu::BufferDescriptor { label: Some("NeuralFluid/Layers"), size: SLOT * plan.len() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut steps = Vec::new();
        let mut ogs = Vec::new();
        for (k, p) in plan.into_iter().enumerate() {
            queue.write_buffer(&params, SLOT * k as u64, bytemuck::bytes_of(&p.params));
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("NeuralFluid/UNet"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &params, offset: SLOT * k as u64, size: wgpu::BufferSize::new(std::mem::size_of::<LayerParams>() as u64) }) },
                    wgpu::BindGroupEntry { binding: 1, resource: tensor_buffer(p.a).as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: tensor_buffer(p.b.unwrap_or(p.a)).as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: weights_buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: bias_buffer.as_entire_binding() },
                    // (the head writes no tensor: it gets a spare one to bind)
                    wgpu::BindGroupEntry { binding: 5, resource: tensor_buffer(if matches!(p.kind, Kind::Head) { 1 } else { p.y }).as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&radiance_view) },
                ],
            });
            if let Kind::Conv { og } = p.kind {
                if !ogs.contains(&og) {
                    ogs.push(og);
                }
            }
            steps.push(Step { kind: p.kind, group, workgroups: p.workgroups });
        }
        let pipelines = ogs.iter().map(|&og| (og, pipeline(og, "conv"))).collect();
        let mut buffers: Vec<wgpu::Buffer> = tensors.into_iter().filter_map(|t| t.1).collect();
        buffers.extend([weights_buffer, bias_buffer, params]);
        Self {
            width,
            height,
            macs: net.macs(width, height),
            steps,
            pipelines,
            upsample: pipeline(1, "upsample"),
            head: pipeline(1, "head"),
            radiance,
            radiance_view,
            _buffers: buffers,
        }
    }

    /// The frame's dispatches into `encoder`, in one compute pass.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let stamp = kansei_core::profiling::gpu_pass("NeuralFluid/UNet");
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("NeuralFluid/UNet"), timestamp_writes: stamp.as_ref().map(kansei_core::profiling::PassStamp::compute) });
        for s in &self.steps {
            let pipeline = match s.kind {
                Kind::Conv { og } => &self.pipelines.iter().find(|p| p.0 == og).unwrap().1,
                Kind::Upsample => &self.upsample,
                Kind::Head => &self.head,
            };
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &s.group, &[]);
            pass.dispatch_workgroups(s.workgroups[0], s.workgroups[1], s.workgroups[2]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unet_wgsl_is_valid() {
        for og in [1, 2, 4] {
            let code = wgsl(og);
            assert!(code.contains("acc0_0"));
            let module = naga::front::wgsl::parse_str(&code).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).expect("valid WGSL");
        }
    }

    #[test]
    fn layer_params_size() {
        assert_eq!(std::mem::size_of::<LayerParams>(), 48);
    }

    #[test]
    fn half_floats_decode() {
        for (bits, value) in [(0x3c00u16, 1.0f32), (0xc000, -2.0), (0x7bff, 65504.0), (0x0001, 5.960_464_5e-8), (0x2e66, 0.099_975_586)] {
            assert_eq!(f16_to_f32(bits), value);
            assert_eq!(crate::f16_bits(value), bits);
        }
    }

    #[test]
    fn blocks_put_each_weight_where_the_shader_reads_it() {
        // one layer, 5 in, 6 out, 3 x 3: weight (o, i, t) = o * 1000 + i * 10 + t
        let l = LayerInfo { name: "t".into(), cin: 5, cout: 6, k: 3, stride: 1, relu: true, w: 0, b: 270 };
        let mut data = vec![0.0; 5 * 6 * 9 + 6];
        for o in 0..6 {
            for i in 0..5 {
                for t in 0..9 {
                    data[(o * 5 + i) * 9 + t] = (o * 1000 + i * 10 + t) as f32;
                }
            }
        }
        let header = Header { widths: vec![4], cin: CHANNELS, cout: 3, mean: vec![0.0; CHANNELS], std: vec![1.0; CHANNELS], layers: vec![l.clone()], target_scale: 1.0, iterations: 0 };
        let net = Network { header, data };
        let b = net.blocks(&l);
        let gin = 2;
        // the shader's weights[((og * gin) + ig) * 9 + t] * v: column c of the block is input c
        for o in 0..6 {
            for i in 0..5 {
                for t in 0..9 {
                    let block = ((o / 4) * gin + i / 4) * 9 + t;
                    assert_eq!(b[block * 16 + (i % 4) * 4 + o % 4], (o * 1000 + i * 10 + t) as f32);
                }
            }
        }
    }
}
