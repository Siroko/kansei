//! Neural fluid: a pool of water with metal, glass and clay bodies moving through it, lit only by
//! a network. Kansei draws no light here: it simulates the water, moves the bodies and renders
//! the network's inputs (positions, normals, surface ids, albedo, the water's surface and the
//! light's position and size: `inputs`). A U-Net trained on Cycles renders of random pools
//! (`training/`) turns them into the lit frame, caustics, reflections and refractions included,
//! in WGSL compute (`unet`).
//!
//! The page (`www/index.html`, `start`) and the native runner (`src/bin/native.rs`: a window,
//! the training data's dump, the evaluation and the bench) share everything below.

pub mod inputs;
pub mod scene;
pub mod sponza;
pub mod unet;
pub mod view;
pub mod water;
pub mod world;
#[cfg(target_arch = "wasm32")]
mod web;

use kansei_core::cameras::Camera;
use kansei_core::renderers::Renderer;

use crate::inputs::{Inputs, CHANNELS};
use crate::scene::{Frame, Script, View, FAR, FOV_Y, NEAR};
use crate::unet::{Network, UNet};
use crate::view::{Mode, Viewer};
use crate::water::Water;
use crate::world::World;

/// The scene's GPU side: the water, the two layers and the packed inputs.
pub struct Lab {
    pub world: World,
    pub water: Water,
    pub inputs: Inputs,
}

impl Lab {
    /// Inputs at `width × height` (the network's resolution), the pool in `sponza` (or on a plain
    /// floor without it).
    pub fn new(renderer: &Renderer, width: u32, height: u32, sponza: Option<sponza::Sponza>) -> Self {
        let water = Water::new(renderer.device());
        let world = World::new(renderer.device(), renderer.queue(), water.vertex_buffer(), sponza);
        let inputs = Inputs::new(renderer.device(), width, height);
        Self { world, water, inputs }
    }

    /// Render `frame`'s inputs (its bodies placed, the water as it is now).
    pub fn render_inputs(&mut self, renderer: &mut Renderer, camera: &mut Camera, frame: &Frame) {
        self.world.set_bodies(&frame.bodies);
        place_camera(camera, &frame.view);
        self.inputs.render(renderer, &mut self.world, camera, self.water.heights(), &frame.light);
    }
}

/// A camera at the scene's field of view and depth range.
pub fn camera(aspect: f32) -> Camera {
    Camera::new(FOV_Y, NEAR, FAR, aspect)
}

pub fn place_camera(camera: &mut Camera, view: &View) {
    let [x, y, z] = view.position;
    camera.set_position(x, y, z);
    let [tx, ty, tz] = view.target;
    camera.look_at(&kansei_core::math::Vec3::new(tx, ty, tz));
    camera.update_projection_matrix();
}

/// A still frame: a moment of the held-out sequence restored exactly (bodies, light, camera,
/// the water's heights), with its Cycles render when there is one.
pub struct Still {
    pub name: String,
    pub frame: Frame,
    pub heights: Vec<f32>,
    /// Display-encoded RGBA8, and its size.
    pub reference: Option<(u32, u32, Vec<u8>)>,
}

impl Still {
    /// From a dumped frame's JSON (`native --dump`/`--sequence`) and its heights.
    pub fn from_dump(json: &[u8], heights: &[u8]) -> Result<Self, String> {
        let record: serde_json::Value = serde_json::from_slice(json).map_err(|e| e.to_string())?;
        let frame: Frame = serde_json::from_value(record["frame"].clone()).map_err(|e| e.to_string())?;
        let name = record["name"].as_str().unwrap_or("still").to_string();
        let heights = heights.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>();
        if heights.len() != (scene::GRID[0] * scene::GRID[1]) as usize {
            return Err(format!("{name}: {} heights, the grid has {}", heights.len(), scene::GRID[0] * scene::GRID[1]));
        }
        Ok(Self { name, frame, heights, reference: None })
    }
}

/// The example: the water and bodies moving (or a still), their inputs, the network, the view.
pub struct NeuralFluid {
    pub lab: Lab,
    pub network: Option<Network>,
    pub unet: Option<UNet>,
    viewer: Viewer,
    camera: Camera,
    pub script: Script,
    pub mode: Mode,
    pub paused: bool,
    still: Option<Still>,
    /// A 1 × 1 stand-in for the radiance before there is a network.
    blank: wgpu::TextureView,
}

impl NeuralFluid {
    /// At the network's resolution `width × height`, drawing into targets of `format`, the pool
    /// in `sponza` (or on a plain floor without it).
    pub fn new(renderer: &Renderer, format: wgpu::TextureFormat, network: Option<Network>, width: u32, height: u32, sponza: Option<sponza::Sponza>) -> Self {
        let (device, queue) = (renderer.device(), renderer.queue());
        let blank = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("NeuralFluid/NoRadiance"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let mut app = Self {
            lab: Lab::new(renderer, width, height, sponza),
            network,
            unet: None,
            viewer: Viewer::new(device, queue, format),
            camera: camera(width as f32 / height as f32),
            script: Script::demo(),
            mode: Mode::Neural,
            paused: false,
            still: None,
            blank,
        };
        app.set_size(renderer, width, height);
        app.restart(renderer, 0.0);
        app
    }

    /// The network's (and inputs') resolution.
    pub fn size(&self) -> (u32, u32) {
        (self.lab.inputs.width, self.lab.inputs.height)
    }

    pub fn set_size(&mut self, renderer: &Renderer, width: u32, height: u32) {
        let (device, queue) = (renderer.device(), renderer.queue());
        if (width, height) != self.size() {
            self.lab.inputs = Inputs::new(device, width, height);
        }
        match &self.network {
            Some(net) => {
                self.lab.inputs.set_normalisation(queue, net.mean(), &net.inv_std());
                self.unet = Some(UNet::new(device, queue, net, &self.lab.inputs.tensor, width, height));
            }
            None => self.lab.inputs.set_normalisation(queue, &[0.0; CHANNELS], &[1.0; CHANNELS]),
        }
        self.camera.aspect = width as f32 / height as f32;
        self.viewer.invalidate();
    }

    /// The live scene from `time`, its water run for two seconds first.
    pub fn restart(&mut self, renderer: &Renderer, time: f32) {
        let warmup = 2.0;
        self.lab.water.reset(renderer.queue(), time - warmup, &self.script.bodies(time - warmup), 7);
        let mut left = warmup;
        while left > 1e-4 {
            let dt = left.min(1.0 / 30.0);
            self.lab.water.advance(renderer.device(), renderer.queue(), &self.script, dt);
            left -= dt;
        }
    }

    /// Show a still (its camera, bodies, light and water) or, with `None`, go back to the live
    /// scene where it was.
    pub fn set_still(&mut self, renderer: &Renderer, still: Option<Still>) {
        let (device, queue) = (renderer.device(), renderer.queue());
        if let Some(s) = &still {
            self.lab.water.set_heights(queue, &s.heights);
            self.lab.water.write_vertices(device, queue);
            match &s.reference {
                Some((w, h, rgba)) => self.viewer.set_reference(device, queue, *w, *h, rgba),
                None => self.viewer.set_reference(device, queue, 1, 1, &[0, 0, 0, 255]),
            }
        } else if self.still.is_some() {
            let t = self.lab.water.time;
            self.restart(renderer, t);
        }
        self.still = still;
    }

    pub fn still(&self) -> Option<&Still> {
        self.still.as_ref()
    }

    /// Step the water by `dt` (not while paused or on a still). Returns the steps taken.
    pub fn advance(&mut self, renderer: &Renderer, dt: f32) -> usize {
        if self.paused || self.still.is_some() {
            return 0;
        }
        self.lab.water.advance(renderer.device(), renderer.queue(), &self.script, dt)
    }

    /// The moment drawn: the still's, or the live scene's now, seen from `view`.
    pub fn frame(&self, view: View) -> Frame {
        match &self.still {
            Some(s) => s.frame.clone(),
            None => self.script.frame(self.lab.water.time, view),
        }
    }

    /// Render the inputs, run the network and draw `self.mode` into `target`.
    pub fn render(&mut self, renderer: &mut Renderer, view: View, target: &wgpu::TextureView) {
        let frame = self.frame(view);
        self.lab.render_inputs(renderer, &mut self.camera, &frame);
        let (device, queue) = (renderer.device(), renderer.queue());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("NeuralFluid/Frame") });
        if let Some(unet) = &self.unet {
            if self.mode == Mode::Neural {
                unet.encode(&mut encoder);
            }
        }
        let radiance = self.unet.as_ref().map_or(&self.blank, |u| &u.radiance_view);
        let mode = if self.unet.is_none() && self.mode == Mode::Neural { Mode::Unlit } else { self.mode };
        self.viewer.encode(device, queue, &mut encoder, target, mode, radiance, &self.lab.inputs);
        queue.submit(Some(encoder.finish()));
    }

    /// The network's last radiance, read back (half floats, `[channel][y][x]`, RGB): for the
    /// evaluation (natively: it waits for the GPU).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_radiance(&self, renderer: &Renderer) -> Option<Vec<u16>> {
        let unet = self.unet.as_ref()?;
        let (w, h) = (unet.width, unet.height);
        let device = renderer.device();
        let row = (w * 8).div_ceil(256) * 256;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("NeuralFluid/RadianceReadback"), size: (row * h) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &unet.radiance, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        renderer.queue().submit(Some(encoder.finish()));
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = slice.get_mapped_range().expect("mapped radiance");
        let texels: &[u16] = bytemuck::cast_slice(&data);
        let mut out = vec![0u16; 3 * (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let t = y * (row as usize / 2) + x * 4;
                for c in 0..3 {
                    out[c * (w * h) as usize + y * w as usize + x] = texels[t + c];
                }
            }
        }
        Some(out)
    }
}

/// IEEE half-precision bits of `x`, rounded to nearest even.
pub fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    let round = |value: u32, shift: u32| {
        let kept = value >> shift;
        let rest = value & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rest > half || (rest == half && kept & 1 == 1) { kept + 1 } else { kept }
    };
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        return sign | round(man | 0x80_0000, (14 - e) as u32) as u16;
    }
    // a carry out of the mantissa rounds up into the exponent, as it should
    sign | round(((e as u32) << 23) | man, 13) as u16
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_precision_rounding() {
        assert_eq!(super::f16_bits(1.0), 0x3c00);
        assert_eq!(super::f16_bits(-2.0), 0xc000);
        assert_eq!(super::f16_bits(65504.0), 0x7bff);
        assert_eq!(super::f16_bits(1e6), 0x7c00);
        assert_eq!(super::f16_bits(0.0), 0);
        assert_eq!(super::f16_bits(5.960_464_5e-8), 1);
        assert_eq!(super::f16_bits(0.1), 0x2e66);
        assert_eq!(super::f16_bits(1.0 + 1.0 / 2048.0), 0x3c00); // a tie rounds to even
    }
}
