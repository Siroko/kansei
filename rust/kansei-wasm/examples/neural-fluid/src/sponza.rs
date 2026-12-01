//! The Sponza atrium round the pool: Crytek's Sponza as the Khronos glTF sample assets carry it
//! (`Models/Sponza/glTF`), loaded at run time and never part of the repository. Natively it is
//! read from a folder (`--sponza <dir>`); on the page it is fetched from the Khronos repository
//! (or `?sponza=<base URL>`).
//!
//! Its parts come in the scene's frame (`SPONZA_OFFSET` after the glTF's own scale): the nave's
//! floor at `FLOOR_Y`, the nave centred on the pool along x. Each material keeps its base colour
//! texture (mipmapped, sRGB) and its alpha mask (the plants), which the input material reads as
//! albedo; the dump writes the same triangles and texture names for Blender
//! (`world::export_meshes`), so Cycles renders exactly what the network sees.

use kansei_core::geometries::{Geometry, Vertex};
use kansei_core::loaders::GLTFLoader;

use crate::scene::SPONZA_OFFSET;

/// Where the page fetches Sponza from by default.
pub const SPONZA_URL: &str = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/Sponza/glTF/";

/// A material: base colour factor, texture (an index into `Sponza::textures`), alpha mask.
#[derive(Clone, Debug)]
pub struct SponzaMaterial {
    pub base_color: [f32; 4],
    pub texture: Option<usize>,
    /// The cut-off below which an alpha-masked texel is a hole (`None`: opaque).
    pub alpha_cutoff: Option<f32>,
}

/// A decoded texture: RGBA8 (sRGB) and where it came from (its file name).
pub struct SponzaTexture {
    pub uri: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// One primitive, in the scene's frame.
pub struct SponzaPart {
    pub geometry: Geometry,
    pub material: usize,
}

pub struct Sponza {
    pub parts: Vec<SponzaPart>,
    pub materials: Vec<SponzaMaterial>,
    pub textures: Vec<SponzaTexture>,
}

impl Sponza {
    /// From the glTF's JSON, its binary buffer, and its images' encoded bytes by URI.
    pub fn from_gltf(json: &[u8], bin: Vec<u8>, image: &mut dyn FnMut(&str) -> Option<Vec<u8>>) -> Result<Self, String> {
        let gltf = GLTFLoader::load_gltf_with_buffers(json, vec![bin])?;
        let doc: serde_json::Value = serde_json::from_slice(json).map_err(|e| e.to_string())?;
        // the images each material samples, decoded once
        let uris: Vec<String> = doc["images"].as_array().map(|a| a.iter().map(|i| i["uri"].as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
        let mut textures = Vec::new();
        let mut decoded: Vec<Option<usize>> = vec![None; uris.len()];
        let mut materials = Vec::new();
        for (k, m) in gltf.materials.iter().enumerate() {
            let json_m = &doc["materials"][k];
            let alpha_cutoff = (json_m["alphaMode"].as_str() == Some("MASK")).then(|| json_m["alphaCutoff"].as_f64().unwrap_or(0.5) as f32);
            let texture = match &m.base_color_texture {
                Some(t) if t.image < uris.len() => {
                    if decoded[t.image].is_none() {
                        let bytes = image(&uris[t.image]).ok_or_else(|| format!("Sponza: no image {}", uris[t.image]))?;
                        let img = image::load_from_memory(&bytes).map_err(|e| format!("{}: {e}", uris[t.image]))?.to_rgba8();
                        textures.push(SponzaTexture { uri: uris[t.image].clone(), width: img.width(), height: img.height(), rgba: img.into_raw() });
                        decoded[t.image] = Some(textures.len() - 1);
                    }
                    decoded[t.image]
                }
                _ => None,
            };
            materials.push(SponzaMaterial { base_color: m.base_color, texture, alpha_cutoff });
        }
        let offset = glam::Vec3::from(SPONZA_OFFSET);
        let parts = gltf
            .renderables
            .into_iter()
            .map(|r| {
                let m = glam::Mat4::from_translation(r.position.to_glam() + offset)
                    * glam::Mat4::from_rotation_z(r.rotation.z)
                    * glam::Mat4::from_rotation_y(r.rotation.y)
                    * glam::Mat4::from_rotation_x(r.rotation.x)
                    * glam::Mat4::from_scale(r.scale.to_glam());
                let n = m.inverse().transpose();
                let vertices = r
                    .geometry
                    .vertices
                    .iter()
                    .map(|v| {
                        let p = m.transform_point3(glam::Vec3::new(v.position[0], v.position[1], v.position[2]));
                        let nn = n.transform_vector3(glam::Vec3::from(v.normal)).normalize_or_zero();
                        Vertex { position: [p.x, p.y, p.z, 1.0], normal: nn.to_array(), uv: v.uv }
                    })
                    .collect();
                SponzaPart { geometry: Geometry::new("NeuralFluid/Sponza", vertices, r.geometry.indices.clone()), material: r.material_index }
            })
            .collect();
        Ok(Self { parts, materials, textures })
    }

    /// From a folder holding `Sponza.gltf`, `Sponza.bin` and its images.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_dir(dir: &std::path::Path) -> Result<Self, String> {
        let json = std::fs::read(dir.join("Sponza.gltf")).map_err(|e| format!("{}: {e}", dir.display()))?;
        let bin = std::fs::read(dir.join("Sponza.bin")).map_err(|e| e.to_string())?;
        Self::from_gltf(&json, bin, &mut |uri| std::fs::read(dir.join(uri)).ok())
    }

    /// Fetched from `base` (a URL ending in `/`), images in parallel.
    #[cfg(target_arch = "wasm32")]
    pub async fn fetch(base: &str, progress: &dyn Fn(&str)) -> Result<Self, String> {
        let get = |name: String| async move { kansei_wasm::fetch_bytes(&name).await.map_err(|e| format!("{name}: {e:?}")) };
        progress("fetching Sponza…");
        let json = get(format!("{base}Sponza.gltf")).await?;
        let bin = get(format!("{base}Sponza.bin")).await?;
        let doc: serde_json::Value = serde_json::from_slice(&json).map_err(|e| e.to_string())?;
        let uris: Vec<String> = doc["images"].as_array().map(|a| a.iter().filter_map(|i| i["uri"].as_str().map(String::from)).collect()).unwrap_or_default();
        let fetched = futures_join(uris.iter().map(|u| get(format!("{base}{u}"))).collect()).await;
        let mut images: std::collections::HashMap<String, Vec<u8>> = std::collections::HashMap::new();
        for (u, f) in uris.iter().zip(fetched) {
            images.insert(u.clone(), f?);
        }
        progress("decoding Sponza's textures…");
        Self::from_gltf(&json, bin, &mut |uri| images.get(uri).cloned())
    }

    pub fn triangles(&self) -> usize {
        self.parts.iter().map(|p| p.geometry.indices.len() / 3).sum()
    }
}

/// Await futures together (fetches run in parallel in the browser).
#[cfg(target_arch = "wasm32")]
async fn futures_join<T>(futures: Vec<impl std::future::Future<Output = T>>) -> Vec<T> {
    let mut pinned: Vec<std::pin::Pin<Box<dyn std::future::Future<Output = T>>>> = futures.into_iter().map(|f| Box::pin(f) as _).collect();
    let mut out: Vec<Option<T>> = (0..pinned.len()).map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut pending = false;
        for (k, f) in pinned.iter_mut().enumerate() {
            if out[k].is_none() {
                match f.as_mut().poll(cx) {
                    std::task::Poll::Ready(v) => out[k] = Some(v),
                    std::task::Poll::Pending => pending = true,
                }
            }
        }
        if pending { std::task::Poll::Pending } else { std::task::Poll::Ready(()) }
    })
    .await;
    out.into_iter().map(|v| v.unwrap()).collect()
}

/// A mipmapped sRGB texture of RGBA8 texels: each level the linear-light average of 2 × 2 of
/// the one above (alpha averaged as it is), so a distant wall's albedo is its texels' mean, as
/// Cycles' supersampling makes it.
pub fn mipmapped_texture(device: &wgpu::Device, queue: &wgpu::Queue, label: &str, width: u32, height: u32, rgba: &[u8]) -> wgpu::TextureView {
    let levels = 32 - width.max(height).leading_zeros();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let to_linear = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let to_srgb = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u8
    };
    let mut level: Vec<f32> = rgba.chunks_exact(4).flat_map(|p| [to_linear(p[0]), to_linear(p[1]), to_linear(p[2]), p[3] as f32 / 255.0]).collect();
    let (mut w, mut h) = (width, height);
    for mip in 0..levels {
        let bytes: Vec<u8> = level.chunks_exact(4).flat_map(|p| [to_srgb(p[0]), to_srgb(p[1]), to_srgb(p[2]), (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8]).collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: mip, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = vec![0.0f32; (nw * nh * 4) as usize];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut s = 0.0;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (sx, sy) = ((2 * x + dx).min(w - 1), (2 * y + dy).min(h - 1));
                        s += level[((sy * w + sx) * 4 + c) as usize];
                    }
                    next[((y * nw + x) * 4 + c) as usize] = s / 4.0;
                }
            }
        }
        level = next;
        (w, h) = (nw, nh);
    }
    texture.create_view(&Default::default())
}
