use super::cones::gradient_sky_lighting;
use super::inject::{RadianceInjection, SceneGiSettings};
use super::probes::{SdfProbeOptions, SdfProbes};
use super::sdf::{JumpFloodSdf, SdfSeeds};
use super::voxelize::{MeshVoxelizer, SURFACE_WORDS_PER_VOXEL};
use super::volume::{VoxelGiQuality, VoxelVolume};
use crate::renderers::SharedLayouts;

/// What `Renderer::enable_voxel_gi` builds.
#[derive(Clone, Copy, Debug)]
pub struct SceneVoxelGiOptions {
    /// The tier asked for; it steps down to what the device holds within `budget_bytes` (see
    /// `VoxelGiQuality::fit_scene`).
    pub quality: VoxelGiQuality,
    /// The box the volume covers, metres: the room, or the part of the scene whose light
    /// bounces. Outside it there is no voxel GI.
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// The reference radiance is stored against (see `VoxelVolume`).
    pub radiance_scale: f32,
    /// Most bytes the volume and its static surfaces may take (0: no limit). 24 MiB keeps a
    /// phone at `Low`.
    pub budget_bytes: u64,
}

impl Default for SceneVoxelGiOptions {
    fn default() -> Self {
        Self { quality: VoxelGiQuality::Medium, bounds_min: [-1.0; 3], bounds_max: [1.0; 3], radiance_scale: 1.0, budget_bytes: 0 }
    }
}

/// Voxel GI for a scene's meshes (the renderer's, `Renderer::enable_voxel_gi`). Each frame,
/// after the shadow maps and before the GBuffer:
/// 1. the renderables with a `Renderable::gi` surface are drawn into voxels through their own
///    `vertex_main` (`MeshVoxelizer`): the static ones when they change, the dynamic ones every
///    frame;
/// 2. the voxels are lit into the volume's mip 0 by the renderer's lights through their shadow
///    maps, plus their emission and one more bounce of last frame's light (`settings`);
/// 3. the volume's mips are rebuilt.
///
/// Read it with `gi::VoxelGIEffect` (screen-space cones), or with `VOXEL_CONES_WGSL` from
/// any pass or material. Optionally it keeps a distance field of the voxels (`enable_sdf`) and
/// irradiance probes traced in it (`enable_probes`), updated after the mips.
pub struct SceneVoxelGi {
    pub settings: SceneGiSettings,
    /// Light the volume (the injection and the mips) every this many frames (1, the default:
    /// every frame), and whenever the static surfaces were voxelized again. The light lags as
    /// many frames: for consumers that blend it over time anyway, such as the probes (`enable_probes`,
    /// whose irradiance settles over tens of frames), 2 to 4 halve or quarter its cost.
    pub lighting_interval: u32,
    /// Leave the dynamic renderables' voxels and their distance field's flood as they are on a
    /// frame none of them changed (transform, surface, geometry, visibility): the same voxels,
    /// the same field, without voxelizing and flooding them again (off by default). Only for
    /// dynamic renderables that move rigidly: one whose vertex stage moves its vertices without
    /// the renderable changing (a skinned mesh, wind from a uniform) needs it off.
    pub skip_still_dynamic: bool,
    /// What the dynamic renderables were made of last frame (`skip_still_dynamic`).
    dynamic_key: Option<Vec<u32>>,
    dynamic_redone: bool,
    /// Frames since the volume was last lit.
    lighting_age: u32,
    quality: VoxelGiQuality,
    volume: VoxelVolume,
    voxelizer: MeshVoxelizer,
    pub(crate) injection: RadianceInjection,
    sky: wgpu::Buffer,
    /// The sky the volume's light sees past it: `sky`, or the one `use_sky_lighting` gave.
    sky_source: wgpu::Buffer,
    sdf: Option<JumpFloodSdf>,
    probes: Option<SdfProbes>,
    /// The field's static seeds must flood again (it was just made).
    sdf_stale: bool,
    device: wgpu::Device,
}

impl SceneVoxelGi {
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue, shared: &SharedLayouts, light_buf: &wgpu::Buffer, options: SceneVoxelGiOptions) -> Self {
        let quality = options.quality.fit_scene(&device.limits(), options.bounds_min, options.bounds_max, options.budget_bytes);
        let mut volume = VoxelVolume::new(device, options.bounds_min, options.bounds_max, quality.resolution(), options.radiance_scale);
        // walls show a cone the face it meets first, and stay opaque for it
        volume.set_anisotropic_mips(device, true);
        let voxelizer = MeshVoxelizer::new(device, queue, shared, light_buf, *volume.layout());
        use wgpu::util::DeviceExt;
        // no sky past the volume until one is set
        let sky = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("VoxelGI/SceneSky"),
            contents: bytemuck::cast_slice(&gradient_sky_lighting([0.0; 3], [0.0; 3])),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let injection = RadianceInjection::new(device, &volume, &sky);
        let settings = SceneGiSettings { bounce_steps: quality.cone_steps() / 2, ..Default::default() };
        Self { settings, lighting_interval: 1, skip_still_dynamic: false, dynamic_key: None, dynamic_redone: true, lighting_age: u32::MAX, quality, volume, voxelizer, injection, sky_source: sky.clone(), sky, sdf: None, probes: None, sdf_stale: false, device: device.clone() }
    }

    /// The tier in use (the one asked for, or lower if the device could not hold it).
    pub fn quality(&self) -> VoxelGiQuality {
        self.quality
    }

    /// The volume of the scene's light, for its consumers.
    pub fn volume(&self) -> &VoxelVolume {
        &self.volume
    }

    pub fn voxelizer(&self) -> &MeshVoxelizer {
        &self.voxelizer
    }

    pub(crate) fn voxelizer_mut(&mut self) -> &mut MeshVoxelizer {
        &mut self.voxelizer
    }

    /// Voxelize the static renderables again next frame (after changing something the
    /// voxelizer can't see, such as a material's texture).
    pub fn invalidate(&mut self) {
        self.voxelizer.invalidate();
    }

    /// The sky past the volume, from `down` to `up` (scene radiance), for the voxels' bounce
    /// cones: see `gradient_sky_lighting`. Black until set. Ignored after `use_sky_lighting`.
    pub fn set_sky_gradient(&self, queue: &wgpu::Queue, up: [f32; 3], down: [f32; 3]) {
        queue.write_buffer(&self.sky, 0, bytemuck::cast_slice(&gradient_sky_lighting(up, down)));
    }

    /// Take the sky from `sky_lighting` (a `SkyLighting` uniform such as
    /// `SkyAtmosphereBindings::sky_lighting`) instead of the gradient.
    pub fn use_sky_lighting(&mut self, sky_lighting: &wgpu::Buffer) {
        self.injection.set_sky(sky_lighting);
        self.sky_source = sky_lighting.clone();
    }

    /// Back to the gradient's sky (`set_sky_gradient`) after `use_sky_lighting`.
    pub fn reset_sky_lighting(&mut self) {
        let sky = self.sky.clone();
        self.use_sky_lighting(&sky);
    }

    /// Bytes on the GPU: the radiance with its mips (and anisotropic chains), the surface
    /// buffers, the distance field and the probes.
    pub fn memory_bytes(&self) -> u64 {
        let layout = self.volume.layout();
        let surfaces = 1 + self.voxelizer.dynamic_surfaces().is_some() as u64;
        layout.radiance_bytes() + self.volume.anisotropic_bytes() + surfaces * layout.voxel_count() * SURFACE_WORDS_PER_VOXEL * 4 + self.sdf.as_ref().map_or(0, |s| s.memory_bytes())
            + self.probes.as_ref().map_or(0, |p| p.memory_bytes())
    }

    /// Keep a distance field of the voxelized surfaces (`JumpFloodSdf`, over the volume's
    /// layout): the static renderables' part floods again when they change, the dynamic ones'
    /// every frame they exist. It shadows the injection (`settings.sdf_shadows`), and
    /// `VoxelGIEffect::set_sdf` reads it for AO and a debug slice. About 12 bytes a voxel, 20
    /// with dynamic renderables. Sampling it needs the device's `FLOAT32_FILTERABLE` (the renderer
    /// requires it by default).
    pub fn enable_sdf(&mut self) {
        if self.sdf.is_none() {
            assert!(
                self.device.features().contains(wgpu::Features::FLOAT32_FILTERABLE),
                "SceneVoxelGi::enable_sdf needs the device's FLOAT32_FILTERABLE (RendererConfig::require_float32_filterable)"
            );
            self.sdf = Some(JumpFloodSdf::new(&self.device, *self.volume.layout(), SdfSeeds::Surfaces, Some(self.voxelizer.static_surfaces())));
            self.sdf_stale = true;
        }
    }

    /// Drop the distance field, and the probes traced in it.
    pub fn disable_sdf(&mut self) {
        self.sdf = None;
        self.probes = None;
    }

    /// Keep irradiance probes traced in the distance field (`SdfProbes`; it enables the field):
    /// updated each frame after the volume is lit, following the camera. Read them with
    /// `VoxelGIEffect::set_probes` or a material's `PROBES_WGSL`. Calling it again with other
    /// options builds them anew.
    pub fn enable_probes(&mut self, options: SdfProbeOptions) {
        self.enable_sdf();
        if self.probes.as_ref().is_none_or(|p| p.options != options) {
            self.probes = Some(SdfProbes::new(&self.device, &self.volume, options));
        }
    }

    pub fn disable_probes(&mut self) {
        self.probes = None;
    }

    /// The probes, if enabled.
    pub fn probes(&self) -> Option<&SdfProbes> {
        self.probes.as_ref()
    }

    /// The probes, to change their options between frames.
    pub fn probes_mut(&mut self) -> Option<&mut SdfProbes> {
        self.probes.as_mut()
    }

    /// The distance field, if enabled.
    pub fn sdf(&self) -> Option<&JumpFloodSdf> {
        self.sdf.as_ref()
    }

    /// Whether the dynamic surfaces must be voxelized again this frame: always, but with
    /// `skip_still_dynamic` when `key` (what the dynamic renderables are made of) is last frame's.
    pub(crate) fn dynamic_changed(&mut self, key: Vec<u32>) -> bool {
        let changed = !self.skip_still_dynamic || self.dynamic_key.as_ref() != Some(&key);
        self.dynamic_key = Some(key);
        self.dynamic_redone = changed;
        changed
    }

    /// Whether the last frame voxelized (and flooded) the dynamic renderables again: false on the
    /// frames `skip_still_dynamic` left them as they were.
    pub fn dynamic_redone(&self) -> bool {
        self.dynamic_redone
    }

    /// Record the distance field's update (after the voxelization): `static_changed` when the
    /// static surfaces were voxelized again, `any_dynamic` when dynamic ones are this frame,
    /// `dynamic_changed` when they were voxelized again (`dynamic_changed`).
    pub(crate) fn encode_sdf(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, static_changed: bool, any_dynamic: bool, dynamic_changed: bool) {
        let Some(sdf) = &mut self.sdf else { return };
        let mut changed = static_changed || std::mem::take(&mut self.sdf_stale);
        if changed {
            sdf.encode_static(encoder);
        }
        let mut flood = dynamic_changed;
        if any_dynamic != sdf.has_dynamic() {
            sdf.set_dynamic_surfaces(device, self.voxelizer.dynamic_surfaces().filter(|_| any_dynamic));
            changed = true;
            flood = true;
        }
        if any_dynamic && flood {
            sdf.encode_dynamic(encoder);
            changed = true;
        }
        if changed {
            sdf.encode_distance(encoder);
        }
    }

    /// Record the injection and the mips (after the voxelization) when they are due
    /// (`lighting_interval`), or `now` (the static surfaces changed).
    pub(crate) fn encode_lighting(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, now: bool) {
        self.lighting_age = self.lighting_age.saturating_add(1);
        if !now && self.lighting_age < self.lighting_interval.max(1) {
            return;
        }
        self.lighting_age = 0;
        self.injection.encode(device, queue, encoder, &self.volume, &self.voxelizer, self.sdf.as_ref(), &self.settings);
        self.volume.build_mips(encoder);
    }

    /// Record the probes' update (after the lighting), the grid around `eye`.
    pub(crate) fn encode_probes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, eye: Option<[f32; 3]>) {
        let (Some(probes), Some(sdf)) = (self.probes.as_mut(), self.sdf.as_ref()) else { return };
        probes.encode(device, queue, encoder, &self.volume, sdf, &self.voxelizer, &self.sky_source, eye);
    }
}
