use crate::math::Vec4;
use crate::cameras::Camera;
use crate::geometries::Vertex;
use crate::lights::{Light, LightUniforms, LIGHT_UNIFORM_BYTES};
use crate::materials::{ComputePass, Material};
use crate::objects::Scene;
use super::compute_batch::ComputeBatch;
use super::gbuffer::GBuffer;
use super::shared_layouts::SharedLayouts;

/// Device limits the renderer requests from the adapter.
#[derive(Debug, Clone, Default)]
pub enum RequiredLimits {
    /// WebGPU's default limits, which every adapter supports (for example 16 sampled textures
    /// and 8 storage buffers per shader stage, 4 bind groups).
    #[default]
    Default,
    /// Everything the adapter supports: more sampled textures and storage buffers per shader
    /// stage, larger textures and buffers. Query what was granted with `Renderer::limits()`.
    Adapter,
    /// Exactly these limits; device creation fails if the adapter cannot meet them. Start from
    /// `wgpu::Limits::default()` and raise what you need.
    Custom(wgpu::Limits),
}

impl RequiredLimits {
    /// The limits to request from an adapter that supports `adapter`.
    pub fn resolve(&self, adapter: &wgpu::Limits) -> wgpu::Limits {
        match self {
            RequiredLimits::Default => wgpu::Limits::default(),
            RequiredLimits::Adapter => adapter.clone(),
            RequiredLimits::Custom(limits) => limits.clone(),
        }
    }
}

/// Core WebGPU renderer configuration.
pub struct RendererConfig {
    pub width: u32,
    pub height: u32,
    pub device_pixel_ratio: f32,
    pub sample_count: u32,
    pub clear_color: Vec4,
    pub present_mode: wgpu::PresentMode,
    /// Device limits to request (WebGPU's defaults unless raised).
    pub required_limits: RequiredLimits,
    /// Require `FLOAT32_FILTERABLE` (linear sampling of r32float/rg32float/rgba32float textures,
    /// which the voxel GI distance field needs). Initialization fails on adapters without it,
    /// among them many phones' GPUs; pass `false` to run there without it. An adapter that has it
    /// gives it either way. Default `true`, as the TypeScript renderer's `requireFloat32Filterable`.
    pub require_float32_filterable: bool,
}

impl RendererConfig {
    /// The features to ask of a device, of those its adapter `offers`.
    ///
    /// Optional ones are requested only where they are offered, so devices without them still
    /// initialize. TIMESTAMP_QUERY lets apps time GPU passes (perf HUDs); the texture compression
    /// features let KTX2 textures stay block-compressed on the GPU; EXPERIMENTAL_RAY_QUERY
    /// (native: Vulkan, Metal, DX12 with DXC) lets the ray tracing grid trace in hardware
    /// (`rt::RtBackend`).
    fn features(&self, offers: wgpu::Features) -> wgpu::Features {
        let float32 = wgpu::Features::FLOAT32_FILTERABLE;
        let optional = float32 | wgpu::Features::TIMESTAMP_QUERY | crate::loaders::ktx2::CompressionSupport::FEATURES | wgpu::Features::EXPERIMENTAL_RAY_QUERY;
        let features = offers & optional;
        if self.require_float32_filterable { features | float32 } else { features }
    }
}

impl Default for RendererConfig {
    fn default() -> Self {
        Self {
            width: 800,
            height: 600,
            device_pixel_ratio: 1.0,
            sample_count: 4,
            clear_color: Vec4::new(0.0, 0.0, 0.0, 1.0),
            present_mode: wgpu::PresentMode::Fifo,
            required_limits: RequiredLimits::Default,
            require_float32_filterable: true,
        }
    }
}

/// A pass's cached render bundles: the visible static renderables (`is_bundled`), opaque then
/// transparent, so the dynamic ones can be drawn live between them; with occlusion culling, also
/// the second phase of the opaque ones culled in two phases (`DrawSet::Late`). `None` where there
/// was nothing to record.
struct SceneBundles {
    opaque: Option<wgpu::RenderBundle>,
    transmissive: Option<wgpu::RenderBundle>,
    transparent: Option<wgpu::RenderBundle>,
    late: Option<wgpu::RenderBundle>,
    /// The renderables recorded (`bundle_key`), and those culled in two phases; the bundles are
    /// re-recorded when either changes.
    key: (Vec<usize>, Vec<usize>),
}

/// Which of a pass's scene renderables a bundle, or the live draws of the dynamic ones, draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrawSet {
    /// The opaque renderables: with occlusion culling, the first phase, whose depth the pyramid is
    /// built from.
    Opaque,
    /// The transmissive renderables (`MaterialOptions::transmissive`), drawn after the GBuffer's
    /// background copy (both phases' instances).
    Transmissive,
    /// The transparent renderables (both phases' instances); they do not occlude.
    Transparent,
    /// Occlusion's second phase: the instances it found visible of the opaque renderables culled
    /// in two phases.
    Late,
}

impl DrawSet {
    fn includes(self, r: &crate::objects::Renderable) -> bool {
        match self {
            DrawSet::Opaque => !r.is_transparent() && !r.is_transmissive(),
            DrawSet::Transmissive => r.is_transmissive(),
            DrawSet::Transparent => r.is_transparent(),
            DrawSet::Late => !r.is_transparent() && !r.is_transmissive() && r.instance_culling.as_ref().is_some_and(|c| c.two_phase_in(MAIN_VIEW)),
        }
    }

    /// Draw `r` for the camera: its culled instances (the first phase's with occlusion), and
    /// for the transparent and late sets the second phase's.
    fn draw<'a>(self, enc: &mut impl wgpu::util::RenderEncoder<'a>, r: &'a crate::objects::Renderable) {
        if self != DrawSet::Late {
            draw_geometry(enc, r, MAIN_VIEW);
        }
        if self != DrawSet::Opaque {
            draw_late_geometry(enc, r, MAIN_VIEW);
        }
    }
}

/// The main GPU renderer.
/// Frames a shadow caster's fingerprint holds before the spot shadow maps cache it.
pub const SPOT_CACHE_STILL_FRAMES: u32 = 8;

/// What the spot shadow maps drew in a frame (`Renderer::spot_shadow_cache_stats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpotShadowCacheStats {
    /// Layers whose still casters' cache was drawn again, and the draws that took.
    pub layers_recached: u32,
    pub cached_draws: u32,
    /// Casters drawn live over the cache (or all of them, the cache off).
    pub live_draws: u32,
    /// Still casters the layers took from the cache without drawing them.
    pub kept: u32,
    /// Texels the layers took back from their cache (where moving casters were drawn the frame
    /// before, or all of a layer whose cache was drawn again).
    pub restored_texels: u32,
}

pub struct Renderer {
    pub config: RendererConfig,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
    adapter_info: Option<wgpu::AdapterInfo>,
    surface: Option<wgpu::Surface<'static>>,
    surface_config: Option<wgpu::SurfaceConfiguration>,
    presentation_format: wgpu::TextureFormat,
    /// `render_with_postprocessing` draws here instead of the surface (`set_frame_target`).
    frame_target: Option<wgpu::Texture>,
    // Depth texture for the canvas render path
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
    // MSAA color texture (if sample_count > 1)
    msaa_texture: Option<wgpu::Texture>,
    msaa_view: Option<wgpu::TextureView>,
    // Shared per-object matrix buffers (dynamic offset uniform)
    world_matrices_buf: Option<wgpu::Buffer>,
    normal_matrices_buf: Option<wgpu::Buffer>,
    world_matrices_staging: Vec<f32>,
    normal_matrices_staging: Vec<f32>,
    matrix_alignment: u32,
    last_object_count: usize,
    // Shared bind group layouts
    shared_layouts: Option<SharedLayouts>,
    // Mesh bind group (group 1) — dynamic offset into matrix buffers
    mesh_bind_group: Option<wgpu::BindGroup>,
    // Light uniform buffer (packed into camera bind group, binding 2)
    light_buf: Option<wgpu::Buffer>,
    light_uniforms: LightUniforms,
    // Shadow resources
    shadow_map: Option<crate::shadows::ShadowMap>,
    shadow_uniform_buf: Option<wgpu::Buffer>,
    shadow_bind_group: Option<wgpu::BindGroup>,
    shadow_comparison_sampler: Option<wgpu::Sampler>,
    shadow_dummy_depth_tex: Option<wgpu::Texture>,
    shadow_dummy_depth_view: Option<wgpu::TextureView>,
    cube_dummy_tex: Option<wgpu::Texture>,
    cube_dummy_view: Option<wgpu::TextureView>,
    cube_shadow_sampler: Option<wgpu::Sampler>,
    shadow_pipeline: Option<wgpu::RenderPipeline>,
    shadow_light_vp_bgl: Option<wgpu::BindGroupLayout>,
    shadow_light_vp_bg: Option<wgpu::BindGroup>,
    shadows_enabled: bool,
    // Cubemap shadow resources (point lights)
    cubemap_shadow_map: Option<crate::shadows::CubeMapShadowMap>,
    // Spot lights: storage buffer, shadow atlas and comparison sampler (group 3, bindings 5-7)
    spot_lights: crate::lights::spot_lights_gpu::SpotLightsGpu,
    spot_light_buf: Option<wgpu::Buffer>,
    spot_shadow_atlas: Option<crate::shadows::SpotShadowAtlas>,
    /// the still shadow casters kept in the atlas's cache (`set_spot_shadow_cache`), each caster's
    /// fingerprint and the frames it has held, and what the last frame drew
    spot_shadow_cache: bool,
    spot_casters: std::collections::HashMap<usize, (u64, u32)>,
    spot_cache_stats: SpotShadowCacheStats,
    spot_dummy_atlas_view: Option<wgpu::TextureView>,
    spot_shadow_sampler: Option<wgpu::Sampler>,
    // Cascaded sun/moon shadows (group 3, bindings 10-12), and a count-0 stand-in without them
    cascaded_shadows: Option<crate::shadows::CascadedShadowMap>,
    sky_occlusion: Option<crate::shadows::SkyOcclusion>,
    cascade_dummy_buf: Option<wgpu::Buffer>,
    // Clustered light lists (group 3, bindings 8-9)
    light_clusters: Option<crate::lights::light_clusters::LightClusters>,
    clustered_lights: bool,
    // GPU instance culling (renderables with `instance_culling`)
    cull_pipeline: Option<crate::culling::CullPipeline>,
    // occlusion culling; the views culled in two phases this frame (cull view indices: the
    // camera's, reflections'), the renderables culled in two phases in them, and those culled so
    // in the camera's (scene indices); and the culling statistics
    occlusion: crate::culling::Occlusion,
    occlusion_views: Vec<usize>,
    two_phase_any: Vec<usize>,
    two_phase: Vec<usize>,
    cull_stats: crate::culling::StatsReadback,
    // Cluster LOD: the cull's pipelines and view, and the error budget in pixels
    cluster_culling: Option<crate::clusters::ClusterCulling>,
    cluster_threshold: f32,
    shadow_cluster_error_scale: f32,
    /// This frame's cluster cuts: (scene index, cull view), sorted.
    cluster_cuts: Vec<(usize, usize)>,
    // the renderables the last frame drew on the cluster path (the bundles recorded them so)
    clustered: Vec<usize>,
    // Planar reflections, drawn after the shadow maps and before the main pass
    planar_reflections: Vec<crate::reflections::PlanarReflection>,
    // Render bundle caching (the static renderables; dynamic ones are drawn live)
    render_bundle: Option<SceneBundles>,
    gbuffer_bundle: Option<SceneBundles>,
    gbuffer_last_sample_count: u32,
    // Depth-copy pass (resolve MSAA depth for compute shaders)
    depth_copy_pipeline: Option<wgpu::RenderPipeline>,
    depth_copy_bgl: Option<wgpu::BindGroupLayout>,
    // Fraction of the surface size the post-processing path renders the scene at
    render_scale: f32,
    // Voxel GI of the scene's meshes (`enable_voxel_gi`)
    voxel_gi: Option<crate::gi::SceneVoxelGi>,
    // Voxel GI of an open scene's meshes, in a clipmap round the camera (`enable_voxel_clipmap`)
    voxel_clipmap: Option<crate::gi::SceneVoxelClipmap>,
    rt_grid: Option<crate::rt::SceneRtGrid>,
    // The sky the voxel GI sees past its volume and clipmap (`set_environment`)
    environment: Option<crate::environment::EnvironmentLighting>,
}

/// wgpu's environment variables with DX12 on DXC unless `WGPU_DX12_COMPILER` says otherwise.
/// wgpu's own default (`auto`) falls back to FXC without a word when it finds no DXC, and FXC
/// works 20 minutes on the path tracer's trace shader before failing (X4505); DXC takes 23 s.
#[cfg(not(target_arch = "wasm32"))]
fn native_instance_descriptor() -> wgpu::InstanceDescriptor {
    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    let compiler = &mut descriptor.backend_options.dx12.shader_compiler;
    match wgpu::Dx12Compiler::from_env() {
        None if cfg!(all(windows, target_env = "msvc", not(target_arch = "aarch64"))) => {
            *compiler = wgpu::Dx12Compiler::StaticDxc;
        }
        None => *compiler = wgpu::Dx12Compiler::default_dynamic_dxc(),
        Some(wgpu::Dx12Compiler::Fxc) if cfg!(windows) => log::warn!(
            "WGPU_DX12_COMPILER=fxc: DX12 compiles with FXC, which can take many minutes on large \
             shaders and fails on the path tracer's (X4505)"
        ),
        Some(_) => {}
    }
    descriptor
}

impl Renderer {
    pub fn new(config: RendererConfig) -> Self {
        Self {
            config,
            device: None,
            queue: None,
            adapter_info: None,
            surface: None,
            surface_config: None,
            presentation_format: wgpu::TextureFormat::Bgra8Unorm,
            frame_target: None,
            depth_texture: None,
            depth_view: None,
            msaa_texture: None,
            msaa_view: None,
            world_matrices_buf: None,
            normal_matrices_buf: None,
            world_matrices_staging: Vec::new(),
            normal_matrices_staging: Vec::new(),
            matrix_alignment: 256,
            last_object_count: 0,
            shared_layouts: None,
            mesh_bind_group: None,
            light_buf: None,
            light_uniforms: LightUniforms::new(),
            shadow_map: None,
            shadow_uniform_buf: None,
            shadow_bind_group: None,
            shadow_comparison_sampler: None,
            shadow_dummy_depth_tex: None,
            shadow_dummy_depth_view: None,
            cube_dummy_tex: None,
            cube_dummy_view: None,
            cube_shadow_sampler: None,
            shadow_pipeline: None,
            shadow_light_vp_bgl: None,
            shadow_light_vp_bg: None,
            shadows_enabled: false,
            cubemap_shadow_map: None,
            spot_lights: crate::lights::spot_lights_gpu::SpotLightsGpu::new(),
            spot_light_buf: None,
            spot_shadow_atlas: None,
            spot_shadow_cache: true,
            spot_casters: std::collections::HashMap::new(),
            spot_cache_stats: SpotShadowCacheStats::default(),
            spot_dummy_atlas_view: None,
            spot_shadow_sampler: None,
            cascaded_shadows: None,
            sky_occlusion: None,
            cascade_dummy_buf: None,
            light_clusters: None,
            clustered_lights: true,
            cull_pipeline: None,
            occlusion: crate::culling::Occlusion::new(),
            occlusion_views: Vec::new(),
            two_phase_any: Vec::new(),
            two_phase: Vec::new(),
            cull_stats: crate::culling::StatsReadback::new(),
            cluster_culling: None,
            cluster_threshold: 1.0,
            shadow_cluster_error_scale: 1.0,
            cluster_cuts: Vec::new(),
            clustered: Vec::new(),
            planar_reflections: Vec::new(),
            render_bundle: None,
            gbuffer_bundle: None,
            gbuffer_last_sample_count: 0,
            depth_copy_pipeline: None,
            depth_copy_bgl: None,
            render_scale: 1.0,
            voxel_gi: None,
            voxel_clipmap: None,
            rt_grid: None,
            environment: None,
        }
    }

    /// Create and initialize a Renderer from a wgpu `SurfaceTarget`.
    ///
    /// Handles `Instance`, `Surface`, and `Adapter` creation internally so that
    /// user code does not need to touch raw wgpu bootstrap.
    ///
    /// **Native (winit):**
    /// ```ignore
    /// let renderer = pollster::block_on(Renderer::create(config, window.clone()));
    /// ```
    ///
    /// **WASM (canvas):**
    /// ```ignore
    /// Initialize from an HTML canvas element (WASM only).
    /// ```ignore
    /// renderer.initialize_with_canvas(canvas).await;
    /// ```
    #[cfg(target_arch = "wasm32")]
    pub async fn initialize_with_canvas(&mut self, canvas: web_sys::HtmlCanvasElement) {
        self.initialize_with_target(wgpu::SurfaceTarget::Canvas(canvas)).await;
    }

    /// Initialize from an `OffscreenCanvas` (WASM only): a page's canvas handed to a worker
    /// with `transferControlToOffscreen`, so the renderer runs off the page's main thread.
    #[cfg(target_arch = "wasm32")]
    pub async fn initialize_with_offscreen_canvas(&mut self, canvas: web_sys::OffscreenCanvas) {
        self.initialize_with_target(wgpu::SurfaceTarget::OffscreenCanvas(canvas)).await;
    }

    /// Initialize the Renderer from a platform surface target.
    /// Handles Instance, Surface, Adapter, Device creation internally.
    ///
    /// Native: `renderer.initialize_with_target(window.clone()).await`
    /// WASM: `renderer.initialize_with_canvas(canvas).await`
    ///
    /// Natively it honours wgpu's environment variables: `WGPU_BACKEND` (for example `dx12`,
    /// `vulkan`, `metal`, `gl`), `WGPU_DX12_COMPILER` (`fxc`, `dxc`, `staticdxc`, `auto`),
    /// `WGPU_ADAPTER_NAME` and `WGPU_POWER_PREF`; unset, every backend, the default adapter and
    /// DX12 on DXC: the one built into kansei-core on Windows MSVC x64, elsewhere `dxcompiler.dll`
    /// beside the executable or on the PATH, without which DX12 is left out (logged as an error)
    /// rather than falling back to FXC. [`Renderer::adapter_info`] says which adapter it chose.
    pub async fn initialize_with_target(&mut self, target: impl Into<wgpu::SurfaceTarget<'static>>) {
        #[cfg(target_arch = "wasm32")]
        let descriptor = wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        };
        #[cfg(not(target_arch = "wasm32"))]
        let descriptor = native_instance_descriptor();
        #[cfg(windows)]
        let dynamic_dxc = descriptor.backends.contains(wgpu::Backends::DX12)
            && matches!(descriptor.backend_options.dx12.shader_compiler, wgpu::Dx12Compiler::DynamicDxc { .. });
        let instance = wgpu::Instance::new(descriptor);
        // wgpu drops a backend that fails to start with only a debug log
        #[cfg(windows)]
        if dynamic_dxc && instance.enumerate_adapters(wgpu::Backends::DX12).await.is_empty() {
            log::error!(
                "DX12 is unavailable: no adapter, most likely because dxcompiler.dll did not load \
                 (put it beside the executable, or set WGPU_DX12_COMPILER=fxc to accept FXC)"
            );
        }
        let surface = instance
            .create_surface(target)
            .expect("Failed to create surface");
        let adapter = wgpu::util::initialize_adapter_from_env_or_default(&instance, Some(&surface))
            .await
            .expect("No suitable GPU adapter found");
        self.initialize(surface, &adapter).await;
    }

    /// Low-level initialization with a pre-created surface and adapter.
    ///
    /// Prefer [`Renderer::create`] which handles Instance/Surface/Adapter
    /// creation automatically.
    #[doc(hidden)]
    pub async fn initialize(&mut self, surface: wgpu::Surface<'static>, adapter: &wgpu::Adapter) {
        self.adapter_info = Some(adapter.get_info());
        let (device, queue) = self.request_device(adapter).await;
        let surface_caps = surface.get_capabilities(adapter);
        let format = surface_caps.formats.iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        // Pick best available present mode: prefer requested, fallback to Mailbox, then Fifo
        let present_mode = if surface_caps.present_modes.contains(&self.config.present_mode) {
            self.config.present_mode
        } else if surface_caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            log::info!("PresentMode::{:?} not supported, using Mailbox", self.config.present_mode);
            wgpu::PresentMode::Mailbox
        } else {
            log::info!("Using PresentMode::Fifo (vsync)");
            wgpu::PresentMode::Fifo
        };
        log::info!("Present mode: {:?} (available: {:?})", present_mode, surface_caps.present_modes);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: self.config.width,
            height: self.config.height,
            present_mode,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        // a zero size (a window not laid out yet) is configured by the first resize to a real one
        if has_area(surface_config.width, surface_config.height) {
            surface.configure(&device, &surface_config);
        }

        self.presentation_format = format;
        self.initialize_resources(device, queue);
        self.surface = Some(surface);
        self.surface_config = Some(surface_config);
    }

    /// Initialize without a surface, for offscreen work: `render_to_gbuffer`, impostor bakes,
    /// tests. `render` needs a surface; `render_with_postprocessing` a surface or a frame target
    /// (`set_frame_target`).
    #[doc(hidden)]
    pub async fn initialize_headless(&mut self, adapter: &wgpu::Adapter) {
        self.adapter_info = Some(adapter.get_info());
        let (device, queue) = self.request_device(adapter).await;
        self.presentation_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        self.initialize_resources(device, queue);
    }

    async fn request_device(&self, adapter: &wgpu::Adapter) -> (wgpu::Device, wgpu::Queue) {
        let info = adapter.get_info();
        log::info!("adapter: {} ({:?}, driver {} {})", info.name, info.backend, info.driver, info.driver_info);
        let required_features = self.config.features(adapter.features());
        assert!(
            adapter.features().contains(required_features),
            "{} does not support FLOAT32_FILTERABLE; create the Renderer with `require_float32_filterable: false` to run without it \
             (features that filter 32-bit float textures, such as the voxel GI distance field, will not work)",
            info.name
        );
        let mut required_limits = self.config.required_limits.resolve(&adapter.limits());
        let experimental_features = if required_features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            // the acceleration structures' limits are 0 unless raised
            let a = adapter.limits();
            required_limits.max_blas_primitive_count = a.max_blas_primitive_count;
            required_limits.max_blas_geometry_count = a.max_blas_geometry_count;
            required_limits.max_tlas_instance_count = a.max_tlas_instance_count;
            required_limits.max_acceleration_structures_per_shader_stage = a.max_acceleration_structures_per_shader_stage;
            // SAFETY: wgpu's ray queries are experimental (their API may change, and may have
            // bugs); only the grid's hardware backend uses them, on the backends rt::RtBackend trusts
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Kansei Device"),
                required_features,
                required_limits,
                experimental_features,
                memory_hints: wgpu::MemoryHints::default(),
                ..Default::default()
            })
            .await
            .expect("Failed to create device");
        log::info!("texture compression: {:?}", crate::loaders::ktx2::CompressionSupport::of_device(&device));
        let limits = device.limits();
        log::info!(
            "device limits: {} sampled textures, {} samplers, {} storage buffers per shader stage; textures up to {}",
            limits.max_sampled_textures_per_shader_stage,
            limits.max_samplers_per_shader_stage,
            limits.max_storage_buffers_per_shader_stage,
            limits.max_texture_dimension_2d
        );
        (device, queue)
    }

    /// The renderer's own GPU resources on a new device.
    fn initialize_resources(&mut self, device: wgpu::Device, queue: wgpu::Queue) {
        self.matrix_alignment = device.limits().min_uniform_buffer_offset_alignment;
        self._create_depth_texture(&device);

        // Create shared bind group layouts
        let shared = SharedLayouts::new(&device);

        // Create light uniform buffer
        let light_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Renderer/Lights"),
            size: LIGHT_UNIFORM_BYTES as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Shadow resources — dummy depth texture + comparison sampler + uniform buffer
        let dummy_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Renderer/DummyDepth"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let dummy_depth_view = dummy_depth.create_view(&Default::default());

        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Renderer/ShadowSampler"),
            compare: Some(wgpu::CompareFunction::Less),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // Dummy cubemap distance texture (1x1x6 r32float)
        let cube_dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Renderer/DummyCubeShadow"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 6 },
            mip_level_count: 1, sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let cube_dummy_view = cube_dummy_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let cube_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Renderer/CubeShadowSampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let shadow_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Renderer/ShadowUniforms"),
            size: 96,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Spot lights: a fixed-capacity storage buffer (so bind groups never go stale), a 1x1
        // dummy atlas until spot shadows are enabled, and the atlas' comparison sampler
        let spot_light_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Renderer/SpotLights"),
            size: crate::lights::spot_lights_gpu::SPOT_LIGHTS_BUFFER_BYTES as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spot_dummy_atlas_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("Renderer/DummySpotShadowAtlas"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::shadows::SpotShadowAtlas::FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let spot_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Renderer/SpotShadowSampler"),
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        self.shared_layouts = Some(shared);
        self.light_buf = Some(light_buf);
        self.shadow_dummy_depth_tex = Some(dummy_depth);
        self.shadow_dummy_depth_view = Some(dummy_depth_view);
        self.shadow_comparison_sampler = Some(comparison_sampler);
        self.shadow_uniform_buf = Some(shadow_uniform_buf);
        self.cube_dummy_tex = Some(cube_dummy_tex);
        self.cube_dummy_view = Some(cube_dummy_view);
        self.cube_shadow_sampler = Some(cube_shadow_sampler);
        self.light_clusters = Some(crate::lights::light_clusters::LightClusters::new(&device, &spot_light_buf));
        // zero-initialised: cascade count 0, everything lit
        self.cascade_dummy_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Renderer/NoCascades"),
            size: 384,
            usage: wgpu::BufferUsages::UNIFORM,
            mapped_at_creation: false,
        }));
        self.spot_light_buf = Some(spot_light_buf);
        self.spot_dummy_atlas_view = Some(spot_dummy_atlas_view);
        self.spot_shadow_sampler = Some(spot_shadow_sampler);

        self.device = Some(device);
        self.queue = Some(queue);
        self.rebuild_shadow_bind_group();
    }

    /// (Re)create the shared shadow bind group (group 3) from the enabled shadow resources, with
    /// 1x1 dummies standing in for the others.
    fn rebuild_shadow_bind_group(&mut self) {
        let device = self.device.as_ref().unwrap();
        let shared = self.shared_layouts.as_ref().unwrap();
        // the cascaded map's widest cascade stands in for the single directional map
        let dir_view = self
            .cascaded_shadows
            .as_ref()
            .map(|c| &c.far_view)
            .or_else(|| self.shadow_map.as_ref().and_then(|sm| sm.depth_view.as_ref()))
            .unwrap_or_else(|| self.shadow_dummy_depth_view.as_ref().unwrap());
        let (cascade_view, cascade_buf) = match &self.cascaded_shadows {
            Some(c) => (&c.array_view, &c.uniform),
            None => (self.spot_dummy_atlas_view.as_ref().unwrap(), self.cascade_dummy_buf.as_ref().unwrap()),
        };
        let cube_view = self
            .cubemap_shadow_map
            .as_ref()
            .map(|c| &c.distance_view)
            .unwrap_or_else(|| self.cube_dummy_view.as_ref().unwrap());
        let spot_view = self
            .spot_shadow_atlas
            .as_ref()
            .map(|a| &a.array_view)
            .unwrap_or_else(|| self.spot_dummy_atlas_view.as_ref().unwrap());
        let view = wgpu::BindingResource::TextureView;
        let sampler = wgpu::BindingResource::Sampler;
        let clusters = self.light_clusters.as_ref().unwrap();
        self.shadow_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Renderer/ShadowBG"),
            layout: &shared.shadow_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view(dir_view) },
                wgpu::BindGroupEntry { binding: 1, resource: sampler(self.shadow_comparison_sampler.as_ref().unwrap()) },
                wgpu::BindGroupEntry { binding: 2, resource: self.shadow_uniform_buf.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: view(cube_view) },
                wgpu::BindGroupEntry { binding: 4, resource: sampler(self.cube_shadow_sampler.as_ref().unwrap()) },
                wgpu::BindGroupEntry { binding: 5, resource: view(spot_view) },
                wgpu::BindGroupEntry { binding: 6, resource: self.spot_light_buf.as_ref().unwrap().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: sampler(self.spot_shadow_sampler.as_ref().unwrap()) },
                wgpu::BindGroupEntry { binding: 8, resource: clusters.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: clusters.lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: view(cascade_view) },
                wgpu::BindGroupEntry { binding: 11, resource: cascade_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: sampler(self.spot_shadow_sampler.as_ref().unwrap()) },
            ],
        }));
        self.sync_voxel_gi_shadows();
        self.invalidate_bundle();
    }

    /// Make a renderable drawable into the GBuffer's targets: its geometry and instance buffers
    /// uploaded, its material's bind group and GBuffer pipeline (`sample_count`) made.
    pub(crate) fn prepare_for_gbuffer(&self, r: &mut crate::objects::Renderable, sample_count: u32) {
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        if !r.geometry.initialized {
            r.geometry.initialize(device);
        }
        if let Some(g) = r.shadow_geometry.as_mut().filter(|g| !g.initialized) {
            g.initialize(device);
        }
        for cb in &mut r.geometry.instance_buffers {
            cb.ensure_ready(device, queue);
        }
        r.material.ensure_bindables_initialized(self);
        r.material.initialize(device, self.shared_layouts.as_ref().unwrap());
        let instance_layouts: Vec<_> = r.geometry.instance_buffers.iter().filter_map(|cb| cb.vertex_layout()).collect();
        let layouts: Vec<_> = std::iter::once(Vertex::LAYOUT).chain(instance_layouts.iter().map(|il| il.as_layout())).collect();
        r.material.get_pipeline(device, &layouts, &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, sample_count);
    }

    /// Cluster LOD's error budget (`Renderable::clusters`), in pixels at the render size: each
    /// cluster drawn is the coarsest whose simplification error the camera sees under it. 1 by
    /// default; 0 draws the full mesh.
    /// The triangles `r`'s cluster LOD cuts (`Renderable::clusters`) drew in the camera's view
    /// and in all its views together (the camera's, the shadow maps', the grid's...), as the cull's
    /// counts last read back (a few frames late); `None` before a reading or without clusters.
    pub fn cluster_triangles(&self, r: &crate::objects::Renderable) -> Option<(u32, u32)> {
        let id = r.clusters.as_ref()?.gpu.as_ref()?.id;
        let counts = self.cluster_culling.as_ref()?.counts();
        let mine: Vec<(u32, u32)> = counts.iter().filter(|((c, _), _)| *c == id).map(|((_, view), (_, triangles))| (*view, *triangles)).collect();
        (!mine.is_empty()).then(|| (mine.iter().filter(|(v, _)| *v as usize == MAIN_VIEW).map(|(_, t)| t).sum(), mine.iter().map(|(_, t)| t).sum()))
    }

    /// Every cluster LOD cut's triangles as `cluster_triangles` gives them: (the camera's view,
    /// all views).
    pub fn cluster_triangles_total(&self) -> (u32, u32) {
        let Some(culling) = self.cluster_culling.as_ref() else { return (0, 0) };
        culling.counts().iter().fold((0, 0), |(main, all), ((_, view), (_, t))| (main + if *view as usize == MAIN_VIEW { *t } else { 0 }, all + t))
    }

    pub fn set_cluster_error_threshold(&mut self, pixels: f32) {
        self.cluster_threshold = pixels.max(0.0);
    }

    pub fn cluster_error_threshold(&self) -> f32 {
        self.cluster_threshold
    }

    /// How much coarser than the camera's the shadow maps' cluster cuts are (spot lights and
    /// cascades): their budget is the error threshold times this (1 by default).
    pub fn set_shadow_cluster_error_scale(&mut self, scale: f32) {
        self.shadow_cluster_error_scale = scale.max(0.0);
    }

    pub fn shadow_cluster_error_scale(&self) -> f32 {
        self.shadow_cluster_error_scale
    }

    /// Make `r`'s cluster pipeline for a pass's targets, or drop its cluster LOD with a warning
    /// when the cluster path can't draw it: it keeps the ordinary path.
    fn prepare_cluster_pipeline(&self, r: &mut crate::objects::Renderable, color_formats: &[wgpu::TextureFormat], depth_format: wgpu::TextureFormat, sample_count: u32) {
        if r.clusters.is_none() {
            return;
        }
        let first = r.geometry.instance_buffers.first();
        let problem = if r.geometry.instance_buffers.len() > 1 {
            Some("more than one instance buffer".to_string())
        } else if first.is_some_and(|cb| cb.vertex_layout().is_none_or(|l| l.stride % 4 != 0)) {
            Some("an instance buffer without a vertex layout of whole words".to_string())
        } else if r.instance_culling.is_none() && first.is_some_and(|cb| cb.gpu_buffer().is_some_and(|b| !b.usage().contains(wgpu::BufferUsages::STORAGE))) {
            Some("an instance buffer without STORAGE usage (and no InstanceCulling)".to_string())
        } else {
            let layout = first.and_then(|cb| cb.vertex_layout());
            r.material.get_cluster_pipeline(self.device.as_ref().unwrap(), self.shared_layouts.as_ref().unwrap(), layout.as_ref(), color_formats, depth_format, sample_count).err()
        };
        if let Some(problem) = problem {
            log::warn!("{}: no cluster LOD ({problem}); drawn as is", r.material.label);
            r.clusters = None;
        }
    }

    /// Make `r`'s cluster depth pipelines for the shadow passes it casts into (the spot atlas;
    /// the cascades and the sky's top-down view), or drop its cluster LOD with a warning when the
    /// cluster path can't draw it.
    fn prepare_cluster_depth_pipelines(&self, r: &mut crate::objects::Renderable, spot: bool, cascades: bool) {
        if r.clusters.is_none() || !r.cast_shadow {
            return;
        }
        let layout = r.geometry.instance_buffers.first().and_then(|cb| cb.vertex_layout());
        let (device, shared) = (self.device.as_ref().unwrap(), self.shared_layouts.as_ref().unwrap());
        let targets = [(spot, crate::shadows::SpotShadowAtlas::FORMAT, crate::shadows::SpotShadowAtlas::DEPTH_BIAS), (cascades, crate::shadows::CascadedShadowMap::FORMAT, crate::shadows::CascadedShadowMap::DEPTH_BIAS)];
        for (_, format, bias) in targets.into_iter().filter(|t| t.0) {
            if let Err(problem) = r.material.get_cluster_depth_pipeline(device, shared, layout.as_ref(), format, bias) {
                log::warn!("{}: no cluster LOD ({problem}); drawn as is", r.material.label);
                r.clusters = None;
                return;
            }
        }
    }

    /// Whether the passes find renderable `index`'s cluster cut for cull view `view` this frame.
    #[cfg(test)]
    pub(crate) fn has_cluster_cut(&self, scene: &Scene, index: usize, view: usize) -> bool {
        scene.get_renderable(index).is_some_and(|r| cluster_cut(&self.cluster_cuts, r, index, view).is_some())
    }

    /// Make `r`'s cluster velocity pipeline when its material writes motion vectors, or drop its
    /// cluster LOD with a warning when the cluster path can't draw it.
    fn prepare_cluster_velocity_pipeline(&self, r: &mut crate::objects::Renderable) {
        if r.clusters.is_none() || !r.material.options.outputs_velocity {
            return;
        }
        let layout = r.geometry.instance_buffers.first().and_then(|cb| cb.vertex_layout());
        if let Err(problem) = r.material.get_cluster_velocity_pipeline(self.device.as_ref().unwrap(), self.shared_layouts.as_ref().unwrap(), layout.as_ref()) {
            log::warn!("{}: no cluster LOD ({problem}); drawn as is", r.material.label);
            r.clusters = None;
        }
    }

    /// The lights uniform (group 1, binding 2 of every camera).
    pub(crate) fn light_buffer(&self) -> &wgpu::Buffer {
        self.light_buf.as_ref().expect("renderer initialized")
    }

    /// The shadows and lights bind group (group 3).
    pub(crate) fn shadow_bind_group(&self) -> &wgpu::BindGroup {
        self.shadow_bind_group.as_ref().expect("renderer initialized")
    }

    /// Returns a reference to the underlying wgpu device.
    ///
    /// Prefer using higher-level APIs (e.g. `material.set_uniform_bindable()`)
    /// instead of accessing the device directly. This accessor will be removed
    /// in a future release once all subsystems manage their own GPU resources.
    #[doc(hidden)]
    pub fn device(&self) -> &wgpu::Device {
        self.device.as_ref().expect("Renderer not initialized")
    }

    /// Returns a reference to the underlying wgpu queue.
    ///
    /// Prefer using higher-level APIs instead of accessing the queue directly.
    /// This accessor will be removed in a future release.
    #[doc(hidden)]
    /// The limits the device was created with (see `RendererConfig::required_limits`).
    pub fn limits(&self) -> wgpu::Limits {
        self.device().limits()
    }

    /// The block-compressed texture formats the device can sample, which decide what KTX2
    /// textures transcode to (`loaders::ktx2::transcode`).
    pub fn compression_support(&self) -> crate::loaders::ktx2::CompressionSupport {
        crate::loaders::ktx2::CompressionSupport::of_device(self.device())
    }

    pub fn queue(&self) -> &wgpu::Queue {
        self.queue.as_ref().expect("Renderer not initialized")
    }

    pub fn shared_layouts(&self) -> &SharedLayouts {
        self.shared_layouts.as_ref().expect("Renderer not initialized")
    }

    pub(crate) fn raw_device(&self) -> &wgpu::Device {
        self.device()
    }

    pub(crate) fn raw_queue(&self) -> &wgpu::Queue {
        self.queue()
    }

    pub fn create_command_encoder(&self, desc: &wgpu::CommandEncoderDescriptor) -> wgpu::CommandEncoder {
        self.device().create_command_encoder(desc)
    }

    pub fn submit(&self, command_buffers: impl IntoIterator<Item = wgpu::CommandBuffer>) {
        self.queue().submit(command_buffers);
    }

    /// Create a 2D RGBA texture from raw bytes, ready for use as a material binding.
    /// The texture is initialized on the GPU and the data is uploaded immediately.
    pub fn create_texture_from_rgba(&self, label: &str, width: u32, height: u32, data: &[u8]) -> crate::buffers::Texture {
        let device = self.device();
        let queue = self.queue();
        let mut tex = crate::buffers::Texture::new_2d(
            label, width, height,
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        tex.initialize(device);
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex.gpu_texture().unwrap(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: None,
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        tex
    }

    /// Create a linear-filtering sampler for texture sampling.
    pub fn create_sampler_linear(&self) -> wgpu::Sampler {
        self.device().create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        })
    }

    /// Build a material's bind group using this renderer's shared layouts.
    /// Convenience wrapper so user code doesn't need to access `device()` or
    /// `shared_layouts()` directly.
    pub fn build_material_bind_group(
        &self,
        material: &mut Material,
        resources: &[(u32, crate::materials::BindingResource)],
    ) {
        material.create_bind_group(self.device(), self.shared_layouts(), resources);
    }

    pub fn compute(&self, pass: &ComputePass, workgroups_x: u32, workgroups_y: u32, workgroups_z: u32) {
        ComputeBatch::submit(self.device(), self.queue(), &[(pass, workgroups_x, workgroups_y, workgroups_z)]);
    }

    pub fn compute_batch(&self, passes: &[(&ComputePass, u32, u32, u32)]) {
        ComputeBatch::submit(self.device(), self.queue(), passes);
    }

    pub fn presentation_format(&self) -> wgpu::TextureFormat {
        self.presentation_format
    }

    /// The adapter the renderer runs on: its name, backend (Vulkan, DX12, Metal, BrowserWebGpu…),
    /// device type and driver.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        self.adapter_info.as_ref().expect("Renderer not initialized")
    }

    pub fn surface(&self) -> Option<&wgpu::Surface<'static>> {
        self.surface.as_ref()
    }

    /// The surface's next texture to draw a frame into, or `None` to skip the frame: without a
    /// surface, at a zero size (a minimised window), while the window is occluded or the
    /// surface timed out, and when it is outdated or lost, which configures it again for the
    /// next frame. The render paths skip their frame the same way; a frame drawn by hand
    /// presents this texture.
    pub fn acquire_surface_texture(&self) -> Option<wgpu::SurfaceTexture> {
        let (surface, config) = (self.surface.as_ref()?, self.surface_config.as_ref()?);
        if !has_area(config.width, config.height) {
            return None;
        }
        match surface_frame(surface.get_current_texture()) {
            Ok(texture) => Some(texture),
            Err(SurfaceSkip::Wait) => None,
            Err(SurfaceSkip::Reconfigure) => {
                log::info!("surface outdated or lost: configured again at {}x{}", config.width, config.height);
                surface.configure(self.device.as_ref()?, config);
                None
            }
            Err(SurfaceSkip::Invalid) => {
                log::warn!("surface texture: validation error; frame skipped");
                None
            }
        }
    }

    /// Draw the frames of `render_with_postprocessing` into a texture instead of the surface
    /// (None, the default: the surface): stills, frame sequences and tests from a renderer
    /// without a window (`initialize_headless`), through the whole chain with its histories, one
    /// call a frame as on screen. The texture is of `presentation_format()`, the renderer's size
    /// (`width()` x `height()`) and RENDER_ATTACHMENT usage (with COPY_SRC to read it back).
    pub fn set_frame_target(&mut self, target: Option<wgpu::Texture>) {
        self.frame_target = target;
    }

    pub fn frame_target(&self) -> Option<&wgpu::Texture> {
        self.frame_target.as_ref()
    }

    pub fn width(&self) -> u32 { self.config.width }
    pub fn height(&self) -> u32 { self.config.height }

    /// Render the scene at `scale` times the surface size (clamped to 0.25..=1) in
    /// `render_with_postprocessing`. The GBuffer and every scene pass run at `render_size()`;
    /// the post-processing chain's upscaler (`TemporalAAEffect`) reconstructs the surface size
    /// from the jittered frames, and the effects after it run at the surface size. Without an
    /// upscaler in the chain the blit stretches the image to the surface.
    pub fn set_render_scale(&mut self, scale: f32) {
        self.render_scale = if scale.is_finite() { scale.clamp(0.25, 1.0) } else { 1.0 };
    }

    pub fn render_scale(&self) -> f32 {
        self.render_scale
    }

    /// The size the post-processing path renders the scene at: the surface size times the
    /// render scale, rounded.
    pub fn render_size(&self) -> (u32, u32) {
        scaled_size(self.config.width, self.config.height, self.render_scale)
    }

    /// The surface and the canvas path's targets to `width` x `height`, the window's size in
    /// physical pixels (or less: Metal stretches a smaller drawable over its layer). At a zero
    /// size (a minimised window) the surface keeps its last configuration and frames are
    /// skipped until a resize to a real size.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width;
        self.config.height = height;
        if self.device.is_none() || !has_area(width, height) { return; }
        // Configure surface
        if let (Some(ref surface), Some(ref mut config)) = (&self.surface, &mut self.surface_config) {
            config.width = width;
            config.height = height;
            surface.configure(self.device.as_ref().unwrap(), config);
        }
        // Recreate depth/MSAA (separate borrow scope)
        self._recreate_size_dependent();
    }

    fn _recreate_size_dependent(&mut self) {
        let w = self.config.width;
        let h = self.config.height;
        let sc = self.config.sample_count;
        let fmt = self.presentation_format;
        let device = self.device.as_ref().unwrap();

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Renderer/Depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: sc,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24Plus,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
        });
        self.depth_view = Some(tex.create_view(&Default::default()));
        self.depth_texture = Some(tex);

        if sc > 1 {
            let msaa = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Renderer/MSAA"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1, sample_count: sc,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT, view_formats: &[],
            });
            self.msaa_view = Some(msaa.create_view(&Default::default()));
            self.msaa_texture = Some(msaa);
        }
    }

    fn _create_depth_texture(&mut self, device: &wgpu::Device) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Renderer/Depth"),
            size: wgpu::Extent3d {
                width: self.config.width.max(1),
                height: self.config.height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: self.config.sample_count,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24Plus,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.depth_view = Some(tex.create_view(&Default::default()));
        self.depth_texture = Some(tex);

        if self.config.sample_count > 1 {
            let msaa = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Renderer/MSAA"),
                size: wgpu::Extent3d {
                    width: self.config.width.max(1),
                    height: self.config.height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: self.config.sample_count,
                dimension: wgpu::TextureDimension::D2,
                format: self.presentation_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.msaa_view = Some(msaa.create_view(&Default::default()));
            self.msaa_texture = Some(msaa);
        }
    }

    /// Ensure shared per-object matrix buffers are large enough.
    fn _ensure_matrix_buffers(&mut self, count: usize) {
        if count <= self.last_object_count && self.world_matrices_buf.is_some() {
            return;
        }
        let device = self.device.as_ref().unwrap();
        let alignment = self.matrix_alignment as usize;
        let floats_per_slot = alignment / 4;
        let total_floats = count * floats_per_slot;
        let total_bytes = (total_floats * 4) as u64;

        self.world_matrices_staging.resize(total_floats, 0.0);
        self.normal_matrices_staging.resize(total_floats, 0.0);

        let world_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Renderer/WorldMatrices"),
            size: total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let normal_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Renderer/NormalMatrices"),
            size: total_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Rebuild mesh bind group (group 1) to point at the new buffers
        let shared = self.shared_layouts.as_ref().unwrap();
        self.mesh_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Renderer/MeshBG"),
            layout: &shared.mesh_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &normal_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(64),
                    }),
                },
                // world matrix, then last frame's (for motion vectors): shaders may declare
                // either a mat4x4 or `KanseiMeshTransforms` (cameras::MOTION_VECTORS_WGSL)
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &world_buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(128),
                    }),
                },
            ],
        }));

        self.world_matrices_buf = Some(world_buf);
        self.normal_matrices_buf = Some(normal_buf);
        self.last_object_count = count;

        // Bind group changed — cached bundles are stale
        self.render_bundle = None;
        self.gbuffer_bundle = None;
    }

    /// Invalidate all cached render bundles.
    ///
    /// Call this when scene objects are added/removed, materials change,
    /// or shadow resources are recreated.
    pub fn invalidate_bundle(&mut self) {
        self.render_bundle = None;
        self.gbuffer_bundle = None;
    }

    /// Record the scene's static renderables for a pass into its opaque and transparent bundles,
    /// and the second occlusion phase's when `key.1` (the two-phase renderables) is not empty.
    fn build_scene_bundles(
        &self,
        scene: &Scene,
        camera: &Camera,
        color_formats: &[wgpu::TextureFormat],
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        key: (Vec<usize>, Vec<usize>),
    ) -> SceneBundles {
        let bundle = |set| self.build_render_bundle(scene, camera, color_formats, depth_format, sample_count, set);
        let late = if key.1.is_empty() { None } else { bundle(DrawSet::Late) };
        SceneBundles { opaque: bundle(DrawSet::Opaque), transmissive: bundle(DrawSet::Transmissive), transparent: bundle(DrawSet::Transparent), late, key }
    }

    /// Pre-record the draws of the visible static renderables (`is_bundled`) of `set` into a
    /// reusable `RenderBundle`; `None` when none of them is drawn.
    fn build_render_bundle(
        &self,
        scene: &Scene,
        camera: &Camera,
        color_formats: &[wgpu::TextureFormat],
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        set: DrawSet,
    ) -> Option<wgpu::RenderBundle> {
        let device = self.device.as_ref().unwrap();
        let alignment = self.matrix_alignment;

        let formats: Vec<Option<wgpu::TextureFormat>> =
            color_formats.iter().map(|f| Some(*f)).collect();
        let mut encoder =
            device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: Some("RenderBundle"),
                color_formats: &formats,
                depth_stencil: Some(wgpu::RenderBundleDepthStencil {
                    format: depth_format,
                    depth_read_only: false,
                    stencil_read_only: true,
                }),
                sample_count,
                multiview: None,
            });

        // Set camera bind group (group 1) — same for all objects
        encoder.set_bind_group(1, camera.bind_group().unwrap(), &[]);

        // Set shadow bind group (group 3) — same for all objects
        if let Some(ref bg) = self.shadow_bind_group {
            encoder.set_bind_group(3, bg, &[]);
        }

        // State tracking for dedup
        let mut current_pipeline_ptr: usize = 0;
        let mut current_material_bg_ptr: usize = 0;
        let mut draws = 0;

        for scene_idx in scene.ordered_indices() {
            let r = match scene.get_renderable(scene_idx) {
                Some(r) => r,
                None => continue,
            };
            if !r.visible || !r.geometry.initialized || !is_bundled(r) || !set.includes(r) {
                continue;
            }

            // Get pipeline
            let num_vb = 1 + r.geometry.instance_buffers.len();
            let key = crate::materials::PipelineKey {
                color_formats: color_formats.to_vec(),
                depth_format,
                sample_count,
                num_vertex_buffers: num_vb,
            };
            // the camera's cluster draw where the renderable has one, else its geometry's
            let cluster = CameraClusterDraw::of(r, &key);
            let Some(pipeline) = cluster.map(|c| c.pipeline).or_else(|| r.material.pipeline_cache.get(&key)) else { continue };

            // Set pipeline (skip if same)
            let pipeline_ptr = pipeline as *const _ as usize;
            if pipeline_ptr != current_pipeline_ptr {
                encoder.set_pipeline(pipeline);
                current_pipeline_ptr = pipeline_ptr;
                current_material_bg_ptr = 0; // reset material bg tracking
            }

            // Set material bind group (group 0, skip if same)
            if let Some(bg) = r.material.bind_group() {
                let bg_ptr = bg as *const _ as usize;
                if bg_ptr != current_material_bg_ptr {
                    encoder.set_bind_group(0, bg, &[]);
                    current_material_bg_ptr = bg_ptr;
                }
            }

            // Set mesh bind group (group 2) with dynamic offsets, then the vertex/index buffers and
            // the draw (the camera's culled instances, if culled; the cut, with cluster LOD)
            let offset = mesh_offset(scene_idx, alignment);
            match cluster {
                Some(cluster) => cluster.draw(&mut encoder, set, offset),
                None => {
                    encoder.set_bind_group(2, self.mesh_bind_group.as_ref().unwrap(), &[offset, offset]);
                    set.draw(&mut encoder, r);
                }
            }
            draws += 1;
        }

        (draws > 0).then(|| encoder.finish(&Default::default()))
    }

    /// Draw the visible dynamic renderables (`Renderable::dynamic`) of `set` directly in a live
    /// render pass, after the bundle of the same set.
    /// They are never recorded into a bundle, so each frame's draw reads the matrices uploaded
    /// for that frame.
    #[allow(clippy::too_many_arguments)]
    fn draw_dynamic_renderables<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &'a Scene,
        camera: &'a Camera,
        color_formats: &[wgpu::TextureFormat],
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        set: DrawSet,
    ) {
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        // executing a bundle clears the pass's state: bind the shared groups again
        let mut shared_bound = false;
        for scene_idx in scene.ordered_indices() {
            let Some(r) = scene.get_renderable(scene_idx) else { continue };
            if !r.visible || !r.dynamic || !r.geometry.initialized || r.geometry.is_indirect() || !set.includes(r) {
                continue;
            }
            let key = crate::materials::PipelineKey {
                color_formats: color_formats.to_vec(),
                depth_format,
                sample_count,
                num_vertex_buffers: 1 + r.geometry.instance_buffers.len(),
            };
            let cluster = CameraClusterDraw::of(r, &key);
            let Some(pipeline) = cluster.map(|c| c.pipeline).or_else(|| r.material.pipeline_cache.get(&key)) else { continue };
            if !shared_bound {
                pass.set_bind_group(1, camera.bind_group().unwrap(), &[]);
                if let Some(bg) = &self.shadow_bind_group {
                    pass.set_bind_group(3, bg, &[]);
                }
                shared_bound = true;
            }
            pass.set_pipeline(pipeline);
            if let Some(bg) = r.material.bind_group() {
                pass.set_bind_group(0, bg, &[]);
            }
            let offset = mesh_offset(scene_idx, self.matrix_alignment);
            match cluster {
                Some(cluster) => cluster.draw(pass, set, offset),
                None => {
                    pass.set_bind_group(2, mesh_bg, &[offset, offset]);
                    set.draw(pass, r);
                }
            }
        }
    }

    /// Draw `sets` of a pass's scene renderables (all but the indirect ones): for each, its cached
    /// bundle and then its dynamic renderables, drawn live.
    #[allow(clippy::too_many_arguments)]
    fn draw_scene_renderables<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        bundles: &'a SceneBundles,
        scene: &'a Scene,
        camera: &'a Camera,
        color_formats: &[wgpu::TextureFormat],
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
        sets: &[DrawSet],
    ) {
        for &set in sets {
            let bundle = match set {
                DrawSet::Opaque => &bundles.opaque,
                DrawSet::Transmissive => &bundles.transmissive,
                DrawSet::Transparent => &bundles.transparent,
                DrawSet::Late => &bundles.late,
            };
            if let Some(bundle) = bundle {
                pass.execute_bundles(std::iter::once(bundle));
            }
            self.draw_dynamic_renderables(pass, scene, camera, color_formats, depth_format, sample_count, set);
        }
    }

    /// Draw indirect renderables (GPU-driven geometry like marching cubes)
    /// directly in a live render pass. Called after executing the render bundle.
    fn draw_indirect_renderables<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        scene: &'a Scene,
        camera: &'a Camera,
        color_formats: &[wgpu::TextureFormat],
        depth_format: wgpu::TextureFormat,
        sample_count: u32,
    ) {
        let alignment = self.matrix_alignment;

        pass.set_bind_group(1, camera.bind_group().unwrap(), &[]);
        if let Some(ref bg) = self.shadow_bind_group {
            pass.set_bind_group(3, bg, &[]);
        }

        for scene_idx in scene.ordered_indices() {
            let r = match scene.get_renderable(scene_idx) {
                Some(r) => r,
                None => continue,
            };
            if !r.visible || !r.geometry.initialized || !r.geometry.is_indirect() {
                continue;
            }

            let num_vb = 1 + r.geometry.instance_buffers.len();
            let key = crate::materials::PipelineKey {
                color_formats: color_formats.to_vec(),
                depth_format,
                sample_count,
                num_vertex_buffers: num_vb,
            };
            let pipeline = match r.material.pipeline_cache.get(&key) {
                Some(p) => p,
                None => {
                    log::warn!("Indirect renderable '{}' missing pipeline for key {:?}",
                        r.geometry.label, key);
                    continue;
                }
            };

            pass.set_pipeline(pipeline);

            if let Some(bg) = r.material.bind_group() {
                pass.set_bind_group(0, bg, &[]);
            }

            let offset = mesh_offset(scene_idx, alignment);
            pass.set_bind_group(2, self.mesh_bind_group.as_ref().unwrap(), &[offset, offset]);
            pass.set_vertex_buffer(0, r.geometry.active_vertex_buffer().unwrap().slice(..));
            pass.set_index_buffer(
                r.geometry.active_index_buffer().unwrap().slice(..),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed_indirect(
                r.geometry.active_indirect_buffer().unwrap(),
                0,
            );
        }
    }

    /// Upload camera + per-object matrices to GPU.
    fn upload_all(&mut self, scene: &Scene, camera: &Camera) {
        let queue = self.queue.as_ref().unwrap();

        // Upload camera matrices (camera owns its buffers)
        camera.upload(queue);

        // Upload lights
        let lights_vec: Vec<&Light> = scene.lights().collect();
        self.light_uniforms.pack_refs(&lights_vec);
        if let Some(ref buf) = self.light_buf {
            queue.write_buffer(buf, 0, self.light_uniforms.as_bytes());
        }
        let (spot_layers, spot_resolution) = self.spot_shadow_atlas.as_ref().map(|a| (a.layers, a.resolution)).unwrap_or((0, 0));
        self.spot_lights.pack(scene.lights(), spot_layers, spot_resolution);
        if let Some(ref buf) = self.spot_light_buf {
            queue.write_buffer(buf, 0, self.spot_lights.as_bytes());
        }

        // Upload per-object matrices: a slot per scene child, at its scene index (`mesh_offset`)
        let count = scene.children_len();
        self._ensure_matrix_buffers(count);

        let alignment = self.matrix_alignment as usize;
        debug_assert!(alignment >= 128, "mesh slots hold two matrices");
        write_mesh_slots(scene, &mut self.world_matrices_staging, &mut self.normal_matrices_staging, alignment / 4);

        let queue = self.queue.as_ref().unwrap();
        if !scene.is_empty() {
            if let Some(ref buf) = self.world_matrices_buf {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.world_matrices_staging));
            }
            if let Some(ref buf) = self.normal_matrices_buf {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&self.normal_matrices_staging));
            }
        }
    }

    /// Upload all scene object matrices to shared GPU buffers.
    /// Public wrapper around upload_all for backward compatibility.
    pub fn upload_matrices(&mut self, scene: &Scene, camera: &Camera) {
        self.upload_all(scene, camera);
    }

    /// Enable directional shadow mapping.
    pub fn enable_shadows(&mut self, resolution: u32) {
        let device = self.device.as_ref().unwrap();
        let mut sm = crate::shadows::ShadowMap::new(resolution);
        sm.initialize(device);

        let shared = self.shared_layouts.as_ref().unwrap();

        // Shadow pipeline (depth-only, no fragment)
        let shadow_light_vp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Shadow/LightVPBGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Shadow/PipelineLayout"),
            bind_group_layouts: &[Some(&shadow_light_vp_bgl), Some(&shared.camera_bgl), Some(&shared.mesh_bgl)],
            immediate_size: 0,
        });

        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Shadow/Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/shadow_vs.wgsl").into()),
        });

        self.shadow_pipeline = Some(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Shadow/Pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("shadow_vs"),
                buffers: &[Some(crate::geometries::Vertex::LAYOUT)],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        }));

        // Light VP bind group
        self.shadow_light_vp_bg = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadow/LightVPBG"),
            layout: &shadow_light_vp_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sm.light_vp_buf.as_ref().unwrap().as_entire_binding(),
            }],
        }));

        self.shadow_light_vp_bgl = Some(shadow_light_vp_bgl);
        self.shadow_map = Some(sm);
        self.shadows_enabled = true;
        self.rebuild_shadow_bind_group();
    }

    /// The directional shadow map, once `enable_shadows` has been called.
    pub fn shadow_map(&self) -> Option<&crate::shadows::ShadowMap> {
        self.shadow_map.as_ref()
    }

    /// The point-light cube shadow atlas, once `enable_point_shadows` has been called.
    pub fn cubemap_shadow_map(&self) -> Option<&crate::shadows::CubeMapShadowMap> {
        self.cubemap_shadow_map.as_ref()
    }

    /// Enable cubemap shadow mapping for point lights.
    pub fn enable_point_shadows(&mut self, resolution: u32, max_lights: u32) {
        let csm = crate::shadows::CubeMapShadowMap::new(self, resolution, max_lights);

        self.cubemap_shadow_map = Some(csm);
        self.rebuild_shadow_bind_group();
    }

    /// Enable cascaded shadow maps for the scene's first directional light, when it has
    /// `cast_shadow` (the sun, or the moon at night): stable cascades, drawn through the casters' own vertex shaders and
    /// culled per cascade, sampled with contact-hardening PCSS by materials that include
    /// `shadows::CASCADED_SHADOWS_WGSL`. It replaces `enable_shadows`: the widest cascade also
    /// serves shaders that read the single directional map (group 3 binding 0).
    pub fn enable_cascaded_shadows(&mut self, options: crate::shadows::CascadedShadowOptions) {
        let device = self.device.as_ref().unwrap();
        let shared = self.shared_layouts.as_ref().unwrap();
        self.cascaded_shadows = Some(crate::shadows::CascadedShadowMap::new(device, &shared.camera_bgl, self.light_buf.as_ref().unwrap(), options));
        self.rebuild_shadow_bind_group();
    }

    /// The cascaded shadow map, once `enable_cascaded_shadows` has been called.
    pub fn cascaded_shadow_map(&self) -> Option<&crate::shadows::CascadedShadowMap> {
        self.cascaded_shadows.as_ref()
    }

    /// Fit the cascades to the camera for the first directional light (if it casts shadows), and point
    /// the single-map shadow uniforms at the widest cascade (before culling, which culls for the
    /// cascades too).
    fn update_cascaded_shadows(&mut self, scene: &Scene, camera: &Camera) {
        let Some(csm) = self.cascaded_shadows.as_mut() else { return };
        let queue = self.queue.as_ref().unwrap();
        // the scene's first directional light, when it casts shadows (as the fog assumes)
        let sun = scene
            .lights()
            .find_map(|l| match l {
                crate::lights::Light::Directional(d) => Some(d),
                _ => None,
            })
            .filter(|d| d.cast_shadow);
        let Some(sun) = sun else {
            csm.disable(queue);
            if let Some(buf) = &self.shadow_uniform_buf {
                queue.write_buffer(buf, 0, bytemuck::cast_slice(&[0.0f32; 24]));
            }
            return;
        };
        let dir = glam::Vec3::new(sun.direction.x, sun.direction.y, sun.direction.z);
        let color = sun.effective_color();
        csm.fit(camera, dir);
        let eye = camera.inverse_view_matrix.to_glam().w_axis.truncate();
        csm.upload(queue, dir, glam::Vec3::new(color.x, color.y, color.z), eye);
        if let (Some(buf), Some(vp)) = (&self.shadow_uniform_buf, csm.far_view_projection()) {
            let mut data = [0.0f32; 24];
            data[..16].copy_from_slice(&vp.to_cols_array());
            data[16] = 0.0005; // bias (the single-map path of basic_lit.wgsl)
            data[17] = 2.0 * csm.options.max_distance / csm.options.resolution as f32; // normal bias
            data[18] = 1.0; // shadowEnabled
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&data));
        }
    }

    /// Cull view of cascade `index`, after the camera, the spot layers and the reflections.
    fn cascade_view(&self, index: usize) -> usize {
        self.reflection_view(self.planar_reflections.len()) + index
    }

    /// Cull view of the sky occlusion's top-down view, after the cascades.
    fn sky_occlusion_view(&self) -> usize {
        self.cascade_view(self.cascaded_shadows.as_ref().map_or(0, |c| c.slots.len()))
    }

    /// Cull view of the voxel clipmap's job slot `slot` (the region it voxelizes), after the sky
    /// occlusion's.
    fn gi_view(&self, slot: usize) -> usize {
        self.sky_occlusion_view() + self.sky_occlusion.is_some() as usize + slot
    }

    /// Sky occlusion around the camera: how much of the sky each point sees past the canopy
    /// (`SkyOcclusion`), for materials to dim their sky ambient light by with
    /// `shadows::SKY_OCCLUSION_WGSL`. The shadow casters on its layers are drawn from straight
    /// above when the camera has moved far enough, culled on the GPU; call `SkyOcclusion::refresh` (through
    /// `sky_occlusion_mut`) after changing the scene under it.
    pub fn enable_sky_occlusion(&mut self, options: crate::shadows::SkyOcclusionOptions) {
        let device = self.device.as_ref().unwrap();
        let shared = self.shared_layouts.as_ref().unwrap();
        self.sky_occlusion = Some(crate::shadows::SkyOcclusion::new(device, &shared.camera_bgl, self.light_buf.as_ref().unwrap(), options));
        self.invalidate_bundle();
    }

    /// The sky occlusion, once `enable_sky_occlusion` has been called.
    pub fn sky_occlusion(&self) -> Option<&crate::shadows::SkyOcclusion> {
        self.sky_occlusion.as_ref()
    }

    pub fn sky_occlusion_mut(&mut self) -> Option<&mut crate::shadows::SkyOcclusion> {
        self.sky_occlusion.as_mut()
    }

    /// While the sky occlusion is being rebuilt: a tile of the top-down pass a frame (the shadow
    /// casters on its layers seen from above, culled to that tile), then its pyramid and its
    /// volume's slabs (`SkyOcclusion::build`).
    fn run_sky_occlusion_pass(&mut self, scene: &Scene) {
        if !self.sky_occlusion.as_ref().is_some_and(|s| s.building()) {
            return;
        }
        let view = self.sky_occlusion_view();
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        let cuts = &self.cluster_cuts;
        let sky = self.sky_occlusion.as_mut().unwrap();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/SkyOcclusion") });
        if let Some([x, y, w, h]) = sky.tile_scissor() {
            let load = if sky.first_tile() { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/SkyOcclusionPass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: sky.depth_view(),
                    depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/SkyOcclusionPass").as_ref().map(crate::profiling::PassStamp::render),
                ..Default::default()
            });
            pass.set_scissor_rect(x, y, w, h);
            pass.set_bind_group(1, sky.camera().bind_group().unwrap(), &[]);
            for scene_idx in scene.ordered_indices() {
                let Some(r) = scene.get_renderable(scene_idx) else { continue };
                if !r.visible || !r.cast_shadow || !r.geometry.initialized || r.layers & sky.options.layer_mask == 0 {
                    continue;
                }
                let key = crate::materials::DepthPipelineKey::new(
                    crate::shadows::SkyOcclusion::FORMAT,
                    1 + r.geometry.instance_buffers.len(),
                    crate::shadows::SkyOcclusion::DEPTH_BIAS,
                );
                let offset = mesh_offset(scene_idx, self.matrix_alignment);
                // its cut for this view, on the cluster path
                if let Some((cut, pipeline)) = cluster_cut(cuts, r, scene_idx, view).zip(r.material.cluster_depth_pipeline(&key)) {
                    draw_cut(&mut pass, r, cut, pipeline, offset);
                    continue;
                }
                let Some(pipeline) = r.material.depth_pipeline_cache.get(&key) else { continue };
                pass.set_pipeline(pipeline);
                if let Some(bg) = r.material.bind_group() {
                    pass.set_bind_group(0, bg, &[]);
                }
                pass.set_bind_group(2, mesh_bg, &[offset, offset]);
                draw_caster(&mut pass, r, view);
            }
        }
        sky.build(device, queue, &mut encoder);
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Render each cascade: every visible shadow caster, culled to the cascade (instances on the
    /// GPU, static renderables by their bounding sphere: `outside_shadow_frustum`).
    fn run_cascade_shadow_pass(&mut self, scene: &Scene) {
        let Some(csm) = self.cascaded_shadows.as_ref() else { return };
        if csm.slots.is_empty() {
            return;
        }
        let device = self.device.as_ref().unwrap();
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        let cuts = &self.cluster_cuts;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/CascadedShadows") });
        for cascade in 0..csm.slots.len() {
            let view = self.cascade_view(cascade);
            let view_proj = csm.slots[cascade].projection * csm.slots[cascade].view;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/CascadePass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: csm.layer_view(cascade),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/CascadePass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
            });
            pass.set_bind_group(1, csm.camera(cascade).bind_group().unwrap(), &[]);
            for scene_idx in scene.ordered_indices() {
                let Some(r) = scene.get_renderable(scene_idx) else { continue };
                if !r.visible || !r.cast_shadow || !r.geometry.initialized || outside_shadow_frustum(r, view_proj) {
                    continue;
                }
                let key = crate::materials::DepthPipelineKey::new(
                    crate::shadows::CascadedShadowMap::FORMAT,
                    1 + r.geometry.instance_buffers.len(),
                    crate::shadows::CascadedShadowMap::DEPTH_BIAS,
                );
                let offset = mesh_offset(scene_idx, self.matrix_alignment);
                // its cut for this view, on the cluster path
                if let Some((cut, pipeline)) = cluster_cut(cuts, r, scene_idx, view).zip(r.material.cluster_depth_pipeline(&key)) {
                    draw_cut(&mut pass, r, cut, pipeline, offset);
                    continue;
                }
                let Some(pipeline) = r.material.depth_pipeline_cache.get(&key) else { continue };
                pass.set_pipeline(pipeline);
                if let Some(bg) = r.material.bind_group() {
                    pass.set_bind_group(0, bg, &[]);
                }
                pass.set_bind_group(2, mesh_bg, &[offset, offset]);
                draw_caster(&mut pass, r, view);
            }
        }
        self.queue.as_ref().unwrap().submit(std::iter::once(encoder.finish()));
    }

    /// Shade spot lights through the clustered light lists (the default): each fragment visits
    /// only the lights whose range and cone reach its cluster. Off, every fragment visits every
    /// light (for comparisons and debugging).
    pub fn set_clustered_lights(&mut self, enabled: bool) {
        self.clustered_lights = enabled;
    }

    /// Enable perspective shadow maps for spot lights: each frame, the first `max_lights` spot
    /// lights with `cast_shadow` (in scene order) render a `resolution`² layer of the spot shadow
    /// atlas, drawing every caster through its material's own vertex shader.
    /// Voxel GI for the scene's meshes over a box (`gi::SceneVoxelGi`): every frame, after the
    /// shadow maps, the renderables with a `Renderable::gi` surface are voxelized (the static ones
    /// when they change) and lit by the scene's lights through their shadow maps, with the
    /// bounces adding up over frames. Read the result with `gi::VoxelGIEffect`. Calling it again
    /// replaces the volume.
    ///
    /// ```ignore
    /// renderer.enable_voxel_gi(SceneVoxelGiOptions { bounds_min, bounds_max, ..Default::default() });
    /// let effect = VoxelGIEffect::new(renderer.voxel_gi().unwrap().volume(), Default::default());
    /// ```
    pub fn enable_voxel_gi(&mut self, options: crate::gi::SceneVoxelGiOptions) {
        let device = self.device.as_ref().unwrap();
        let gi = crate::gi::SceneVoxelGi::new(device, self.queue.as_ref().unwrap(), self.shared_layouts.as_ref().unwrap(), self.light_buf.as_ref().unwrap(), options);
        log::info!("voxel GI: {:?}, {:?} voxels, {:.1} MiB", gi.quality(), gi.volume().dims(), gi.memory_bytes() as f64 / (1 << 20) as f64);
        self.voxel_gi = Some(gi);
        self.sync_voxel_gi_shadows();
        self.sync_environment();
    }

    /// Turn voxel GI off and free its volume.
    pub fn disable_voxel_gi(&mut self) {
        self.voxel_gi = None;
    }

    /// The sky the scene's voxel GI (`enable_voxel_gi`'s volume and `enable_voxel_clipmap`'s
    /// clipmap, now or enabled later) sees past them: an `environment::EnvironmentLighting` from a
    /// `GradientEnvironment`, `SkyAtmosphere::lighting` or an `HdrEnvironment`, as
    /// `SceneVoxelGi::use_sky_lighting` takes it; None: their own gradient again
    /// (`set_sky_gradient`). Give the post-processing chain the same
    /// (`PostProcessingVolume::set_environment`).
    pub fn set_environment(&mut self, environment: Option<&crate::environment::EnvironmentLighting>) {
        self.environment = environment.cloned();
        self.sync_environment();
        if environment.is_none() {
            if let Some(gi) = &mut self.voxel_gi {
                gi.reset_sky_lighting();
            }
            if let Some(gi) = &mut self.voxel_clipmap {
                gi.reset_sky_lighting();
            }
        }
    }

    /// The environment `set_environment` gave.
    pub fn environment(&self) -> Option<&crate::environment::EnvironmentLighting> {
        self.environment.as_ref()
    }

    fn sync_environment(&mut self) {
        let Some(environment) = &self.environment else { return };
        if let Some(gi) = &mut self.voxel_gi {
            gi.use_sky_lighting(&environment.sky_lighting);
        }
        if let Some(gi) = &mut self.voxel_clipmap {
            gi.use_sky_lighting(&environment.sky_lighting);
        }
    }

    pub fn voxel_gi(&self) -> Option<&crate::gi::SceneVoxelGi> {
        self.voxel_gi.as_ref()
    }

    pub fn voxel_gi_mut(&mut self) -> Option<&mut crate::gi::SceneVoxelGi> {
        self.voxel_gi.as_mut()
    }

    /// Point voxel GI's light injections (the volume's and the clipmap's) at the shadow maps
    /// enabled now.
    fn sync_voxel_gi_shadows(&mut self) {
        let volume = self.voxel_gi.as_mut().map(|gi| &mut gi.injection.shadows);
        let clipmap = self.voxel_clipmap.as_mut().map(|gi| &mut gi.injection.shadows);
        for shadows in volume.into_iter().chain(clipmap) {
            shadows.set_spot_lights(self.spot_light_buf.as_ref(), self.spot_shadow_atlas.as_ref());
            match &self.cascaded_shadows {
                Some(csm) => shadows.set_cascaded_shadow_map(Some(csm)),
                None => shadows.set_shadow_map(self.shadow_map.as_ref().filter(|_| self.shadows_enabled)),
            }
            shadows.set_point_shadows(self.cubemap_shadow_map.as_ref());
        }
    }

    /// Make the voxelization pipelines of a GI renderable (with vertex buffers `layouts`), for
    /// the volume's voxelizer and the clipmap's.
    fn prepare_voxel_pipeline(&self, r: &mut crate::objects::Renderable, layouts: &[wgpu::VertexBufferLayout]) {
        if r.gi.is_none() {
            return;
        }
        let volume = self.voxel_gi.as_ref().map(|gi| (gi.voxelizer().id(), gi.voxelizer().bind_group_layout(), gi.voxelizer().fragment(), gi.voxelizer().sample_count()));
        let clipmap = self.voxel_clipmap.as_ref().map(|gi| (gi.voxelizer().id(), gi.voxelizer().bind_group_layout(), gi.voxelizer().fragment(), gi.voxelizer().sample_count()));
        let (device, shared) = (self.device.as_ref().unwrap(), self.shared_layouts.as_ref().unwrap());
        for (id, bgl, fragment, samples) in volume.into_iter().chain(clipmap) {
            r.material.get_voxel_pipeline(device, shared, id, layouts, bgl, fragment, crate::gi::MeshVoxelizer::TARGET_FORMAT, samples);
        }
        // the clipmap draws the cut of a renderable with cluster LOD (its mesh where it can't)
        if let (Some((id, bgl, fragment, samples)), true) = (clipmap, r.clusters.is_some()) {
            let instances = r.geometry.instance_buffers.first().and_then(|cb| cb.vertex_layout());
            if let Err(problem) = r.material.get_cluster_voxel_pipeline(device, shared, id, instances.as_ref(), bgl, fragment, crate::gi::MeshVoxelizer::TARGET_FORMAT, samples) {
                log::warn!("{}: voxelized as a mesh, not by its cluster cuts ({problem})", r.material.label);
            }
        }
    }

    /// A ray tracing grid of the scene's triangles round the camera (`rt::SceneRtGrid`), for
    /// passes that trace rays through it (`rt::RT_GRID_WGSL`): the renderables with
    /// `Renderable::rt`, culled for its box and cut by cluster LOD at
    /// `cluster_error_cells` of error on the GPU, rebuilt after the frame's culling when the box
    /// moves or what it holds changes. Calling it again replaces the grid.
    ///
    /// ```ignore
    /// renderer.enable_rt_grid(SceneRtGridOptions { grid: RtGridOptions { dims: [128, 64, 128], cell: 0.5, ..Default::default() }, ..Default::default() });
    /// let grid = renderer.rt_grid().unwrap().grid(); // bind grid.bind_group_entries(first)
    /// ```
    pub fn enable_rt_grid(&mut self, options: crate::rt::SceneRtGridOptions) {
        self.rt_grid = Some(crate::rt::SceneRtGrid::new(self.device.as_ref().unwrap(), options));
    }

    pub fn disable_rt_grid(&mut self) {
        self.rt_grid = None;
    }

    /// The ray tracing grid, once `enable_rt_grid` has been called.
    pub fn rt_grid(&self) -> Option<&crate::rt::SceneRtGrid> {
        self.rt_grid.as_ref()
    }

    pub fn rt_grid_mut(&mut self) -> Option<&mut crate::rt::SceneRtGrid> {
        self.rt_grid.as_mut()
    }

    /// Cull view of the ray tracing grid's box, after the voxel clipmap's.
    fn rt_view(&self) -> usize {
        self.gi_view(self.voxel_clipmap.as_ref().map_or(0, |gi| gi.voxelizer().job_slots() as usize))
    }

    /// Plan the ray tracing grid's frame before the culling, whose view its box is: follow the
    /// camera, and whether to rebuild (the static renderables in it changed, a dynamic one is).
    fn plan_rt_grid(&mut self, scene: &Scene, camera: &Camera) {
        let Some(rt) = self.rt_grid.as_mut() else { return };
        let mut key = Vec::new();
        let mut any_dynamic = false;
        for idx in scene.ordered_indices() {
            let Some(r) = scene.get_renderable(idx) else { continue };
            let Some(surface) = r.rt.filter(|_| r.visible && r.geometry.initialized) else { continue };
            if r.dynamic {
                any_dynamic = true;
                continue;
            }
            key.push(idx as u32);
            key.extend(r.world_matrix.as_slice().iter().map(|f| f.to_bits()));
            key.extend(surface.albedo.iter().map(|f| f.to_bits()));
            key.extend([surface.surface_word(), r.geometry.index_count(), r.geometry.instance_count, r.geometry.revision, r.rt_placement.as_ref().map_or(0, |p| p.wgsl().len() as u32)]);
        }
        let eye = camera.inverse_view_matrix.to_glam().w_axis.truncate();
        rt.plan(self.device.as_ref().unwrap(), eye, key, any_dynamic);
    }

    /// The ray tracing grid's rebuild, after the culling (its view's culled instances and cuts).
    fn run_rt_grid(&mut self, scene: &Scene) {
        let slot = self.rt_view();
        let Some(rt) = self.rt_grid.as_mut().filter(|rt| rt.rebuilding()) else { return };
        rt.build(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap(), scene, slot);
    }

    /// Voxel GI for an open scene's meshes, in a clipmap round the camera
    /// (`gi::SceneVoxelClipmap`): nested windows of voxels, each twice as coarse as the one
    /// before, following the camera. Every frame, after the shadow maps, the windows move in steps
    /// and the slabs they moved into are voxelized (a region a frame, `jobs_per_frame`), the
    /// dynamic renderables are voxelized into the finest levels, and the voxels are lit by the
    /// scene's lights through their shadow maps (or cones through the clipmap where those don't
    /// reach), the bounces adding up over frames. Read the result with
    /// `gi::VoxelGIEffect::with_clipmap`. Calling it again replaces the clipmap; it can run next to
    /// `enable_voxel_gi`'s volume.
    ///
    /// ```ignore
    /// renderer.enable_voxel_clipmap(SceneVoxelClipmapOptions { voxel_size: 0.5, levels: 5, ..Default::default() });
    /// let effect = VoxelGIEffect::with_clipmap(renderer.voxel_clipmap().unwrap().clipmap(), Default::default());
    /// ```
    pub fn enable_voxel_clipmap(&mut self, options: crate::gi::SceneVoxelClipmapOptions) {
        let device = self.device.as_ref().unwrap();
        let gi = crate::gi::SceneVoxelClipmap::new(device, self.shared_layouts.as_ref().unwrap(), self.light_buf.as_ref().unwrap(), options);
        let layout = *gi.clipmap().layout();
        log::info!(
            "voxel GI clipmap: {} levels of {:?} voxels, {} m to {} m voxels, {:.1} MiB",
            layout.levels,
            layout.dims,
            layout.voxel_size,
            layout.level_voxel_size(layout.levels - 1),
            gi.memory_bytes() as f64 / (1 << 20) as f64
        );
        self.voxel_clipmap = Some(gi);
        self.sync_voxel_gi_shadows();
        self.sync_environment();
    }

    /// Turn the voxel clipmap off and free it.
    pub fn disable_voxel_clipmap(&mut self) {
        self.voxel_clipmap = None;
    }

    pub fn voxel_clipmap(&self) -> Option<&crate::gi::SceneVoxelClipmap> {
        self.voxel_clipmap.as_ref()
    }

    pub fn voxel_clipmap_mut(&mut self) -> Option<&mut crate::gi::SceneVoxelClipmap> {
        self.voxel_clipmap.as_mut()
    }

    /// Plan the voxel clipmap's frame (`enable_voxel_clipmap`) before the culling, whose views its
    /// regions are: whether the static GI renderables changed (every level is voxelized again
    /// then), and the regions voxelized this frame, the windows following `camera`.
    fn plan_voxel_clipmap(&mut self, scene: &Scene, camera: &Camera) {
        let Some(gi) = self.voxel_clipmap.as_mut() else { return };
        // what the static surfaces are made of
        let mut key = Vec::new();
        for idx in scene.ordered_indices() {
            let Some(r) = scene.get_renderable(idx) else { continue };
            let Some(surface) = r.gi.filter(|_| r.visible && r.geometry.initialized && !r.dynamic) else { continue };
            key.push(idx as u32);
            key.extend(r.world_matrix.as_slice().iter().map(|f| f.to_bits()));
            key.extend(surface.albedo.iter().chain(&surface.emission).map(|f| f.to_bits()));
            key.extend([r.geometry.index_count(), r.geometry.instance_count]);
        }
        let static_changed = gi.voxelizer_mut().static_changed(key);
        let eye = camera.inverse_view_matrix.to_glam().w_axis.truncate();
        gi.plan(self.queue.as_ref().unwrap(), eye, static_changed);
    }

    /// The voxel clipmap's frame, after the culling and the shadow maps: voxelize the regions
    /// planned (`plan_voxel_clipmap`) with the static GI renderables (instanced ones as culled for
    /// each region, cluster LOD ones by their cut there), voxelize the dynamic ones into the
    /// finest levels, then light the levels due this frame.
    fn run_voxel_clipmap(&mut self, scene: &Scene, camera: &Camera) {
        let eye = camera.inverse_view_matrix.to_glam().w_axis.truncate();
        let job_views: Vec<usize> = (0..self.voxel_clipmap.as_ref().map_or(0, |gi| gi.jobs().len())).map(|slot| self.gi_view(slot)).collect();
        let Some(gi) = self.voxel_clipmap.as_mut() else { return };
        if !gi.settings.enabled {
            return;
        }
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        let alignment = self.matrix_alignment;
        let cuts = &self.cluster_cuts;
        gi.injection.shadows.update_lights(scene.lights(), false);

        // the renderables drawn into voxels: visible, with a surface and a ready pipeline (their
        // mesh's, or their cluster cuts')
        let voxelizer_id = gi.voxelizer().id();
        let draws: Vec<ClipmapDraw> = scene
            .ordered_indices()
            .filter_map(|idx| {
                let r = scene.get_renderable(idx)?;
                if !r.visible || !r.geometry.initialized || r.gi.is_none() {
                    return None;
                }
                let mesh = r.material.voxel_pipeline_cache.get(&(voxelizer_id, 1 + r.geometry.instance_buffers.len()));
                let cluster = r.clusters.as_ref().and(r.material.cluster_voxel_pipeline_cache.get(&voxelizer_id));
                (mesh.is_some() || cluster.is_some()).then_some(ClipmapDraw { index: idx, renderable: r, mesh, cluster })
            })
            .collect();
        let surfaces: Vec<_> = draws.iter().map(|d| d.renderable.gi.unwrap()).collect();
        // each mesh's world box, to skip the regions it can't reach (instanced ones: none)
        let bounds: Vec<Option<(glam::Vec3, glam::Vec3)>> = draws
            .iter()
            .map(|d| {
                let (lo, hi) = gi.local_bounds(d.index, &d.renderable.geometry)?;
                let world = d.renderable.world_matrix.to_glam();
                let corners = (0..8).map(|k| world.transform_point3(glam::Vec3::new([lo.x, hi.x][k & 1], [lo.y, hi.y][(k >> 1) & 1], [lo.z, hi.z][(k >> 2) & 1])));
                Some(corners.fold((glam::Vec3::splat(f32::MAX), glam::Vec3::splat(f32::MIN)), |(a, b), p| (a.min(p), b.max(p))))
            })
            .collect();
        gi.voxelizer_mut().write_draws(queue, &surfaces);
        let any_dynamic = draws.iter().any(|d| d.renderable.dynamic);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/VoxelClipmap") });
        // the static renderables into this frame's regions, each cleared first
        let voxelizer = gi.voxelizer();
        let layout = *gi.clipmap().layout();
        for (slot, job) in gi.jobs().iter().enumerate() {
            voxelizer.encode_clear(&mut encoder, slot, gi.clipmap());
            let Some(groups) = voxelizer.groups(crate::gi::ClipSurfaces::Static, slot) else { continue };
            let pass_of = ClipmapPass { region: job.region.bounds(&layout), reach: layout.level_voxel_size(job.region.level), view: Some(job_views[slot]), cuts };
            for (axis, group) in groups.iter().enumerate() {
                let mut pass = voxelizer.begin_pass(&mut encoder, crate::gi::ClipSurfaces::Static, slot, axis);
                draw_clipmap_voxels(&mut pass, &draws, &bounds, &pass_of, group, voxelizer, mesh_bg, alignment);
            }
        }
        // the windows move with the regions done
        gi.commit_jobs(queue);
        // the dynamic renderables into the finest levels' whole windows
        if any_dynamic {
            gi.voxelizer_mut().ensure_dynamic();
            let voxelizer = gi.voxelizer();
            voxelizer.clear_dynamic(&mut encoder);
            for level in 0..voxelizer.dynamic_levels() as usize {
                let Some(groups) = voxelizer.groups(crate::gi::ClipSurfaces::Dynamic, level) else { continue };
                let Some(window) = gi.clipmap().level_bounds(level as u32) else { continue };
                let pass_of = ClipmapPass { region: window, reach: gi.clipmap().layout().level_voxel_size(level as u32), view: None, cuts };
                for (axis, group) in groups.iter().enumerate() {
                    let mut pass = voxelizer.begin_pass(&mut encoder, crate::gi::ClipSurfaces::Dynamic, level, axis);
                    draw_clipmap_voxels(&mut pass, &draws, &bounds, &pass_of, group, voxelizer, mesh_bg, alignment);
                }
            }
        }
        let levels = gi.levels_to_light();
        gi.encode_lighting(device, queue, &mut encoder, &levels, any_dynamic);
        gi.encode_probes(device, queue, &mut encoder, eye);
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Voxel GI's frame: voxelize the GI renderables (the static ones when they changed, the
    /// dynamic ones always), light the voxels through this frame's shadow maps, rebuild the mips,
    /// then the distance field and the probes (around `camera`) if enabled.
    fn run_voxel_gi(&mut self, scene: &Scene, camera: &Camera) {
        let Some(gi) = self.voxel_gi.as_mut() else { return };
        if !gi.settings.enabled {
            return;
        }
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        let alignment = self.matrix_alignment;
        gi.injection.shadows.update_lights(scene.lights(), false);

        // the renderables drawn into voxels: visible, with a surface and a ready pipeline
        let voxelizer_id = gi.voxelizer().id();
        let draws: Vec<(usize, &crate::objects::Renderable, &wgpu::RenderPipeline)> = scene
            .ordered_indices()
            .filter_map(|idx| {
                let r = scene.get_renderable(idx)?;
                if !r.visible || !r.geometry.initialized || r.gi.is_none() {
                    return None;
                }
                let pipeline = r.material.voxel_pipeline_cache.get(&(voxelizer_id, 1 + r.geometry.instance_buffers.len()))?;
                Some((idx, r, pipeline))
            })
            .collect();
        // what the static surfaces are made of: a change voxelizes them again
        let mut key = Vec::new();
        for (idx, r, _) in draws.iter().filter(|d| !d.1.dynamic) {
            let surface = r.gi.unwrap();
            key.push(*idx as u32);
            key.extend(r.world_matrix.as_slice().iter().map(|f| f.to_bits()));
            key.extend(surface.albedo.iter().chain(&surface.emission).map(|f| f.to_bits()));
            key.extend([r.geometry.index_count(), r.geometry.instance_count]);
        }
        // and the dynamic ones (`SceneVoxelGi::skip_still_dynamic`)
        let mut dynamic_key = Vec::new();
        for (idx, r, _) in draws.iter().filter(|d| d.1.dynamic) {
            let surface = r.gi.unwrap();
            dynamic_key.push(*idx as u32);
            dynamic_key.extend(r.world_matrix.as_slice().iter().map(|f| f.to_bits()));
            dynamic_key.extend(surface.albedo.iter().chain(&surface.emission).map(|f| f.to_bits()));
            dynamic_key.extend([r.geometry.index_count(), r.geometry.instance_count, r.geometry.revision]);
        }
        let dynamic_changed = gi.dynamic_changed(dynamic_key);
        let surfaces: Vec<_> = draws.iter().map(|d| d.1.gi.unwrap()).collect();
        let voxelizer = gi.voxelizer_mut();
        voxelizer.write_draws(device, queue, &surfaces);
        let static_changed = voxelizer.static_changed(key);
        let any_dynamic = draws.iter().any(|d| d.1.dynamic);
        if any_dynamic {
            voxelizer.ensure_dynamic(device);
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/VoxelGI") });
        let voxelizer = gi.voxelizer();
        let sets = [(crate::gi::SurfaceSet::Static, static_changed), (crate::gi::SurfaceSet::Dynamic, voxelizer.dynamic_surfaces().is_some() && dynamic_changed)];
        for (set, redo) in sets {
            if !redo {
                continue;
            }
            voxelizer.clear(&mut encoder, set);
            let dynamic = set == crate::gi::SurfaceSet::Dynamic;
            if !draws.iter().any(|d| d.1.dynamic == dynamic) {
                continue;
            }
            for axis in 0..3 {
                let mut pass = voxelizer.begin_pass(&mut encoder, axis);
                for (k, (idx, r, pipeline)) in draws.iter().enumerate() {
                    if r.dynamic != dynamic {
                        continue;
                    }
                    pass.set_pipeline(pipeline);
                    if let Some(bg) = r.material.bind_group() {
                        pass.set_bind_group(0, bg, &[]);
                    }
                    let offset = mesh_offset(*idx, alignment);
                    pass.set_bind_group(2, mesh_bg, &[offset, offset]);
                    pass.set_bind_group(3, voxelizer.group(axis, set), &[voxelizer.draw_offset(k)]);
                    // every instance: no cull view is the voxelizer's
                    draw_geometry(&mut pass, r, usize::MAX);
                }
            }
        }
        gi.encode_sdf(device, &mut encoder, static_changed, any_dynamic, dynamic_changed);
        gi.encode_lighting(device, queue, &mut encoder, static_changed);
        let eye = camera.inverse_view_matrix.to_glam().w_axis;
        gi.encode_probes(device, queue, &mut encoder, Some([eye.x, eye.y, eye.z]));
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Draw the scene into `gbuffer` as `render_with_postprocessing` does, without a surface
    /// (for tests and offscreen captures).
    #[doc(hidden)]
    pub fn render_scene_offscreen(&mut self, scene: &mut Scene, camera: &mut Camera, gbuffer: &GBuffer) {
        self.render_scene_to_gbuffer(scene, camera, gbuffer);
        camera.end_frame();
    }

    pub fn enable_spot_shadows(&mut self, resolution: u32, max_lights: u32) {
        let device = self.device.as_ref().unwrap();
        let shared = self.shared_layouts.as_ref().unwrap();
        let atlas = crate::shadows::SpotShadowAtlas::new(device, &shared.camera_bgl, self.light_buf.as_ref().unwrap(), resolution, max_lights);
        self.spot_shadow_atlas = Some(atlas);
        self.rebuild_shadow_bind_group();
    }

    /// Keep the spot shadow maps' still casters (on by default): a caster that isn't `dynamic`,
    /// instanced, indirect or cut by cluster LOD, and whose transform, geometry and depth pipeline
    /// have held for `SPOT_CACHE_STILL_FRAMES` frames, is drawn into a cache of each light's layer,
    /// drawn again only when the light or one of its still casters changes; each frame copies the
    /// cache into the layer and draws the other casters over it. The same depth, from far fewer
    /// draws. A material whose vertex stage moves its vertices without the renderable changing
    /// (wind read from a uniform) needs the renderable `dynamic`, `invalidate_spot_shadow_cache`
    /// after the change, or the cache off.
    pub fn set_spot_shadow_cache(&mut self, on: bool) {
        self.spot_shadow_cache = on;
        if !on {
            if let Some(atlas) = self.spot_shadow_atlas.as_mut() {
                atlas.drop_cache();
            }
        }
    }

    /// Draw the spot shadow maps' still casters again next frame (after a change the renderer
    /// can't see, such as a vertex stage's uniform).
    pub fn invalidate_spot_shadow_cache(&mut self) {
        if let Some(atlas) = self.spot_shadow_atlas.as_mut() {
            atlas.cache_keys.fill(None);
        }
    }

    /// What the spot shadow maps drew last frame: the still casters cached and redrawn, the
    /// casters drawn live over the cache.
    pub fn spot_shadow_cache_stats(&self) -> SpotShadowCacheStats {
        self.spot_cache_stats
    }

    /// The spot-light shadow atlas, once `enable_spot_shadows` has been called.
    pub fn spot_shadow_atlas(&self) -> Option<&crate::shadows::SpotShadowAtlas> {
        self.spot_shadow_atlas.as_ref()
    }

    /// The storage buffer holding the scene's spot lights (`KanseiSpotLights` in
    /// `lights::SPOT_LIGHT_TYPES_WGSL`), rewritten every frame. Materials see it at group 3
    /// binding 6; effects such as the volumetric fog bind it themselves.
    pub fn spot_lights_buffer(&self) -> &wgpu::Buffer {
        self.spot_light_buf.as_ref().expect("Renderer not initialized")
    }

    /// Create a camera's GPU resources (bind group with this renderer's lights).
    pub(crate) fn init_camera(&self, camera: &mut Camera) {
        let shared = self.shared_layouts.as_ref().expect("Renderer not initialized");
        camera.gpu_initialize(self.device(), &shared.camera_bgl, self.light_buf.as_ref().unwrap());
    }

    /// Register a planar reflection; the renderer draws it every frame, after the shadow maps
    /// and before the main pass. Returns its index for `planar_reflection(_mut)`.
    pub fn add_planar_reflection(&mut self, reflection: crate::reflections::PlanarReflection) -> usize {
        self.planar_reflections.push(reflection);
        self.planar_reflections.len() - 1
    }

    pub fn planar_reflection(&self, index: usize) -> Option<&crate::reflections::PlanarReflection> {
        self.planar_reflections.get(index)
    }

    pub fn planar_reflection_mut(&mut self, index: usize) -> Option<&mut crate::reflections::PlanarReflection> {
        self.planar_reflections.get_mut(index)
    }

    /// Point every planar reflection's mirrored camera for this frame (before culling, which
    /// culls for them too).
    fn update_planar_reflection_cameras(&mut self, camera: &Camera) {
        let queue = self.queue.as_ref().unwrap();
        for reflection in &mut self.planar_reflections {
            reflection.update_camera(queue, camera);
        }
    }

    /// Cull view of planar reflection `index`, after the camera and the spot shadow layers.
    fn reflection_view(&self, index: usize) -> usize {
        1 + self.spot_shadow_atlas.as_ref().map_or(0, |a| a.layers as usize) + index
    }

    /// Draw every planar reflection: the scene from the mirrored camera (only renderables on the
    /// reflection's layer mask) with the materials' GBuffer pipelines, then its resolve and mips.
    /// Those with `screen_space` project `screen`'s GBuffer instead (still last frame's, before
    /// this frame's pass; without one they are not updated).
    fn render_planar_reflections(&mut self, scene: &Scene, screen: Option<(&Camera, &GBuffer)>) {
        if self.planar_reflections.is_empty() {
            return;
        }
        let queue = self.queue.as_ref().unwrap();
        let device = self.device.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/PlanarReflections") });
        if let Some((camera, gbuffer)) = screen.filter(|(_, gbuffer)| gbuffer.sample_count == 1) {
            for reflection in self.planar_reflections.iter_mut().filter(|r| r.is_active() && r.screen_space) {
                reflection.project_screen_space(device, queue, &mut encoder, camera, gbuffer);
            }
        }
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        let shadow_bg = self.shadow_bind_group.as_ref();
        let alignment = self.matrix_alignment;
        let cc = &self.config.clear_color;
        let clear = wgpu::Color { r: cc.x as f64, g: cc.y as f64, b: cc.z as f64, a: cc.w as f64 };
        let reflection_views: Vec<usize> = (0..self.planar_reflections.len()).map(|index| self.reflection_view(index)).collect();
        let cuts = &self.cluster_cuts;
        for (reflection, &view) in self.planar_reflections.iter().zip(&reflection_views).filter(|(r, _)| r.is_active() && !r.screen_space) {
            let two_phase = self.occlusion_views.contains(&view) && !self.two_phase_any.is_empty();
            let draw = |encoder: &mut wgpu::CommandEncoder, phase: ReflectionPhase| draw_reflection(encoder, scene, cuts, reflection, view, phase, clear, mesh_bg, shadow_bg, alignment);
            if !two_phase {
                draw(&mut encoder, ReflectionPhase::All);
            } else {
                // the opaque renderables with their first phase's instances; a pyramid of the
                // mirror's depth; the second phase against it; its instances and the transparent
                draw(&mut encoder, ReflectionPhase::Early);
                let pipeline = self.cull_pipeline.as_ref().unwrap();
                let (pyramid, pyramid_bind_group) = self.occlusion.pyramid_for(view, device, (reflection.width(), reflection.height()), pipeline);
                pyramid.build_linear(device, queue, &mut encoder, reflection.depth_attachment(), reflection.occlusion_view().proj.inverse());
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Renderer/ReflectionOcclusionCulling"), timestamp_writes: crate::profiling::gpu_pass("Renderer/ReflectionOcclusionCulling").as_ref().map(crate::profiling::PassStamp::compute) });
                    pass.set_pipeline(&pipeline.late);
                    pass.set_bind_group(1, pipeline.view_bind_group(), &[]);
                    pass.set_bind_group(2, pyramid_bind_group, &[]);
                    for &idx in &self.two_phase_any {
                        let Some(r) = scene.get_renderable(idx) else { continue };
                        if let Some(culling) = r.instance_culling.as_ref().filter(|c| c.two_phase_in(view) && r.layers & reflection.layer_mask != 0) {
                            culling.dispatch_late(&mut pass, view);
                        }
                    }
                }
                draw(&mut encoder, ReflectionPhase::Late);
            }
            reflection.resolve(queue, &mut encoder);
        }
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// The velocity pass: clear the GBuffer's velocity texture to `NO_VELOCITY`, then redraw the
    /// opaque renderables whose material has `outputs_velocity` with its velocity pipeline (the
    /// same shader, only @location(4) kept), depth-tested against the GBuffer.
    fn draw_velocity(&self, encoder: &mut wgpu::CommandEncoder, scene: &Scene, camera: &Camera, gbuffer: &GBuffer) {
        let no_velocity = GBuffer::NO_VELOCITY as f64;
        let mut attachments: [Option<wgpu::RenderPassColorAttachment>; GBuffer::VELOCITY_TARGET + 1] = Default::default();
        attachments[GBuffer::VELOCITY_TARGET] = Some(wgpu::RenderPassColorAttachment {
            view: &gbuffer.velocity_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color { r: no_velocity, g: no_velocity, b: 0.0, a: 0.0 }),
                store: wgpu::StoreOp::Store,
            },
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Renderer/VelocityPass"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &gbuffer.depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: crate::profiling::gpu_pass("Renderer/VelocityPass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
        });
        pass.set_bind_group(1, camera.bind_group().unwrap(), &[]);
        if let Some(bg) = &self.shadow_bind_group {
            pass.set_bind_group(3, bg, &[]);
        }
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        for scene_idx in scene.ordered_indices() {
            let Some(r) = scene.get_renderable(scene_idx) else { continue };
            if !r.visible || !r.geometry.initialized || !r.material.options.outputs_velocity || r.is_transparent() {
                continue;
            }
            let offset = mesh_offset(scene_idx, self.matrix_alignment);
            // the camera's cut, as the GBuffer drew it
            if let Some((cut, pipeline)) = cluster_cut(&self.cluster_cuts, r, scene_idx, MAIN_VIEW).zip(r.material.cluster_velocity_pipeline.as_ref()) {
                draw_cut(&mut pass, r, cut, pipeline, offset);
                continue;
            }
            let Some(pipeline) = r.material.velocity_pipeline_cache.get(&(1 + r.geometry.instance_buffers.len())) else { continue };
            pass.set_pipeline(pipeline);
            if let Some(bg) = r.material.bind_group() {
                pass.set_bind_group(0, bg, &[]);
            }
            pass.set_bind_group(2, mesh_bg, &[offset, offset]);
            draw_geometry(&mut pass, r, MAIN_VIEW);
            draw_late_geometry(&mut pass, r, MAIN_VIEW);
        }
    }

    /// Render each shadowed spot light's depth into its atlas layer: every visible shadow caster,
    /// with its material's depth pipeline and the light's camera in group 1. With the cache
    /// (`set_spot_shadow_cache`) the still casters come from the layer's cache, drawn again only
    /// when what it holds changed, and the others are drawn over it.
    fn run_spot_shadow_pass(&mut self, scene: &Scene) {
        let Some(atlas) = self.spot_shadow_atlas.as_mut() else { return };
        if self.spot_lights.shadows.is_empty() {
            return;
        }
        let queue = self.queue.as_ref().unwrap();
        for slot in &self.spot_lights.shadows {
            atlas.update_camera(queue, slot.layer, slot.view, slot.projection);
        }
        let key = crate::materials::DepthPipelineKey::new(crate::shadows::SpotShadowAtlas::FORMAT, 1, crate::shadows::SpotShadowAtlas::DEPTH_BIAS);
        // the casters, whether each is still (cached), and its fingerprint
        let mut casters: Vec<(usize, bool, u64)> = Vec::new();
        let mut held = std::collections::HashMap::with_capacity(self.spot_casters.len());
        for idx in scene.ordered_indices() {
            let Some(r) = scene.get_renderable(idx) else { continue };
            if !r.visible || !r.cast_shadow || !r.geometry.initialized {
                continue;
            }
            let simple = !r.dynamic && r.clusters.is_none() && !r.geometry.is_instanced() && !r.geometry.is_indirect();
            if !(simple && self.spot_shadow_cache) {
                casters.push((idx, false, 0));
                continue;
            }
            let print = caster_fingerprint(r, r.material.depth_pipeline_cache.get(&key));
            let frames = match self.spot_casters.get(&idx) {
                Some(&(p, n)) if p == print => n.saturating_add(1),
                _ => 0,
            };
            held.insert(idx, (print, frames));
            casters.push((idx, frames >= SPOT_CACHE_STILL_FRAMES, print));
        }
        self.spot_casters = held;
        let device = self.device.as_ref().unwrap();
        let mesh_bg = self.mesh_bind_group.as_ref().unwrap();
        let alignment = self.matrix_alignment;
        let cuts = &self.cluster_cuts;
        let mut stats = SpotShadowCacheStats::default();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/SpotShadows") });
        for slot in &self.spot_lights.shadows {
            let view_proj = slot.projection * slot.view;
            let layer = slot.layer;
            let in_view = |&&(idx, _, _): &&(usize, bool, u64)| scene.get_renderable(idx).is_some_and(|r| !outside_shadow_frustum(r, view_proj));
            let cached = self.spot_shadow_cache && casters.iter().any(|c| c.1);
            if cached {
                // what the layer's cache holds: the light, and its still casters
                use std::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                slot.view.to_cols_array().map(f32::to_bits).hash(&mut h);
                slot.projection.to_cols_array().map(f32::to_bits).hash(&mut h);
                let still: Vec<&(usize, bool, u64)> = casters.iter().filter(|c| c.1).filter(in_view).collect();
                for c in &still {
                    (c.0, c.2).hash(&mut h);
                }
                let key = h.finish();
                atlas.ensure_cache(device);
                if atlas.cache_keys[layer as usize] != Some(key) {
                    let mut pass = spot_shadow_pass(&mut encoder, atlas.cache_view(layer), wgpu::LoadOp::Clear(1.0), "Renderer/SpotShadowCache");
                    pass.set_bind_group(1, atlas.camera(layer).bind_group().unwrap(), &[]);
                    for &&(idx, _, _) in &still {
                        stats.cached_draws += draw_spot_caster(&mut pass, scene, idx, layer, mesh_bg, alignment, cuts) as u32;
                    }
                    drop(pass);
                    atlas.cache_keys[layer as usize] = Some(key);
                    atlas.dirty[layer as usize] = None;
                    stats.layers_recached += 1;
                } else {
                    stats.kept += still.len() as u32;
                }
                // the layer is its cache but where the moving casters were drawn last frame (all
                // of it after the cache was drawn): put the cache back there, draw them again
                let res = atlas.resolution;
                let restore = atlas.dirty[layer as usize].unwrap_or(Some([0, 0, res, res]));
                let live: Vec<usize> = casters.iter().filter(|c| !c.1).filter(in_view).map(|c| c.0).collect();
                let mut drawn: Option<[u32; 4]> = None;
                for &idx in &live {
                    let r = scene.get_renderable(idx).unwrap();
                    let rect = shadow_rect(r, view_proj, res).unwrap_or([0, 0, res, res]);
                    drawn = Some(drawn.map_or(rect, |d| [d[0].min(rect[0]), d[1].min(rect[1]), d[2].max(rect[2]), d[3].max(rect[3])]));
                }
                if restore.is_some() || !live.is_empty() {
                    let mut pass = spot_shadow_pass(&mut encoder, atlas.layer_view(layer), wgpu::LoadOp::Load, "Renderer/SpotShadowPass");
                    if let Some(rect) = restore {
                        atlas.restore(&mut pass, layer, rect);
                        stats.restored_texels += (rect[2] - rect[0]) * (rect[3] - rect[1]);
                    }
                    pass.set_bind_group(1, atlas.camera(layer).bind_group().unwrap(), &[]);
                    for &idx in &live {
                        stats.live_draws += draw_spot_caster(&mut pass, scene, idx, layer, mesh_bg, alignment, cuts) as u32;
                    }
                }
                atlas.dirty[layer as usize] = Some(drawn);
                continue;
            }
            let mut pass = spot_shadow_pass(&mut encoder, atlas.layer_view(layer), wgpu::LoadOp::Clear(1.0), "Renderer/SpotShadowPass");
            pass.set_bind_group(1, atlas.camera(layer).bind_group().unwrap(), &[]);
            for &(idx, _, _) in casters.iter().filter(in_view) {
                stats.live_draws += draw_spot_caster(&mut pass, scene, idx, layer, mesh_bg, alignment, cuts) as u32;
            }
            drop(pass);
            atlas.dirty[layer as usize] = None;
        }
        self.spot_cache_stats = stats;
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// The views instance culling runs for, at fixed indices: `MAIN_VIEW`, then `spot_view(l)`
    /// for every layer of the spot shadow atlas (`None` when no light uses it this frame), then
    /// `reflection_view(r)` for every planar reflection, then `cascade_view(c)` for every cascade.
    fn cull_views(&self, camera: &Camera) -> Vec<Option<crate::culling::CullView>> {
        let mut views = vec![Some(crate::culling::CullView { view_proj: camera.projection_matrix.to_glam() * camera.view_matrix.to_glam(), casters_only: false, reflection: false, gi: false, rt: false, layer_mask: None, lod_distance_scale: 1.0 })];
        if let Some(atlas) = &self.spot_shadow_atlas {
            views.resize(1 + atlas.layers as usize, None);
            for slot in &self.spot_lights.shadows {
                views[spot_view(slot.layer)] = Some(crate::culling::CullView { view_proj: slot.projection * slot.view, casters_only: true, reflection: false, gi: false, rt: false, layer_mask: None, lod_distance_scale: 1.0 });
            }
        }
        // then planar reflections (`reflection_view`): the mirrored camera, near plane at the water
        // (none for those reflecting the screen)
        views.extend(self.planar_reflections.iter().map(|r| {
            (r.is_active() && !r.screen_space).then(|| crate::culling::CullView {
                view_proj: r.cull_view_proj(),
                casters_only: false,
                reflection: true,
                gi: false,
                rt: false,
                layer_mask: Some(r.layer_mask),
                lod_distance_scale: r.lod_distance_scale,
            })
        }));
        // then the cascades (`cascade_view`)
        if let Some(csm) = &self.cascaded_shadows {
            views.extend(csm.slots.iter().map(|s| Some(crate::culling::CullView { view_proj: s.projection * s.view, casters_only: true, reflection: false, gi: false, rt: false, layer_mask: None, lod_distance_scale: 1.0 })));
        }
        // then the sky occlusion's top-down view (`sky_occlusion_view`), while it is being rebuilt
        if let Some(sky) = &self.sky_occlusion {
            let lod_distance_scale = sky.options.lod_distance_scale;
            let layer_mask = Some(sky.options.layer_mask);
            views.push(sky.cull_view().map(|view_proj| crate::culling::CullView { view_proj, casters_only: true, reflection: false, gi: false, rt: false, layer_mask, lod_distance_scale }));
        }
        // then the voxel clipmap's regions (`gi_view`), while they are voxelized
        if let Some(gi) = &self.voxel_clipmap {
            views.extend((0..gi.voxelizer().job_slots() as usize).map(|slot| {
                gi.gi_view(slot).map(|(view_proj, _)| crate::culling::CullView { view_proj, casters_only: false, reflection: false, gi: true, rt: false, layer_mask: None, lod_distance_scale: 1.0 })
            }));
        }
        // then the ray tracing grid's box (`rt_view`)
        if let Some(rt) = &self.rt_grid {
            views.push(Some(crate::culling::CullView { view_proj: rt.cull_view_proj(), casters_only: false, reflection: false, gi: false, rt: true, layer_mask: None, lod_distance_scale: 1.0 }));
        }
        views
    }

    /// What each cull view is, in `cull_views` order (for the stats).
    fn cull_view_kinds(&self) -> Vec<crate::culling::CullViewKind> {
        use crate::culling::CullViewKind;
        let mut kinds = vec![CullViewKind::Camera];
        if let Some(atlas) = &self.spot_shadow_atlas {
            kinds.extend((0..atlas.layers).map(CullViewKind::SpotShadow));
        }
        kinds.extend((0..self.planar_reflections.len() as u32).map(CullViewKind::Reflection));
        if let Some(csm) = &self.cascaded_shadows {
            kinds.extend((0..csm.slots.len() as u32).map(CullViewKind::Cascade));
        }
        if self.sky_occlusion.is_some() {
            kinds.push(CullViewKind::SkyOcclusion);
        }
        if let Some(gi) = &self.voxel_clipmap {
            kinds.extend((0..gi.voxelizer().job_slots()).map(CullViewKind::VoxelGi));
        }
        if self.rt_grid.is_some() {
            kinds.push(CullViewKind::RtGrid);
        }
        kinds
    }

    /// Cull every visible renderable with `instance_culling` for every view that draws it (after
    /// the frame's uploads, before its shadow and main passes). Renderables with `occlusion` get
    /// the first phase here in the views culled in two phases: the camera's with `depth_size`
    /// (the GBuffer's, when the frame can build a depth pyramid), and the active reflections with
    /// `occlusion_culling`; their second phase is in `run_late_culling` and
    /// `render_planar_reflections`.
    fn run_instance_culling(&mut self, scene: &mut Scene, camera: &Camera, depth_size: Option<(u32, u32)>, target_height: u32) {
        let kinds = self.cull_view_kinds();
        self.cull_stats.begin_frame(self.device.as_ref().unwrap(), kinds);
        self.two_phase.clear();
        self.two_phase_any.clear();
        self.occlusion_views.clear();
        let culled: Vec<usize> = scene
            .ordered_indices()
            .filter(|&i| scene.get_renderable(i).is_some_and(|r| r.visible && r.instance_culling.is_some() && r.geometry.initialized))
            .collect();
        if culled.is_empty() {
            let main = self.occlusion.main_view(camera);
            self.run_cluster_culling(scene, camera, &main, target_height);
            return;
        }
        let mut views = self.cull_views(camera);
        // the camera's view, or the frozen one
        let main = self.occlusion.main_view(camera);
        views[MAIN_VIEW] = Some(main.cull);
        // the views culled in two phases, with what their occlusion test projects with
        let mut occlusion: Vec<(usize, crate::culling::OcclusionView)> = depth_size.filter(|_| self.occlusion.enabled).map(|size| (MAIN_VIEW, main.occlusion(size))).into_iter().collect();
        for (index, reflection) in self.planar_reflections.iter().enumerate() {
            if reflection.is_active() && reflection.occlusion_culling && !reflection.screen_space {
                occlusion.push((self.reflection_view(index), reflection.occlusion_view()));
            }
        }
        let occlusion_views: Vec<usize> = occlusion.iter().map(|(view, _)| *view).collect();
        let reset = self.occlusion.take_reset(camera.previous_view_projection().is_none());
        let stats = self.cull_stats.enabled;
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let pipeline = self.cull_pipeline.get_or_insert_with(|| crate::culling::CullPipeline::new(device));
        // the frame's views, in one write (those culled in two phases with what occlusion projects
        // with)
        let gpu_views: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(slot, view)| match view {
                Some(view) => view.gpu(main.lod_origin, occlusion.iter().find(|(v, _)| *v == slot).map(|(_, o)| o), stats),
                None => bytemuck::Zeroable::zeroed(),
            })
            .collect();
        pipeline.set_views(device, queue, &gpu_views);
        let mut stale_bundles = false;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/InstanceCulling") });
        for &idx in &culled {
            let r = scene.get_renderable_mut(idx).unwrap();
            let (world, index_count, casts_shadow, layers, gi_surface, rt_surface) = (r.world_matrix.to_glam(), r.geometry.index_count(), r.cast_shadow, r.layers, r.gi.is_some(), r.rt.is_some());
            // cluster LOD has no occlusion phases yet
            let clustered = r.clusters.is_some();
            let culling = r.instance_culling.as_mut().unwrap();
            stale_bundles |= culling.ensure_views(device, &pipeline.bgl, views.len());
            let two_phase_views: &[usize] = if culling.occlusion && !clustered { &occlusion_views } else { &[] };
            stale_bundles |= culling.ensure_occlusion(device, pipeline, two_phase_views);
            culling.set_two_phase(two_phase_views);
            if two_phase_views.iter().any(|&v| culling.two_phase_in(v)) {
                if reset {
                    culling.reset_visibility(&mut encoder);
                }
                self.two_phase_any.push(idx);
            }
            if culling.two_phase_in(MAIN_VIEW) {
                self.two_phase.push(idx);
            }
            culling.begin_frame(queue, &mut encoder, world, index_count, casts_shadow, layers, gi_surface, rt_surface);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Renderer/InstanceCulling"), timestamp_writes: crate::profiling::gpu_pass("Renderer/InstanceCulling").as_ref().map(crate::profiling::PassStamp::compute) });
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(1, pipeline.view_bind_group(), &[]);
            // a renderable's views in one dispatch; the shader skips those it is not drawn in
            for &idx in &culled {
                let r = scene.get_renderable(idx).unwrap();
                let culling = r.instance_culling.as_ref().unwrap();
                culling.dispatch(&mut pass);
                for (slot, view) in views.iter().enumerate() {
                    let Some(view) = view else { continue };
                    if !view.draws(r.cast_shadow, r.layers, r.gi.is_some(), r.rt.is_some()) || culling.two_phase_in(slot) {
                        continue;
                    }
                    let draw = culling.view(slot).unwrap();
                    self.cull_stats.record(slot, culling.tested(), draw.args, draw.offset, r.clusters.is_some());
                }
            }
            // occlusion's first phase, in each view culled in two phases
            if !self.two_phase_any.is_empty() {
                pass.set_pipeline(&pipeline.early);
                pass.set_bind_group(1, pipeline.view_bind_group(), &[]);
                for &view in &occlusion_views {
                    for &idx in &self.two_phase_any {
                        let r = scene.get_renderable(idx).unwrap();
                        let culling = r.instance_culling.as_ref().unwrap();
                        if !culling.two_phase_in(view) || !views[view].is_some_and(|v| v.draws(r.cast_shadow, r.layers, r.gi.is_some(), r.rt.is_some())) {
                            continue;
                        }
                        culling.dispatch_early(&mut pass, view);
                        // (tested once, by the first phase)
                        for (draw, tested) in [(culling.view(view), culling.tested()), (culling.late(view), 0)] {
                            let draw = draw.unwrap();
                            self.cull_stats.record(view, tested, draw.args, draw.offset, false);
                        }
                    }
                }
            }
        }
        queue.submit(std::iter::once(encoder.finish()));
        self.occlusion_views = occlusion_views;
        if stale_bundles {
            self.invalidate_bundle();
        }
        self.run_cluster_culling(scene, camera, &main, target_height);
    }

    /// Cluster LOD in every view, once the instances are culled. Each visible renderable with
    /// `clusters` gets its mesh's cut for each view it is drawn in (`cull_views`: the camera,
    /// with `main` the live or frozen one `target_height` pixels high, the shadow maps, the
    /// reflections and the sky's top-down view), which those views' passes draw.
    fn run_cluster_culling(&mut self, scene: &mut Scene, camera: &Camera, main: &crate::culling::MainView, target_height: u32) {
        let indices: Vec<usize> = scene.ordered_indices().filter(|&i| scene.get_renderable(i).is_some_and(|r| r.visible && r.clusters.is_some() && r.geometry.initialized)).collect();
        if indices.is_empty() {
            self.cluster_cuts.clear();
            // renderables that left the cluster path are drawn as meshes again
            if !self.clustered.is_empty() {
                self.clustered.clear();
                self.invalidate_bundle();
            }
            return;
        }
        let mut views = self.cull_views(camera);
        views[MAIN_VIEW] = Some(main.cull);
        let lods = self.cluster_views(camera, main, target_height);
        debug_assert_eq!(views.len(), lods.len(), "cluster views in cull_views order");
        // the voxel clipmap's views: a cut there that grew was too small for what it voxelized
        let gi_views = self.voxel_clipmap.as_ref().map_or(0..0, |gi| self.gi_view(0)..self.gi_view(gi.voxelizer().job_slots() as usize));
        let mut grown_gi = Vec::new();
        // the ray tracing grid's view: a cut there that grew left clusters out of its build
        let rt_view = self.rt_grid.as_ref().map(|_| self.rt_view());
        let mut grown_rt = false;
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();
        let culling = self.cluster_culling.get_or_insert_with(|| crate::clusters::ClusterCulling::new(device));
        culling.begin_frame(device);
        culling.set_views(queue, &lods.iter().map(|v| v.unwrap_or_else(bytemuck::Zeroable::zeroed)).collect::<Vec<_>>());
        let layout = &self.shared_layouts.as_ref().unwrap().cluster_mesh_bgl;
        let matrices = (self.normal_matrices_buf.as_ref().unwrap(), self.world_matrices_buf.as_ref().unwrap());
        let mut stale = false;
        let mut cuts = Vec::new();
        for &idx in &indices {
            let r = scene.get_renderable_mut(idx).unwrap();
            let world = r.world_matrix.to_glam();
            let first = r.geometry.instance_buffers.first();
            let stride = first.and_then(|cb| cb.vertex_layout()).map_or(0, |l| l.stride as u32);
            let back_faces_culled = !r.is_transparent() && r.material.options.cull_mode == crate::materials::CullMode::Back;
            for (slot, view) in views.iter().enumerate() {
                let (Some(view), Some(_)) = (view, lods[slot]) else { continue };
                if !view.draws(r.cast_shadow, r.layers, r.gi.is_some(), r.rt.is_some()) {
                    continue;
                }
                let source = match (first, r.instance_culling.as_ref()) {
                    (None, _) => crate::clusters::InstanceSource::None,
                    (Some(_), Some(c)) => {
                        let Some(draw) = c.view(slot) else { continue };
                        crate::clusters::InstanceSource::Culled { records: draw.instances, first_record: (draw.instances_offset / c.culled_stride() as u64) as u32, capacity: c.count, args: draw.args, count_word: (draw.offset / 4) as u32 + 1 }
                    }
                    (Some(cb), None) => match cb.gpu_buffer() {
                        Some(records) => crate::clusters::InstanceSource::All { records, count: r.geometry.instance_count },
                        None => continue,
                    },
                };
                let changed = r.clusters.as_mut().unwrap().prepare(device, queue, culling, layout, matrices, slot as u32, source, stride, world, back_faces_culled);
                // (only the camera's passes record bundles)
                stale |= changed && slot == MAIN_VIEW;
                if changed && gi_views.contains(&slot) && !r.dynamic {
                    grown_gi.push(slot - gi_views.start);
                }
                grown_rt |= changed && Some(slot) == rt_view;
                cuts.push((idx, slot));
            }
        }
        let gpus: Vec<(&crate::clusters::ClusterGpu, u32)> = cuts.iter().filter_map(|&(i, slot)| Some((scene.get_renderable(i)?.clusters.as_ref()?.gpu.as_ref()?, slot as u32))).collect();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Renderer/ClusterCulling") });
        culling.encode(&mut encoder, &gpus);
        queue.submit(Some(encoder.finish()));
        // what each cut claimed, to size its draw list to (a few frames later)
        culling.read_back(device, queue, &gpus);
        for (gpu, slot) in &gpus {
            self.cull_stats.record_clusters(*slot as usize, gpu.cut(*slot).unwrap().args());
        }
        // renderables joining or leaving the camera's cluster path are drawn the other way
        let prepared: Vec<usize> = cuts.iter().filter(|(_, slot)| *slot == MAIN_VIEW).map(|(i, _)| *i).collect();
        if stale || prepared != self.clustered {
            self.invalidate_bundle();
        }
        self.clustered = prepared;
        // (in draw order until now: transparent renderables last, back to front)
        cuts.sort_unstable();
        self.cluster_cuts = cuts;
        if let Some(gi) = self.voxel_clipmap.as_mut() {
            for slot in grown_gi {
                gi.cut_grew(slot);
            }
        }
        if let (true, Some(rt)) = (grown_rt, self.rt_grid.as_mut()) {
            rt.cut_grew();
        }
    }

    /// Each cull view's cluster view (`cull_views` order, `None` where that has none): its
    /// frustum, the eye, its pixels per radian (per metre in the orthographic cascades and sky
    /// view), and its budget, the error threshold times the view's scale.
    fn cluster_views(&self, camera: &Camera, main: &crate::culling::MainView, target_height: u32) -> Vec<Option<crate::clusters::ClusterViewGpu>> {
        let threshold = self.cluster_threshold;
        let shadow = threshold * self.shadow_cluster_error_scale;
        let pixels_per_radian = target_height as f32 / (2.0 * (camera.fov.to_radians() * 0.5).tan());
        let mut views = vec![Some(crate::clusters::ClusterViewGpu::new(main.cull.view_proj, main.lod_origin, pixels_per_radian, camera.near, threshold, false))];
        if let Some(atlas) = &self.spot_shadow_atlas {
            views.resize(1 + atlas.layers as usize, None);
            for slot in &self.spot_lights.shadows {
                views[spot_view(slot.layer)] = Some(cluster_view(slot.projection * slot.view, slot.projection, slot.view, atlas.resolution, projection_near(slot.projection), shadow));
            }
        }
        views.extend(self.planar_reflections.iter().map(|r| {
            let c = r.camera();
            // (the camera's near: the mirrored projection's near plane is the water, which a level
            // view meets far out)
            (r.is_active() && !r.screen_space).then(|| cluster_view(r.cull_view_proj(), c.projection_matrix.to_glam(), c.view_matrix.to_glam(), r.height(), camera.near, threshold * r.lod_error_scale))
        }));
        if let Some(csm) = &self.cascaded_shadows {
            views.extend(csm.slots.iter().map(|s| Some(cluster_view(s.projection * s.view, s.projection, s.view, csm.options.resolution, projection_near(s.projection), shadow))));
        }
        if let Some(sky) = &self.sky_occlusion {
            let c = sky.camera();
            views.push(sky.cull_view().map(|view_proj| cluster_view(view_proj, c.projection_matrix.to_glam(), c.view_matrix.to_glam(), sky.options.resolution, projection_near(c.projection_matrix.to_glam()), threshold * sky.options.lod_error_scale)));
        }
        // the clipmap's regions: orthographic, a pixel a voxel, the cut's errors within its budget
        // of voxels
        if let Some(gi) = &self.voxel_clipmap {
            let budget = gi.options().cluster_error_voxels;
            views.extend((0..gi.voxelizer().job_slots() as usize).map(|slot| {
                gi.gi_view(slot).map(|(view_proj, voxel)| {
                    let centre = view_proj.inverse().transform_point3(glam::Vec3::new(0.0, 0.0, 0.5));
                    crate::clusters::ClusterViewGpu::new(view_proj, centre, 1.0 / voxel, 0.01, budget, true)
                })
            }));
        }
        // the ray tracing grid's box: orthographic, a pixel a cell
        if let Some(rt) = &self.rt_grid {
            views.push(Some(rt.cluster_view()));
        }
        views
    }

    /// Occlusion's second phase, once the first phase's opaque depth is in `gbuffer`: build the
    /// depth pyramid from it and cull the two-phase renderables against it (not while frozen,
    /// when the second phase draws nothing).
    fn run_late_culling(&mut self, encoder: &mut wgpu::CommandEncoder, scene: &Scene, gbuffer: &GBuffer) {
        if self.two_phase.is_empty() || self.occlusion.frozen() {
            return;
        }
        let device = self.device.as_ref().unwrap();
        let pipeline = self.cull_pipeline.as_ref().unwrap();
        let (pyramid, pyramid_bind_group) = self.occlusion.pyramid_for(MAIN_VIEW, device, (gbuffer.width, gbuffer.height), pipeline);
        pyramid.build(device, encoder, &gbuffer.depth_view);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("Renderer/OcclusionCulling"), timestamp_writes: crate::profiling::gpu_pass("Renderer/OcclusionCulling").as_ref().map(crate::profiling::PassStamp::compute) });
        pass.set_pipeline(&pipeline.late);
        pass.set_bind_group(1, pipeline.view_bind_group(), &[]);
        pass.set_bind_group(2, pyramid_bind_group, &[]);
        for &idx in &self.two_phase {
            if let Some(culling) = scene.get_renderable(idx).and_then(|r| r.instance_culling.as_ref()) {
                culling.dispatch_late(&mut pass, MAIN_VIEW);
            }
        }
    }

    /// Occlusion culling for renderables whose `InstanceCulling` has `occlusion` (on by default;
    /// those renderables opt in). It applies to the camera in `render_with_postprocessing` with a
    /// single-sampled GBuffer; `render` and shadow maps cull by frustum and LOD only, and planar
    /// reflections have their own switch (`PlanarReflection::occlusion_culling`).
    ///
    /// Each frame runs in two phases. The first draws, with the rest of the opaque scene, the
    /// instances in view that the camera saw last frame; a depth pyramid is built from that depth;
    /// the second tests every instance in view against it and draws the visible ones the first
    /// left out (disoccluded, or new in view) in a second GBuffer pass, followed by the
    /// transparent renderables (which do not occlude). Everything visible is drawn the frame it
    /// appears, whatever the camera does; the history only decides which phase draws it. The
    /// occluders are everything opaque drawn in the first phase: renderables without culling
    /// (terrain, large meshes), frustum-culled instances, and the instances seen last frame.
    ///
    /// It pays where much instanced geometry is hidden and costly to draw. The second phase
    /// costs a pyramid build, a second cull and a second GBuffer pass that loads and stores every
    /// target: about 1 ms at 1440 x 810 on an Apple GPU, whose tile-based rendering already
    /// drops hidden pixels cheaply. Measure a scene before enabling it (`set_culling_stats`, and
    /// the occlusion-culling example's `bench=1`).
    pub fn set_occlusion_culling(&mut self, enabled: bool) {
        if enabled != self.occlusion.enabled {
            self.occlusion.request_reset();
        }
        self.occlusion.enabled = enabled;
    }

    pub fn occlusion_culling(&self) -> bool {
        self.occlusion.enabled
    }

    /// Forget which instances the camera saw (the renderer does on a camera cut, when the camera's
    /// `reset_motion` was called): the next frame's first phase draws none of them, and the second
    /// tests them all against the depth of the rest of the scene.
    pub fn reset_occlusion_history(&mut self) {
        self.occlusion.request_reset();
    }

    /// Debugging: freeze the camera's culling where it is. Until unfrozen, the camera's view draws
    /// the instances it drew when frozen (culled by that frustum, LOD origin and, with occlusion,
    /// that visibility), wherever the camera moves: fly round to see what is culled.
    pub fn set_freeze_culling(&mut self, frozen: bool) {
        self.occlusion.freeze = frozen;
    }

    /// Profile frames (see `profiling`): each labelled pass's GPU time, from timestamp queries
    /// (where the adapter offers `timestamp-query`), and each labelled section's CPU time. Off by
    /// default; costs a thread-local check per pass and section while off.
    pub fn set_profiling(&mut self, enabled: bool) {
        crate::profiling::set_enabled(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap(), enabled);
    }

    /// Whether frames are profiled (`set_profiling`).
    pub fn profiling(&self) -> bool {
        crate::profiling::is_enabled()
    }

    /// End a profiled frame of work recorded without a surface (offscreen tools and tests: the
    /// surface's frames end their own).
    #[doc(hidden)]
    pub fn end_profiled_frame(&self) {
        crate::profiling::end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
    }

    /// The frames profiled since the last call, averaged per frame (the GPU's arrive a few frames
    /// late); `FrameProfile::report` formats them.
    pub fn take_profile(&self) -> crate::profiling::FrameProfile {
        crate::profiling::take(self.device.as_ref().unwrap())
    }

    /// Count what instance culling does per view (a few atomics per workgroup of 64 instances), for
    /// `culling_stats`.
    pub fn set_culling_stats(&mut self, enabled: bool) {
        self.cull_stats.enabled = enabled;
    }

    /// The latest culling statistics read back from the GPU, once `set_culling_stats(true)`. The
    /// readback is asynchronous: a few frames old, and under heavy GPU load up to seconds (check
    /// `CullingStats::frame`).
    pub fn culling_stats(&self) -> Option<&crate::culling::CullingStats> {
        self.cull_stats.latest()
    }

    /// The depth pyramid occlusion culling built this frame, from the depth of its first phase
    /// (GBuffer size, `DepthReduction::Max`), once built.
    pub fn depth_pyramid(&self) -> Option<&crate::culling::DepthPyramid> {
        self.occlusion.pyramid(MAIN_VIEW)
    }

    /// Run the cubemap shadow pass for point lights.
    ///
    /// This is extracted into its own method to avoid borrow conflicts in render().
    fn run_cubemap_shadow_pass(&mut self, scene: &Scene) {
        // Collect shadow-casting point lights
        let shadow_point_lights: Vec<_> = scene
            .lights()
            .filter_map(|l| match l {
                crate::lights::Light::Point(pl) if pl.cast_shadow => {
                    Some((pl.position, pl.radius))
                }
                _ => None,
            })
            .collect();

        let csm = match self.cubemap_shadow_map.as_mut() {
            Some(csm) => csm,
            None => return,
        };

        let max = csm.max_lights as usize;
        let shadow_point_lights: Vec<_> = shadow_point_lights.into_iter().take(max).collect();

        if shadow_point_lights.is_empty() {
            return;
        }

        let (first_light_pos, first_light_radius) = shadow_point_lights[0];
        let light_pos = [first_light_pos.x, first_light_pos.y, first_light_pos.z];

        let queue = self.queue.as_ref().unwrap();
        let device = self.device.as_ref().unwrap();

        // Upload face uniforms for first shadow-casting point light
        csm.upload_face_uniforms(queue, 0, &light_pos, first_light_radius);

        // Ensure mesh buffers hold a slot per scene child (slots follow the scene index, as in
        // the renderer's own matrix buffers)
        csm.ensure_mesh_buffers(device, scene.children_len());

        // Upload mesh matrices to cubemap shadow's own buffers
        let csm_alignment = csm.matrix_alignment();
        let floats_per_slot = csm_alignment as usize / 4;

        for idx in scene.ordered_indices() {
            if let Some(r) = scene.get_renderable(idx) {
                let offset = idx * floats_per_slot;
                if offset + 16 <= csm.world_staging_len() {
                    csm.write_world_matrix(idx, r.world_matrix.as_slice());
                    csm.write_normal_matrix(idx, r.normal_matrix.as_slice());
                }
            }
        }
        csm.upload_mesh_matrices(queue);

        let shadow_far = csm.shadow_far;
        let csm_uniform_alignment = csm.uniform_alignment();

        // Render 6 faces
        for face in 0..6u32 {
            let face_slot = face as usize; // light 0, face N
            let color_view = csm.face_color_view(face_slot);

            let mut encoder = device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CubemapShadow"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: shadow_far as f64,
                                g: 0.0,
                                b: 0.0,
                                a: 0.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: csm.scratch_depth_view(),
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: crate::profiling::gpu_pass("CubemapShadow").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
                });

                pass.set_pipeline(csm.pipeline());
                let light_offset = face * csm_uniform_alignment;
                pass.set_bind_group(0, csm.light_uniform_bg(), &[light_offset]);

                for scene_idx in scene.ordered_indices() {
                    if let Some(r) = scene.get_renderable(scene_idx) {
                        if !r.visible || !r.cast_shadow || !r.geometry.initialized {
                            continue;
                        }

                        let offset = mesh_offset(scene_idx, csm_alignment);
                        pass.set_bind_group(1, csm.mesh_bg(), &[offset, offset]);
                        let g = caster(r);
                        pass.set_vertex_buffer(0, g.active_vertex_buffer().unwrap().slice(..));
                        pass.set_index_buffer(g.active_index_buffer().unwrap().slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..g.index_count(), 0, 0..1);
                    }
                }
            }
            queue.submit(std::iter::once(encoder.finish()));
        }

        // Upload point shadow params to shadow uniform buffer
        let mut shadow_data = [0.0f32; 24];
        // Preserve existing directional shadow data if present
        if let Some(vp) = self.cascaded_shadows.as_ref().and_then(|c| c.far_view_projection()) {
            let csm = self.cascaded_shadows.as_ref().unwrap();
            shadow_data[..16].copy_from_slice(&vp.to_cols_array());
            shadow_data[16] = 0.0005;
            shadow_data[17] = 2.0 * csm.options.max_distance / csm.options.resolution as f32;
            shadow_data[18] = 1.0; // shadowEnabled
        } else if self.shadows_enabled {
            if let Some(ref sm) = self.shadow_map {
                shadow_data[..16].copy_from_slice(sm.light_vp.as_slice());
                shadow_data[16] = sm.bias;
                shadow_data[17] = sm.normal_bias;
                shadow_data[18] = 1.0; // shadowEnabled
            }
        }
        shadow_data[19] = 1.0; // pointShadowEnabled
        shadow_data[20] = light_pos[0];
        shadow_data[21] = light_pos[1];
        shadow_data[22] = light_pos[2];
        shadow_data[23] = first_light_radius;

        if let Some(ref buf) = self.shadow_uniform_buf {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&shadow_data));
        }
    }

    /// Render the scene to the canvas surface (simple path).
    pub fn render(&mut self, scene: &mut Scene, camera: &mut Camera) {
        if !has_area(self.config.width, self.config.height) {
            return;
        }
        // Phase 0: Update transforms, prepare scene
        camera.update_view_matrix();
        scene.prepare(camera.position());

        // Phase 0.5: Initialize geometries, instance buffers, and pre-warm pipelines
        {
            let device = self.device.as_ref().unwrap();
            let queue = self.queue.as_ref().unwrap();
            let shared = self.shared_layouts.as_ref().unwrap();
            let format = self.presentation_format;
            let sample_count = self.config.sample_count;
            let depth_format = wgpu::TextureFormat::Depth24Plus;
            let spot_shadows = self.spot_shadow_atlas.is_some();
            let cascades = self.cascaded_shadows.is_some();
            let sky_occlusion = self.sky_occlusion.is_some();
            let reflections = !self.planar_reflections.is_empty();

            let ordered_indices: Vec<usize> = scene.ordered_indices().collect();
            for idx in ordered_indices {
                let r = scene.get_renderable_mut(idx).expect("ordered scene index should exist");
                if !r.geometry.initialized {
                    r.geometry.initialize(device);
                }
                if let Some(g) = r.shadow_geometry.as_mut().filter(|g| !g.initialized) {
                    g.initialize(device);
                }
                for cb in &mut r.geometry.instance_buffers {
                    cb.ensure_ready(device, queue);
                }
                r.material.ensure_bindables_initialized(self);
                r.material.initialize(device, shared);

                let instance_layouts: Vec<_> = r.geometry.instance_buffers.iter()
                    .filter_map(|cb| cb.vertex_layout())
                    .collect();
                let mut layouts = vec![Vertex::LAYOUT];
                for il in &instance_layouts {
                    layouts.push(il.as_layout());
                }

                r.material.get_pipeline(
                    device, &layouts,
                    &[format], depth_format, sample_count,
                );
                self.prepare_cluster_pipeline(r, &[format], depth_format, sample_count);
                if spot_shadows && r.cast_shadow {
                    r.material.get_depth_pipeline(device, &layouts, crate::shadows::SpotShadowAtlas::FORMAT, crate::shadows::SpotShadowAtlas::DEPTH_BIAS);
                }
                if (cascades || sky_occlusion) && r.cast_shadow {
                    r.material.get_depth_pipeline(device, &layouts, crate::shadows::CascadedShadowMap::FORMAT, crate::shadows::CascadedShadowMap::DEPTH_BIAS);
                }
                self.prepare_cluster_depth_pipelines(r, spot_shadows, cascades || sky_occlusion);
                self.prepare_voxel_pipeline(r, &layouts);
                if reflections {
                    r.material.get_pipeline(device, &layouts, &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, 1);
                    self.prepare_cluster_pipeline(r, &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, 1);
                }
            }
        }

        // Initialize camera GPU resources if needed
        if !camera.initialized {
            let device = self.device.as_ref().unwrap();
            let shared = self.shared_layouts.as_ref().unwrap();
            camera.gpu_initialize(device, &shared.camera_bgl, self.light_buf.as_ref().unwrap());
        }

        // Phase 1: Upload camera + per-object matrices
        self.upload_all(scene, camera);

        // GPU instance culling for every view (camera, spot shadows, reflections, cascades)
        self.update_planar_reflection_cameras(camera);
        self.update_cascaded_shadows(scene, camera);
        if let Some(sky) = self.sky_occlusion.as_mut() {
            sky.update(self.queue.as_ref().unwrap(), camera);
        }
        // the voxel clipmap's regions are views the culling serves
        self.plan_voxel_clipmap(scene, camera);
        self.run_instance_culling(scene, camera, None, self.config.height);
        self.cull_stats.end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap(), camera.frame());

        // Shadow pass
        if self.shadows_enabled && self.cascaded_shadows.is_none() {
            if let Some(ref mut sm) = self.shadow_map {
                // Find first directional light
                let dir_light_dir = scene.lights().find_map(|l| {
                    if let crate::lights::Light::Directional(dl) = l { Some(dl.direction) } else { None }
                });

                if let Some(light_dir) = dir_light_dir {
                    sm.compute_light_vp(camera, &light_dir);
                    sm.upload(self.queue.as_ref().unwrap());

                    // Upload shadow uniforms (96 bytes)
                    let mut shadow_data = [0.0f32; 24];
                    shadow_data[..16].copy_from_slice(sm.light_vp.as_slice());
                    shadow_data[16] = sm.bias;
                    shadow_data[17] = sm.normal_bias;
                    shadow_data[18] = 1.0; // shadowEnabled
                    shadow_data[19] = 0.0; // pointShadowEnabled
                    shadow_data[20] = 0.0; // pointLightPos.x
                    shadow_data[21] = 0.0; // pointLightPos.y
                    shadow_data[22] = 0.0; // pointLightPos.z
                    shadow_data[23] = 0.0; // pointShadowFar
                    if let Some(ref buf) = self.shadow_uniform_buf {
                        self.queue.as_ref().unwrap().write_buffer(buf, 0, bytemuck::cast_slice(&shadow_data));
                    }

                    // Render shadow depth pass
                    let device = self.device.as_ref().unwrap();
                    let mut shadow_encoder = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = shadow_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("Renderer/ShadowPass"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                view: sm.depth_view.as_ref().unwrap(),
                                depth_ops: Some(wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(1.0),
                                    store: wgpu::StoreOp::Store,
                                }),
                                stencil_ops: None,
                            }),
                            timestamp_writes: crate::profiling::gpu_pass("Renderer/ShadowPass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
                        });

                        pass.set_pipeline(self.shadow_pipeline.as_ref().unwrap());
                        pass.set_bind_group(0, self.shadow_light_vp_bg.as_ref().unwrap(), &[]);
                        pass.set_bind_group(1, camera.bind_group().unwrap(), &[]);

                        let alignment = self.matrix_alignment;
                        for scene_idx in scene.ordered_indices() {
                            let r = scene.get_renderable(scene_idx).unwrap();
                            if !r.visible || !r.cast_shadow || !r.geometry.initialized {
                                continue;
                            }

                            let offset = mesh_offset(scene_idx, alignment);
                            pass.set_bind_group(2, self.mesh_bind_group.as_ref().unwrap(), &[offset, offset]);

                            let g = caster(r);
                            pass.set_vertex_buffer(0, g.active_vertex_buffer().unwrap().slice(..));
                            pass.set_index_buffer(g.active_index_buffer().unwrap().slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(0..g.index_count(), 0, 0..1);
                        }
                    }
                    self.queue.as_ref().unwrap().submit(std::iter::once(shadow_encoder.finish()));
                }
            }
        }

        // Upload disabled shadow uniforms when shadows are off
        if !self.shadows_enabled && self.cubemap_shadow_map.is_none() && self.cascaded_shadows.is_none() {
            let shadow_data = [0.0f32; 24];
            if let Some(ref buf) = self.shadow_uniform_buf {
                self.queue.as_ref().unwrap().write_buffer(buf, 0, bytemuck::cast_slice(&shadow_data));
            }
        }

        // Cubemap shadow pass (point lights)
        if self.cubemap_shadow_map.is_some() {
            self.run_cubemap_shadow_pass(scene);
        }

        // Spot light shadow maps
        self.run_spot_shadow_pass(scene);
        // Cascaded sun/moon shadows
        self.run_cascade_shadow_pass(scene);
        self.run_sky_occlusion_pass(scene);
        // voxel GI: the GI renderables into voxels, lit through this frame's shadow maps
        self.run_voxel_gi(scene, camera);
        self.run_voxel_clipmap(scene, camera);

        // Planar reflections (they sample this frame's shadow maps), shaded with every light,
        // then the light clusters for the camera's passes
        if !self.planar_reflections.is_empty() {
            self.light_clusters.as_ref().unwrap().disable(self.queue.as_ref().unwrap());
        }
        self.render_planar_reflections(scene, None);
        let clusters = self.light_clusters.as_ref().unwrap();
        if self.clustered_lights {
            clusters.build(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap(), camera, self.config.width, self.config.height);
        } else {
            clusters.disable(self.queue.as_ref().unwrap());
        }

        // Check material dirty flags → invalidate bundle
        for idx in scene.ordered_indices() {
            if let Some(r) = scene.get_renderable(idx) {
                if r.material_dirty {
                    self.render_bundle = None;
                    break;
                }
            }
        }

        // Build render bundle if needed
        let format = self.presentation_format;
        let sample_count = self.config.sample_count;
        let depth_format = wgpu::TextureFormat::Depth24Plus;
        let key = (bundle_key(scene), Vec::new());
        if self.render_bundle.as_ref().is_none_or(|b| b.key != key) {
            self.render_bundle = Some(self.build_scene_bundles(
                scene,
                camera,
                &[format],
                depth_format,
                sample_count,
                key,
            ));
        }

        // Clear material_dirty flags
        let ordered: Vec<usize> = scene.ordered_indices().collect();
        for idx in ordered {
            if let Some(r) = scene.get_renderable_mut(idx) {
                r.material_dirty = false;
            }
        }

        // Phase 2+3: Create render pass and execute bundle
        // no surface texture (occluded, timed out, outdated): skip the frame, the camera's too
        let Some(output) = self.acquire_surface_texture() else {
            crate::profiling::end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
            return;
        };
        let canvas_view = output.texture.create_view(&Default::default());

        let device = self.device.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Renderer/RenderEncoder"),
        });

        let cc = &self.config.clear_color;

        {
            let color_view = if sample_count > 1 {
                self.msaa_view.as_ref().unwrap()
            } else {
                &canvas_view
            };
            let resolve = if sample_count > 1 { Some(&canvas_view) } else { None };

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/MainPass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color_view,
                    depth_slice: None,
                    resolve_target: resolve,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: cc.x as f64, g: cc.y as f64, b: cc.z as f64, a: cc.w as f64,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_view.as_ref().unwrap(),
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/MainPass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
            });

            // Static renderables from the bundles, dynamic ones drawn live
            self.draw_scene_renderables(
                &mut pass, self.render_bundle.as_ref().unwrap(), scene, camera,
                &[format], depth_format, sample_count, &[DrawSet::Opaque, DrawSet::Transmissive, DrawSet::Transparent],
            );

            // Draw GPU-driven indirect renderables in the same pass
            let fmt = self.presentation_format;
            self.draw_indirect_renderables(
                &mut pass, scene, camera,
                &[fmt], wgpu::TextureFormat::Depth24Plus,
                self.config.sample_count,
            );
        }

        self.queue.as_ref().unwrap().submit(std::iter::once(encoder.finish()));
        self.queue.as_ref().unwrap().present(output);
        camera.end_frame();
        crate::profiling::end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
    }

    /// Render scene with post-processing effects.
    /// Show `input` (an HDR image made without the GBuffer, such as the path tracer's) through
    /// `volume`'s chain (its `ToneMapEffect`, ...) on the surface. Effects that read the GBuffer
    /// find it empty.
    pub(crate) fn present_through(&mut self, input: &wgpu::TextureView, camera: &Camera, volume: &mut crate::postprocessing::PostProcessingVolume) {
        let (width, height) = (self.config.width, self.config.height);
        if !has_area(width, height) {
            return;
        }
        volume.ensure_gbuffer(width, height);
        let Some(output) = self.acquire_surface_texture() else {
            crate::profiling::end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
            return;
        };
        let canvas_view = output.texture.create_view(&Default::default());
        volume.render_from(Some(input), camera, &canvas_view, width, height);
        self.queue.as_ref().unwrap().present(output);
        crate::profiling::end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
    }

    pub fn render_with_postprocessing(
        &mut self,
        scene: &mut Scene,
        camera: &mut Camera,
        volume: &mut crate::postprocessing::PostProcessingVolume,
    ) {
        let _frame = crate::profiling::cpu_scope("frame");
        let width = self.config.width;
        let height = self.config.height;
        if !has_area(width, height) {
            return;
        }
        let (render_width, render_height) = self.render_size();
        volume.ensure_gbuffer(render_width, render_height);

        // sub-pixel jitter for temporal anti-aliasing, in rendered pixels: a Halton (2, 3)
        // sequence of 8 phases per displayed pixel, so each one still sees 8 samples when
        // rendering below the display size
        camera.jitter = if volume.wants_jitter() {
            let i = camera.frame() % jitter_phases(self.render_scale) + 1;
            [(2.0 * halton(i, 2) - 1.0) / render_width as f32, (2.0 * halton(i, 3) - 1.0) / render_height as f32]
        } else {
            [0.0, 0.0]
        };

        // Render scene to GBuffer (actually draw into it), its motion vectors only for a chain
        // that reads them
        {
            let velocity = volume.reads_velocity();
            let gbuffer = volume.gbuffer().unwrap();
            self.render_scene_to_gbuffer_with(scene, camera, gbuffer, velocity);
        }

        // Get surface texture for blit
        let t = crate::profiling::cpu_scope("frame/surface");
        // the offscreen target, or the surface's texture; with neither (occluded, timed out,
        // outdated) the GBuffer is drawn but nothing is shown, and the camera's frame doesn't end,
        // so the next one's motion vectors (and TAA's history) still reach back to the last frame
        // shown
        let (canvas_view, output) = match &self.frame_target {
            Some(texture) => (texture.create_view(&Default::default()), None),
            None => {
                let Some(output) = self.acquire_surface_texture() else {
                    crate::profiling::end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
                    return;
                };
                (output.texture.create_view(&Default::default()), Some(output))
            }
        };
        drop(t);

        // the ray tracing grid ready for the effects' traces (the hardware backend's TLAS)
        if let Some(rt) = &self.rt_grid {
            rt.grid().prepare_trace(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
        }

        // Run post-processing chain + blit
        volume.render(camera, &canvas_view, width, height);

        if let Some(output) = output {
            let _t = crate::profiling::cpu_scope("frame/present");
            self.queue.as_ref().unwrap().present(output);
        }
        camera.end_frame();
        crate::profiling::end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap());
    }

    /// Draw the scene into the GBuffer's targets, its motion vectors included.
    pub(crate) fn render_scene_to_gbuffer(&mut self, scene: &mut Scene, camera: &mut Camera, gbuffer: &GBuffer) {
        self.render_scene_to_gbuffer_with(scene, camera, gbuffer, true);
    }

    /// Draw the scene into the GBuffer's targets; its velocity pass (the materials'
    /// `outputs_velocity`) only with `velocity`, else the velocity texture keeps what it had.
    pub(crate) fn render_scene_to_gbuffer_with(
        &mut self,
        scene: &mut Scene,
        camera: &mut Camera,
        gbuffer: &GBuffer,
        velocity: bool,
    ) {
        let _scene = crate::profiling::cpu_scope("scene");
        let t = crate::profiling::cpu_scope("scene/prepare");
        camera.update_view_matrix();
        scene.prepare(camera.position());

        // Initialize camera GPU resources if needed
        if !camera.initialized {
            let device = self.device.as_ref().unwrap();
            let shared = self.shared_layouts.as_ref().unwrap();
            camera.gpu_initialize(device, &shared.camera_bgl, self.light_buf.as_ref().unwrap());
        }

        // Initialize geometries + pre-warm pipelines for GBuffer formats
        let device = self.device.as_ref().unwrap();
        let sample_count = gbuffer.sample_count;
        let spot_shadows = self.spot_shadow_atlas.is_some();
            let cascades = self.cascaded_shadows.is_some();
            let sky_occlusion = self.sky_occlusion.is_some();

        let ordered_indices: Vec<usize> = scene.ordered_indices().collect();
        for idx in ordered_indices {
            let r = scene.get_renderable_mut(idx).expect("ordered scene index should exist");
            self.prepare_for_gbuffer(r, sample_count);
            self.prepare_cluster_pipeline(r, &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, sample_count);
            let instance_layouts: Vec<_> = r.geometry.instance_buffers.iter()
                .filter_map(|cb| cb.vertex_layout())
                .collect();
            let mut layouts = vec![Vertex::LAYOUT];
            for il in &instance_layouts {
                layouts.push(il.as_layout());
            }
            if spot_shadows && r.cast_shadow {
                r.material.get_depth_pipeline(device, &layouts, crate::shadows::SpotShadowAtlas::FORMAT, crate::shadows::SpotShadowAtlas::DEPTH_BIAS);
            }
            if (cascades || sky_occlusion) && r.cast_shadow {
                r.material.get_depth_pipeline(device, &layouts, crate::shadows::CascadedShadowMap::FORMAT, crate::shadows::CascadedShadowMap::DEPTH_BIAS);
            }
            self.prepare_cluster_depth_pipelines(r, spot_shadows, cascades || sky_occlusion);
            self.prepare_voxel_pipeline(r, &layouts);
            if r.material.options.outputs_velocity {
                r.material.get_velocity_pipeline(device, &layouts);
            }
            self.prepare_cluster_velocity_pipeline(r);
            // the rendered reflections' targets are single-sampled
            if sample_count != 1 && !self.planar_reflections.is_empty() {
                self.prepare_cluster_pipeline(r, &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, 1);
            }
        }

        // Upload camera + per-object matrices
        drop(t);
        let t = crate::profiling::cpu_scope("scene/upload");
        self.upload_all(scene, camera);

        // GPU instance culling for every view (camera, spot shadows, reflections, cascades)
        drop(t);
        let t = crate::profiling::cpu_scope("scene/culling");
        self.update_planar_reflection_cameras(camera);
        self.update_cascaded_shadows(scene, camera);
        if let Some(sky) = self.sky_occlusion.as_mut() {
            sky.update(self.queue.as_ref().unwrap(), camera);
        }
        // occlusion needs the GBuffer's single-sampled depth
        let depth_size = (gbuffer.sample_count == 1).then_some((gbuffer.width, gbuffer.height));
        // the voxel clipmap's regions and the ray tracing grid's box are views the culling serves
        self.plan_voxel_clipmap(scene, camera);
        self.plan_rt_grid(scene, camera);
        self.run_instance_culling(scene, camera, depth_size, gbuffer.height);
        self.run_rt_grid(scene);
        drop(t);
        let t = crate::profiling::cpu_scope("scene/shadows");

        // Shadow pass (if enabled)
        if self.shadows_enabled && self.cascaded_shadows.is_none() {
            if let Some(ref mut sm) = self.shadow_map {
                let dir_light_dir = scene.lights().find_map(|l| {
                    if let crate::lights::Light::Directional(dl) = l { Some(dl.direction) } else { None }
                });

                if let Some(light_dir) = dir_light_dir {
                    sm.compute_light_vp(camera, &light_dir);
                    sm.upload(self.queue.as_ref().unwrap());

                    let mut shadow_data = [0.0f32; 24];
                    shadow_data[..16].copy_from_slice(sm.light_vp.as_slice());
                    shadow_data[16] = sm.bias;
                    shadow_data[17] = sm.normal_bias;
                    shadow_data[18] = 1.0; // shadowEnabled
                    if let Some(ref buf) = self.shadow_uniform_buf {
                        self.queue.as_ref().unwrap().write_buffer(buf, 0, bytemuck::cast_slice(&shadow_data));
                    }

                    let device = self.device.as_ref().unwrap();
                    let mut shadow_encoder = device.create_command_encoder(&Default::default());
                    {
                        let mut pass = shadow_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("Shadow/GBufferPath"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                view: sm.depth_view.as_ref().unwrap(),
                                depth_ops: Some(wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(1.0),
                                    store: wgpu::StoreOp::Store,
                                }),
                                stencil_ops: None,
                            }),
                            timestamp_writes: crate::profiling::gpu_pass("Shadow/GBufferPath").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
                        });

                        pass.set_pipeline(self.shadow_pipeline.as_ref().unwrap());
                        pass.set_bind_group(0, self.shadow_light_vp_bg.as_ref().unwrap(), &[]);
                        pass.set_bind_group(1, camera.bind_group().unwrap(), &[]);

                        let alignment = self.matrix_alignment;
                        for scene_idx in scene.ordered_indices() {
                            let r = scene.get_renderable(scene_idx).unwrap();
                            if !r.visible || !r.cast_shadow || !r.geometry.initialized {
                                continue;
                            }

                            let offset = mesh_offset(scene_idx, alignment);
                            pass.set_bind_group(2, self.mesh_bind_group.as_ref().unwrap(), &[offset, offset]);
                            let g = caster(r);
                            pass.set_vertex_buffer(0, g.active_vertex_buffer().unwrap().slice(..));
                            pass.set_index_buffer(g.active_index_buffer().unwrap().slice(..), wgpu::IndexFormat::Uint32);
                            pass.draw_indexed(0..g.index_count(), 0, 0..1);
                        }
                    }
                    self.queue.as_ref().unwrap().submit(std::iter::once(shadow_encoder.finish()));
                }
            }
        } else if self.cubemap_shadow_map.is_none() && self.cascaded_shadows.is_none() {
            let shadow_data = [0.0f32; 24];
            if let Some(ref buf) = self.shadow_uniform_buf {
                self.queue.as_ref().unwrap().write_buffer(buf, 0, bytemuck::cast_slice(&shadow_data));
            }
        }

        // Cubemap shadow pass (point lights)
        if self.cubemap_shadow_map.is_some() {
            self.run_cubemap_shadow_pass(scene);
        }

        // Spot light shadow maps
        self.run_spot_shadow_pass(scene);
        // Cascaded sun/moon shadows
        self.run_cascade_shadow_pass(scene);
        self.run_sky_occlusion_pass(scene);
        // voxel GI: the GI renderables into voxels, lit through this frame's shadow maps
        self.run_voxel_gi(scene, camera);
        self.run_voxel_clipmap(scene, camera);

        // Planar reflections (they sample this frame's shadow maps), shaded with every light,
        // then the light clusters for the camera's passes
        if !self.planar_reflections.is_empty() {
            self.light_clusters.as_ref().unwrap().disable(self.queue.as_ref().unwrap());
        }
        drop(t);
        let t = crate::profiling::cpu_scope("scene/reflections");
        self.render_planar_reflections(scene, Some((camera, gbuffer)));
        drop(t);
        let t = crate::profiling::cpu_scope("scene/clusters");
        let clusters = self.light_clusters.as_ref().unwrap();
        if self.clustered_lights {
            // tiles of the GBuffer's pixels (the render size)
            clusters.build(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap(), camera, gbuffer.width, gbuffer.height);
        } else {
            clusters.disable(self.queue.as_ref().unwrap());
        }

        drop(t);
        let t = crate::profiling::cpu_scope("scene/bundles");
        // Check material dirty flags → invalidate gbuffer bundle
        for idx in scene.ordered_indices() {
            if let Some(r) = scene.get_renderable(idx) {
                if r.material_dirty {
                    self.gbuffer_bundle = None;
                    break;
                }
            }
        }

        // Build GBuffer render bundle if needed (with the second occlusion phase's)
        let key = (bundle_key(scene), self.two_phase.clone());
        if self.gbuffer_bundle.as_ref().is_none_or(|b| b.key != key)
            || self.gbuffer_last_sample_count != gbuffer.sample_count
        {
            self.gbuffer_bundle = Some(self.build_scene_bundles(
                scene,
                camera,
                &GBuffer::MRT_FORMATS,
                GBuffer::DEPTH_FORMAT,
                gbuffer.sample_count,
                key,
            ));
            self.gbuffer_last_sample_count = gbuffer.sample_count;
        }

        // Clear material_dirty flags
        let ordered: Vec<usize> = scene.ordered_indices().collect();
        for idx in ordered {
            if let Some(r) = scene.get_renderable_mut(idx) {
                r.material_dirty = false;
            }
        }

        // GBuffer MRT render pass
        drop(t);
        let t = crate::profiling::cpu_scope("scene/gbuffer");
        let device = self.device.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Renderer/GBufferDraw"),
        });
        let cc = &self.config.clear_color;
        let clear = wgpu::Color { r: cc.x as f64, g: cc.y as f64, b: cc.z as f64, a: cc.w as f64 };
        let black = wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };

        // the transmissive renderables split the pass: they draw after the background copy
        let transmissive = scene.ordered_indices().filter_map(|i| scene.get_renderable(i)).any(|r| r.visible && r.geometry.initialized && r.is_transmissive());

        // Pass 1: Opaque objects (render bundle)
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/GBufferOpaquePass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.color_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.emissive_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.normal_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.albedo_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &gbuffer.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/GBufferOpaquePass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
            });
            // Static renderables from the bundles, dynamic ones drawn live; with occlusion culling,
            // only the opaque ones (the first phase); with transmissive ones, the transparent ones
            // after them (pass 2)
            let sets: &[DrawSet] = if self.two_phase.is_empty() && !transmissive { &[DrawSet::Opaque, DrawSet::Transparent] } else { &[DrawSet::Opaque] };
            self.draw_scene_renderables(
                &mut pass, self.gbuffer_bundle.as_ref().unwrap(), scene, camera,
                &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, gbuffer.sample_count, sets,
            );
        }

        // Occlusion's second phase: cull against the pyramid of the first phase's depth, then draw
        // what it found visible, and the transparent renderables
        if !self.two_phase.is_empty() {
            self.run_late_culling(&mut encoder, scene, gbuffer);
            let load = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
            let attachment = |view| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: load });
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/GBufferLatePass"),
                color_attachments: &[
                    attachment(&gbuffer.color_view),
                    attachment(&gbuffer.emissive_view),
                    attachment(&gbuffer.normal_view),
                    attachment(&gbuffer.albedo_view),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &gbuffer.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/GBufferLatePass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
            });
            self.draw_scene_renderables(
                &mut pass, self.gbuffer_bundle.as_ref().unwrap(), scene, camera,
                &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, gbuffer.sample_count, if transmissive { &[DrawSet::Late] } else { &[DrawSet::Late, DrawSet::Transparent] },
            );
        }

        // Copy opaque color → background texture (for refractive objects to sample), and its depth
        // (single-sampled: the depth texture is the one drawn into)
        encoder.copy_texture_to_texture(
            gbuffer.color_texture.as_image_copy(),
            gbuffer.background_texture.as_image_copy(),
            wgpu::Extent3d { width: gbuffer.width, height: gbuffer.height, depth_or_array_layers: 1 },
        );
        if gbuffer.sample_count == 1 {
            encoder.copy_texture_to_texture(
                gbuffer.depth_texture.as_image_copy(),
                gbuffer.background_depth_texture.as_image_copy(),
                wgpu::Extent3d { width: gbuffer.width, height: gbuffer.height, depth_or_array_layers: 1 },
            );
        }

        // Pass 2: Indirect/refractive objects (Load existing MRT + depth), the transmissive ones
        // and then the transparent ones, when there are any (an empty pass would still load and
        // store every target)
        let indirect = scene.ordered_indices().filter_map(|i| scene.get_renderable(i)).any(|r| r.visible && r.geometry.initialized && r.geometry.is_indirect());
        if indirect || transmissive {
            let load = wgpu::LoadOp::Load;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/GBufferIndirectPass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.color_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.emissive_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.normal_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.albedo_view, depth_slice: None, resolve_target: None,
                        ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &gbuffer.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/GBufferIndirectPass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
            });
            if transmissive {
                self.draw_scene_renderables(
                    &mut pass, self.gbuffer_bundle.as_ref().unwrap(), scene, camera,
                    &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, gbuffer.sample_count, &[DrawSet::Transmissive, DrawSet::Transparent],
                );
            }
            self.draw_indirect_renderables(
                &mut pass, scene, camera,
                &GBuffer::MRT_FORMATS, GBuffer::DEPTH_FORMAT, sample_count,
            );
        }

        // Pass 3: motion vectors of the materials that write them, against the GBuffer depth;
        // the rest of the velocity texture keeps NO_VELOCITY (skipped when nothing reads it)
        if velocity {
            self.draw_velocity(&mut encoder, scene, camera, gbuffer);
        }

        drop(t);
        let t = crate::profiling::cpu_scope("scene/submit");
        self.queue.as_ref().unwrap().submit(std::iter::once(encoder.finish()));
        drop(t);
        self.cull_stats.end_frame(self.device.as_ref().unwrap(), self.queue.as_ref().unwrap(), camera.frame());
    }

    /// Render scene into a GBuffer for post-processing.
    pub fn render_to_gbuffer(&mut self, scene: &mut Scene, camera: &mut Camera, gbuffer: &GBuffer) {
        camera.update_view_matrix();
        scene.prepare(camera.position());
        self.upload_all(scene, camera);

        let device = self.device.as_ref().unwrap();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Renderer/GBufferEncoder"),
        });

        let cc = &self.config.clear_color;
        let clear = wgpu::Color { r: cc.x as f64, g: cc.y as f64, b: cc.z as f64, a: cc.w as f64 };
        let black = wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };

        if gbuffer.sample_count > 1 {
            // MSAA path — clear only for now (GBuffer draw loop comes in Plan 2)
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/GBufferPass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: gbuffer.color_msaa_view.as_ref().unwrap(),
                        depth_slice: None,
                        resolve_target: Some(&gbuffer.color_view),
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Discard },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: gbuffer.emissive_msaa_view.as_ref().unwrap(),
                        depth_slice: None,
                        resolve_target: Some(&gbuffer.emissive_view),
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Discard },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: gbuffer.normal_msaa_view.as_ref().unwrap(),
                        depth_slice: None,
                        resolve_target: Some(&gbuffer.normal_view),
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Discard },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: gbuffer.albedo_msaa_view.as_ref().unwrap(),
                        depth_slice: None,
                        resolve_target: Some(&gbuffer.albedo_view),
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Discard },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: gbuffer.depth_msaa_view.as_ref().unwrap(),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/GBufferPass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
            });
        } else {
            // Non-MSAA path — clear only for now (GBuffer draw loop comes in Plan 2)
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Renderer/GBufferPass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.color_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.emissive_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.normal_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &gbuffer.albedo_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(black), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &gbuffer.depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: crate::profiling::gpu_pass("Renderer/GBufferPass").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
            });
        }

        self.queue.as_ref().unwrap().submit(std::iter::once(encoder.finish()));
    }

    /// Reads `buffer` (which needs `COPY_SRC`) back to the CPU without blocking: the copy is
    /// submitted now and the future resolves once the browser has mapped it. It holds no borrow
    /// of the renderer. Natively, awaiting it waits for the GPU.
    pub fn read_buffer_async<T: bytemuck::Pod>(&self, buffer: &wgpu::Buffer) -> super::BufferReadback<T> {
        super::BufferReadback::new(self.device(), self.queue(), buffer)
    }

    /// Read data back from a GPU buffer to CPU.
    /// Creates a staging buffer, copies, maps, and returns the data.
    pub fn read_back_buffer_sync<T: bytemuck::Pod + Clone>(&self, buffer: &wgpu::Buffer, size: u64) -> Vec<T> {
        let device = self.device.as_ref().unwrap();
        let queue = self.queue.as_ref().unwrap();

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Readback/Staging"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Readback/Encoder"),
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size);
        queue.submit(std::iter::once(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).ok();
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();

        let data = slice.get_mapped_range().unwrap();
        let result: Vec<T> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging.unmap();
        result
    }

    fn ensure_depth_copy_pipeline(&mut self) {
        if self.depth_copy_pipeline.is_some() { return; }
        let device = self.device.as_ref().unwrap();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("DepthCopy"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/depth_copy.wgsl").into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("DepthCopy/BGL"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: true,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[Some(&bgl)], immediate_size: 0,
        });
        self.depth_copy_pipeline = Some(device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("DepthCopy"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), buffers: &[], compilation_options: Default::default() },
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), targets: &[], compilation_options: Default::default() }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        }));
        self.depth_copy_bgl = Some(bgl);
    }

    pub fn copy_msaa_depth(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        msaa_depth_view: &wgpu::TextureView,
        resolved_depth_view: &wgpu::TextureView,
    ) {
        self.ensure_depth_copy_pipeline();
        let device = self.device.as_ref().unwrap();
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: self.depth_copy_bgl.as_ref().unwrap(),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(msaa_depth_view),
            }],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("DepthCopy"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: resolved_depth_view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            }),
            timestamp_writes: crate::profiling::gpu_pass("DepthCopy").as_ref().map(crate::profiling::PassStamp::render), ..Default::default()
        });
        pass.set_pipeline(self.depth_copy_pipeline.as_ref().unwrap());
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Initialize and update a compute system.
    pub fn run_system(&self, system: &mut dyn crate::systems::ComputeSystem, dt: f32) {
        if !system.is_initialized() {
            let device = self.device.as_ref().unwrap();
            let queue = self.queue.as_ref().unwrap();
            system.initialize(device, queue);
        }
        system.update(dt);
    }
}

/// Cull view of the camera; spot shadow layer `l` is `spot_view(l)`.
const MAIN_VIEW: usize = 0;

fn spot_view(layer: u32) -> usize {
    1 + layer as usize
}

/// Byte offset of scene child `scene_idx`'s slot in the per-object matrix buffers (group 2's
/// dynamic offsets). Slots follow the scene index, not the draw order, so a renderable keeps its
/// slot, and a recorded render bundle its data, whatever else is shown or hidden.
/// A renderable voxel GI's clipmap draws: its scene index, and its voxelization pipelines for
/// its mesh and for its cluster cuts (`Renderable::clusters`), whichever it has.
struct ClipmapDraw<'a> {
    index: usize,
    renderable: &'a crate::objects::Renderable,
    mesh: Option<&'a wgpu::RenderPipeline>,
    cluster: Option<&'a wgpu::RenderPipeline>,
}

/// A clipmap voxelization pass: the world box it voxelizes, the voxel size there, and for a
/// static region its cull view (the renderables' compacted instances and cluster cuts there:
/// `Renderer::gi_view`, with this frame's `cuts`); None for the dynamic renderables' whole window.
struct ClipmapPass<'c> {
    region: (glam::Vec3, glam::Vec3),
    reach: f32,
    view: Option<usize>,
    cuts: &'c [(usize, usize)],
}

/// Draw the static renderables of `draws` (with `pass_of.view`) or the dynamic ones (without)
/// into a clipmap voxelization pass, with `group` as group 3:
/// - a mesh whose world box (`bounds`, None: unknown) misses the region by more than a voxel and
///   2 % of its own size is skipped;
/// - in a static region, an instanced renderable draws its instances culled for the region (with
///   the layout its material reads), and one with cluster LOD its cut there;
/// - a dynamic one draws its instances as they are, unless culling would change their layout
///   (crossfades): it is left out.
#[allow(clippy::too_many_arguments)]
fn draw_clipmap_voxels<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    draws: &[ClipmapDraw<'a>],
    bounds: &[Option<(glam::Vec3, glam::Vec3)>],
    pass_of: &ClipmapPass<'a>,
    group: &wgpu::BindGroup,
    voxelizer: &crate::gi::ClipmapVoxelizer,
    mesh_bg: &wgpu::BindGroup,
    alignment: u32,
) {
    let (region_lo, region_hi) = pass_of.region;
    let dynamic = pass_of.view.is_none();
    for (k, d) in draws.iter().enumerate() {
        let r = d.renderable;
        if r.dynamic != dynamic {
            continue;
        }
        if let Some((lo, hi)) = bounds[k] {
            // (a material may sway or bend its vertices a little past the mesh's bounds)
            let margin = glam::Vec3::splat(pass_of.reach + 0.02 * (hi - lo).length());
            if (lo - margin).cmpgt(region_hi).any() || (hi + margin).cmplt(region_lo).any() {
                continue;
            }
        }
        let offset = mesh_offset(d.index, alignment);
        if let Some(view) = pass_of.view {
            // its cut for the region, on the cluster path
            if let Some((cut, pipeline)) = cluster_cut(pass_of.cuts, r, d.index, view).zip(d.cluster) {
                pass.set_bind_group(3, group, &[voxelizer.draw_offset(k)]);
                draw_cut(pass, r, cut, pipeline, offset);
                continue;
            }
        } else if r.instance_culling.as_ref().is_some_and(|c| c.culled_stride() != c.stride) {
            continue;
        }
        let Some(pipeline) = d.mesh else { continue };
        pass.set_pipeline(pipeline);
        if let Some(bg) = r.material.bind_group() {
            pass.set_bind_group(0, bg, &[]);
        }
        pass.set_bind_group(2, mesh_bg, &[offset, offset]);
        pass.set_bind_group(3, group, &[voxelizer.draw_offset(k)]);
        // a static region's view culls the instances; the dynamic window draws them all
        draw_geometry(pass, r, pass_of.view.filter(|_| r.instance_culling.is_some()).unwrap_or(usize::MAX));
    }
}

fn mesh_offset(scene_idx: usize, alignment: u32) -> u32 {
    scene_idx as u32 * alignment
}

/// Write every visible renderable's world matrix, last frame's world matrix (which it then
/// replaces) and normal matrix into its slot of the staging arrays, which hold `floats_per_slot`
/// floats per scene child; slot `i` is scene child `i` (`mesh_offset`).
fn write_mesh_slots(scene: &Scene, world_staging: &mut [f32], normal_staging: &mut [f32], floats_per_slot: usize) {
    for idx in scene.ordered_indices() {
        if let Some(renderable) = scene.get_renderable(idx) {
            let offset = idx * floats_per_slot;
            let world = renderable.world_matrix;
            let previous = renderable.previous_world_matrix.replace(Some(world)).unwrap_or(world);
            world_staging[offset..offset + 16].copy_from_slice(world.as_slice());
            world_staging[offset + 16..offset + 32].copy_from_slice(previous.as_slice());
            normal_staging[offset..offset + 16].copy_from_slice(renderable.normal_matrix.as_slice());
        }
    }
}

/// Whether the cached render bundles record `r` when it is visible. Dynamic renderables are
/// drawn live after them, indirect ones in `draw_indirect_renderables`.
fn is_bundled(r: &crate::objects::Renderable) -> bool {
    !r.dynamic && !r.geometry.is_indirect()
}

/// The renderables a pass's bundles hold: the scene indices of the visible bundled ones, sorted.
/// Showing, hiding, adding or un-marking one changes it, and the bundles are re-recorded.
fn bundle_key(scene: &Scene) -> Vec<usize> {
    let mut key: Vec<usize> = scene
        .ordered_indices()
        .filter(|&i| scene.get_renderable(i).is_some_and(|r| r.visible && is_bundled(r)))
        .collect();
    key.sort_unstable();
    key
}

/// Which of a planar reflection's passes to draw: the only one, or with occlusion culling the
/// first (opaque renderables, first-phase instances) or the second (second-phase instances, then
/// the transparent renderables, over the first's targets).
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReflectionPhase {
    All,
    Early,
    Late,
}

/// A planar reflection's pass `phase`: the scene's visible renderables on its layers, drawn from
/// the mirrored camera and culled for its cull view `view`.
#[allow(clippy::too_many_arguments)]
fn draw_reflection(
    encoder: &mut wgpu::CommandEncoder,
    scene: &Scene,
    cuts: &[(usize, usize)],
    reflection: &crate::reflections::PlanarReflection,
    view: usize,
    phase: ReflectionPhase,
    clear: wgpu::Color,
    mesh_bg: &wgpu::BindGroup,
    shadow_bg: Option<&wgpu::BindGroup>,
    alignment: u32,
) {
    let late = phase == ReflectionPhase::Late;
    let targets = reflection.color_attachments();
    let load = |cleared| if late { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(cleared) };
    let attachment = |view, cleared| Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: load(cleared), store: wgpu::StoreOp::Store } });
    let black = wgpu::Color::TRANSPARENT;
    let label = if late { "Renderer/PlanarReflectionLatePass" } else { "Renderer/PlanarReflectionPass" };
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[attachment(targets[0], clear), attachment(targets[1], black), attachment(targets[2], black), attachment(targets[3], black)],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: reflection.depth_attachment(),
            depth_ops: Some(wgpu::Operations { load: if late { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(1.0) }, store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        timestamp_writes: crate::profiling::gpu_pass(label).as_ref().map(crate::profiling::PassStamp::render),
        ..Default::default()
    });
    // only the surface's part of the screen, when its bounds are known
    if let Some([x, y, w, h]) = reflection.scissor() {
        pass.set_scissor_rect(x, y, w, h);
    }
    pass.set_bind_group(1, reflection.camera().bind_group().unwrap(), &[]);
    if let Some(bg) = shadow_bg {
        pass.set_bind_group(3, bg, &[]);
    }
    for scene_idx in scene.ordered_indices() {
        let Some(r) = scene.get_renderable(scene_idx) else { continue };
        if !r.visible || !r.geometry.initialized || r.layers & reflection.layer_mask == 0 {
            continue;
        }
        let two_phase = r.instance_culling.as_ref().is_some_and(|c| c.two_phase_in(view));
        let drawn = match phase {
            ReflectionPhase::All => true,
            ReflectionPhase::Early => !r.is_transparent(),
            ReflectionPhase::Late => r.is_transparent() || two_phase,
        };
        if !drawn {
            continue;
        }
        let key = crate::materials::PipelineKey {
            color_formats: GBuffer::MRT_FORMATS.to_vec(),
            depth_format: GBuffer::DEPTH_FORMAT,
            sample_count: 1,
            num_vertex_buffers: 1 + r.geometry.instance_buffers.len(),
        };
        let offset = mesh_offset(scene_idx, alignment);
        // its cut for the mirrored view, on the cluster path (single-phase: never late when opaque)
        if let Some((cut, pipeline)) = cluster_cut(cuts, r, scene_idx, view).zip(r.material.cluster_pipeline(&key)) {
            draw_cut(&mut pass, r, cut, pipeline, offset);
            continue;
        }
        let Some(pipeline) = r.material.pipeline_cache.get(&key) else { continue };
        pass.set_pipeline(pipeline);
        if let Some(bg) = r.material.bind_group() {
            pass.set_bind_group(0, bg, &[]);
        }
        pass.set_bind_group(2, mesh_bg, &[offset, offset]);
        // culled against the mirrored view, whose near plane is the water
        if late && !r.is_transparent() {
            draw_late_geometry(&mut pass, r, view);
        } else {
            draw_geometry(&mut pass, r, view);
        }
    }
}

/// A renderable's camera draw on the cluster path: its material's cluster pipeline for the pass,
/// the vertex stage's group 2, and the indirect draw the cluster cull wrote.
#[derive(Clone, Copy)]
struct CameraClusterDraw<'a> {
    pipeline: &'a wgpu::RenderPipeline,
    group: &'a wgpu::BindGroup,
    indices: &'a wgpu::Buffer,
    args: &'a wgpu::Buffer,
}

impl<'a> CameraClusterDraw<'a> {
    /// `r`'s, when it has cluster LOD ready and a cluster pipeline for a pass of `key`.
    fn of(r: &'a crate::objects::Renderable, key: &crate::materials::PipelineKey) -> Option<Self> {
        let cut = r.clusters.as_ref()?.gpu.as_ref()?.cut(MAIN_VIEW as u32)?;
        Some(Self { pipeline: r.material.cluster_pipeline(key)?, group: cut.draw_bind_group()?, indices: cut.indices(), args: cut.args() })
    }

    /// Draw it in `set` (nothing in the late set: clusters have no occlusion phases yet).
    fn draw(self, enc: &mut impl wgpu::util::RenderEncoder<'a>, set: DrawSet, offset: u32) {
        if set != DrawSet::Late {
            enc.set_bind_group(2, Some(self.group), &[offset, offset]);
            enc.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
            enc.draw_indexed_indirect(self.args, 0);
        }
    }
}

/// Renderable `r`'s (scene index `index`) cluster cut for cull view `view` this frame, if `cuts`
/// (the frame's, sorted) holds it.
fn cluster_cut<'a>(cuts: &[(usize, usize)], r: &'a crate::objects::Renderable, index: usize, view: usize) -> Option<&'a crate::clusters::Cut> {
    cuts.binary_search(&(index, view)).ok()?;
    r.clusters.as_ref()?.gpu.as_ref()?.cut(view as u32)
}

/// Draw `r`'s cluster cut `cut` with `pipeline`: its material's group 0, the cut's group 2 at
/// the renderable's matrix offset, and the indirect draw the cull wrote.
fn draw_cut<'a>(enc: &mut impl wgpu::util::RenderEncoder<'a>, r: &'a crate::objects::Renderable, cut: &'a crate::clusters::Cut, pipeline: &'a wgpu::RenderPipeline, offset: u32) {
    let Some(group) = cut.draw_bind_group() else { return };
    enc.set_pipeline(pipeline);
    if let Some(bg) = r.material.bind_group() {
        enc.set_bind_group(0, Some(bg), &[]);
    }
    enc.set_bind_group(2, Some(group), &[offset, offset]);
    enc.set_index_buffer(cut.indices().slice(..), wgpu::IndexFormat::Uint32);
    enc.draw_indexed_indirect(cut.args(), 0);
}

/// Bind a renderable's vertex and index buffers and draw it for cull view `view`: its culled,
/// compacted instances (indirect) when it has `InstanceCulling`, otherwise its geometry as is.
/// Whether static renderable `r` lies wholly outside the frustum of the shadow view `view_proj`
/// (its near plane aside: a caster between the light and the frustum still shadows it), by its
/// geometry's bounding sphere: the shadow passes skip it. Instanced renderables (culled per view on
/// the GPU), cluster ones (cut per view), dynamic ones (a skinned or vertex-animated mesh strays
/// from its CPU vertices) and those a compute pass writes are never skipped.
fn outside_shadow_frustum(r: &crate::objects::Renderable, view_proj: glam::Mat4) -> bool {
    if r.dynamic || r.clusters.is_some() || r.geometry.is_instanced() || r.geometry.is_indirect() {
        return false;
    }
    let Some((centre, radius)) = r.geometry.bounding_sphere() else { return false };
    let world = r.object.world_matrix.to_glam();
    let scale = world.x_axis.truncate().length().max(world.y_axis.truncate().length()).max(world.z_axis.truncate().length());
    let p = world.transform_point3(centre).extend(1.0);
    let radius = radius * scale;
    let (x, y, z, w) = (view_proj.row(0), view_proj.row(1), view_proj.row(2), view_proj.row(3));
    // left, right, bottom, top and far (depth 0..1: far is w - z)
    [w + x, w - x, w + y, w - y, w - z].iter().any(|plane| plane.dot(p) < -radius * plane.truncate().length())
}

/// The mesh `r` casts its shadow with: its `shadow_geometry` (uploaded, and `r` plain), or its
/// geometry.
fn caster(r: &crate::objects::Renderable) -> &crate::geometries::Geometry {
    match &r.shadow_geometry {
        Some(g) if g.initialized && !r.geometry.is_instanced() && !r.geometry.is_indirect() => g,
        _ => &r.geometry,
    }
}

/// Draw `r` into a shadow map (view `view`): its `caster` mesh, or its geometry as culled there.
fn draw_caster<'a>(enc: &mut impl wgpu::util::RenderEncoder<'a>, r: &'a crate::objects::Renderable, view: usize) {
    let g = caster(r);
    if std::ptr::eq(g, &r.geometry) {
        return draw_geometry(enc, r, view);
    }
    enc.set_vertex_buffer(0, Some(g.active_vertex_buffer().unwrap().slice(..)));
    enc.set_index_buffer(g.active_index_buffer().unwrap().slice(..), wgpu::IndexFormat::Uint32);
    enc.draw_indexed(0..g.index_count(), 0, 0..1);
}

fn draw_geometry<'a>(enc: &mut impl wgpu::util::RenderEncoder<'a>, r: &'a crate::objects::Renderable, view: usize) {
    bind_and_draw(enc, r, r.instance_culling.as_ref().and_then(|c| c.view(view)));
}

/// The surface's next texture, suboptimal or not; `None` when it is outdated, lost, occluded or
/// timed out: skip the frame then (and configure the surface again when it is outdated or lost),
/// never panic, since on macOS this runs inside winit's `drawRect:`, which cannot unwind.
/// [`Renderer::acquire_surface_texture`] reconfigures the renderer's own surface itself.
pub fn surface_texture(surface: &wgpu::Surface) -> Option<wgpu::SurfaceTexture> {
    surface_frame(surface.get_current_texture()).ok()
}

/// Why a frame finds no surface texture to draw into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceSkip {
    /// Occluded or timed out: try again next frame. On Metal a new window reads as occluded
    /// until macOS first shows it, and wgpu then hands out no drawable.
    Wait,
    /// Outdated or lost: configure the surface again, then try next frame.
    Reconfigure,
    /// A validation error, already reported to the device's error handler.
    Invalid,
}

/// The texture in the surface's answer, or why the frame has none.
fn surface_frame(current: wgpu::CurrentSurfaceTexture) -> Result<wgpu::SurfaceTexture, SurfaceSkip> {
    match current {
        wgpu::CurrentSurfaceTexture::Success(texture) | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => Ok(texture),
        wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => Err(SurfaceSkip::Wait),
        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => Err(SurfaceSkip::Reconfigure),
        wgpu::CurrentSurfaceTexture::Validation => Err(SurfaceSkip::Invalid),
    }
}

/// Draw the second phase of a renderable culled in two phases in cull view `view` this frame
/// (nothing otherwise).
fn draw_late_geometry<'a>(enc: &mut impl wgpu::util::RenderEncoder<'a>, r: &'a crate::objects::Renderable, view: usize) {
    if let Some(late) = r.instance_culling.as_ref().and_then(|c| c.late(view)) {
        bind_and_draw(enc, r, Some(late));
    }
}

fn bind_and_draw<'a>(enc: &mut impl wgpu::util::RenderEncoder<'a>, r: &'a crate::objects::Renderable, culled: Option<crate::culling::CulledDraw<'a>>) {
    enc.set_vertex_buffer(0, Some(r.geometry.active_vertex_buffer().unwrap().slice(..)));
    for (i, cb) in r.geometry.instance_buffers.iter().enumerate() {
        let buffer = match culled {
            Some(draw) if i == 0 => Some((draw.instances, draw.instances_offset)),
            _ => cb.gpu_buffer().map(|b| (b, 0)),
        };
        if let Some((buffer, offset)) = buffer {
            enc.set_vertex_buffer(i as u32 + 1, Some(buffer.slice(offset..)));
        }
    }
    enc.set_index_buffer(r.geometry.active_index_buffer().unwrap().slice(..), wgpu::IndexFormat::Uint32);
    if let Some(draw) = culled {
        enc.draw_indexed_indirect(draw.args, draw.offset);
    } else if r.geometry.is_indirect() {
        enc.draw_indexed_indirect(r.geometry.active_indirect_buffer().unwrap(), 0);
    } else {
        enc.draw_indexed(0..r.geometry.index_count(), 0, 0..r.geometry.instance_count);
    }
}

/// A cluster view from a view's frustum (`view_proj`), its projection and view matrices, its
/// target's height in pixels and its `near` distance (errors of nearer spheres are clamped to
/// it), `threshold` pixels of error: orthographic when the projection is.
fn cluster_view(view_proj: glam::Mat4, projection: glam::Mat4, view: glam::Mat4, height: u32, near: f32, threshold: f32) -> crate::clusters::ClusterViewGpu {
    // a perspective projection's w is the view depth (±1 in z's column); an orthographic one's is 1
    let orthographic = projection.z_axis.w == 0.0;
    // pixels per radian at the centre, or per metre: half the height times y's scale
    let pixels = height as f32 * 0.5 * projection.y_axis.y.abs();
    crate::clusters::ClusterViewGpu::new(view_proj, view.inverse().w_axis.truncate(), pixels, near, threshold, orthographic)
}

/// A perspective projection's near distance (0.01 when it has none to read).
fn projection_near(projection: glam::Mat4) -> f32 {
    let near = (projection.w_axis.z / projection.z_axis.z).abs();
    if near.is_finite() && near > 0.0 { near } else { 0.01 }
}

/// Whether a surface of `width` x `height` can be configured and drawn: a minimised window's is 0.
fn has_area(width: u32, height: u32) -> bool {
    width > 0 && height > 0
}

/// `width` x `height` times `scale`, rounded, at least 1 x 1.
fn scaled_size(width: u32, height: u32, scale: f32) -> (u32, u32) {
    let scaled = |n: u32| ((n as f32 * scale).round() as u32).max(1);
    (scaled(width), scaled(height))
}

/// Jitter phases for a render scale: 8 per displayed pixel.
fn jitter_phases(scale: f32) -> u32 {
    (8.0 / (scale * scale)).round() as u32
}

/// The `index`-th element (from 1) of the Halton sequence in `base`, in [0, 1).
fn halton(mut index: u32, base: u32) -> f32 {
    let mut result = 0.0;
    let mut f = 1.0;
    while index > 0 {
        f /= base as f32;
        result += f * (index % base) as f32;
        index /= base;
    }
    result
}

#[cfg(test)]
mod tests {
    #[test]
    fn float32_filterable_is_required_unless_told_otherwise() {
        use super::RendererConfig;
        use wgpu::Features;
        let (float32, timing) = (Features::FLOAT32_FILTERABLE, Features::TIMESTAMP_QUERY);
        let required = RendererConfig::default();
        assert_eq!(required.features(timing | float32), timing | float32);
        assert_eq!(required.features(timing), timing | float32);
        let optional = RendererConfig { require_float32_filterable: false, ..Default::default() };
        assert_eq!(optional.features(timing | float32), timing | float32);
        assert_eq!(optional.features(timing | Features::SHADER_F16), timing);
    }

    #[test]
    fn halton_sequence() {
        assert_eq!(super::halton(1, 2), 0.5);
        assert_eq!(super::halton(2, 2), 0.25);
        assert_eq!(super::halton(3, 2), 0.75);
        assert!((super::halton(1, 3) - 1.0 / 3.0).abs() < 1e-6);
        assert!((super::halton(2, 3) - 2.0 / 3.0).abs() < 1e-6);
        assert!((super::halton(4, 3) - 4.0 / 9.0).abs() < 1e-6);
    }

    #[test]
    fn a_frame_without_a_surface_texture_is_skipped() {
        use super::{has_area, surface_frame, SurfaceSkip};
        use wgpu::CurrentSurfaceTexture as Current;
        // Metal reads a new window as occluded until macOS first shows it (its first drawRect:)
        assert_eq!(surface_frame(Current::Occluded).err(), Some(SurfaceSkip::Wait));
        assert_eq!(surface_frame(Current::Timeout).err(), Some(SurfaceSkip::Wait));
        assert_eq!(surface_frame(Current::Outdated).err(), Some(SurfaceSkip::Reconfigure));
        assert_eq!(surface_frame(Current::Lost).err(), Some(SurfaceSkip::Reconfigure));
        assert_eq!(surface_frame(Current::Validation).err(), Some(SurfaceSkip::Invalid));
        // a minimised window's surface is neither configured nor drawn
        assert!(has_area(1600, 900));
        assert!(!has_area(0, 900));
        assert!(!has_area(1600, 0));
    }

    #[test]
    fn render_size_and_jitter_phases_follow_the_scale() {
        assert_eq!(super::scaled_size(1920, 1080, 1.0), (1920, 1080));
        assert_eq!(super::scaled_size(1920, 1080, 0.5), (960, 540));
        assert_eq!(super::scaled_size(1920, 1080, 0.67), (1286, 724));
        assert_eq!(super::scaled_size(1, 1, 0.25), (1, 1));
        assert_eq!(super::jitter_phases(1.0), 8);
        assert_eq!(super::jitter_phases(0.5), 32);
    }

    use crate::geometries::BoxGeometry;
    use crate::materials::{Material, MaterialOptions};
    use crate::math::Vec3;
    use crate::objects::{Object3D, Renderable, Scene, SceneNode};

    /// A scene of a transform node, then three boxes at x = 1, 2, 3 (the second one dynamic).
    fn three_boxes() -> Scene {
        let mut scene = Scene::new();
        scene.add(SceneNode::Transform(Object3D::new()));
        for x in 1..=3 {
            let material = Material::new("Box", "", vec![], MaterialOptions::default());
            let mut r = Renderable::new(BoxGeometry::new(1.0, 1.0, 1.0), material);
            r.set_position(x as f32, 0.0, 0.0);
            r.dynamic = x == 2;
            scene.add(SceneNode::Renderable(r));
        }
        scene.prepare(&Vec3::ZERO);
        scene
    }

    /// The x translation written into each of the scene's slots (0 where nothing was written).
    fn slot_translations(scene: &Scene) -> Vec<f32> {
        const FLOATS_PER_SLOT: usize = 64; // 256-byte slots
        let mut world = vec![0.0; scene.children_len() * FLOATS_PER_SLOT];
        let mut normal = world.clone();
        super::write_mesh_slots(scene, &mut world, &mut normal, FLOATS_PER_SLOT);
        world.chunks(FLOATS_PER_SLOT).map(|slot| slot[12]).collect()
    }

    #[test]
    fn mesh_slots_follow_the_scene_index_whatever_is_hidden() {
        let mut scene = three_boxes();
        assert_eq!(slot_translations(&scene), [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(super::mesh_offset(3, 256), 768);

        // hiding the first box leaves every other box in its slot
        scene.get_renderable_mut(1).unwrap().visible = false;
        scene.prepare(&Vec3::ZERO);
        assert_eq!(slot_translations(&scene), [0.0, 0.0, 2.0, 3.0]);
    }

    #[test]
    fn bundles_hold_the_visible_static_renderables() {
        let mut scene = three_boxes();
        assert_eq!(super::bundle_key(&scene), [1, 3]);

        // showing or hiding a dynamic renderable keeps the bundles
        scene.get_renderable_mut(2).unwrap().visible = false;
        scene.prepare(&Vec3::ZERO);
        assert_eq!(super::bundle_key(&scene), [1, 3]);

        // hiding a static one, or making it dynamic, re-records them
        scene.get_renderable_mut(1).unwrap().visible = false;
        scene.prepare(&Vec3::ZERO);
        assert_eq!(super::bundle_key(&scene), [3]);
        scene.get_renderable_mut(3).unwrap().dynamic = true;
        assert!(super::bundle_key(&scene).is_empty());
    }
}

/// A depth-only pass into a spot shadow layer (or its cache).
fn spot_shadow_pass<'e>(encoder: &'e mut wgpu::CommandEncoder, view: &wgpu::TextureView, load: wgpu::LoadOp<f32>, label: &'static str) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view, depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
        timestamp_writes: crate::profiling::gpu_pass(label).as_ref().map(crate::profiling::PassStamp::render),
        ..Default::default()
    })
}

/// Draw caster `idx` into spot shadow layer `layer`: its cut there on the cluster path, else its
/// caster mesh with its material's depth pipeline. False when it has no pipeline yet.
fn draw_spot_caster<'a>(pass: &mut wgpu::RenderPass<'a>, scene: &'a Scene, idx: usize, layer: u32, mesh_bg: &'a wgpu::BindGroup, alignment: u32, cuts: &[(usize, usize)]) -> bool {
    let Some(r) = scene.get_renderable(idx) else { return false };
    let key = crate::materials::DepthPipelineKey::new(crate::shadows::SpotShadowAtlas::FORMAT, 1 + r.geometry.instance_buffers.len(), crate::shadows::SpotShadowAtlas::DEPTH_BIAS);
    let offset = mesh_offset(idx, alignment);
    if let Some((cut, pipeline)) = cluster_cut(cuts, r, idx, spot_view(layer)).zip(r.material.cluster_depth_pipeline(&key)) {
        draw_cut(pass, r, cut, pipeline, offset);
        return true;
    }
    let Some(pipeline) = r.material.depth_pipeline_cache.get(&key) else { return false };
    pass.set_pipeline(pipeline);
    if let Some(bg) = r.material.bind_group() {
        pass.set_bind_group(0, bg, &[]);
    }
    pass.set_bind_group(2, mesh_bg, &[offset, offset]);
    // culled against this light's frustum, not the camera's
    draw_caster(pass, r, spot_view(layer));
    true
}

/// What a still shadow caster's depth depends on: its transform, its caster mesh, its depth
/// pipeline and material bind group.
fn caster_fingerprint(r: &crate::objects::Renderable, pipeline: Option<&wgpu::RenderPipeline>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for f in r.world_matrix.as_slice() {
        f.to_bits().hash(&mut h);
    }
    let g = caster(r);
    (g as *const crate::geometries::Geometry as usize, g.revision, g.vertex_count(), g.index_count(), r.geometry.revision).hash(&mut h);
    g.active_vertex_buffer().hash(&mut h);
    g.active_index_buffer().hash(&mut h);
    pipeline.hash(&mut h);
    r.material.bind_group().hash(&mut h);
    h.finish()
}

/// The texels (`[x0, y0, x1, y1)`) of a shadow map of `res`² for `view_proj` that a caster can
/// cover: its bounding sphere's box projected, two texels wider. None when that isn't known (no
/// sphere, instances, a cut) or the box reaches behind the light.
fn shadow_rect(r: &crate::objects::Renderable, view_proj: glam::Mat4, res: u32) -> Option<[u32; 4]> {
    if r.clusters.is_some() || r.geometry.is_instanced() || r.geometry.is_indirect() {
        return None;
    }
    let (centre, radius) = caster(r).bounding_sphere()?;
    let world = r.world_matrix.to_glam();
    let scale = world.x_axis.truncate().length().max(world.y_axis.truncate().length()).max(world.z_axis.truncate().length());
    let (c, radius) = (world.transform_point3(centre), radius * scale);
    let (mut lo, mut hi) = (glam::Vec2::splat(f32::MAX), glam::Vec2::splat(f32::MIN));
    for k in 0..8 {
        let corner = c + glam::Vec3::new(if k & 1 == 0 { -radius } else { radius }, if k & 2 == 0 { -radius } else { radius }, if k & 4 == 0 { -radius } else { radius });
        let p = view_proj * corner.extend(1.0);
        if p.w <= 1e-6 {
            return None;
        }
        let ndc = glam::Vec2::new(p.x, p.y) / p.w;
        // texels: x right, y down
        let t = glam::Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * res as f32;
        lo = lo.min(t);
        hi = hi.max(t);
    }
    let clamp = |v: f32| (v.max(0.0) as u32).min(res);
    let rect = [clamp(lo.x.floor() - 2.0), clamp(lo.y.floor() - 2.0), clamp(hi.x.ceil() + 2.0), clamp(hi.y.ceil() + 2.0)];
    Some(rect)
}
