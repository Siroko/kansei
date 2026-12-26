//! `render_with_postprocessing` into a texture (`Renderer::set_frame_target`), on a renderer
//! without a surface: the frame is there to read back, the camera's frames advance, and without
//! the target they are skipped again. Skipped (passes) when no adapter is available.

use kansei_core::cameras::Camera;
use kansei_core::geometries::BoxGeometry;
use kansei_core::materials::Material;
use kansei_core::math::Vec4;
use kansei_core::objects::{Renderable, Scene, SceneNode};
use kansei_core::postprocessing::PostProcessingVolume;
use kansei_core::renderers::{Renderer, RendererConfig};

const SIZE: u32 = 64;

fn pixels(renderer: &Renderer, target: &wgpu::Texture) -> Vec<[u8; 4]> {
    let staging = renderer.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (SIZE * SIZE * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = renderer.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        // (64 texels of 4 bytes: a whole aligned row)
        wgpu::TexelCopyBufferInfo { buffer: &staging, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE * 4), rows_per_image: None } },
        target.size(),
    );
    renderer.queue().submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    renderer.device().poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = staging.slice(..).get_mapped_range().unwrap();
    data.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
}

#[test]
fn a_frame_target_takes_the_frames_of_a_renderer_without_a_surface() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else { return };
    let mut renderer = Renderer::new(RendererConfig { width: SIZE, height: SIZE, sample_count: 1, clear_color: Vec4::new(0.0, 0.0, 0.2, 1.0), ..Default::default() });
    pollster::block_on(renderer.initialize_headless(&adapter));
    let mut scene = Scene::new();
    scene.add(SceneNode::Renderable(Renderable::new(BoxGeometry::new(1.0, 1.0, 1.0), Material::emissive("Box", [1.0, 0.1, 0.0]))));
    let mut camera = Camera::new(45.0, 0.1, 100.0, 1.0);
    camera.set_position(0.0, 0.0, 4.0);
    let mut volume = PostProcessingVolume::new(&renderer, vec![]);

    let target = renderer.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("Target"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.presentation_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    renderer.set_frame_target(Some(target.clone()));
    for _ in 0..3 {
        renderer.render_with_postprocessing(&mut scene, &mut camera, &mut volume);
    }
    assert_eq!(camera.frame(), 3, "each frame ends as one shown does");
    let image = pixels(&renderer, &target);
    let at = |x: u32, y: u32| image[(y * SIZE + x) as usize];
    let (middle, corner) = (at(SIZE / 2, SIZE / 2), at(1, 1));
    assert!(middle[0] > 200 && middle[2] < 40, "the box in the middle: {middle:?}");
    assert!(corner[0] < 10 && corner[2] > 60, "the clear colour round it: {corner:?}");

    renderer.set_frame_target(None);
    renderer.render_with_postprocessing(&mut scene, &mut camera, &mut volume);
    assert_eq!(camera.frame(), 3, "neither a surface nor a target: skipped");
}
