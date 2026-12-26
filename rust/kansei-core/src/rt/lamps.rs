//! The small lights at the rays' hits: [`RtLamps`].

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use super::local_lights::LightGpu;
use super::RtLocalLight;

/// The most lamps `RtLamps` holds; the rest of a longer list are left out.
pub const RT_LAMPS_MAX: usize = 160;
const CELLS: usize = 3400;
/// The lamps a cell lists, and the ones every point looks at.
const LISTED: usize = 16;
const NONE: u8 = 255;

/// The WGSL `KanseiRtLamps` and what reads it, before the includer's binding.
pub(crate) const RT_LAMPS_WGSL: &str = include_str!("shaders/rt_lamps.wgsl");

/// The WGSL `KanseiRtLamps`' header; its lamps and its cells follow.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HeaderGpu {
    origin: [f32; 3],
    cell: f32,
    dims: [u32; 3],
    count: u32,
    moving: [u8; LISTED],
    pad: [u32; 4],
}

const LAMPS_AT: usize = std::mem::size_of::<HeaderGpu>();
const CELLS_AT: usize = LAMPS_AT + RT_LAMPS_MAX * std::mem::size_of::<LightGpu>();
pub(crate) const SIZE: usize = CELLS_AT + CELLS * LISTED;

/// A buffer of no lamps, for an effect without them.
pub(crate) fn no_lamps(device: &wgpu::Device) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some("RtLamps/None"), size: SIZE as u64, usage: wgpu::BufferUsages::UNIFORM, mapped_at_creation: false })
}

/// [`super::RtLocalLightsEffect`]'s lights for the other ray-traced effects: `RtDiffuseGiEffect`
/// (its hits lit by one drawn at random, with a shadow ray), `RtReflectionsEffect` and its glass
/// (their hits lit by them all, the two strongest shadowed): `set_lamps(Some(lamps.buffer()))` on
/// each, once. Without it a surface those lamps light is dark in a mirror and through glass, and
/// gives no bounce.
///
/// `update` each frame with every lamp in the same order, a dark one with a black colour: over the
/// box given (the ray tracing grid's: no ray hits past it) a grid of cells lists the lamps nearest
/// and strongest at each, made again only when lamps come or brighten; up to sixteen may move.
pub struct RtLamps {
    buffer: wgpu::Buffer,
    /// what the cells were made from: each lamp's place, range and the strongest it has been
    made: Vec<(Vec3, f32, f32)>,
    bounds: Option<(Vec3, Vec3)>,
    lists: Lists,
}

#[derive(Default)]
struct Lists {
    origin: Vec3,
    cell: f32,
    dims: [u32; 3],
    cells: Vec<[u8; LISTED]>,
}

fn strength(l: &RtLocalLight) -> f32 {
    l.color[0] * 0.2126 + l.color[1] * 0.7152 + l.color[2] * 0.0722
}

/// The cells over `lo` to `hi` and the lamps (place, range, strength) that give the most light in
/// each, the strongest first.
fn list(lamps: &[(Vec3, f32, f32)], lo: Vec3, hi: Vec3) -> Lists {
    let size = (hi - lo).max(Vec3::splat(1e-3));
    let mut cell = (size.x * size.y * size.z / CELLS as f32).cbrt();
    let dims = loop {
        let d = (size / cell).ceil().max(Vec3::ONE).as_uvec3();
        if (d.x * d.y * d.z) as usize <= CELLS {
            break d;
        }
        cell *= 1.02;
    };
    let half = cell * 0.5 * 3.0f32.sqrt();
    let mut cells = Vec::with_capacity((dims.x * dims.y * dims.z) as usize);
    let mut reach: Vec<(f32, u8)> = Vec::with_capacity(lamps.len());
    for i in 0..dims.x * dims.y * dims.z {
        let at = glam::UVec3::new(i % dims.x, (i / dims.x) % dims.y, i / (dims.x * dims.y));
        let centre = lo + (at.as_vec3() + 0.5) * cell;
        reach.clear();
        for (k, (p, range, strength)) in lamps.iter().enumerate() {
            let d2 = p.distance_squared(centre);
            if *strength > 0.0 && d2 < (range + half) * (range + half) {
                let window = (1.0 - (d2 / (range * range)).powi(2)).max(0.02);
                reach.push((strength * window * window / d2.max(half * half), k as u8));
            }
        }
        reach.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut listed = [NONE; LISTED];
        for (slot, (_, k)) in listed.iter_mut().zip(&reach) {
            *slot = *k;
        }
        cells.push(listed);
    }
    Lists { origin: lo, cell, dims: dims.to_array(), cells }
}

impl RtLamps {
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor { label: Some("RtLamps"), size: SIZE as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Self { buffer, made: Vec::new(), bounds: None, lists: Lists::default() }
    }

    /// The uniform the effects read (`set_lamps`).
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }

    /// This frame's lamps, in the same order every frame, and the box their light is looked up in.
    pub fn update(&mut self, queue: &wgpu::Queue, lamps: &[RtLocalLight], lo: Vec3, hi: Vec3) {
        let lamps = &lamps[..lamps.len().min(RT_LAMPS_MAX)];
        let mut moving = [NONE; LISTED];
        let mut moved = 0;
        let mut stale = self.bounds != Some((lo, hi)) || self.made.len() != lamps.len();
        if !stale {
            for (k, (l, (at, range, most))) in lamps.iter().zip(&self.made).enumerate() {
                if l.position.distance_squared(*at) > 1e-10 {
                    if moved < LISTED {
                        moving[moved] = k as u8;
                    }
                    moved += 1;
                } else if strength(l) > most * 1.25 || (l.range - range).abs() > range * 0.05 {
                    stale = true;
                }
            }
        }
        if stale || moved > LISTED {
            let before = if self.made.len() == lamps.len() { std::mem::take(&mut self.made) } else { Vec::new() };
            // (one that moves stays out of the cells: every point looks at it)
            self.made = lamps
                .iter()
                .enumerate()
                .map(|(k, l)| {
                    let seen = before.get(k).filter(|b| b.0 == l.position).map_or(0.0, |b| b.2);
                    (l.position, l.range, strength(l).max(seen))
                })
                .collect();
            self.lists = list(&self.made, lo, hi);
            self.bounds = Some((lo, hi));
            moving = [NONE; LISTED];
            queue.write_buffer(&self.buffer, CELLS_AT as u64, bytemuck::cast_slice(&self.lists.cells));
        } else {
            // a lamp listed in the cells it was in and moving since would count twice near them
            for k in moving.iter().filter(|k| **k != NONE) {
                let mut changed = false;
                for cell in &mut self.lists.cells {
                    if let Some(at) = cell.iter().position(|c| c == k) {
                        cell.copy_within(at + 1.., at);
                        cell[LISTED - 1] = NONE;
                        changed = true;
                    }
                }
                if changed {
                    queue.write_buffer(&self.buffer, CELLS_AT as u64, bytemuck::cast_slice(&self.lists.cells));
                }
            }
        }
        let header = HeaderGpu { origin: self.lists.origin.to_array(), cell: self.lists.cell, dims: self.lists.dims, count: lamps.len() as u32, moving, pad: [0; 4] };
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(&header));
        let gpu: Vec<LightGpu> = lamps.iter().map(LightGpu::from).collect();
        if !gpu.is_empty() {
            queue.write_buffer(&self.buffer, LAMPS_AT as u64, bytemuck::cast_slice(&gpu));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buffer_fits_a_uniform_everywhere() {
        assert!(SIZE <= 65536, "{SIZE}");
        assert_eq!(LAMPS_AT, 64);
        assert_eq!(CELLS_AT % 16, 0);
    }

    /// Every cell lists the lamps that give the most light at its middle, the strongest first, and
    /// none out of reach.
    #[test]
    fn a_cell_lists_the_lamps_that_matter_there() {
        let lamps: Vec<_> = (0..60).map(|k| (Vec3::new((k % 10) as f32 * 0.2, 0.1, (k / 10) as f32 * 0.2), 0.7, 1.0 + (k % 7) as f32)).collect();
        let (lo, hi) = (Vec3::new(-0.2, 0.0, -0.2), Vec3::new(2.2, 0.5, 1.2));
        let l = list(&lamps, lo, hi);
        assert!(l.cells.len() <= CELLS && l.cells.len() > CELLS / 2, "{}", l.cells.len());
        assert!((Vec3::from(l.dims.map(|d| d as f32)) * l.cell).cmpge(hi - lo - 1e-4).all());
        for (i, cell) in l.cells.iter().enumerate() {
            let i = i as u32;
            let at = glam::UVec3::new(i % l.dims[0], (i / l.dims[0]) % l.dims[1], i / (l.dims[0] * l.dims[1]));
            let centre = l.origin + (at.as_vec3() + 0.5) * l.cell;
            let listed = cell.iter().take_while(|k| **k != NONE).count();
            assert!(cell[listed..].iter().all(|k| *k == NONE), "no gaps");
            let nearest = lamps.iter().filter(|(p, r, _)| p.distance(centre) < *r).count();
            assert!(listed >= nearest.min(LISTED), "{listed} of {nearest}");
        }
    }
}
