//! What is in the pool, where, and how it moves: plain data, shared by the page, the native
//! runner and the training data's dump, and written to JSON for Blender (`training/blender`).
//!
//! Metres, y up, the still water at y = 0. The pool's inside spans `POOL_HALF` round the origin,
//! its floor at `POOL_FLOOR`; the deck round it is at `DECK_HEIGHT`. Bodies move on sine paths
//! ([`Motion`]), the light on an orbit ([`LightPath`]); a [`Script`] is a set of both, fixed for
//! the demo ([`Script::demo`]) or drawn at random for training ([`Script::random`]).

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Half the pool's inside along x and z (m).
pub const POOL_HALF: [f32; 2] = [1.2, 0.8];
/// The pool's floor (m).
pub const POOL_FLOOR: f32 = -0.45;
/// The deck round the pool (m), a little over the still water.
pub const DECK_HEIGHT: f32 = 0.06;
/// How far the deck reaches from the pool's middle (m).
pub const DECK_HALF: f32 = 6.0;
/// The water's grid: vertices along x and z, a centimetre apart, over the pool's inside.
pub const GRID: [u32; 2] = [241, 161];
/// The network's resolution (16:9); its inputs are rendered at this size.
pub const NET_WIDTH: u32 = 512;
pub const NET_HEIGHT: u32 = 288;
/// The camera's vertical field of view (degrees) and depth range (m).
pub const FOV_Y: f32 = 40.0;
pub const NEAR: f32 = 0.05;
pub const FAR: f32 = 40.0;
/// The pool's tiles: their size and grout half-width (m), and colours (linear).
pub const TILE: f32 = 0.15;
pub const GROUT: f32 = 0.006;
pub const TILE_COLOR: [f32; 3] = [0.58, 0.76, 0.8];
pub const GROUT_COLOR: [f32; 3] = [0.26, 0.3, 0.32];
pub const DECK_COLOR: [f32; 3] = [0.5, 0.47, 0.43];
/// The camera orbit's range: elevation (radians) and distance (m) round `ORBIT_TARGET`.
pub const ELEVATION: [f32; 2] = [0.42, 1.3];
pub const DISTANCE: [f32; 2] = [2.6, 4.6];
pub const ORBIT_TARGET: [f32; 3] = [0.0, -0.12, 0.0];

/// What a pixel's surface is, as the network's one-hot inputs number them (0 is the sky).
pub const ID_TILES: u32 = 1;
pub const ID_DECK: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Shape {
    /// radius 1
    Sphere,
    /// 1 × 1 × 1
    Box,
    /// ring radius 1, tube radius `TORUS_TUBE`, round the y axis
    Torus,
    /// radius 1, height 1, round the y axis, centred
    Cylinder,
}

/// The torus's tube radius against its ring's.
pub const TORUS_TUBE: f32 = 0.35;

impl Shape {
    pub const ALL: [Shape; 4] = [Shape::Sphere, Shape::Box, Shape::Torus, Shape::Cylinder];

    pub fn name(self) -> &'static str {
        match self {
            Shape::Sphere => "sphere",
            Shape::Box => "box",
            Shape::Torus => "torus",
            Shape::Cylinder => "cylinder",
        }
    }
}

/// A body's surface: diffuse clay, a metal (its colour is F0) or clear glass (index 1.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Finish {
    Clay,
    Metal,
    Glass,
}

impl Finish {
    /// The surface id the network reads.
    pub fn id(self) -> u32 {
        match self {
            Finish::Clay => 3,
            Finish::Metal => 4,
            Finish::Glass => 5,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Body {
    pub shape: Shape,
    pub finish: Finish,
    /// Clay's albedo, a metal's F0, glass's tint (linear).
    pub color: [f32; 3],
    /// A metal's roughness (clay and glass ignore it).
    pub roughness: f32,
    pub position: [f32; 3],
    /// Euler angles (radians), applied x, then y, then z (`Object3D`'s order).
    pub rotation: [f32; 3],
    pub scale: [f32; 3],
}

impl Body {
    /// World from local, as `Object3D` builds it: T · Rz · Ry · Rx · S.
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_translation(Vec3::from(self.position))
            * Mat4::from_rotation_z(self.rotation[2])
            * Mat4::from_rotation_y(self.rotation[1])
            * Mat4::from_rotation_x(self.rotation[0])
            * Mat4::from_scale(Vec3::from(self.scale))
    }

    /// The sphere of the same volume, at the body's centre: what pushes the water.
    pub fn displacement_sphere(&self) -> ([f32; 3], f32) {
        let [sx, sy, sz] = self.scale;
        let volume = match self.shape {
            Shape::Sphere => 4.0 / 3.0 * std::f32::consts::PI * sx * sy * sz,
            Shape::Box => sx * sy * sz,
            Shape::Torus => 2.0 * std::f32::consts::PI.powi(2) * TORUS_TUBE * TORUS_TUBE * sx * sy * sz,
            Shape::Cylinder => std::f32::consts::PI * sx * sy * sz,
        };
        (self.position, (volume * 3.0 / (4.0 * std::f32::consts::PI)).cbrt())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Light {
    pub position: [f32; 3],
    /// The sphere light's radius (m): how soft its shadows and caustics are.
    pub radius: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct View {
    pub position: [f32; 3],
    pub target: [f32; 3],
}

impl View {
    /// On the orbit round `ORBIT_TARGET`: azimuth from +x toward +z, elevation over the deck.
    pub fn orbit(azimuth: f32, elevation: f32, distance: f32) -> Self {
        let t = Vec3::from(ORBIT_TARGET);
        let d = Vec3::new(elevation.cos() * azimuth.cos(), elevation.sin(), elevation.cos() * azimuth.sin());
        Self { position: (t + d * distance).to_array(), target: t.to_array() }
    }

    /// The camera's world matrix (camera to world, looking down its -z with y up).
    pub fn camera_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(Vec3::from(self.position), Vec3::from(self.target), Vec3::Y).inverse()
    }
}

/// One moment: what the inputs are rendered from and Cycles renders.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    pub time: f32,
    pub view: View,
    pub light: Light,
    pub bodies: Vec<Body>,
}

/// A body's path: each coordinate `base + amp · sin(freq · t + phase)`, its rotation
/// `rot0 + spin · t`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Motion {
    pub base: [f32; 3],
    pub amp: [f32; 3],
    pub freq: [f32; 3],
    pub phase: [f32; 3],
    pub rot0: [f32; 3],
    pub spin: [f32; 3],
}

impl Motion {
    pub fn still(at: [f32; 3]) -> Self {
        Self { base: at, amp: [0.0; 3], freq: [0.0; 3], phase: [0.0; 3], rot0: [0.0; 3], spin: [0.0; 3] }
    }

    pub fn at(&self, t: f32) -> ([f32; 3], [f32; 3]) {
        let p = std::array::from_fn(|k| self.base[k] + self.amp[k] * (self.freq[k] * t + self.phase[k]).sin());
        let r = std::array::from_fn(|k| self.rot0[k] + self.spin[k] * t);
        (p, r)
    }
}

/// A body and how it moves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Actor {
    pub body: Body,
    pub motion: Motion,
}

/// The light's path: an ellipse round `center` (radii `orbit`), bobbing by `bob`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightPath {
    pub center: [f32; 3],
    pub orbit: [f32; 2],
    pub speed: f32,
    pub phase: f32,
    pub bob: f32,
    pub radius: f32,
}

impl LightPath {
    pub fn at(&self, t: f32) -> Light {
        let a = self.speed * t + self.phase;
        let [cx, cy, cz] = self.center;
        Light { position: [cx + self.orbit[0] * a.cos(), cy + self.bob * (1.7 * a).sin(), cz + self.orbit[1] * a.sin()], radius: self.radius }
    }
}

/// Everything that moves, and how often drops fall on the water.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Script {
    pub actors: Vec<Actor>,
    pub light: LightPath,
    /// Drops a second, and their strength (m/s pushed down at the centre).
    pub drops: f32,
    pub drop_strength: f32,
}

impl Script {
    pub fn bodies(&self, t: f32) -> Vec<Body> {
        self.actors
            .iter()
            .map(|a| {
                let (position, rotation) = a.motion.at(t);
                Body { position, rotation, ..a.body.clone() }
            })
            .collect()
    }

    pub fn frame(&self, t: f32, view: View) -> Frame {
        Frame { time: t, view, light: self.light.at(t), bodies: self.bodies(t) }
    }

    /// The example's scene: a chrome ball bobbing through the surface, a glass ball dipping in
    /// and out, a gold ring riding the water, clay pieces in it and on its floor, and the light
    /// circling overhead.
    pub fn demo() -> Self {
        let body = |shape, finish, color: [f32; 3], roughness, scale: [f32; 3]| Body { shape, finish, color, roughness, position: [0.0; 3], rotation: [0.0; 3], scale };
        let actors = vec![
            Actor {
                body: body(Shape::Sphere, Finish::Metal, [0.92, 0.92, 0.94], 0.04, [0.17; 3]),
                motion: Motion { base: [0.35, 0.0, 0.05], amp: [0.55, 0.13, 0.4], freq: [0.31, 0.83, 0.47], phase: [0.0, 0.4, 1.2], rot0: [0.0; 3], spin: [0.0; 3] },
            },
            Actor {
                body: body(Shape::Sphere, Finish::Glass, [1.0, 1.0, 1.0], 0.0, [0.15; 3]),
                motion: Motion { base: [-0.5, 0.06, -0.1], amp: [0.32, 0.2, 0.42], freq: [0.43, 0.57, 0.29], phase: [2.0, 0.0, 0.3], rot0: [0.0; 3], spin: [0.0; 3] },
            },
            Actor {
                body: body(Shape::Torus, Finish::Metal, [1.0, 0.77, 0.34], 0.12, [0.13, 0.13, 0.13]),
                motion: Motion { base: [0.0, 0.01, 0.42], amp: [0.7, 0.025, 0.12], freq: [0.21, 1.3, 0.37], phase: [1.0, 0.0, 2.2], rot0: [0.15, 0.0, 0.0], spin: [0.0, 0.35, 0.0] },
            },
            Actor {
                body: body(Shape::Box, Finish::Clay, [0.8, 0.33, 0.12], 0.0, [0.24, 0.24, 0.24]),
                motion: Motion { base: [0.75, -0.33, -0.48], amp: [0.0; 3], freq: [0.0; 3], phase: [0.0; 3], rot0: [0.0, 0.5, 0.0], spin: [0.0, 0.2, 0.0] },
            },
            Actor {
                body: body(Shape::Cylinder, Finish::Clay, [0.18, 0.5, 0.45], 0.0, [0.09, 0.34, 0.09]),
                motion: Motion { base: [-0.85, -0.05, 0.45], amp: [0.0, 0.06, 0.0], freq: [0.0, 0.9, 0.0], phase: [0.0; 3], rot0: [0.0; 3], spin: [0.0; 3] },
            },
            Actor {
                body: body(Shape::Sphere, Finish::Clay, [0.85, 0.82, 0.76], 0.0, [0.11; 3]),
                motion: Motion { base: [-0.1, -0.2, -0.45], amp: [0.5, 0.12, 0.0], freq: [0.5, 1.0, 0.0], phase: [0.0, 1.57, 0.0], rot0: [0.0; 3], spin: [0.0; 3] },
            },
        ];
        let light = LightPath { center: [0.2, 2.3, 0.1], orbit: [1.3, 0.9], speed: 0.17, phase: 0.6, bob: 0.25, radius: 0.07 };
        Self { actors, light, drops: 20.0, drop_strength: 0.7 }
    }

    /// A random scene for the training data: up to two metal and two glass bodies and up to
    /// four clay ones, of any shape and size, floating, sinking, bobbing through the surface,
    /// resting on the floor or flying over it; a light anywhere over the pool, of any size.
    pub fn random(rng: &mut Rng) -> Self {
        let mut actors = Vec::new();
        let metals = rng.weighted(&[0.2, 0.5, 0.3]);
        let glasses = rng.weighted(&[0.25, 0.5, 0.25]);
        let clays = rng.weighted(&[0.15, 0.25, 0.25, 0.2, 0.15]);
        let finishes = std::iter::repeat_n(Finish::Metal, metals).chain(std::iter::repeat_n(Finish::Glass, glasses)).chain(std::iter::repeat_n(Finish::Clay, clays));
        for finish in finishes {
            let shape = match finish {
                Finish::Metal => [Shape::Sphere, Shape::Torus, Shape::Box, Shape::Cylinder][rng.weighted(&[0.5, 0.2, 0.15, 0.15])],
                Finish::Glass => [Shape::Sphere, Shape::Torus, Shape::Box, Shape::Cylinder][rng.weighted(&[0.55, 0.15, 0.15, 0.15])],
                Finish::Clay => Shape::ALL[rng.below(4)],
            };
            let size = rng.range(0.07, 0.22);
            let scale = match shape {
                Shape::Sphere => [size; 3],
                Shape::Box => [size * rng.range(1.0, 2.0), size * rng.range(1.0, 2.0), size * rng.range(1.0, 2.0)],
                Shape::Torus => [size * 0.8; 3],
                Shape::Cylinder => {
                    let r = size * rng.range(0.4, 0.8);
                    [r, size * rng.range(1.0, 3.0), r]
                }
            };
            let half_height = match shape {
                Shape::Sphere => size,
                Shape::Box | Shape::Cylinder => 0.5 * scale[1],
                Shape::Torus => TORUS_TUBE * scale[1],
            };
            let reach = scale[0].max(scale[2]) * if shape == Shape::Torus { 1.0 + TORUS_TUBE } else { 1.0 };
            let (color, roughness) = match finish {
                Finish::Clay => (hsv(rng.f32(), rng.range(0.15, 0.8), rng.range(0.3, 0.85)), 1.0),
                Finish::Metal => {
                    let palette = [[0.95, 0.95, 0.96], [1.0, 0.77, 0.34], [0.96, 0.64, 0.54], [0.91, 0.92, 0.92]];
                    let c = palette[rng.below(palette.len())];
                    let k = rng.range(0.65, 1.0);
                    ([c[0] * k, c[1] * k, c[2] * k], rng.range(0.02, 0.3))
                }
                Finish::Glass => {
                    if rng.chance(0.7) {
                        ([1.0, 1.0, 1.0], 0.0)
                    } else {
                        ([rng.range(0.8, 1.0), rng.range(0.85, 1.0), rng.range(0.85, 1.0)], 0.0)
                    }
                }
            };
            // where: in the water (0.85 of them) or on the deck; at a height of its own
            let on_deck = rng.chance(0.15);
            let (bx, bz) = if on_deck {
                let side = rng.below(4);
                let along = rng.range(-1.0, 1.0);
                let out = rng.range(0.15, 1.2) + reach;
                match side {
                    0 => (POOL_HALF[0] + out, along * (POOL_HALF[1] + 0.8)),
                    1 => (-POOL_HALF[0] - out, along * (POOL_HALF[1] + 0.8)),
                    2 => (along * (POOL_HALF[0] + 0.8), POOL_HALF[1] + out),
                    _ => (along * (POOL_HALF[0] + 0.8), -POOL_HALF[1] - out),
                }
            } else {
                (rng.range(-1.0, 1.0) * (POOL_HALF[0] - reach - 0.05).max(0.05), rng.range(-1.0, 1.0) * (POOL_HALF[1] - reach - 0.05).max(0.05))
            };
            let floor = if on_deck { DECK_HEIGHT } else { POOL_FLOOR };
            let by = match (on_deck, rng.weighted(&[0.4, 0.2, 0.2, 0.2])) {
                (true, 0 | 1) => floor + half_height,
                (true, _) => floor + half_height + rng.range(0.05, 0.5),
                (false, 0) => rng.range(-0.6, 0.6) * half_height,
                (false, 1) => rng.range(floor + half_height, -half_height),
                (false, 2) => floor + half_height,
                (false, _) => rng.range(half_height + 0.02, 0.7),
            };
            let moving = rng.chance(0.75);
            let amp = |rng: &mut Rng, a: f32| if moving { rng.range(0.0, a) } else { 0.0 };
            let (ax, az) = if on_deck { (amp(rng, 0.2), amp(rng, 0.2)) } else { (amp(rng, 0.45), amp(rng, 0.3)) };
            let ay = amp(rng, 0.18);
            let motion = Motion {
                base: [bx, by, bz],
                amp: [ax, ay, az],
                freq: [rng.range(0.15, 1.1), rng.range(0.3, 1.6), rng.range(0.15, 1.1)],
                phase: [rng.range(0.0, 6.3), rng.range(0.0, 6.3), rng.range(0.0, 6.3)],
                rot0: [rng.range(-0.6, 0.6), rng.range(0.0, 6.3), rng.range(-0.6, 0.6)],
                spin: [if moving { rng.range(-0.4, 0.4) } else { 0.0 }, if moving { rng.range(-1.0, 1.0) } else { 0.0 }, 0.0],
            };
            let body = Body { shape, finish, color, roughness, position: [0.0; 3], rotation: [0.0; 3], scale };
            actors.push(Actor { body, motion });
        }
        let light = LightPath {
            center: [rng.range(-1.6, 1.6), rng.range(1.0, 3.4), rng.range(-1.1, 1.1)],
            orbit: [rng.range(0.0, 1.0), rng.range(0.0, 0.8)],
            speed: rng.range(0.0, 0.35),
            phase: rng.range(0.0, 6.3),
            bob: rng.range(0.0, 0.3),
            radius: (rng.range(0.02f32.ln(), 0.25f32.ln())).exp(),
        };
        let (drops, drop_strength) = if rng.chance(0.8) { (rng.range(1.0f32.ln(), 50.0f32.ln()).exp(), rng.range(0.4, 1.0)) } else { (0.0, 0.0) };
        Self { actors, light, drops, drop_strength }
    }
}

/// A random camera on the orbit (the demo's range, a little wider), its target jittered.
pub fn random_view(rng: &mut Rng) -> View {
    let mut v = View::orbit(rng.range(0.0, std::f32::consts::TAU), rng.range(ELEVATION[0] - 0.05, ELEVATION[1] + 0.05), rng.range(DISTANCE[0] - 0.2, DISTANCE[1] + 0.3));
    for k in [0, 2] {
        v.target[k] += rng.range(-0.35, 0.35);
        v.position[k] += rng.range(-0.1, 0.1);
    }
    v.target[1] += rng.range(-0.15, 0.1);
    v
}

fn hsv(h: f32, s: f32, v: f32) -> [f32; 3] {
    let f = |n: f32| {
        let k = (n + h * 6.0) % 6.0;
        v - v * s * (k.min(4.0 - k).clamp(0.0, 1.0))
    };
    // to linear (the HSV is picked as sRGB-ish display colours)
    [f(5.0), f(3.0), f(1.0)].map(|c| c.powf(2.2))
}

/// A small deterministic generator (SplitMix64): the same seed gives the same training set on
/// every machine.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f32()
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p
    }

    /// An index drawn by the weights.
    pub fn weighted(&mut self, weights: &[f32]) -> usize {
        let total: f32 = weights.iter().sum();
        let mut x = self.f32() * total;
        for (i, w) in weights.iter().enumerate() {
            if x < *w {
                return i;
            }
            x -= w;
        }
        weights.len() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn body_matrix_matches_object3d_order() {
        let b = Body { shape: Shape::Box, finish: Finish::Clay, color: [1.0; 3], roughness: 1.0, position: [1.0, 2.0, 3.0], rotation: [0.3, -0.7, 1.1], scale: [0.5, 2.0, 1.5] };
        let mut o = kansei_core::objects::Object3D::new();
        o.position = kansei_core::math::Vec3::new(1.0, 2.0, 3.0);
        o.rotation = kansei_core::math::Vec3::new(0.3, -0.7, 1.1);
        o.scale = kansei_core::math::Vec3::new(0.5, 2.0, 1.5);
        o.update_model_matrix();
        let k = o.model_matrix.to_glam();
        assert!(k.abs_diff_eq(b.matrix(), 1e-5), "{k} vs {}", b.matrix());
    }

    #[test]
    fn python_constants_match() {
        let py = include_str!("../training/nf/constants.py");
        let value = |name: &str| -> Vec<f32> {
            let line = py.lines().find(|l| l.starts_with(&format!("{name} = "))).unwrap_or_else(|| panic!("{name} missing"));
            line.split('=').nth(1).unwrap().trim().trim_matches(|c| c == '(' || c == ')').split(',').map(|v| v.trim().parse().unwrap()).collect()
        };
        assert_eq!(value("TILE"), [TILE]);
        assert_eq!(value("GROUT"), [GROUT]);
        assert_eq!(value("TILE_COLOR"), TILE_COLOR);
        assert_eq!(value("GROUT_COLOR"), GROUT_COLOR);
        assert_eq!(value("DECK_COLOR"), DECK_COLOR);
        assert_eq!(value("TORUS_TUBE"), [TORUS_TUBE]);
    }

    #[test]
    fn random_scripts_are_deterministic_and_in_range() {
        let (a, b) = (Script::random(&mut Rng::new(7)), Script::random(&mut Rng::new(7)));
        assert_eq!(a, b);
        let mut rng = Rng::new(1);
        for _ in 0..200 {
            let s = Script::random(&mut rng);
            assert!(s.actors.len() <= 8);
            let l = s.light.at(3.0);
            assert!(l.position[1] > 0.5 && l.radius >= 0.019 && l.radius <= 0.251);
        }
    }
}
