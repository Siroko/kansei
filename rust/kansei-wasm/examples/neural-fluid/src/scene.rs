//! What is in the scene, where, and how it moves: plain data, shared by the page, the native
//! runner and the training data's dump, and written to JSON for Blender (`training/blender`).
//!
//! Metres, y up, the still water at y = 0. A pool of dark mosaic tiles (its inside spans
//! `POOL_HALF` round the origin, its floor at `POOL_FLOOR`), a raised basin with a stone rim, in
//! the middle of the Sponza atrium's nave (`sponza`): the nave runs along x, its floor at
//! `FLOOR_Y`, walled by the arcades' columns and banners at about `NAVE_HALF[1]` either side, open
//! to the sky. Bodies, in the water and on the nave's floor or on stone plinths, are ice and glass
//! (crystals, clusters, gems, chunks, the Stanford dragon), polished metal (spheres, rings, a
//! torus-knot sculpture) and clay. One key light, a small sphere far off like the sun, comes in
//! through the open roof and throws their shadows and caustics; a sunset sky fills (the
//! reference's HDR environment: Kansei and the network know only that it is always the same).
//!
//! Bodies move on sine paths ([`Motion`]), the key light round the scene ([`LightPath`]); a
//! [`Script`] is a set of both, fixed for the demo ([`Script::demo`]) or drawn at random around
//! that look for training ([`Script::random`]).

use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};

/// Half the pool's inside along x and z (m).
pub const POOL_HALF: [f32; 2] = [1.2, 0.8];
/// The pool's floor (m).
pub const POOL_FLOOR: f32 = -0.45;
/// The pool's tiles reach up to here; the basin rim's stone lip goes on up to `COPING_TOP`.
pub const TILE_TOP: f32 = 0.04;
/// The basin's rim: its width and its top (m); its outer walls go down to the floor.
pub const COPING_WIDTH: f32 = 0.22;
pub const COPING_TOP: f32 = 0.09;
/// The nave's floor round the basin (m).
pub const FLOOR_Y: f32 = -0.5;
/// Sponza's place: added to the glTF's positions (after its scale), so the nave's floor is at
/// `FLOOR_Y` and the nave is centred on the pool along x.
pub const SPONZA_OFFSET: [f32; 3] = [0.5, -0.48, 0.3];
/// The nave's free floor round the pool: half its length along x and its width along z (m)
/// between the arcades' banners.
pub const NAVE_HALF: [f32; 2] = [7.5, 1.9];
/// The camera keeps this far from the nave's middle along z (inside the banners).
pub const CAMERA_Z_LIMIT: f32 = 1.45;
/// The water's grid: vertices along x and z, a centimetre apart, over the pool's inside.
pub const GRID: [u32; 2] = [241, 161];
/// The network's resolution (16:9); its inputs are rendered at this size.
pub const NET_WIDTH: u32 = 512;
pub const NET_HEIGHT: u32 = 288;
/// The camera's vertical field of view (degrees) and depth range (m).
pub const FOV_Y: f32 = 40.0;
pub const NEAR: f32 = 0.05;
pub const FAR: f32 = 80.0;

/// The pool's mosaic: tile size and grout half-width (m), colours (linear albedo), and how much
/// tiles vary one to the next.
pub const MOSAIC: f32 = 0.075;
pub const MOSAIC_GROUT: f32 = 0.0035;
pub const TILE_COLOR: [f32; 3] = [0.03, 0.14, 0.17];
pub const GROUT_COLOR: [f32; 3] = [0.28, 0.31, 0.31];
pub const TILE_VARIATION: f32 = 0.15;
pub const COPING_COLOR: [f32; 3] = [0.5, 0.47, 0.42];
/// The basin's stone: blocks `STONE` (m, along and across their course) in a running bond, their
/// joints' half-width, colours and variation.
pub const STONE: [f32; 2] = [0.42, 0.21];
pub const STONE_JOINT: f32 = 0.004;
pub const STONE_COLOR: [f32; 3] = [0.52, 0.46, 0.38];
pub const JOINT_COLOR: [f32; 3] = [0.24, 0.21, 0.18];
pub const STONE_VARIATION: f32 = 0.12;

/// The camera orbit's range: elevation (radians) and distance (m) round `ORBIT_TARGET`.
pub const ELEVATION: [f32; 2] = [0.25, 1.3];
pub const DISTANCE: [f32; 2] = [2.6, 6.0];
pub const ORBIT_TARGET: [f32; 3] = [-0.6, -0.05, 0.0];

/// What a pixel's surface is, as the network's one-hot inputs number them (0 is the sky): the
/// pool's tiles, then every other diffuse surface (the basin's rim, Sponza, plinths).
pub const ID_TILES: u32 = 1;
pub const ID_STONE: u32 = 2;

/// How a surface's albedo is made (the input material's and Blender's switch): plain, the pool's
/// mosaic, the basin's stone blocks, or a texture (Sponza's).
pub const PATTERN_PLAIN: u32 = 0;
pub const PATTERN_MOSAIC: u32 = 1;
pub const PATTERN_STONE: u32 = 2;
pub const PATTERN_TEXTURE: u32 = 3;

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
    /// radius 0.5, 2 tall, round the y axis, centred
    Capsule,
    /// a hexagonal ice crystal: flat base at y = -1, a pointed tip at y = 1, 0.4 across its corners
    Crystal,
    /// five crystals growing out of one base
    Cluster,
    /// a faceted gem (an icosahedron, radius 1)
    Gem,
    /// an irregular faceted chunk of ice, about radius 1
    Chunk,
    /// a (2, 3) torus knot, about 1.2 across
    Knot,
    /// the Stanford dragon (the low-poly `assets/dragon_low.bin`; Cycles renders the scan), 2
    /// long along x, 1.41 tall, centred on its bounding box
    Dragon,
}

/// The torus's tube radius against its ring's.
pub const TORUS_TUBE: f32 = 0.35;

impl Shape {
    pub const ALL: [Shape; 11] = [Shape::Sphere, Shape::Box, Shape::Torus, Shape::Cylinder, Shape::Capsule, Shape::Crystal, Shape::Cluster, Shape::Gem, Shape::Chunk, Shape::Knot, Shape::Dragon];

    pub fn name(self) -> &'static str {
        match self {
            Shape::Sphere => "sphere",
            Shape::Box => "box",
            Shape::Torus => "torus",
            Shape::Cylinder => "cylinder",
            Shape::Capsule => "capsule",
            Shape::Crystal => "crystal",
            Shape::Cluster => "cluster",
            Shape::Gem => "gem",
            Shape::Chunk => "chunk",
            Shape::Knot => "knot",
            Shape::Dragon => "dragon",
        }
    }
}

/// A body's surface: diffuse clay or stone, a metal (its colour is F0), glass or ice (its
/// colour a tint, its roughness frosting it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Finish {
    Clay,
    Metal,
    Glass,
    Stone,
}

impl Finish {
    /// The surface id the network reads.
    pub fn id(self) -> u32 {
        match self {
            Finish::Clay => 3,
            Finish::Metal => 4,
            Finish::Glass => 5,
            Finish::Stone => ID_STONE,
        }
    }
}

fn default_ior() -> f32 {
    1.5
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Body {
    pub shape: Shape,
    pub finish: Finish,
    /// Clay's or stone's albedo, a metal's F0, glass's tint (linear).
    pub color: [f32; 3],
    /// A metal's or glass's roughness (clay and stone ignore it).
    pub roughness: f32,
    /// Glass's index of refraction (1.31 for ice, 1.5 for glass).
    #[serde(default = "default_ior")]
    pub ior: f32,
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
        let volume = crate::world::unit_volume(self.shape) * sx * sy * sz;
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

    /// The same view, the camera moved along z if need be to stay inside the nave's banners.
    pub fn in_nave(mut self) -> Self {
        self.position[2] = self.position[2].clamp(-CAMERA_Z_LIMIT, CAMERA_Z_LIMIT);
        self.position[0] = self.position[0].clamp(-NAVE_HALF[0], NAVE_HALF[0]);
        self
    }

    /// The camera's world matrix (camera to world, looking down its -z with y up).
    pub fn camera_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(Vec3::from(self.position), Vec3::from(self.target), Vec3::Y).inverse()
    }

    /// Where the ray through `ndc` (x right, y up, -1 to 1) of a view `aspect` wide meets the
    /// still water, if inside the pool more than `margin` from its walls: (x, z).
    pub fn water_point(&self, ndc: [f32; 2], aspect: f32, margin: f32) -> Option<[f32; 2]> {
        let eye = Vec3::from(self.position);
        let forward = (Vec3::from(self.target) - eye).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let t = (FOV_Y.to_radians() * 0.5).tan();
        let ray = (forward + right * (ndc[0] * t * aspect) + up * (ndc[1] * t)).normalize();
        if ray.y >= -1e-4 {
            return None;
        }
        let hit = eye + ray * (-eye.y / ray.y);
        (hit.x.abs() <= POOL_HALF[0] - margin && hit.z.abs() <= POOL_HALF[1] - margin).then_some([hit.x, hit.z])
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
    pub fn still(at: [f32; 3], rotation: [f32; 3]) -> Self {
        Self { base: at, amp: [0.0; 3], freq: [0.0; 3], phase: [0.0; 3], rot0: rotation, spin: [0.0; 3] }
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

/// The key light's path: `distance` from the origin, circling at `speed` (radians a second)
/// from `azimuth` and swinging by `azimuth_amp`, its elevation swinging by `elevation_amp`; its
/// size an angle, as a sun's. It is far outside Sponza: it reaches the nave through the open roof
/// when it is high, or low along the nave.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightPath {
    pub azimuth: f32,
    pub speed: f32,
    /// A swing of the azimuth (radians) at `azimuth_freq`.
    #[serde(default)]
    pub azimuth_amp: f32,
    #[serde(default)]
    pub azimuth_freq: f32,
    pub elevation: f32,
    pub elevation_amp: f32,
    pub elevation_freq: f32,
    pub distance: f32,
    /// Angular radius (radians).
    pub angle: f32,
}

impl LightPath {
    pub fn at(&self, t: f32) -> Light {
        let a = self.azimuth + self.speed * t + self.azimuth_amp * (self.azimuth_freq * t).sin();
        let e = self.elevation + self.elevation_amp * (self.elevation_freq * t).sin();
        let d = self.distance;
        Light { position: [d * e.cos() * a.cos(), d * e.sin(), d * e.cos() * a.sin()], radius: d * self.angle.tan() }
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

/// The most bodies a scene has.
pub const MAX_ACTORS: usize = 16;

/// The unit dragon's half height (`world::shape_extent(Shape::Dragon)[1]`, rounded up a little).
pub const DRAGON_HALF_HEIGHT: f32 = 0.705;

fn body(shape: Shape, finish: Finish, color: [f32; 3], roughness: f32, ior: f32, scale: [f32; 3]) -> Body {
    Body { shape, finish, color, roughness, ior, position: [0.0; 3], rotation: [0.0; 3], scale }
}

/// Ice's tint and index, and clear glass's.
const ICE: ([f32; 3], f32) = ([0.86, 0.95, 1.0], 1.31);
const GLASS: ([f32; 3], f32) = ([1.0, 1.0, 1.0], 1.5);
/// A pale sea-green glass tint: the hero dragon's, so its glass reads.
const SEA_GLASS: [f32; 3] = [0.8, 0.95, 0.91];
const CHROME: [f32; 3] = [0.93, 0.93, 0.95];
const GOLD: [f32; 3] = [1.0, 0.77, 0.34];
const COPPER: [f32; 3] = [0.96, 0.64, 0.54];
const TERRACOTTA: [f32; 3] = [0.55, 0.22, 0.12];
const PLINTH: [f32; 3] = [0.45, 0.43, 0.4];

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

    /// The example's scene, in Sponza's nave. Beside the basin at its -x end: a clear glass
    /// Stanford dragon, the sun low along the nave behind it throwing its caustics onto the floor,
    /// the basin's rim and the water, swinging slowly so they sweep. In the water: a chrome ball
    /// bobbing, a chunk of ice and two ice cubes drifting, a gold ring riding the ripples, a glass
    /// ball dipping in and out. Round the basin: a polished torus knot and a cluster of ice
    /// crystals on stone plinths, a frosted gem and a lone crystal along its sides, terracotta and
    /// pale clay forms.
    pub fn demo() -> Self {
        let a = |body: Body, motion: Motion| Actor { body, motion };
        let still = Motion::still;
        let f = FLOOR_Y;
        let actors = vec![
            // the centrepiece: the dragon, of pale sea-green glass, on the floor beside the basin,
            // side on to the nave
            a(body(Shape::Dragon, Finish::Glass, SEA_GLASS, 0.0, GLASS.1, [0.62; 3]), still([-1.78, f + DRAGON_HALF_HEIGHT * 0.62, 0.0], [0.0, 1.45, 0.0])),
            // in the water: a chrome ball, a chunk of ice, a gold ring, a glass ball dipping in
            // and out, two ice cubes
            a(body(Shape::Sphere, Finish::Metal, CHROME, 0.03, 1.5, [0.14; 3]), Motion { base: [0.25, 0.0, 0.15], amp: [0.6, 0.12, 0.35], freq: [0.27, 0.83, 0.41], phase: [0.0, 0.4, 1.2], rot0: [0.0; 3], spin: [0.0; 3] }),
            a(body(Shape::Chunk, Finish::Glass, ICE.0, 0.03, ICE.1, [0.16, 0.12, 0.14]), Motion { base: [-0.45, 0.02, -0.3], amp: [0.35, 0.03, 0.3], freq: [0.21, 1.1, 0.29], phase: [2.0, 0.0, 0.3], rot0: [0.2, 0.0, 0.1], spin: [0.0, 0.3, 0.0] }),
            a(body(Shape::Torus, Finish::Metal, GOLD, 0.1, 1.5, [0.11; 3]), Motion { base: [0.55, 0.01, -0.45], amp: [0.4, 0.02, 0.12], freq: [0.19, 1.3, 0.37], phase: [1.0, 0.0, 2.2], rot0: [0.12, 0.0, 0.0], spin: [0.0, 0.35, 0.0] }),
            a(body(Shape::Sphere, Finish::Glass, GLASS.0, 0.0, GLASS.1, [0.1; 3]), Motion { base: [-0.8, -0.05, 0.45], amp: [0.15, 0.18, 0.12], freq: [0.4, 0.6, 0.5], phase: [0.5, 2.0, 0.0], rot0: [0.0; 3], spin: [0.0; 3] }),
            a(body(Shape::Box, Finish::Glass, ICE.0, 0.05, ICE.1, [0.09, 0.08, 0.09]), Motion { base: [-0.1, 0.01, 0.55], amp: [0.5, 0.012, 0.12], freq: [0.17, 1.4, 0.23], phase: [0.3, 0.0, 1.0], rot0: [0.1, 0.4, 0.05], spin: [0.0, -0.25, 0.0] }),
            a(body(Shape::Box, Finish::Glass, ICE.0, 0.05, ICE.1, [0.07, 0.065, 0.075]), Motion { base: [0.75, 0.01, 0.3], amp: [0.25, 0.01, 0.25], freq: [0.21, 1.7, 0.19], phase: [2.4, 1.0, 0.2], rot0: [0.08, 1.1, -0.06], spin: [0.0, 0.3, 0.0] }),
            // past the basin's +x end: plinths with a turning chrome torus knot and an ice cluster
            a(body(Shape::Box, Finish::Stone, PLINTH, 0.0, 1.5, [0.45, 0.7, 0.45]), still([2.35, f + 0.35, -0.85], [0.0, 0.3, 0.0])),
            a(body(Shape::Knot, Finish::Metal, CHROME, 0.04, 1.5, [0.28; 3]), Motion { base: [2.35, f + 0.7 + 0.34, -0.85], amp: [0.0; 3], freq: [0.0; 3], phase: [0.0; 3], rot0: [0.4, 0.0, 0.0], spin: [0.0, 0.4, 0.0] }),
            a(body(Shape::Box, Finish::Stone, PLINTH, 0.0, 1.5, [0.5, 0.55, 0.5]), still([2.45, f + 0.275, 0.9], [0.0, -0.2, 0.0])),
            a(body(Shape::Cluster, Finish::Glass, ICE.0, 0.02, ICE.1, [0.26; 3]), Motion { base: [2.45, f + 0.55 + 0.26, 0.9], amp: [0.0; 3], freq: [0.0; 3], phase: [0.0; 3], rot0: [0.0, 0.0, 0.0], spin: [0.0, 0.12, 0.0] }),
            // along the basin's sides: a frosted gem and a lone crystal
            a(body(Shape::Gem, Finish::Glass, GLASS.0, 0.12, GLASS.1, [0.14; 3]), still([0.35, f + 0.14, 1.42], [0.3, 0.5, 0.2])),
            a(body(Shape::Crystal, Finish::Glass, ICE.0, 0.0, ICE.1, [0.22, 0.3, 0.22]), still([-0.4, f + 0.3, -1.42], [0.12, 0.4, -0.1])),
            // clay forms
            a(body(Shape::Capsule, Finish::Clay, TERRACOTTA, 0.0, 1.5, [0.16, 0.16, 0.16]), still([3.4, f + 0.08, 0.25], [0.0, 0.7, 1.5708])),
            a(body(Shape::Sphere, Finish::Clay, [0.78, 0.74, 0.68], 0.0, 1.5, [0.13; 3]), still([3.3, f + 0.13, -0.45], [0.0; 3])),
            a(body(Shape::Sphere, Finish::Clay, TERRACOTTA, 0.0, 1.5, [0.08; 3]), still([3.6, f + 0.08, -0.2], [0.0; 3])),
        ];
        // the sun high from -x, along the nave behind the dragon, through the open roof (lower,
        // the roof's end shades the dragon)
        let light = LightPath { azimuth: std::f32::consts::PI, speed: 0.0, azimuth_amp: 0.1, azimuth_freq: 0.12, elevation: 1.2, elevation_amp: 0.05, elevation_freq: 0.09, distance: 30.0, angle: 0.008 };
        Self { actors, light, drops: 16.0, drop_strength: 0.7 }
    }

    /// A Stanford dragon for a random scene: polished metal, ice or glass, or clay; standing on
    /// the pool's floor (its back out of the water or all under it) or on the nave's floor
    /// beside the basin.
    fn random_dragon(rng: &mut Rng) -> Actor {
        let (finish, color, roughness, ior) = match rng.weighted(&[0.45, 0.35, 0.2]) {
            0 => (Finish::Metal, [GOLD, CHROME, COPPER, [0.75, 0.76, 0.78]][rng.below(4)], rng.range(0.03, 0.2), 1.5),
            1 => {
                let (tint, ior) = if rng.chance(0.5) { ICE } else { GLASS };
                (Finish::Glass, tint, if rng.chance(0.3) { rng.range(0.05, 0.15) } else { rng.range(0.0, 0.03) }, ior)
            }
            _ => (Finish::Clay, [TERRACOTTA, [0.78, 0.74, 0.68], [0.3, 0.32, 0.36]][rng.below(3)], 1.0, 1.5),
        };
        let (scale, at, yaw) = if rng.chance(0.3) {
            let s = rng.range(0.3, 0.55);
            (s, [rng.range(-0.3, 0.3), POOL_FLOOR + DRAGON_HALF_HEIGHT * s, rng.range(-0.15, 0.15)], rng.range(0.0, std::f32::consts::TAU))
        } else {
            // beside the basin along the nave, side on or end on
            let s = rng.range(0.3, 0.7);
            let side = if rng.chance(0.5) { 1.0 } else { -1.0 };
            let x = side * (POOL_HALF[0] + COPING_WIDTH + 0.45 * s + rng.range(0.05, 3.0));
            let z = rng.range(-1.0, 1.0) * (NAVE_HALF[1] - 0.2 - s).max(0.0);
            let yaw = if rng.chance(0.6) { 1.5708 + rng.range(-0.4, 0.4) } else { rng.range(0.0, std::f32::consts::TAU) };
            (s, [x, FLOOR_Y + DRAGON_HALF_HEIGHT * s, z], yaw)
        };
        let spin = if rng.chance(0.2) { rng.range(-0.3, 0.3) } else { 0.0 };
        Actor { body: body(Shape::Dragon, finish, color, roughness, ior, [scale; 3]), motion: Motion { spin: [0.0, spin, 0.0], ..Motion::still(at, [0.0, yaw, 0.0]) } }
    }

    /// A random scene around the demo's look for the training data: zero to four bodies in the
    /// water (floating, bobbing, sinking or resting on its floor), two to nine on the nave's floor
    /// (on it, on stone plinths or over it), each ice or glass, metal or clay, of any shape and
    /// size, and a dragon in 45% of them; the sun along the nave or high overhead, onto the pool
    /// through the open roof, sharp or soft.
    pub fn random(rng: &mut Rng) -> Self {
        let mut actors = Vec::new();
        if rng.chance(0.45) {
            actors.push(Self::random_dragon(rng));
        }
        let in_pool = rng.weighted(&[0.1, 0.25, 0.3, 0.2, 0.15]);
        let on_deck = 2 + rng.below(8);
        for k in 0..in_pool + on_deck {
            if actors.len() >= MAX_ACTORS {
                break;
            }
            let pool = k < in_pool;
            let finish = [Finish::Glass, Finish::Metal, Finish::Clay][rng.weighted(&[0.4, 0.35, 0.25])];
            let shape = match (finish, pool) {
                (Finish::Glass, true) => [Shape::Sphere, Shape::Chunk, Shape::Gem, Shape::Box, Shape::Torus, Shape::Crystal][rng.weighted(&[0.25, 0.3, 0.15, 0.1, 0.1, 0.1])],
                (Finish::Glass, false) => [Shape::Crystal, Shape::Cluster, Shape::Gem, Shape::Chunk, Shape::Sphere, Shape::Box][rng.weighted(&[0.25, 0.2, 0.15, 0.2, 0.1, 0.1])],
                (Finish::Metal, true) => [Shape::Sphere, Shape::Torus, Shape::Knot, Shape::Capsule, Shape::Box][rng.weighted(&[0.4, 0.3, 0.1, 0.1, 0.1])],
                (Finish::Metal, false) => [Shape::Knot, Shape::Sphere, Shape::Torus, Shape::Capsule, Shape::Cylinder, Shape::Box][rng.weighted(&[0.3, 0.25, 0.15, 0.1, 0.1, 0.1])],
                _ => Shape::ALL[[0, 1, 3, 4, 7, 9][rng.below(6)]],
            };
            let size = rng.range(0.07, 0.24);
            let scale = match shape {
                Shape::Box => [size * rng.range(0.8, 1.8), size * rng.range(0.8, 1.8), size * rng.range(0.8, 1.8)],
                Shape::Cylinder => {
                    let r = size * rng.range(0.3, 0.6);
                    [r, size * rng.range(1.0, 3.0), r]
                }
                Shape::Crystal => [size * rng.range(0.8, 1.2), size * rng.range(1.0, 1.8), size * rng.range(0.8, 1.2)],
                Shape::Chunk => [size * rng.range(0.8, 1.2), size * rng.range(0.6, 1.0), size * rng.range(0.8, 1.2)],
                Shape::Torus => [size * 0.8; 3],
                _ => [size; 3],
            };
            let (color, roughness, ior) = match finish {
                Finish::Clay => {
                    let palette = [TERRACOTTA, [0.78, 0.74, 0.68], [0.3, 0.32, 0.36], [0.62, 0.52, 0.36]];
                    let c = palette[rng.below(palette.len())];
                    let k = rng.range(0.8, 1.15);
                    ([c[0] * k, c[1] * k, c[2] * k], 1.0, 1.5)
                }
                Finish::Metal => {
                    let palette = [CHROME, GOLD, COPPER, [0.75, 0.76, 0.78]];
                    let c = palette[rng.below(palette.len())];
                    (c, rng.range(0.02, 0.25), 1.5)
                }
                Finish::Glass => {
                    let (tint, ior) = if rng.chance(0.6) { ICE } else { GLASS };
                    let rough = if rng.chance(0.3) { rng.range(0.06, 0.18) } else { rng.range(0.0, 0.03) };
                    (tint, rough, ior)
                }
                Finish::Stone => (PLINTH, 1.0, 1.5),
            };
            let half = crate::world::shape_extent(shape);
            let (hw, hh) = (half[0].max(half[2]) * scale[0].max(scale[2]), half[1] * scale[1]);
            let spin = rng.range(-0.5, 0.5) * rng.weighted(&[0.4, 0.6]) as f32;
            let motion = if pool {
                let (bx, bz) = (rng.range(-1.0, 1.0) * (POOL_HALF[0] - hw - 0.05).max(0.05), rng.range(-1.0, 1.0) * (POOL_HALF[1] - hw - 0.05).max(0.05));
                let by = match rng.weighted(&[0.45, 0.2, 0.15, 0.2]) {
                    0 => rng.range(-0.6, 0.4) * hh,
                    1 => rng.range(POOL_FLOOR + hh, -hh),
                    2 => POOL_FLOOR + hh,
                    _ => rng.range(hh + 0.03, 0.6),
                };
                let moving = rng.chance(0.8);
                let amp = |rng: &mut Rng, a: f32| if moving { rng.range(0.0, a) } else { 0.0 };
                Motion {
                    base: [bx, by, bz],
                    amp: [amp(rng, 0.45), amp(rng, 0.16), amp(rng, 0.3)],
                    freq: [rng.range(0.15, 1.0), rng.range(0.3, 1.5), rng.range(0.15, 1.0)],
                    phase: [rng.range(0.0, 6.3), rng.range(0.0, 6.3), rng.range(0.0, 6.3)],
                    rot0: [rng.range(-0.5, 0.5), rng.range(0.0, 6.3), rng.range(-0.5, 0.5)],
                    spin: [0.0, spin, 0.0],
                }
            } else {
                // on the nave's floor round the basin, between the banners
                let edge = [POOL_HALF[0] + COPING_WIDTH, POOL_HALF[1] + COPING_WIDTH];
                let (bx, bz) = loop {
                    let x = rng.range(-4.5, 4.5);
                    let z = rng.range(-1.0, 1.0) * (NAVE_HALF[1] - 0.15 - hw).max(0.05);
                    if x.abs() > edge[0] + hw + 0.03 || z.abs() > edge[1] + hw + 0.03 {
                        break (x, z);
                    }
                };
                let mut base_y = FLOOR_Y;
                if rng.chance(0.45) && actors.len() + 1 < MAX_ACTORS {
                    // a plinth under it
                    let w = (2.0 * hw + rng.range(0.1, 0.35)).max(0.3);
                    let h = rng.range(0.2, 0.9);
                    let plinth = body(Shape::Box, Finish::Stone, [PLINTH[0] * rng.range(0.8, 1.1), PLINTH[1] * rng.range(0.8, 1.1), PLINTH[2] * rng.range(0.8, 1.1)], 1.0, 1.5, [w, h, w * rng.range(0.8, 1.2)]);
                    actors.push(Actor { body: plinth, motion: Motion::still([bx, FLOOR_Y + 0.5 * h, bz], [0.0, rng.range(0.0, 6.3), 0.0]) });
                    base_y += h;
                }
                let lift = if rng.chance(0.2) { rng.range(0.05, 0.6) } else { 0.0 };
                let moving = rng.chance(0.25);
                Motion {
                    base: [bx, base_y + hh + lift, bz],
                    amp: if moving { [rng.range(0.0, 0.2), if lift > 0.0 { rng.range(0.0, lift.min(0.1)) } else { 0.0 }, rng.range(0.0, 0.2)] } else { [0.0; 3] },
                    freq: [rng.range(0.2, 0.8), rng.range(0.3, 1.0), rng.range(0.2, 0.8)],
                    phase: [rng.range(0.0, 6.3), rng.range(0.0, 6.3), rng.range(0.0, 6.3)],
                    rot0: [if rng.chance(0.3) { rng.range(-0.4, 0.4) } else { 0.0 }, rng.range(0.0, 6.3), 0.0],
                    spin: [0.0, spin, 0.0],
                }
            };
            actors.push(Actor { body: body(shape, finish, color, roughness, ior, scale), motion });
        }
        // always into the nave through the open roof: along it, or high overhead (a sun the roof
        // blocks leaves the scene near black: those were left out)
        let (azimuth, elevation) = if rng.chance(0.7) {
            (if rng.chance(0.5) { 0.0 } else { std::f32::consts::PI } + rng.range(-0.3, 0.3), rng.range(0.95, 1.45))
        } else {
            (rng.range(0.0, std::f32::consts::TAU), rng.range(1.25, 1.55))
        };
        let light = LightPath {
            azimuth,
            speed: if rng.chance(0.3) { rng.range(-0.03, 0.03) } else { 0.0 },
            azimuth_amp: rng.range(0.0, 0.15),
            azimuth_freq: rng.range(0.05, 0.2),
            elevation,
            elevation_amp: rng.range(0.0, 0.08),
            elevation_freq: rng.range(0.05, 0.3),
            distance: rng.range(25.0, 40.0),
            angle: rng.range(0.004f32.ln(), 0.03f32.ln()).exp(),
        };
        let (drops, drop_strength) = if rng.chance(0.85) { (rng.range(1.0f32.ln(), 40.0f32.ln()).exp(), rng.range(0.4, 1.0)) } else { (0.0, 0.0) };
        Self { actors, light, drops, drop_strength }
    }
}

/// A random camera in the nave: mostly from along it (either end), at the demo's range of
/// elevations and distances (a little wider), its target jittered, kept inside the banners.
/// The training cameras' range beyond `ELEVATION` and `DISTANCE` (the page keeps its camera in
/// it): from either end of the nave, at most this far round (rad); the point looked at moved
/// along the nave and across it at most this far (m), and up or down this much (m).
pub const VIEW_AZIMUTH_SPREAD: f32 = 0.6;
pub const TARGET_SHIFT: [f32; 2] = [1.5, 0.35];
pub const TARGET_RISE: [f32; 2] = [-0.15, 0.2];

pub fn random_view(rng: &mut Rng) -> View {
    let azimuth = if rng.chance(0.5) { 0.0 } else { std::f32::consts::PI } + rng.range(-VIEW_AZIMUTH_SPREAD, VIEW_AZIMUTH_SPREAD);
    let mut v = View::orbit(azimuth, rng.range(ELEVATION[0] - 0.03, ELEVATION[1] + 0.05), rng.range(DISTANCE[0] - 0.2, DISTANCE[1] + 0.3));
    let (dx, dz) = (rng.range(-TARGET_SHIFT[0], TARGET_SHIFT[0]), rng.range(-TARGET_SHIFT[1], TARGET_SHIFT[1]));
    for (k, d) in [(0, dx), (2, dz)] {
        v.target[k] += d;
        v.position[k] += d;
    }
    v.target[1] += rng.range(TARGET_RISE[0], TARGET_RISE[1]);
    v.in_nave()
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
    fn water_point_is_where_the_view_looks() {
        let view = View { position: [3.0, 1.5, 0.4], target: [0.2, 0.0, -0.3] };
        let p = view.water_point([0.0, 0.0], 1.6, 0.0).expect("the centre ray meets the water");
        assert!((p[0] - 0.2).abs() < 1e-5 && (p[1] + 0.3).abs() < 1e-5, "{p:?}");
        // a ray toward the top of the screen, past the horizon, meets nothing
        assert!(View { position: [3.0, 0.3, 0.0], target: [0.0, 0.3, 0.0] }.water_point([0.0, 0.5], 1.6, 0.0).is_none());
        // the walls' margin
        assert!(View { position: [1.15, 1.0, 0.0], target: [1.15, 0.0, 0.01] }.water_point([0.0, 0.0], 1.6, 0.1).is_none());
    }

    #[test]
    fn body_matrix_matches_object3d_order() {
        let b = Body { shape: Shape::Box, finish: Finish::Clay, color: [1.0; 3], roughness: 1.0, ior: 1.5, position: [1.0, 2.0, 3.0], rotation: [0.3, -0.7, 1.1], scale: [0.5, 2.0, 1.5] };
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
        assert_eq!(value("MOSAIC"), [MOSAIC]);
        assert_eq!(value("MOSAIC_GROUT"), [MOSAIC_GROUT]);
        assert_eq!(value("TILE_COLOR"), TILE_COLOR);
        assert_eq!(value("GROUT_COLOR"), GROUT_COLOR);
        assert_eq!(value("TILE_VARIATION"), [TILE_VARIATION]);
        assert_eq!(value("COPING_COLOR"), COPING_COLOR);
        assert_eq!(value("STONE"), STONE);
        assert_eq!(value("STONE_JOINT"), [STONE_JOINT]);
        assert_eq!(value("STONE_COLOR"), STONE_COLOR);
        assert_eq!(value("JOINT_COLOR"), JOINT_COLOR);
        assert_eq!(value("STONE_VARIATION"), [STONE_VARIATION]);
        assert_eq!(value("FLOOR_Y"), [FLOOR_Y]);
        assert_eq!(value("TORUS_TUBE"), [TORUS_TUBE]);
    }

    #[test]
    fn random_scripts_are_deterministic_and_in_range() {
        let (a, b) = (Script::random(&mut Rng::new(7)), Script::random(&mut Rng::new(7)));
        assert_eq!(a, b);
        let mut rng = Rng::new(1);
        for _ in 0..200 {
            let s = Script::random(&mut rng);
            assert!(s.actors.len() <= MAX_ACTORS);
            let l = s.light.at(3.0);
            assert!(l.position[1] > 5.0 && l.radius > 0.0 && l.radius <= 1.5);
            for a in &s.actors {
                let p = a.motion.base;
                assert!(p[0].abs() < NAVE_HALF[0] && p[2].abs() < NAVE_HALF[1], "{p:?}");
            }
        }
    }
}
