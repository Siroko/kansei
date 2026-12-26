// Many small lights with ray-traced soft shadows (rt::RtLocalLightsEffect): bulbs, tubes and
// glowing things a few centimetres across, each a sphere that shines all round or in a cone.
//
// The light they would give with nothing in the way is summed exactly at every pixel (Lambert and
// GGX, a list of lights a tile). What is in the way is found by a ray or a few at each trace texel,
// toward lights drawn at random by the share of the light they give there: the chosen light's hue
// times whether it is seen, and the same without the ray. Both are accumulated and filtered, and
// their quotient is the share of the light that arrives (Heitz, Hill & McGuire 2018, "Combining
// analytic direct illumination and stochastic shadows"): 1 with no noise where every light is
// seen, 0 where none is, noise only in the penumbrae.
//
// Spheres of clear glass (`localSpheres`) let the grid's rays through; what they do to the light is
// looked up instead: a table of how a ball of glass spreads and gathers a beam behind it, so each
// light has the ball's shadow with its bright focus, without rays or noise.
//
// Passes: `trace`, `temporal`, `atrous` (rt_local_lights_filter.wgsl), `composite`.

struct LocalParams {
    invProj       : mat4x4f,
    invView       : mat4x4f,
    prevViewProj  : mat4x4f,   // a point of this frame -> last frame's clip space (`DrawnView`)
    fullSize      : vec2f,
    traceSize     : vec2f,
    frame         : u32,
    downscale     : u32,
    numLights     : u32,
    numSpheres    : u32,
    flags         : u32,       // LOCAL_*
    rays          : u32,       // shadow rays a texel
    view          : u32,       // 0 lit, 1 the share that arrives, 2 their light alone, 3 lights a tile
    stepWidth     : u32,
    temporalAlpha : f32,
    maxHistory    : f32,
    phiDepth      : f32,
    phiNormal     : f32,
    intensity     : f32,
    mirror        : f32,       // reflective surfaces smoother than this see the lamps by their rays
    phiShare      : f32,
    pad0          : f32,
}

struct LocalLight {
    position  : vec3f,
    radius    : f32,           // the emitter's radius (m)
    color     : vec3f,         // candela, times the colour
    range     : f32,
    direction : vec3f,         // a cone's axis (the way its light travels)
    cosOuter  : f32,           // -2: shines all round
    cosInner  : f32,
    clearance : f32,           // the rays stop this far from the centre (the lamp's own glass)
    pad0      : f32,
    pad1      : f32,
}

struct LocalSphere {
    centre : vec3f,
    radius : f32,
    tint   : vec3f,            // the share of the light left through it
    pad0   : f32,
}

const LOCAL_HISTORY : u32 = 1u;
// light the surfaces the material lit itself too (no roughness: Lambert alone, no shadows)
const LOCAL_ALL_SURFACES : u32 = 2u;
const LOCAL_NO_VELOCITY : f32 = 1.0e4;
const LOCAL_PI : f32 = 3.14159265;
const LOCAL_TILE_LIGHTS : u32 = 64u;
const LOCAL_TILE_SPHERES : u32 = 8u;
// how far behind it (in radii) a glass sphere's shadow and focus are drawn
const LOCAL_SPHERE_REACH : f32 = 12.0;
const LOCAL_TABLE_X : u32 = 64u;
const LOCAL_TABLE_Z : u32 = 32u;
const LOCAL_TABLE_BLUR : u32 = 4u;

@group(0) @binding(0) var<uniform> lp : LocalParams;
@group(0) @binding(1) var<storage, read> localLights : array<LocalLight>;
@group(0) @binding(2) var<storage, read> localSpheres : array<LocalSphere>;
// (x: the light that went through the glass, y: past it), x across, z behind, by blur
@group(0) @binding(3) var<storage, read> localTable : array<vec2f>;

fn lcViewPos(uv: vec2f, depth: f32) -> vec3f {
    let p = lp.invProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return p.xyz / p.w;
}

fn lcWorldPos(uv: vec2f, depth: f32) -> vec3f {
    return (lp.invView * vec4f(lcViewPos(uv, depth), 1.0)).xyz;
}

fn lcHash(a: u32, b: u32, c: u32) -> f32 {
    var h = a * 747796405u + b * 2891336453u + c * 1181783497u + 2654435769u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h >> 8u) / 16777216.0;
}

// The frame's 3D sample for a texel and a ray: the R3 sequence by frame, rotated per texel by
// interleaved gradient noise and hashes.
fn lcSample3(px: vec2u, frame: u32, ray: u32) -> vec3f {
    let ign = fract(52.9829189 * fract(dot(vec2f(px) + f32(ray) * vec2f(17.0, 59.0), vec2f(0.06711056, 0.00583715))));
    let rot = vec3f(ign, lcHash(px.x, px.y, ray * 2u + 7u), lcHash(px.x, px.y, ray * 2u + 8u));
    let r3 = fract(vec3f(0.8191725134, 0.6710436067, 0.5497004779) * f32(frame % 65536u) + 0.5);
    return fract(r3 + rot);
}

fn lcBasis(n: vec3f) -> mat2x3f {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat2x3f(vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x), vec3f(b, s + n.y * n.y * a, -n.y));
}

fn lcOctWrap(v: vec2f) -> vec2f {
    return (1.0 - abs(v.yx)) * select(vec2f(-1.0), vec2f(1.0), v >= vec2f(0.0));
}

fn lcEncodeNormal(n: vec3f) -> vec2f {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    return select(lcOctWrap(p), p, n.z >= 0.0);
}

fn lcDecodeNormal(p: vec2f) -> vec3f {
    var n = vec3f(p, 1.0 - abs(p.x) - abs(p.y));
    let t = max(-n.z, 0.0);
    n = vec3f(n.xy + select(vec2f(t), vec2f(-t), n.xy >= vec2f(0.0)), n.z);
    return normalize(n);
}

// The GBuffer: the surfaces that leave their direct light to the ray-traced effects mark the
// emissive target's alpha (rt_shadows_gbuffer.wgsl), with their roughness.
fn lcMarked(emissiveAlpha: f32) -> bool {
    return emissiveAlpha > 0.03 && emissiveAlpha < 0.47;
}

fn lcRoughness(emissiveAlpha: f32) -> f32 {
    return clamp((emissiveAlpha - 0.05) / 0.4, 0.0, 1.0);
}

// The light's illuminance on a surface facing it at `p` (lux) with nothing in the way: inverse
// square down to its own surface, windowed to zero at its range, in its cone.
struct LcIncoming { toLight: vec3f, distance: f32, illuminance: vec3f };

fn lcIncoming(light: LocalLight, p: vec3f) -> LcIncoming {
    var s: LcIncoming;
    let d = light.position - p;
    let dist2 = max(dot(d, d), 1e-8);
    s.distance = sqrt(dist2);
    s.toLight = d / s.distance;
    let r = dist2 / (light.range * light.range);
    let window = clamp(1.0 - r * r, 0.0, 1.0);
    var cone = 1.0;
    if (light.cosOuter > -1.5) {
        cone = clamp((dot(-s.toLight, light.direction) - light.cosOuter) / max(light.cosInner - light.cosOuter, 1e-4), 0.0, 1.0);
    }
    s.illuminance = light.color * (window * window * cone * cone / max(dist2, light.radius * light.radius));
    return s;
}

fn lcTableAt(x: u32, z: u32, b: u32) -> vec2f {
    return localTable[(b * LOCAL_TABLE_Z + z) * LOCAL_TABLE_X + x];
}

// What a sphere of clear glass makes of a light at `p`: the share that arrives (over 1 in its
// focus).
fn lcThroughSphere(sphere: LocalSphere, light: LocalLight, inc: LcIncoming, p: vec3f) -> vec3f {
    let c = sphere.centre - p;
    let along = dot(c, inc.toLight);
    if (along <= 0.0 || along >= inc.distance) { return vec3f(1.0); }
    let z = along / sphere.radius;
    let x = length(c - inc.toLight * along) / sphere.radius;
    if (x >= 2.0 || z >= LOCAL_SPHERE_REACH) { return vec3f(1.0); }
    // the blur of the light's size seen from the sphere, over the way to the surface
    let blur = z * light.radius / max(inc.distance - along, light.radius);
    // the table's blurs: 0.04, 0.12, 0.36, 1.08 radii
    let fb = clamp(log(max(blur, 1e-4) / 0.04) / log(3.0), 0.0, f32(LOCAL_TABLE_BLUR - 1u));
    let fx = clamp(x * 0.5 * f32(LOCAL_TABLE_X) - 0.5, 0.0, f32(LOCAL_TABLE_X - 1u));
    let fz = clamp(sqrt(z / LOCAL_SPHERE_REACH) * f32(LOCAL_TABLE_Z) - 0.5, 0.0, f32(LOCAL_TABLE_Z - 1u));
    let i = vec3u(vec3f(fx, fz, fb));
    let j = min(i + 1u, vec3u(LOCAL_TABLE_X, LOCAL_TABLE_Z, LOCAL_TABLE_BLUR) - 1u);
    let f = vec3f(fx, fz, fb) - vec3f(i);
    let a = mix(mix(lcTableAt(i.x, i.y, i.z), lcTableAt(j.x, i.y, i.z), f.x), mix(lcTableAt(i.x, j.y, i.z), lcTableAt(j.x, j.y, i.z), f.x), f.y);
    let b = mix(mix(lcTableAt(i.x, i.y, j.z), lcTableAt(j.x, i.y, j.z), f.x), mix(lcTableAt(i.x, j.y, j.z), lcTableAt(j.x, j.y, j.z), f.x), f.y);
    let t = mix(a, b, f.z);
    let share = t.x * sphere.tint + t.y;
    let fade = smoothstep(LOCAL_SPHERE_REACH, LOCAL_SPHERE_REACH * 0.6, z) * smoothstep(2.0, 1.7, x);
    return mix(vec3f(1.0), share, fade);
}

// ---- a tile's lights and spheres ----

var<workgroup> tilePoints : array<vec4f, 64>;
var<workgroup> tileLights : array<u32, 64>;
var<workgroup> tileSpheres : array<u32, 8>;
var<workgroup> tileCount : atomic<u32>;
var<workgroup> tileSphereCount : atomic<u32>;

// The tile's own share of the lists, each invocation some: those whose reach meets the box round
// the tile's lit surfaces (`tilePoints`, w 1 where there is one). Between two barriers.
fn lcCull(index: u32) {
    var lo = vec3f(1e30);
    var hi = vec3f(-1e30);
    for (var k = 0u; k < 64u; k++) {
        let q = tilePoints[k];
        if (q.w > 0.0) {
            lo = min(lo, q.xyz);
            hi = max(hi, q.xyz);
        }
    }
    if (lo.x > hi.x) { return; }
    for (var k = index; k < lp.numLights; k += 64u) {
        let light = localLights[k];
        let near = clamp(light.position, lo, hi) - light.position;
        if (dot(near, near) < light.range * light.range && max(light.color.r, max(light.color.g, light.color.b)) > 0.0) {
            let slot = atomicAdd(&tileCount, 1u);
            if (slot < LOCAL_TILE_LIGHTS) { tileLights[slot] = k; }
        }
    }
    for (var k = index; k < lp.numSpheres; k += 64u) {
        let s = localSpheres[k];
        let near = clamp(s.centre, lo, hi) - s.centre;
        let reach = s.radius * LOCAL_SPHERE_REACH;
        if (dot(near, near) < reach * reach) {
            let slot = atomicAdd(&tileSphereCount, 1u);
            if (slot < LOCAL_TILE_SPHERES) { tileSpheres[slot] = k; }
        }
    }
}

// A tile light's illuminance at `p`, through the tile's glass spheres.
fn lcLit(light: LocalLight, p: vec3f, n: vec3f, spheres: u32) -> LcIncoming {
    var inc = lcIncoming(light, p);
    if (dot(n, inc.toLight) > 0.0 && max(inc.illuminance.r, max(inc.illuminance.g, inc.illuminance.b)) > 0.0) {
        for (var k = 0u; k < spheres; k++) {
            inc.illuminance *= lcThroughSphere(localSpheres[tileSpheres[k]], light, inc, p);
        }
    }
    return inc;
}
