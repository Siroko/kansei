// The lamps of rt::RtLamps at a ray's hit: the small lights RtLocalLightsEffect adds on screen, for
// what the camera sees only through another ray (the diffuse GI's hits, a mirror's, through glass).
// Up to 160 of them and, over a box, a coarse grid whose cells list the sixteen that matter most
// there, in one uniform buffer (those effects have no sampled texture or storage buffer to spare).
// Prefixed to the includer's `kansei_rt_lamps`, a uniform of KanseiRtLamps.

struct KanseiRtLamp {
    position  : vec3f,
    radius    : f32,
    color     : vec3f,         // candela, times the colour
    range     : f32,
    direction : vec3f,         // a cone's axis (the way its light travels)
    cosOuter  : f32,           // -2: shines all round
    cosInner  : f32,
    clearance : f32,           // the rays stop this far from the centre
    pad0      : f32,
    pad1      : f32,
}

struct KanseiRtLamps {
    origin : vec3f,
    cell   : f32,
    dims   : vec3u,
    count  : u32,              // 0: no lamps
    // the lamps every point looks at (those that move): sixteen bytes, an index each, 255 none
    moving : vec4u,
    pad0   : vec4u,
    lamps  : array<KanseiRtLamp, 160>,
    // a cell's lamps, the strongest first, as `moving`
    cells  : array<vec4u, 3400>,
}

// The cell's list at p (none outside the box).
fn kansei_rt_lamps_cell(p: vec3f) -> vec4u {
    let q = floor((p - kansei_rt_lamps.origin) / kansei_rt_lamps.cell);
    if (any(q < vec3f(0.0)) || any(q >= vec3f(kansei_rt_lamps.dims))) {
        return vec4u(0xffffffffu);
    }
    let c = vec3u(q);
    let i = c.x + kansei_rt_lamps.dims.x * (c.y + kansei_rt_lamps.dims.y * c.z);
    return kansei_rt_lamps.cells[min(i, 3399u)];
}

// A lamp's light on a surface at p facing n with nothing in the way: its illuminance (lux, the
// cosine in it), and the ray toward it (`reach`: to its clearance).
struct KanseiRtLampLight {
    light  : vec3f,
    to     : vec3f,
    reach  : f32,
}

fn kansei_rt_lamp_light(index: u32, p: vec3f, n: vec3f) -> KanseiRtLampLight {
    var s : KanseiRtLampLight;
    let lamp = kansei_rt_lamps.lamps[min(index, 159u)];
    let d = lamp.position - p;
    let dist2 = max(dot(d, d), 1e-8);
    let dist = sqrt(dist2);
    s.to = d / dist;
    s.reach = dist - max(lamp.clearance, lamp.radius);
    let r = dist2 / (lamp.range * lamp.range);
    let window = clamp(1.0 - r * r, 0.0, 1.0);
    var cone = 1.0;
    if (lamp.cosOuter > -1.5) {
        cone = clamp((dot(-s.to, lamp.direction) - lamp.cosOuter) / max(lamp.cosInner - lamp.cosOuter, 1e-4), 0.0, 1.0);
    }
    s.light = lamp.color * (max(dot(n, s.to), 0.0) * window * window * cone * cone / max(dist2, lamp.radius * lamp.radius));
    return s;
}

fn kansei_rt_lamp_weight(light: vec3f) -> f32 {
    return dot(light, vec3f(0.2126, 0.7152, 0.0722));
}

// One lamp drawn at random by the light it gives at p: `light` over the chance it had, so its mean
// is the light of them all, for the includer's shadow ray (none: 0).
fn kansei_rt_lamps_draw(p: vec3f, n: vec3f, xi: f32) -> KanseiRtLampLight {
    var drawn : KanseiRtLampLight;
    if (kansei_rt_lamps.count == 0u) {
        return drawn;
    }
    var lists = array<vec4u, 2>(kansei_rt_lamps.moving, kansei_rt_lamps_cell(p));
    var total = 0.0;
    var chosen = 0.0;
    var u = xi;
    for (var k = 0u; k < 32u; k++) {
        let index = (lists[k >> 4u][(k >> 2u) & 3u] >> ((k & 3u) * 8u)) & 255u;
        if (index >= kansei_rt_lamps.count) {
            // (the lists have no gaps: on to the next one, or done)
            k |= 15u;
            continue;
        }
        let s = kansei_rt_lamp_light(index, p, n);
        let w = kansei_rt_lamp_weight(s.light);
        if (w <= 0.0) {
            continue;
        }
        total += w;
        let share = w / total;
        if (u < share) {
            drawn = s;
            chosen = w;
            u = u / share;
        } else {
            u = (u - share) / max(1.0 - share, 1e-6);
        }
    }
    drawn.light *= select(0.0, total / chosen, chosen > 0.0);
    return drawn;
}

// Their light at p with nothing in the way, and its two strongest lamps, for a shadow ray each: the
// others' shadows are left out, so a mirror's or a glass's image has no noise.
struct KanseiRtLampsSum {
    light  : vec3f,
    first  : KanseiRtLampLight,
    second : KanseiRtLampLight,
}

fn kansei_rt_lamps_sum(p: vec3f, n: vec3f) -> KanseiRtLampsSum {
    var sum : KanseiRtLampsSum;
    if (kansei_rt_lamps.count == 0u) {
        return sum;
    }
    var lists = array<vec4u, 2>(kansei_rt_lamps.moving, kansei_rt_lamps_cell(p));
    var w1 = 0.0;
    var w2 = 0.0;
    for (var k = 0u; k < 32u; k++) {
        let index = (lists[k >> 4u][(k >> 2u) & 3u] >> ((k & 3u) * 8u)) & 255u;
        if (index >= kansei_rt_lamps.count) {
            k |= 15u;
            continue;
        }
        let s = kansei_rt_lamp_light(index, p, n);
        let w = kansei_rt_lamp_weight(s.light);
        sum.light += s.light;
        if (w > w1) {
            sum.second = sum.first;
            w2 = w1;
            sum.first = s;
            w1 = w;
        } else if (w > w2) {
            sum.second = s;
            w2 = w;
        }
    }
    return sum;
}
