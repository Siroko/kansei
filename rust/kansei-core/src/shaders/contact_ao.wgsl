// Contact ambient occlusion (`ContactAoEffect`): a stylised darkening of the lit image in creases
// and where objects meet. Per pixel, `samples` points in the hemisphere round the GBuffer's normal,
// up to `radius` world units out (most of them near the surface), each projected to the screen and
// compared with the depth there; an occluder counts by how near the point lies (`falloff`: higher,
// tighter contact shadows) and fades past `radius` in depth; the unoccluded share to the power
// `strength`. The pattern turns every pixel and frame (interleaved gradient noise), for TAA to
// resolve. The sky, glass (its albedo's alpha 0.05-0.45) and the fluid's surface (the emissive
// alpha 0.5 and over) pass through, and what a surface emits (the GBuffer's emissive target)
// isn't darkened: only the light it reflects is. `main` does it all at a pixel; at half resolution
// `trace` finds one pixel's share of each 2 x 2 (with its depth and normal) and `apply` spreads it to
// the others on the same surface.

struct ContactAoParams {
    view      : mat4x4f,
    proj      : mat4x4f,
    invProj   : mat4x4f,
    size      : vec2f,
    radius    : f32,
    strength  : f32,
    falloff   : f32,
    samples   : u32,
    frame     : u32,
    // 1: the occlusion alone, on white of radiance `white`
    debug     : u32,
    white     : f32,
    bias      : f32,
    _pad0     : f32,
    _pad1     : f32,
}

@group(0) @binding(0) var<uniform> ap : ContactAoParams;
@group(0) @binding(1) var depthTex : texture_depth_2d;
@group(0) @binding(2) var normalTex : texture_2d<f32>;
@group(0) @binding(3) var albedoTex : texture_2d<f32>;
@group(0) @binding(4) var emissiveTex : texture_2d<f32>;
@group(0) @binding(5) var inputTex : texture_2d<f32>;
@group(0) @binding(6) var outputTex : texture_storage_2d<rgba16float, write>;
// the half resolution's: the unoccluded share, the view depth (0: nothing to darken), the view normal's xy
@group(0) @binding(7) var halfOut : texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var halfTex : texture_2d<f32>;

fn depthAt(uv: vec2f) -> f32 {
    let dims = textureDimensions(depthTex);
    let q = clamp(vec2i(uv * vec2f(dims)), vec2i(0), vec2i(dims) - 1);
    return textureLoad(depthTex, q, 0);
}

fn viewPos(uv: vec2f, depth: f32) -> vec3f {
    let v = ap.invProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return v.xyz / v.w;
}

// Jorge Jimenez's interleaved gradient noise.
fn ign(p: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

// Whether the pixel passes through: the sky, glass, the fluid's surface.
fn passes(depth: f32, albedoAlpha: f32, emissiveAlpha: f32) -> bool {
    return depth >= 1.0 || (albedoAlpha > 0.025 && albedoAlpha < 0.475) || emissiveAlpha > 0.5;
}

fn viewNormal(px: vec2u) -> vec3f {
    let nWorld = normalize(textureLoad(normalTex, px, 0).xyz * 2.0 - 1.0);
    return normalize((ap.view * vec4f(nWorld, 0.0)).xyz);
}

// The unoccluded share at a pixel whose surface is at `p` (view space) and faces `n`, to the power
// `strength`: dark in creases and contacts. `cell` is the pixel among those traced, for the noise.
fn openShare(cell: vec2u, p: vec3f, n: vec3f) -> f32 {
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.9);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    let noise = ign(vec2f(cell) + f32(ap.frame % 64u) * vec2f(5.588238, 5.588238));
    let count = max(ap.samples, 1u);
    var occluded = 0.0;
    var total = 0.0;
    for (var i = 0u; i < count; i++) {
        // a spiral over the hemisphere (cosine-weighted), turned by the noise; the points' reach
        // from the surface squared toward it
        let f = (f32(i) + noise) / f32(count);
        let phi = 6.2831853 * (f32(i) * 0.618034 + noise);
        let r2 = fract(f * 7.0 + noise * 0.5);
        let sinT = sqrt(r2);
        let dir = t * (cos(phi) * sinT) + b * (sin(phi) * sinT) + n * sqrt(1.0 - r2);
        let reach = ap.radius * mix(0.05, 1.0, f * f);
        let q = p + dir * reach;
        let clip = ap.proj * vec4f(q, 1.0);
        if (clip.w <= 0.0) { continue; }
        let quv = vec2f(clip.x, -clip.y) / clip.w * 0.5 + 0.5;
        // the nearer the point, the more an occluder there counts
        let w = pow(1.0 - f * f * 0.95, ap.falloff);
        total += w;
        if (any(quv < vec2f(0.0)) || any(quv > vec2f(1.0))) { continue; }
        let s = viewPos(quv, depthAt(quv));
        // (view space looks down -z: the scene in front of the point is nearer, larger z)
        let gap = s.z - q.z;
        if (gap > ap.bias) {
            occluded += w * smoothstep(0.0, 1.0, ap.radius / max(abs(p.z - s.z), 1e-4 * ap.radius));
        }
    }
    return pow(clamp(1.0 - occluded / max(total, 1e-4), 0.0, 1.0), ap.strength);
}

// The image's `color` at `px` darkened to `visibility`: the light the surface reflects, not what it
// emits.
fn darken(px: vec2u, color: vec4f, emissive: vec3f, visibility: f32) {
    if (ap.debug == 1u) {
        textureStore(outputTex, px, vec4f(vec3f(ap.white * visibility), color.a));
        return;
    }
    let glow = min(emissive, color.rgb);
    textureStore(outputTex, px, vec4f(glow + (color.rgb - glow) * visibility, color.a));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if (any(vec2f(gid.xy) >= ap.size)) { return; }
    let px = gid.xy;
    let color = textureLoad(inputTex, px, 0);
    let uv = (vec2f(px) + 0.5) / ap.size;
    let depth = depthAt(uv);
    let emissive = textureLoad(emissiveTex, px, 0);
    if (passes(depth, textureLoad(albedoTex, px, 0).a, emissive.a)) {
        textureStore(outputTex, px, select(color, vec4f(vec3f(ap.white), color.a), ap.debug == 1u));
        return;
    }
    darken(px, color, emissive.rgb, openShare(px, viewPos(uv, depth), viewNormal(px)));
}

@compute @workgroup_size(8, 8)
fn trace(@builtin(global_invocation_id) gid: vec3u) {
    let px = gid.xy * 2u;
    if (any(vec2f(px) >= ap.size)) { return; }
    let uv = (vec2f(px) + 0.5) / ap.size;
    let depth = depthAt(uv);
    if (passes(depth, textureLoad(albedoTex, px, 0).a, textureLoad(emissiveTex, px, 0).a)) {
        textureStore(halfOut, gid.xy, vec4f(1.0, 0.0, 0.0, 0.0));
        return;
    }
    let p = viewPos(uv, depth);
    let n = viewNormal(px);
    textureStore(halfOut, gid.xy, vec4f(openShare(gid.xy, p, n), -p.z, n.xy));
}

@compute @workgroup_size(8, 8)
fn apply(@builtin(global_invocation_id) gid: vec3u) {
    if (any(vec2f(gid.xy) >= ap.size)) { return; }
    let px = gid.xy;
    let color = textureLoad(inputTex, px, 0);
    let uv = (vec2f(px) + 0.5) / ap.size;
    let depth = textureLoad(depthTex, px, 0);
    let emissive = textureLoad(emissiveTex, px, 0);
    if (passes(depth, textureLoad(albedoTex, px, 0).a, emissive.a)) {
        textureStore(outputTex, px, select(color, vec4f(vec3f(ap.white), color.a), ap.debug == 1u));
        return;
    }
    let z = -viewPos(uv, depth).z;
    let n = viewNormal(px);
    // the traced pixels round this one, by how near they lie and how alike their surfaces are, wide
    // enough to even out the noise; where none is alike (something thinner than two pixels), the one
    // nearest in depth
    let at = vec2f(px) * 0.5;
    let last = vec2i(ap.size - 1.0) / 2;
    let middle = vec2i(at + 0.5);
    var sum = 0.0;
    var wsum = 0.0;
    var best = 1.0e30;
    var nearest = 1.0;
    for (var k = 0; k < 9; k++) {
        let o = middle + vec2i(k % 3, k / 3) - 1;
        let near = saturate(1.5 - abs(vec2f(o) - at));
        let w = near.x * near.y;
        if (w == 0.0) { continue; }
        let s = textureLoad(halfTex, clamp(o, vec2i(0), last), 0);
        if (s.y <= 0.0) { continue; }
        let off = abs(s.y - z);
        // (the surfaces seen face the eye: the normal's z from its xy)
        let facing = saturate(dot(vec3f(s.zw, sqrt(saturate(1.0 - dot(s.zw, s.zw)))), n));
        let alike = w * exp(-off / (0.01 * z + 1e-4)) * facing * facing * facing * facing;
        sum += alike * s.x;
        wsum += alike;
        if (off < best) { best = off; nearest = s.x; }
    }
    darken(px, color, emissive.rgb, select(nearest, sum / max(wsum, 1e-6), wsum > 1e-3));
}
