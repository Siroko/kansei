// rt::RtShadowsEffect, trace: a shadow ray a light at each texel of the trace resolution (and a
// screen-space contact ray), toward this frame's point of the light's emitter. Writes 1 lit, 0
// shadowed (1 where the light doesn't reach or there is no lit surface), and the guide. With
// `movingRays` over 1, that many rays a light, and their mean, where the history is short or
// partly lit; with `settledFrames` over 1, none on most frames where the light has settled.

@group(0) @binding(2) var depthTex : texture_depth_2d;
@group(0) @binding(3) var normalTex : texture_2d<f32>;
@group(0) @binding(4) var emissiveTex : texture_2d<f32>;
@group(0) @binding(5) var visOutA : texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var visOutB : texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var guideOut : texture_storage_2d<rgba32float, write>;
@group(0) @binding(8) var albedoTex : texture_2d<f32>;
@group(0) @binding(9) var velocityTex : texture_2d<f32>;
@group(0) @binding(10) var prevGuide : texture_2d<f32>;
@group(0) @binding(11) var prevA : texture_2d<f32>;
@group(0) @binding(12) var prevB : texture_2d<f32>;

// Off a surface by a little of a cell (more far from the eye: the depth's precision).
fn shBias(p: vec3f) -> f32 {
    return 0.06 * kansei_rt_grid.cell + 2e-4 * distance(sp.invView[3].xyz, p);
}

// Whether a short ray from `o` along `d` passes in front of what the depth buffer holds: 0 where
// it goes behind a surface within `contactThickness` (a contact the grid is too coarse for). Glass
// (its albedo's alpha 0.05-0.45, kansei_gbuffer_out_glass) lets it through, as the grid's rays.
fn shContact(o: vec3f, d: vec3f, px: vec2u, sample: u32) -> f32 {
    let steps = 10u;
    let jitter = shHash(px.x, px.y, sample * 3u + 1u);
    for (var i = 0u; i < steps; i++) {
        let t = sp.contactLength * (f32(i) + jitter) / f32(steps);
        let q = o + d * t;
        let clip = sp.viewProj * vec4f(q, 1.0);
        if (clip.w <= 0.0) { return 1.0; }
        let ndc = clip.xyz / clip.w;
        let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (any(uv < vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
        let texel = vec2u(uv * sp.fullSize);
        let sceneDepth = textureLoad(depthTex, texel, 0);
        if (sceneDepth >= 1.0) { continue; }
        let albedoAlpha = textureLoad(albedoTex, texel, 0).a;
        if (albedoAlpha > 0.025 && albedoAlpha < 0.475) { continue; }
        // compare view depths: the ray's (its clip w) and the surface's there
        let rayZ = clip.w;
        let sv = sp.invProj * vec4f(ndc.xy, sceneDepth, 1.0);
        let sceneZ = -sv.z / sv.w;
        let behind = rayZ - sceneZ;
        if (behind > 0.01 && behind < sp.contactThickness) {
            return 0.0;
        }
    }
    return 1.0;
}

// The rays each light takes at pixel `px`, whose surface is at `p`: `movingRays` where the surface is
// new to the view, or the shadows on it changed a few frames ago, or did a few texels away (an edge
// that comes this way), and where the light was partly hidden (a penumbra: one ray a frame leaves
// grain in a wide one), else one. By last frame's alone: were this frame's ray to choose, the
// penumbrae would lean to what it found. And none (`settledFrames`) where it is not the texel's turn
// and all the rays round it and round those near it have agreed for a while, each light wholly lit or
// wholly shadowed: `lit` holds what the light was.
struct ShRays { a: vec4u, b: vec4u, litA: vec4f, litB: vec4f };

fn shRays(px: vec2u, uv: vec2f, p: vec3f, turn: bool) -> ShRays {
    let one = ShRays(vec4u(1u), vec4u(1u), vec4f(1.0), vec4f(1.0));
    if (!shPacked()) { return one; }
    let many = ShRays(vec4u(sp.movingRays), vec4u(sp.movingRays), vec4f(1.0), vec4f(1.0));
    var settled = !turn;
    let clip = sp.prevViewProj * vec4f(p, 1.0);
    if ((sp.flags & RT_SHADOW_HISTORY) == 0u || clip.w <= 0.0) { return many; }
    var prevUv = vec2f(clip.x, -clip.y) / clip.w * 0.5 + 0.5;
    let v = textureLoad(velocityTex, px, 0).xy;
    if (abs(v.x) < RT_SHADOW_NO_VELOCITY) {
        prevUv = uv - v;
    }
    let c = vec2i(round((prevUv * sp.fullSize - 0.5) / f32(sp.downscale)));
    let last = vec2i(sp.traceSize) - 1;
    var near = array<vec2i, 9>(vec2i(0, 0), vec2i(3, 1), vec2i(-1, 3), vec2i(-3, -1), vec2i(1, -3), vec2i(6, -5), vec2i(5, 6), vec2i(-6, 5), vec2i(-5, -6));
    for (var k = 0; k < 9; k++) {
        let q = c + near[k];
        if (any(q < vec2i(0)) || any(q > last)) {
            if (k == 0) { return many; }
            continue;
        }
        let g = textureLoad(prevGuide, q, 0);
        if (k == 0 && (g.z <= 0.0 || abs(g.z - clip.w) > clip.w * 0.04)) { return many; }
        if (g.z > 0.0 && shGuideFrames(g.w) < RT_SHADOW_SHORT) { return many; }
        settled = settled && (g.z <= 0.0 || shGuideMixed(g.w) == 0.0);
    }
    let pa = textureLoad(prevA, c, 0);
    let pb = textureLoad(prevB, c, 0);
    let few = vec4u(select(1u, 0u, settled));
    return ShRays(select(few, many.a, abs(pa - 0.5) < vec4f(0.49)), select(few, many.b, abs(pb - 0.5) < vec4f(0.49)), round(pa), round(pb));
}

// Light `k`'s ray number `sample` from `o` (on a surface facing `n`), toward a point of its emitter,
// whose middle is along `toLight`: 1 lit, 0 shadowed.
fn shRay(k: u32, toLight: vec3f, o: vec3f, n: vec3f, px: vec2u, sample: u32) -> f32 {
    let light = shadowLights[k];
    let xi = shSample2(px, sample, k);
    var d = toLight;
    var tMax = sp.maxDistance;
    if (light.kind == 0u) {
        // a direction within the sun's disk
        let b = shBasis(d);
        let r = tan(light.radius) * sqrt(xi.x);
        let a = 6.2831853 * xi.y;
        d = normalize(d + (b[0] * cos(a) + b[1] * sin(a)) * r);
    } else {
        var aim = light.position;
        if (dot(light.axisU, light.axisU) > 0.0) {
            // a point of the rectangle
            aim += light.axisU * (xi.x * 2.0 - 1.0) + light.axisV * (xi.y * 2.0 - 1.0);
        } else if (light.radius > 0.0) {
            // a point of the disk facing the surface
            let b = shBasis(-toLight);
            let r = light.radius * sqrt(xi.x);
            let a = 6.2831853 * xi.y;
            aim += (b[0] * cos(a) + b[1] * sin(a)) * r;
        }
        let toT = aim - o;
        tMax = length(toT) - 0.02;
        d = toT / max(length(toT), 1e-4);
        if (dot(d, n) <= 0.0) { return 0.0; }
    }
    if (kansei_rt_contains(o)) {
        let h = kansei_rt_trace(o, d, 0.0, tMax, KANSEI_RT_ANY_HIT | KANSEI_RT_SOLID);
        if (h.found) { return 0.0; }
    }
    if ((sp.flags & RT_SHADOW_CONTACT) != 0u && sp.contactLength > 0.0) {
        return shContact(o, d, px, sample);
    }
    return 1.0;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let t = id.xy;
    if (any(vec2f(t) >= sp.traceSize)) { return; }
    let px = min(t * sp.downscale, vec2u(sp.fullSize) - 1u);
    let depth = textureLoad(depthTex, px, 0);
    let ea = textureLoad(emissiveTex, px, 0).a;
    var vis = array<f32, 8>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
    if (depth >= 1.0 || !shLitHere(ea)) {
        textureStore(visOutA, t, vec4f(1.0));
        textureStore(visOutB, t, vec4f(1.0));
        textureStore(guideOut, t, vec4f(0.0));
        return;
    }
    let uv = (vec2f(px) + 0.5) / sp.fullSize;
    let p = shWorldPos(uv, depth);
    let n = normalize(textureLoad(normalTex, px, 0).xyz * 2.0 - 1.0);
    let o = p + n * shBias(p);
    let count = min(sp.numLights, RT_SHADOW_MAX_LIGHTS);
    // (whole blocks take their turn: the threads of a block trace together or not at all)
    let block = t / 8u;
    let several = shRays(px, uv, p, (block.x + 2u * block.y + sp.frame) % sp.settledFrames == 0u);
    for (var k = 0u; k < count; k++) {
        let light = shadowLights[k];
        let inc = shIncoming(light, p);
        if (dot(n, inc.toLight) <= 0.0 || max(inc.illuminance.r, max(inc.illuminance.g, inc.illuminance.b)) <= 0.0) {
            continue;
        }
        let rays = select(several.a[k % 4u], several.b[k % 4u], k >= 4u);
        if (rays == 0u) {
            vis[k] = select(several.litA[k % 4u], several.litB[k % 4u], k >= 4u);
            continue;
        }
        var v = 0.0;
        for (var j = 0u; j < rays; j++) {
            v += shRay(k, inc.toLight, o, n, px, sp.frame * rays + j);
        }
        vis[k] = v / f32(rays);
    }
    textureStore(visOutA, t, vec4f(vis[0], vis[1], vis[2], vis[3]));
    textureStore(visOutB, t, vec4f(vis[4], vis[5], vis[6], vis[7]));
    let viewZ = -shViewPos(uv, depth).z;
    // (for the denoiser: the rays the texel's lights took, the most of them)
    let a4 = max(several.a, several.b);
    let most = select(0u, max(max(a4.x, a4.y), max(a4.z, a4.w)), sp.movingRays > 1u);
    textureStore(guideOut, t, vec4f(shEncodeNormal(n), viewZ, f32(most)));
}
