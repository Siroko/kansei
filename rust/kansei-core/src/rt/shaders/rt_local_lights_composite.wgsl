// rt::RtLocalLightsEffect, composite: at each pixel its tile's lights, their light summed as if
// nothing were in the way (Lambert on the GBuffer's albedo, GGX toward the emitter's point closest
// to the reflected ray), times the share that arrives (the filtered lights seen over the lights
// drawn, upsampled with depth and normal weights), added to the lit colour.

@group(0) @binding(4) var depthTex : texture_depth_2d;
@group(0) @binding(5) var normalTex : texture_2d<f32>;
@group(0) @binding(6) var albedoTex : texture_2d<f32>;
@group(0) @binding(7) var emissiveTex : texture_2d<f32>;
@group(0) @binding(8) var inputTex : texture_2d<f32>;
@group(0) @binding(9) var seenTex : texture_2d<f32>;
@group(0) @binding(10) var drawnTex : texture_2d<f32>;
@group(0) @binding(11) var guideTex : texture_2d<f32>;
@group(0) @binding(12) var outputTex : texture_storage_2d<rgba16float, write>;

// The share of each of the light's three colours that arrives at a full-resolution pixel.
fn lcArrives(px: vec2u, z: f32, n: vec3f) -> vec3f {
    let tp = (vec2f(px) + 0.5) / f32(lp.downscale) - 0.5;
    let t0 = vec2i(floor(tp));
    let f = tp - floor(tp);
    let last = vec2i(lp.traceSize) - 1;
    var s = vec3f(0.0);
    var d = vec3f(0.0);
    var best = -1.0;
    var bs = vec3f(1.0);
    var bd = vec3f(1.0);
    for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1u);
        let q = clamp(t0 + o, vec2i(0), last);
        let g = textureLoad(guideTex, q, 0);
        if (g.z <= 0.0) { continue; }
        let similar = exp(-abs(g.z - z) / (0.02 * z + 1e-3)) * pow(max(dot(lcDecodeNormal(g.xy), n), 0.0), 16.0);
        let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * similar;
        let qs = textureLoad(seenTex, q, 0).rgb;
        let qd = textureLoad(drawnTex, q, 0).rgb;
        s += w * qs;
        d += w * qd;
        if (similar > best) { best = similar; bs = qs; bd = qd; }
    }
    if (dot(d, vec3f(1.0)) <= 1e-4) {
        s = bs;
        d = bd;
    }
    let mean = dot(s, vec3f(1.0)) / max(dot(d, vec3f(1.0)), 1e-6);
    // (a colour hardly any light here has: the mean)
    let known = smoothstep(vec3f(0.01), vec3f(0.05), d / max(dot(d, vec3f(1.0)), 1e-6));
    return clamp(mix(vec3f(mean), s / max(d, vec3f(1e-6)), known), vec3f(0.0), vec3f(1.5));
}

// GGX times n.l, for a dielectric or a metal of reflectance `f0`; `widen`: the emitter's size as
// seen from the surface, which spreads the lobe (Karis 2013's normalization).
fn lcGgx(n: vec3f, v: vec3f, l: vec3f, roughness: f32, f0: vec3f, f90: f32, widen: f32) -> vec3f {
    let h = normalize(v + l);
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, v), 1e-4);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(v, h), 0.0);
    let a = max(roughness * roughness, 2e-3);
    let a2 = a * a;
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (LOCAL_PI * dd * dd);
    let vis = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-6);
    let fr = f0 + (vec3f(f90) - f0) * pow(1.0 - vh, 5.0);
    let spread = a / clamp(a + widen, 0.0, 1.0);
    return fr * (d * vis * nl * spread * spread);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) index: u32) {
    let px = id.xy;
    let inside = all(vec2f(px) < lp.fullSize);
    let at = min(px, vec2u(lp.fullSize) - 1u);
    let depth = textureLoad(depthTex, at, 0);
    let albedo = textureLoad(albedoTex, at, 0);
    let ea = textureLoad(emissiveTex, at, 0).a;
    let marked = lcMarked(ea);
    // glass (its albedo's alpha 0.05-0.45) has no light of its own here
    let glass = albedo.a > 0.025 && albedo.a < 0.475;
    let open = (lp.flags & LOCAL_ALL_SURFACES) != 0u && !glass && ea <= 0.03 && max(albedo.r, max(albedo.g, albedo.b)) > 0.0;
    let lit = inside && depth < 1.0 && (marked || open);
    let uv = (vec2f(at) + 0.5) / lp.fullSize;
    let p = lcWorldPos(uv, depth);
    tilePoints[index] = vec4f(p, select(0.0, 1.0, lit));
    workgroupBarrier();
    lcCull(index);
    workgroupBarrier();
    if (!inside) { return; }
    let color = textureLoad(inputTex, px, 0);
    let count = min(atomicLoad(&tileCount), LOCAL_TILE_LIGHTS);
    if (lp.view == 3u) {
        let k = f32(atomicLoad(&tileCount)) / 32.0;
        textureStore(outputTex, px, vec4f(saturate(k), saturate(k - 1.0), select(0.0, 0.2, lit), 1.0));
        return;
    }
    if (!lit) {
        textureStore(outputTex, px, select(color, vec4f(0.0, 0.0, 0.0, color.a), lp.view == 2u));
        return;
    }
    let spheres = min(atomicLoad(&tileSphereCount), LOCAL_TILE_SPHERES);
    let rawN = textureLoad(normalTex, px, 0);
    let n = normalize(rawN.xyz * 2.0 - 1.0);
    let v = normalize(lp.invView[3].xyz - p);
    let r = reflect(-v, n);
    let roughness = lcRoughness(ea);
    // a reflective surface's F0 (1 - the normal's alpha), its highlights here once it is rough
    // enough that a ray rarely finds a small lamp (`mirror`); the others' specular factor
    // (2 - the alpha), a dielectric's F0 0.04
    let reflective = rawN.w < 0.999;
    let specular = clamp(2.0 - rawN.w, 0.0, 1.0);
    // (a metal, the alpha under 0: its share of metal, its colour in the albedo)
    let metallic = saturate(-rawN.w);
    let f0 = select(vec3f(select(0.04 * specular, 1.0 - rawN.w, reflective)), mix(vec3f(0.04), albedo.rgb, metallic), rawN.w < 0.0);
    let f90 = select(specular, 1.0, reflective);
    var gloss = select(0.0, 1.0, marked);
    if (reflective) {
        gloss *= smoothstep(lp.mirror, lp.mirror * 1.5, roughness);
    }
    var diffuse = vec3f(0.0);
    var shine = vec3f(0.0);
    for (var k = 0u; k < count; k++) {
        let light = localLights[tileLights[k]];
        let inc = lcLit(light, p, n, spheres);
        diffuse += inc.illuminance * max(dot(n, inc.toLight), 0.0);
        if (gloss > 0.0 && max(inc.illuminance.r, max(inc.illuminance.g, inc.illuminance.b)) > 0.0) {
            let c = light.position - p;
            let off = dot(c, r) * r - c;
            let l = normalize(c + off * clamp(light.radius / max(length(off), 1e-6), 0.0, 1.0));
            shine += inc.illuminance * lcGgx(n, v, l, roughness, f0, f90, 0.5 * light.radius / inc.distance);
        }
    }
    var arrives = vec3f(1.0);
    if (marked) {
        arrives = lcArrives(px, -lcViewPos(uv, depth).z, n);
    }
    let direct = (albedo.rgb * (1.0 - metallic) / LOCAL_PI * diffuse + shine * gloss) * arrives * lp.intensity;
    var out = vec4f(color.rgb + direct, color.a);
    if (lp.view == 1u) {
        out = vec4f(arrives, color.a);
    } else if (lp.view == 2u) {
        out = vec4f(direct, color.a);
    }
    textureStore(outputTex, px, out);
}
