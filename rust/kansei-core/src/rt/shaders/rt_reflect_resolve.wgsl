// Ray-traced reflections (rt::RtReflectionsEffect), resolve: at full resolution, the frame's
// traced pixels round each pixel upsampled (the four nearest, weighted by distance, depth and
// normal), blended with the history reprojected by the surface (clamped to the traced pixels'
// range, so a moving reflection doesn't ghost), and composited: the lit colour times 1 - F plus F
// times the reflection, F Schlick's Fresnel of the surface's F0 (lessened on rough surfaces).
// Writes the output and the next history. With `roughSamples`, a rough surface's pixel gathers that
// many traced pixels of the same plane instead, as far round it as its lobe is wide on screen (little
// where what it reflects touches it), and its history is held near their mean. Prefixed with
// rt_reflect_common.wgsl.

@group(0) @binding(0) var<uniform> rp : RtReflectParams;
@group(0) @binding(1) var depthTex : texture_depth_2d;
@group(0) @binding(2) var normalTex : texture_2d<f32>;
@group(0) @binding(3) var albedoTex : texture_2d<f32>;
@group(0) @binding(4) var inputTex : texture_2d<f32>;
@group(0) @binding(5) var traceTex : texture_2d<f32>;
@group(0) @binding(6) var historyTex : texture_2d<f32>;
@group(0) @binding(7) var outTex : texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var historyOut : texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var linearSampler : sampler;

fn viewDepth(px: vec2u) -> f32 {
    return -rtViewPos((vec2f(px) + 0.5) / rp.fullSize, textureLoad(depthTex, px, 0)).z;
}

fn heat(x: f32) -> vec3f {
    let t = clamp(x, 0.0, 1.0);
    return clamp(vec3f(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), vec3f(0.0), vec3f(1.0));
}

// The traced pixels round `px` on the plane of its surface `s`, `reach` pixels round it at most: their
// weighted mean (rgb; a 0 where there are none) and spread.
struct RtGathered { mean: vec4f, spread: vec3f };

fn rtGather(px: vec2u, s: RtSurfacePixel, z: f32, reach: f32, j: vec2u) -> RtGathered {
    let last = vec2i(rp.traceSize) - 1;
    let turn = 6.2831853 * fract(52.9829189 * fract(dot(vec2f(px) + 5.588238 * f32(rp.frame % 64u), vec2f(0.06711056, 0.00583715))));
    var sum = vec3f(0.0);
    var squares = vec3f(0.0);
    var wsum = 0.0;
    for (var k = 0u; k < rp.roughSamples; k++) {
        // a sunflower's spiral, turned from pixel to pixel and frame to frame
        let r = sqrt((f32(k) + 0.5) / f32(rp.roughSamples));
        let a = turn + 2.3999632 * f32(k);
        let at = (vec2f(px) + vec2f(cos(a), sin(a)) * r * reach - vec2f(j)) / f32(rp.downscale);
        let t = clamp(vec2i(round(at)), vec2i(0), last);
        let sample = textureLoad(traceTex, vec2u(t), 0);
        if (sample.a <= 0.0) { continue; }
        let src = min(vec2u(t) * rp.downscale + j, vec2u(rp.fullSize) - 1u);
        let depth = textureLoad(depthTex, src, 0);
        let ns = normalize(textureLoad(normalTex, src, 0).xyz * 2.0 - 1.0);
        let off = abs(dot(rtWorldPos((vec2f(src) + 0.5) / rp.fullSize, depth) - s.world, s.n));
        let w = exp(-2.0 * r * r - off / max(z * 0.002, 1e-4)) * pow(max(dot(ns, s.n), 0.0), 32.0);
        sum += w * sample.rgb;
        squares += w * sample.rgb * sample.rgb;
        wsum += w;
    }
    var out : RtGathered;
    if (wsum > 1e-3) {
        let mean = sum / wsum;
        out.mean = vec4f(mean, 1.0);
        out.spread = sqrt(max(squares / wsum - mean * mean, vec3f(0.0)));
    }
    return out;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid : vec3u) {
    if (any(vec2f(gid.xy) >= rp.fullSize)) { return; }
    let px = gid.xy;
    let color = textureLoad(inputTex, px, 0);
    let s = rtSurface(px);
    if (!s.valid) {
        textureStore(outTex, px, select(color, vec4f(0.0, 0.0, 0.0, 1.0), rp.view != 0u));
        textureStore(historyOut, px, vec4f(0.0));
        return;
    }
    // this frame's traced pixels round px: trace texel t is pixel t * downscale + jitter
    let d = rp.downscale;
    let j = rtJitter(rp.frame, d);
    let tp = (vec2f(px) - vec2f(j)) / f32(d);
    let t0 = vec2i(floor(tp));
    let f = tp - floor(tp);
    let z = viewDepth(px);
    let last = vec2i(rp.traceSize) - 1;
    var acc = vec4f(0.0);
    var wsum = 0.0;
    var lo = vec4f(1e30);
    var hi = vec4f(-1e30);
    for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1u);
        let t = clamp(t0 + o, vec2i(0), last);
        let sample = textureLoad(traceTex, vec2u(t), 0);
        if (sample.a <= 0.0) {
            continue;
        }
        let src = min(vec2u(t) * d + j, vec2u(rp.fullSize) - 1u);
        let ns = normalize(textureLoad(normalTex, src, 0).xyz * 2.0 - 1.0);
        let bilinear = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
        let w = (bilinear + 1e-3) * exp(-abs(viewDepth(src) - z) / max(z * 0.02, 1e-3)) * pow(max(dot(ns, s.n), 0.0), 8.0);
        acc += w * sample;
        wsum += w;
        lo = min(lo, sample);
        hi = max(hi, sample);
    }
    let fresh = wsum > 1e-4;
    var current = acc / max(wsum, 1e-4);
    var pad = (hi - lo) * 0.25 + 0.05 * hi;
    if (rp.roughSamples > 0u && fresh && !s.glass) {
        // half the lobe's width where the ray landed, seen from here (pixels): the rays spread over
        // the lobe already, and a gather as wide would blur what they found again
        let far = max(current.a - 1.0, 0.0);
        let reach = min(0.5 * rtLobeTan(s.roughness) * far / (z + far) * 0.5 / rp.invProj[1][1], 0.025) * rp.fullSize.y;
        if (reach > 2.0) {
            let near = rtGather(px, s, z, reach, j);
            if (near.mean.a > 0.5) {
                current = vec4f(near.mean.rgb, current.a);
                lo = vec4f(near.mean.rgb, 0.0);
                hi = vec4f(near.mean.rgb, 1e30);
                pad = vec4f(near.spread + 0.05 * near.mean.rgb, 0.0);
            }
        }
    }
    // the history, where the surface was last frame
    var history = vec4f(0.0);
    if ((rp.flags & RT_REFLECT_HISTORY) != 0u) {
        let clip = rp.prevViewProj * vec4f(s.world, 1.0);
        let uv = vec2f(clip.x, -clip.y) / clip.w * 0.5 + 0.5;
        if (clip.w > 0.0 && all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0))) {
            history = textureSampleLevel(historyTex, linearSampler, uv, 0.0);
        }
    }
    var result = current;
    if (history.a > 0.5 && fresh) {
        result = mix(clamp(history, lo - pad, hi + pad), current, rp.blend);
    } else if (history.a > 0.5) {
        result = history;
    } else if (!fresh) {
        result = vec4f(0.0);
    }
    textureStore(historyOut, px, vec4f(result.rgb, select(0.0, 1.0, fresh || history.a > 0.5)));
    let eye = rp.invView[3].xyz;
    let cosT = max(dot(normalize(eye - s.world), s.n), 0.0);
    var fresnel = s.f0 + (max(vec3f(1.0 - s.roughness), s.f0) - s.f0) * pow(1.0 - cosT, 5.0);
    // glass (RT_REFLECT_GLASS_SHARED): its exact Fresnel, over the light through it, which the glass
    // pass already weighed by 1 - F
    // (a metal's own colour here is its lamps' highlights: nothing under them to lessen)
    var under = mix(1.0 - fresnel, vec3f(1.0), s.metallic);
    if (s.glass) {
        fresnel = vec3f(rtFresnelDielectric(cosT, 1.0, s.ior));
        under = vec3f(1.0);
    }
    let reflection = result.rgb * rp.intensity;
    switch (rp.view) {
        case 1u: { textureStore(outTex, px, vec4f(fresnel * reflection, 1.0)); }
        case 2u: { textureStore(outTex, px, vec4f(reflection, 1.0)); }
        case 3u: { textureStore(outTex, px, vec4f(heat((current.a - 1.0) / 400.0) * rp.heatScale, 1.0)); }
        default: { textureStore(outTex, px, vec4f(color.rgb * under + fresnel * reflection, color.a)); }
    }
}
