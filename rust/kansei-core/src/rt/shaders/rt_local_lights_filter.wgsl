// rt::RtLocalLightsEffect, the denoiser of the lights seen and the lights drawn, alike: `temporal`
// blends this frame's with last frame's where the surface was (reprojected by the velocity target,
// else by depth), held near this frame's rays round it so that a moving caster leaves no trail;
// `atrous` is a step of an a-trous wavelet with depth, normal and share edge stops, the last by how
// much the share still wavers there.

// ---- temporal ----

@group(0) @binding(4) var depthTex : texture_depth_2d;
@group(0) @binding(5) var velocityTex : texture_2d<f32>;
@group(0) @binding(6) var curSeen : texture_2d<f32>;
@group(0) @binding(7) var curDrawn : texture_2d<f32>;
@group(0) @binding(8) var curGuide : texture_2d<f32>;
@group(0) @binding(9) var prevSeen : texture_2d<f32>;
@group(0) @binding(10) var prevDrawn : texture_2d<f32>;
@group(0) @binding(11) var prevGuide : texture_2d<f32>;
@group(0) @binding(12) var outSeen : texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var outDrawn : texture_storage_2d<rgba16float, write>;
@group(0) @binding(14) var outGuide : texture_storage_2d<rgba32float, write>;

// this frame's texels round a workgroup (its 8 x 8 and two each side); drawn's w: 1 where lit
var<workgroup> nearSeen : array<vec4f, 144>;
var<workgroup> nearDrawn : array<vec4f, 144>;

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
    let corner = vec2i(group.xy * 8u) - 2;
    let last = vec2i(lp.traceSize) - 1;
    for (var k = index; k < 144u; k += 64u) {
        let q = corner + vec2i(i32(k % 12u), i32(k / 12u));
        var s = vec4f(0.0);
        var d = vec4f(0.0);
        if (all(q >= vec2i(0)) && all(q <= last) && textureLoad(curGuide, q, 0).z > 0.0) {
            s = textureLoad(curSeen, q, 0);
            d = vec4f(textureLoad(curDrawn, q, 0).rgb, 1.0);
        }
        nearSeen[k] = s;
        nearDrawn[k] = d;
    }
    workgroupBarrier();
    let t = id.xy;
    if (any(vec2f(t) >= lp.traceSize)) { return; }
    let g = textureLoad(curGuide, t, 0);
    let seen = textureLoad(curSeen, t, 0);
    let drawn = textureLoad(curDrawn, t, 0);
    if (g.z <= 0.0) {
        textureStore(outSeen, t, seen);
        textureStore(outDrawn, t, drawn);
        textureStore(outGuide, t, g);
        return;
    }
    let px = min(t * lp.downscale, vec2u(lp.fullSize) - 1u);
    let uv = (vec2f(px) + 0.5) / lp.fullSize;
    let world = lcWorldPos(uv, textureLoad(depthTex, px, 0));
    let n = lcDecodeNormal(g.xy);
    let clip = lp.prevViewProj * vec4f(world, 1.0);
    var prevUv = vec2f(clip.x, -clip.y) / clip.w * 0.5 + 0.5;
    let v = textureLoad(velocityTex, px, 0).xy;
    if (abs(v.x) < LOCAL_NO_VELOCITY) {
        prevUv = uv - v;
    }
    let tolerance = clip.w * 0.04;
    var hs = vec4f(0.0);
    var hd = vec4f(0.0);
    var len = 0.0;
    var wsum = 0.0;
    if ((lp.flags & LOCAL_HISTORY) != 0u && clip.w > 0.0) {
        let tp = (prevUv * lp.fullSize - 0.5) / f32(lp.downscale);
        let t0 = vec2i(floor(tp));
        let f = tp - floor(tp);
        for (var k = 0; k < 4; k++) {
            let o = vec2i(k & 1, k >> 1u);
            let q = t0 + o;
            if (any(q < vec2i(0)) || any(q > last)) { continue; }
            let pg = textureLoad(prevGuide, q, 0);
            if (pg.z <= 0.0 || abs(pg.z - clip.w) > tolerance || dot(lcDecodeNormal(pg.xy), n) < 0.9) { continue; }
            let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
            hs += w * textureLoad(prevSeen, q, 0);
            hd += w * textureLoad(prevDrawn, q, 0);
            len += w * pg.w;
            wsum += w;
        }
    }
    var frames = 1.0;
    var os = seen;
    var od = drawn;
    if (wsum > 1e-3) {
        hs /= wsum;
        hd /= wsum;
        // the history held near this frame's rays round the texel (5 x 5): within their mean give
        // or take their spread (every value lies in 0 to 1, so sqrt(m (1 - m)) at most) and
        // 2 / n; a history moved by more than 0.1 starts over
        var sumS = vec4f(0.0);
        var sumD = vec4f(0.0);
        let here = vec2i(t) - corner;
        for (var k = 0; k < 25; k++) {
            let q = here + vec2i(k % 5 - 2, k / 5 - 2);
            sumS += nearSeen[q.y * 12 + q.x];
            sumD += nearDrawn[q.y * 12 + q.x];
        }
        let count = max(sumD.w, 1.0);
        let meanS = sumS / count;
        let meanD = sumD.rgb / count;
        let boxS = sqrt(saturate(meanS * (1.0 - meanS))) + 2.0 / count;
        let boxD = sqrt(saturate(meanD * (1.0 - meanD))) + 2.0 / count;
        let heldS = clamp(hs, meanS - boxS, meanS + boxS);
        let heldD = clamp(hd.rgb, meanD - boxD, meanD + boxD);
        let ds = abs(heldS - hs).xyz;
        let dd = abs(heldD - hd.rgb);
        let moved = max(max(ds.x, max(ds.y, ds.z)), max(dd.x, max(dd.y, dd.z)));
        len *= 1.0 - saturate((moved - 0.1) / 0.2);
        frames = min(len / wsum + 1.0, lp.maxHistory);
        let alpha = max(lp.temporalAlpha, 1.0 / frames);
        os = mix(heldS, seen, alpha);
        od = vec4f(mix(heldD, drawn.rgb, alpha), 1.0);
    }
    textureStore(outSeen, t, os);
    textureStore(outDrawn, t, od);
    textureStore(outGuide, t, vec4f(g.xyz, frames));
}

// ---- a-trous ----

@group(0) @binding(15) var inSeen : texture_2d<f32>;
@group(0) @binding(16) var inDrawn : texture_2d<f32>;
@group(0) @binding(17) var guideTex : texture_2d<f32>;
@group(0) @binding(18) var filtSeen : texture_storage_2d<rgba16float, write>;
@group(0) @binding(19) var filtDrawn : texture_storage_2d<rgba16float, write>;

fn lcShare(seen: vec4f, drawn: vec4f) -> f32 {
    return (seen.r + seen.g + seen.b) / max(drawn.r + drawn.g + drawn.b, 1e-4);
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) id: vec3u) {
    let t = vec2i(id.xy);
    if (any(vec2f(id.xy) >= lp.traceSize)) { return; }
    let g = textureLoad(guideTex, t, 0);
    let cs = textureLoad(inSeen, t, 0);
    let cd = textureLoad(inDrawn, t, 0);
    if (g.z <= 0.0) {
        textureStore(filtSeen, t, cs);
        textureStore(filtDrawn, t, cd);
        return;
    }
    let last = vec2i(lp.traceSize) - 1;
    let n = lcDecodeNormal(g.xy);
    // how far the mean share here may still be off: the rays' spread (its square kept in w), over
    // the 3 x 3 round it, by the frames behind it; a short history knows nothing of it
    var m = 0.0;
    var m2 = 0.0;
    var c = 0.0;
    for (var k = 0; k < 9; k++) {
        let q = clamp(t + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), last);
        if (textureLoad(guideTex, q, 0).z <= 0.0) { continue; }
        let s = textureLoad(inSeen, q, 0);
        m += dot(s.rgb, vec3f(1.0));
        m2 += s.w;
        c += 1.0;
    }
    m /= c;
    m2 /= c;
    let spread = sqrt(max(m2 - m * m, 0.0) / min(max(g.w, 1.0), 1.0 / lp.temporalAlpha));
    let still = lp.phiShare * max(spread, select(0.0, 0.5, g.w < 4.0)) + 0.02;
    let here = lcShare(cs, cd);
    let kernel = array<f32, 2>(0.5, 0.25);
    var ss = cs * 0.25;
    var sd = cd * 0.25;
    var wsum = 0.25;
    let step = i32(lp.stepWidth);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) { continue; }
            let q = t + vec2i(dx, dy) * step;
            if (any(q < vec2i(0)) || any(q > last)) { continue; }
            let gq = textureLoad(guideTex, q, 0);
            if (gq.z <= 0.0) { continue; }
            let qs = textureLoad(inSeen, q, 0);
            let qd = textureLoad(inDrawn, q, 0);
            let wn = pow(max(dot(lcDecodeNormal(gq.xy), n), 0.0), lp.phiNormal);
            let wz = exp(-abs(gq.z - g.z) / (lp.phiDepth * g.z * f32(step) * 0.02 + 1e-4));
            let ws = exp(-abs(lcShare(qs, qd) - here) / still);
            let w = kernel[abs(dx)] * kernel[abs(dy)] * wn * wz * ws;
            ss += w * qs;
            sd += w * qd;
            wsum += w;
        }
    }
    textureStore(filtSeen, t, ss / wsum);
    textureStore(filtDrawn, t, sd / wsum);
}
