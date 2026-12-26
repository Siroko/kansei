// rt::RtShadowsEffect, the denoiser: `temporal` blends this frame's visibility with last frame's
// where the surface was (reprojected by the velocity target, else by depth), its taps kept only on
// the same surface (depth and normal), held near this frame's rays round it; `atrous` is one step of an a-trous wavelet (a 3 x 3 B-spline
// spread `stepWidth` texels apart) with depth and normal edge stops, more of it where the history
// is short.

// ---- temporal ----

@group(0) @binding(2) var depthTex : texture_depth_2d;
@group(0) @binding(3) var velocityTex : texture_2d<f32>;
@group(0) @binding(4) var curA : texture_2d<f32>;
@group(0) @binding(5) var curB : texture_2d<f32>;
@group(0) @binding(6) var curGuide : texture_2d<f32>;
@group(0) @binding(7) var prevA : texture_2d<f32>;
@group(0) @binding(8) var prevB : texture_2d<f32>;
@group(0) @binding(9) var prevGuide : texture_2d<f32>;
@group(0) @binding(10) var outA : texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var outB : texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var outGuide : texture_storage_2d<rgba32float, write>;

// this frame's rays round a workgroup (its 8 x 8 texels and two each side): each light's, and 1
// where a lit surface holds them
var<workgroup> nearA : array<vec4f, 144>;
var<workgroup> nearB : array<vec4f, 144>;
var<workgroup> nearLit : array<f32, 144>;

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) index: u32) {
    let corner = vec2i(group.xy * 8u) - 2;
    let last = vec2i(sp.traceSize) - 1;
    for (var k = index; k < 144u; k += 64u) {
        let q = corner + vec2i(i32(k % 12u), i32(k / 12u));
        var lit = 0.0;
        var qa = vec4f(0.0);
        var qb = vec4f(0.0);
        if (all(q >= vec2i(0)) && all(q <= last) && textureLoad(curGuide, q, 0).z > 0.0) {
            lit = 1.0;
            qa = textureLoad(curA, q, 0);
            if (sp.numLights > 4u) {
                qb = textureLoad(curB, q, 0);
            }
        }
        nearA[k] = qa;
        nearB[k] = qb;
        nearLit[k] = lit;
    }
    workgroupBarrier();
    let t = id.xy;
    if (any(vec2f(t) >= sp.traceSize)) { return; }
    let g = textureLoad(curGuide, t, 0);
    let a = textureLoad(curA, t, 0);
    let b = textureLoad(curB, t, 0);
    if (g.z <= 0.0) {
        textureStore(outA, t, a);
        textureStore(outB, t, b);
        textureStore(outGuide, t, g);
        return;
    }
    let px = min(t * sp.downscale, vec2u(sp.fullSize) - 1u);
    let uv = (vec2f(px) + 0.5) / sp.fullSize;
    let depth = textureLoad(depthTex, px, 0);
    let world = shWorldPos(uv, depth);
    let n = shDecodeNormal(g.xy);
    let clip = sp.prevViewProj * vec4f(world, 1.0);
    var prevUv = vec2f(clip.x, -clip.y) / clip.w * 0.5 + 0.5;
    let v = textureLoad(velocityTex, px, 0).xy;
    if (abs(v.x) < RT_SHADOW_NO_VELOCITY) {
        prevUv = uv - v;
    }
    let tolerance = clip.w * 0.04;
    var ha = vec4f(0.0);
    var hb = vec4f(0.0);
    var len = 0.0;
    var wsum = 0.0;
    if ((sp.flags & RT_SHADOW_HISTORY) != 0u && clip.w > 0.0) {
        let tp = (prevUv * sp.fullSize - 0.5) / f32(sp.downscale);
        let t0 = vec2i(floor(tp));
        let f = tp - floor(tp);
        for (var k = 0; k < 4; k++) {
            let o = vec2i(k & 1, k >> 1u);
            let q = t0 + o;
            if (any(q < vec2i(0)) || any(q > last)) { continue; }
            let pg = textureLoad(prevGuide, q, 0);
            if (pg.z <= 0.0 || abs(pg.z - clip.w) > tolerance || dot(shDecodeNormal(pg.xy), n) < 0.9) { continue; }
            let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1);
            ha += w * textureLoad(prevA, q, 0);
            hb += w * textureLoad(prevB, q, 0);
            len += w * shGuideFrames(pg.w);
            wsum += w;
        }
    }
    let several = sp.movingRays > 1u;
    var frames = 1.0;
    var mixed = 1.0;
    var oa = a;
    var ob = b;
    if (wsum > 1e-3) {
        ha /= wsum;
        hb /= wsum;
        if (several) {
            // a shadow that moved: where the rays' mean over the 3 x 3 texels round this one is off
            // the history's over the same by more than chance (two of its standard errors), the
            // history goes along with it and counts for fewer frames. (A still shadow's edge is in
            // both means, and stays as sharp as it was.)
            let there = vec2i(round((prevUv * sp.fullSize - 0.5) / f32(sp.downscale)));
            let here = vec2i(t) - corner;
            var newA = vec4f(0.0);
            var newB = vec4f(0.0);
            var oldA = vec4f(0.0);
            var oldB = vec4f(0.0);
            var m = 0.0;
            for (var k = 0; k < 9; k++) {
                let o = vec2i(k % 3 - 1, k / 3 - 1);
                let q = there + o;
                let at = (here.y + o.y) * 12 + here.x + o.x;
                if (any(q < vec2i(0)) || any(q > last) || nearLit[at] == 0.0) { continue; }
                let pg = textureLoad(prevGuide, q, 0);
                if (pg.z <= 0.0 || abs(pg.z - clip.w) > tolerance) { continue; }
                newA += nearA[at];
                oldA += textureLoad(prevA, q, 0);
                if (sp.numLights > 4u) {
                    newB += nearB[at];
                    oldB += textureLoad(prevB, q, 0);
                }
                m += 1.0;
            }
            if (m > 3.0) {
                let rays = m * max(g.w, 1.0);
                let offA = (newA - oldA) / m;
                let offB = (newB - oldB) / m;
                let midA = saturate((newA + oldA) / (2.0 * m));
                let midB = saturate((newB + oldB) / (2.0 * m));
                let followA = saturate(6.0 * (abs(offA) - 2.0 * sqrt(midA * (1.0 - midA) / rays) - 0.02));
                let followB = saturate(6.0 * (abs(offB) - 2.0 * sqrt(midB * (1.0 - midB) / rays) - 0.02));
                ha = saturate(ha + offA * followA);
                hb = saturate(hb + offB * followB);
                let most = max(followA, followB);
                len *= 1.0 - 0.85 * max(max(most.x, most.y), max(most.z, most.w));
            }
        }
        // the history held near this frame's rays round the texel (5 x 5, each lit or not), so a
        // caster that moves leaves no trail of its shadow: within their mean give or take their
        // spread (sqrt(v (1 - v)), and 2 / n, where the rays all agree but the light may not be
        // quite whole); a history moved by more than 0.1 starts over (more of the frame, and of
        // the wavelet). A still penumbra's history lies within its rays' spread and is kept. (Texels
        // that take several rays hold their mean, and those spread less than single rays do: theirs
        // is measured, or what a shadow left behind would stay within it.)
        var sumA = vec4f(0.0);
        var sumB = vec4f(0.0);
        var squareA = vec4f(0.0);
        var squareB = vec4f(0.0);
        var n = 0.0;
        let here = vec2i(t) - corner;
        for (var k = 0; k < 25; k++) {
            let q = here + vec2i(k % 5 - 2, k / 5 - 2);
            let at = q.y * 12 + q.x;
            sumA += nearA[at];
            sumB += nearB[at];
            squareA += nearA[at] * nearA[at];
            squareB += nearB[at] * nearB[at];
            n += nearLit[at];
        }
        let meanA = sumA / n;
        let meanB = select(b, sumB / n, sp.numLights > 4u);
        if (shPacked()) {
            // how mixed the rays round the texel are, of the light mixed the most: 0 where all agree
            // (well inside a shadow, or out of any), whatever its own few rays could be by chance
            let mixA = meanA * (1.0 - meanA);
            let mixB = select(vec4f(0.0), meanB * (1.0 - meanB), sp.numLights > 4u);
            mixed = saturate(4.0 * max(max(max(mixA.x, mixA.y), max(mixA.z, mixA.w)), max(max(mixB.x, mixB.y), max(mixB.z, mixB.w))));
        }
        let spreadA = select(meanA * (1.0 - meanA), squareA / n - meanA * meanA, several);
        let spreadB = select(meanB * (1.0 - meanB), squareB / n - meanB * meanB, several && sp.numLights > 4u);
        let missed = 2.0 / n * select(1.0, saturate(len / wsum / 8.0 - 1.0), several);
        let boxA = sqrt(saturate(spreadA)) + missed;
        let boxB = sqrt(saturate(spreadB)) + missed;
        let heldA = clamp(ha, meanA - boxA, meanA + boxA);
        let heldB = clamp(hb, meanB - boxB, meanB + boxB);
        let da = abs(heldA - ha);
        let db = abs(heldB - hb);
        let moved = max(max(max(da.x, da.y), max(da.z, da.w)), max(max(db.x, db.y), max(db.z, db.w)));
        len *= 1.0 - saturate((moved - 0.1) / 0.2);
        ha = heldA;
        hb = heldB;
        frames = min(len / wsum + 1.0, sp.maxHistory);
        let alpha = max(sp.temporalAlpha, 1.0 / frames);
        oa = mix(ha, a, alpha);
        ob = mix(hb, b, alpha);
    }
    textureStore(outA, t, oa);
    textureStore(outB, t, ob);
    textureStore(outGuide, t, vec4f(g.xyz, select(frames, shPackGuide(frames, mixed), shPacked())));
}

// ---- a-trous ----

@group(0) @binding(13) var inA : texture_2d<f32>;
@group(0) @binding(14) var inB : texture_2d<f32>;
@group(0) @binding(15) var guideTex : texture_2d<f32>;
@group(0) @binding(16) var filtA : texture_storage_2d<rgba16float, write>;
@group(0) @binding(17) var filtB : texture_storage_2d<rgba16float, write>;

fn shShort(frames: f32) -> f32 { return saturate(1.0 - (frames - 1.0) / 11.0); }

// How far off (squared) a history of `frames` frames' rays may be whose mean is `v`. A short one's
// few rays may all agree by chance: it is taken for half lit, the most they can be off.
fn shMeanVariance(v: vec4f, frames: f32, mixed: f32) -> vec4f {
    let rays = f32(sp.movingRays) * clamp(frames, 1.0, 2.0 / sp.temporalAlpha - 1.0);
    return max(v * (1.0 - v), vec4f(mix(0.02, 0.25, shShort(frames) * mixed))) / rays;
}

@compute @workgroup_size(8, 8)
fn atrous(@builtin(global_invocation_id) id: vec3u) {
    let t = vec2i(id.xy);
    if (any(vec2f(id.xy) >= sp.traceSize)) { return; }
    let g = textureLoad(guideTex, t, 0);
    let ca = textureLoad(inA, t, 0);
    let cb = textureLoad(inB, t, 0);
    // (the light settled: nothing to smooth)
    let settled = sp.settledFrames > 1u && shGuideMixed(g.w) == 0.0 && shGuideFrames(g.w) >= RT_SHADOW_SHORT && all(abs(ca - 0.5) > vec4f(0.495)) && all(abs(cb - 0.5) > vec4f(0.495));
    if (g.z <= 0.0 || settled) {
        textureStore(filtA, t, ca);
        textureStore(filtB, t, cb);
        return;
    }
    let n = shDecodeNormal(g.xy);
    let frames = shGuideFrames(g.w);
    let mixed = shGuideMixed(g.w);
    // a long history needs less of the wavelet
    var strength = clamp(1.5 - frames / 12.0, 0.25, 1.0);
    // several rays: the wavelet evens out what chance explains, and leaves what is more than that,
    // the penumbra the rays found: a neighbour counts by how far off it is next to the deviation of
    // the difference of the two histories' means
    let several = sp.movingRays > 1u;
    let varA = shMeanVariance(ca, frames, mixed);
    let varB = shMeanVariance(cb, frames, mixed);
    if (several) {
        // the widest step: only the short histories
        strength = select(1.0, shShort(frames) * mixed, sp.stepWidth >= 4u);
    }
    // the 3 x 3 B-spline: 1/2 at the centre, 1/4 each side, each way
    let kernel = array<f32, 2>(0.5, 0.25);
    var sa = ca * 0.25;
    var sb = cb * 0.25;
    var wa = vec4f(0.25);
    var wb = vec4f(0.25);
    let step = i32(sp.stepWidth);
    let last = vec2i(sp.traceSize) - 1;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            if (dx == 0 && dy == 0) { continue; }
            let q = t + vec2i(dx, dy) * step;
            if (any(q < vec2i(0)) || any(q > last)) { continue; }
            let gq = textureLoad(guideTex, q, 0);
            if (gq.z <= 0.0) { continue; }
            let wn = pow(max(dot(shDecodeNormal(gq.xy), n), 0.0), sp.phiNormal);
            let wz = exp(-abs(gq.z - g.z) / (sp.phiDepth * g.z * f32(step) * 0.02 + 1e-4));
            let w = kernel[abs(dx)] * kernel[abs(dy)] * wn * wz * strength;
            let qa = textureLoad(inA, q, 0);
            let qb = textureLoad(inB, q, 0);
            var ea = vec4f(w);
            var eb = vec4f(w);
            if (several) {
                ea *= exp(-abs(qa - ca) / (2.0 * sqrt(varA + shMeanVariance(qa, shGuideFrames(gq.w), shGuideMixed(gq.w))) + 0.005));
                eb *= exp(-abs(qb - cb) / (2.0 * sqrt(varB + shMeanVariance(qb, shGuideFrames(gq.w), shGuideMixed(gq.w))) + 0.005));
            }
            sa += ea * qa;
            sb += eb * qb;
            wa += ea;
            wb += eb;
        }
    }
    textureStore(filtA, t, sa / wa);
    textureStore(filtB, t, sb / wb);
}
