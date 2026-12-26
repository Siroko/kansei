// rt::RtLocalLightsEffect, trace: at each trace texel, `rays` lights drawn by the share of the
// light they give there, a shadow ray toward a point of each. Writes the hues of the lights seen
// (the mean over the rays; w: the square of the share that arrives, for its spread), the hues of
// the lights drawn, and the guide (the normal octahedral-packed, the view depth).

@group(0) @binding(4) var depthTex : texture_depth_2d;
@group(0) @binding(5) var normalTex : texture_2d<f32>;
@group(0) @binding(6) var emissiveTex : texture_2d<f32>;
@group(0) @binding(7) var seenOut : texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var drawnOut : texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var guideOut : texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) index: u32) {
    let t = id.xy;
    let px = min(t * lp.downscale, vec2u(lp.fullSize) - 1u);
    let inside = all(vec2f(t) < lp.traceSize);
    let depth = textureLoad(depthTex, px, 0);
    let lit = inside && depth < 1.0 && lcMarked(textureLoad(emissiveTex, px, 0).a);
    let uv = (vec2f(px) + 0.5) / lp.fullSize;
    let p = lcWorldPos(uv, depth);
    tilePoints[index] = vec4f(p, select(0.0, 1.0, lit));
    workgroupBarrier();
    lcCull(index);
    workgroupBarrier();
    if (!inside) { return; }
    if (!lit) {
        textureStore(seenOut, t, vec4f(1.0));
        textureStore(drawnOut, t, vec4f(1.0));
        textureStore(guideOut, t, vec4f(0.0));
        return;
    }
    let n = normalize(textureLoad(normalTex, px, 0).xyz * 2.0 - 1.0);
    let viewZ = -lcViewPos(uv, depth).z;
    let count = min(atomicLoad(&tileCount), LOCAL_TILE_LIGHTS);
    let spheres = min(atomicLoad(&tileSphereCount), LOCAL_TILE_SPHERES);
    // each light's share, summed as it goes
    var upTo : array<f32, 64>;
    var hues : array<vec3f, 64>;
    var total = 0.0;
    for (var k = 0u; k < count; k++) {
        let inc = lcLit(localLights[tileLights[k]], p, n, spheres);
        let e = inc.illuminance * max(dot(n, inc.toLight), 0.0);
        let w = e.r + e.g + e.b;
        total += w;
        upTo[k] = total;
        hues[k] = e / max(w, 1e-12);
    }
    if (total <= 0.0) {
        textureStore(seenOut, t, vec4f(1.0));
        textureStore(drawnOut, t, vec4f(1.0));
        textureStore(guideOut, t, vec4f(lcEncodeNormal(n), viewZ, 0.0));
        return;
    }
    // off the surface by a little of a cell (more far from the eye: the depth's precision)
    let o = p + n * (0.06 * kansei_rt_grid.cell + 2e-4 * distance(lp.invView[3].xyz, p));
    let traced = kansei_rt_contains(o);
    let rays = clamp(lp.rays, 1u, 8u);
    var seen = vec3f(0.0);
    var drawn = vec3f(0.0);
    for (var r = 0u; r < rays; r++) {
        let xi = lcSample3(px, lp.frame, r);
        let at = (f32(r) + xi.x) / f32(rays) * total;
        var k = 0u;
        for (; k + 1u < count; k++) {
            if (upTo[k] >= at) { break; }
        }
        let light = localLights[tileLights[k]];
        drawn += hues[k];
        if (!traced) {
            seen += hues[k];
            continue;
        }
        // a point of the emitter's disk facing the surface
        let to = light.position - o;
        let b = lcBasis(-normalize(to));
        let a = 6.2831853 * xi.z;
        let aim = to + (b[0] * cos(a) + b[1] * sin(a)) * (light.radius * sqrt(xi.y));
        let dist = length(aim);
        let d = aim / dist;
        if (dot(d, n) <= 0.0) { continue; }
        let tMax = dist - max(light.clearance, light.radius);
        if (tMax > 0.0) {
            let h = kansei_rt_trace(o, d, 0.0, tMax, KANSEI_RT_ANY_HIT | KANSEI_RT_SOLID);
            if (h.found) { continue; }
        }
        seen += hues[k];
    }
    seen /= f32(rays);
    drawn /= f32(rays);
    let share = dot(seen, vec3f(1.0));
    textureStore(seenOut, t, vec4f(seen, share * share));
    textureStore(drawnOut, t, vec4f(drawn, 1.0));
    textureStore(guideOut, t, vec4f(lcEncodeNormal(n), viewZ, 0.0));
}
