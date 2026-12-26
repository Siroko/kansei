// Ray-traced reflections (rt::RtReflectionsEffect), shared by the trace and the resolve: the
// parameters, the GBuffer's surface (its F0 and roughness, GBUFFER_OUT_WGSL's
// kansei_gbuffer_out_specular), and which pixel of each block is traced this frame. View space
// is right-handed, the camera looking down -z; the depth buffer is [0, 1] perspective.

struct RtReflectParams {
    invProj      : mat4x4f,
    invView      : mat4x4f,
    prevViewProj : mat4x4f,   // world -> the previous frame's clip space
    fullSize     : vec2f,
    traceSize    : vec2f,
    frame        : u32,
    downscale    : u32,       // a pixel of each block this many wide is traced a frame
    flags        : u32,       // RT_REFLECT_ALPHA, RT_REFLECT_STATS, RT_REFLECT_HISTORY, RT_REFLECT_GRID
    view         : u32,       // 0: lit; 1: the reflection Fresnel adds; 2: the mirror image; 3: its cost
    coneTan      : f32,       // the voxel cone past the grid (tan of its half-angle)
    coneSteps    : u32,
    maxDistance  : f32,
    intensity    : f32,
    skyScale     : f32,
    blend        : f32,       // weight of the new frame in the history
    heatScale    : f32,
    glassClearSamples : u32,  // paths a clear glass pixel a frame, spread over the pixel
    viewProj     : mat4x4f,   // world -> this frame's clip space (the hits looked up on screen)
    glassInterfaces : u32,    // the most surfaces a ray through the glass crosses or reflects off
    glassSamples : u32,       // paths a frosted glass pixel a frame (averaged, then over frames)
    indirectScale : f32,      // scale of the voxels' irradiance at the hits the camera doesn't see
    lampRoughness : f32,      // surfaces rougher than this leave the lamps' glow out (0: none do)
    roughSamples : u32,       // traced pixels a rough surface's pixel gathers (0: the four nearest)
    beside       : f32,       // how far from a hit something hides from the camera the lit image stands in (m)
    _pad0        : u32,
    _pad1        : u32,
}

const RT_REFLECT_ALPHA : u32 = 1u;
const RT_REFLECT_STATS : u32 = 2u;
const RT_REFLECT_HISTORY : u32 = 4u;
// trace the grid of triangles (off: the voxel cone alone, from the surface)
const RT_REFLECT_GRID : u32 = 8u;
// light a hit by the lit image where the camera sees the same point (else the voxels)
const RT_REFLECT_SCREEN : u32 = 16u;
// light the hits the camera doesn't see by the lights (shadow rays) and the voxels' irradiance, not
// the voxels' radiance
const RT_REFLECT_DIRECT : u32 = 32u;
// the volume's anisotropic mips are bound (40-45): srcIrradiance gathers as voxel GI's composite
const RT_REFLECT_ANISO : u32 = 64u;
// the hits the camera doesn't see get no indirect light (an image with no GI on screen)
const RT_REFLECT_NO_INDIRECT : u32 = 128u;
// glass is drawn (rt_glass.wgsl): the rays hit the grid's glass triangles too
const RT_REFLECT_GLASS : u32 = 256u;
// the sky past the voxels is the environment cubemap (bindings 16, 17), not the SH
const RT_REFLECT_ENV : u32 = 512u;
// the glass's reflections are traced here with the other surfaces' (RtGlass::reflections_in_trace):
// the glass pass draws the light through it alone, and the resolve adds the reflection
const RT_REFLECT_GLASS_SHARED : u32 = 1024u;
// the glass pass traces half its pixels a frame, a checkerboard (RtGlass::checkerboard)
const RT_REFLECT_GLASS_CHECKER : u32 = 2048u;

fn rtViewPos(uv: vec2f, depth: f32) -> vec3f {
    let p = rp.invProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    return p.xyz / p.w;
}

fn rtWorldPos(uv: vec2f, depth: f32) -> vec3f {
    return (rp.invView * vec4f(rtViewPos(uv, depth), 1.0)).xyz;
}

// The pixel of each downscale x downscale block traced this frame: every one in turn, spread out
// (a Bayer order).
fn rtJitter(frame: u32, downscale: u32) -> vec2u {
    if (downscale <= 1u) {
        return vec2u(0u);
    }
    if (downscale == 2u) {
        var order = array<vec2u, 4>(vec2u(0u, 0u), vec2u(1u, 1u), vec2u(1u, 0u), vec2u(0u, 1u));
        return order[frame % 4u];
    }
    var order = array<vec2u, 16>(
        vec2u(0u, 0u), vec2u(2u, 2u), vec2u(2u, 0u), vec2u(0u, 2u),
        vec2u(1u, 1u), vec2u(3u, 3u), vec2u(3u, 1u), vec2u(1u, 3u),
        vec2u(1u, 0u), vec2u(3u, 2u), vec2u(3u, 0u), vec2u(1u, 2u),
        vec2u(0u, 1u), vec2u(2u, 3u), vec2u(2u, 1u), vec2u(0u, 3u),
    );
    return order[frame % 16u] * (downscale / 4u);
}

// Glass at a pixel (GBUFFER_OUT_WGSL's kansei_gbuffer_out_glass): its albedo's alpha 0.05-0.45,
// below the 0.5-1 of the reflective surfaces.
fn rtIsGlassAlbedo(a: f32) -> bool {
    return a > 0.025 && a < 0.475;
}

// A reflective surface at a pixel: valid where the depth holds a surface whose material wrote a
// normal and an F0 (GBUFFER_OUT_WGSL's kansei_gbuffer_out_specular stores 1 - F0 in the normal's
// alpha and 1 - roughness / 2 in the albedo's; kansei_gbuffer_out leaves both at 1); glass only
// with RT_REFLECT_GLASS_SHARED (its F0 from its index of refraction, its normal facing the eye).
struct RtSurfacePixel {
    world     : vec3f,
    n         : vec3f,
    f0        : vec3f,
    metallic  : f32,          // the share of a metal in it, whose light is all reflected
    roughness : f32,
    valid     : bool,
    glass     : bool,
    ior       : f32,
}

fn rtSurface(px: vec2u) -> RtSurfacePixel {
    var s : RtSurfacePixel;
    let depth = textureLoad(depthTex, px, 0);
    let raw = textureLoad(normalTex, px, 0);
    let a = textureLoad(albedoTex, px, 0).a;
    s.valid = depth < 1.0 && dot(raw.xyz, raw.xyz) > 1e-4;
    if (!s.valid) {
        return s;
    }
    s.world = rtWorldPos((vec2f(px) + 0.5) / rp.fullSize, depth);
    s.n = normalize(raw.xyz * 2.0 - 1.0);
    if (rtIsGlassAlbedo(a)) {
        s.valid = (rp.flags & RT_REFLECT_GLASS_SHARED) != 0u;
        s.glass = true;
        s.ior = 1.0 / clamp(raw.w, 0.05, 1.0);
        let r0 = (s.ior - 1.0) / (s.ior + 1.0);
        s.f0 = vec3f(r0 * r0);
        let roughness = clamp((0.45 - a) / 0.4, 0.0, 1.0);
        // (8-bit: a clear glass's alpha reads a hair off 0.45)
        s.roughness = select(roughness, 0.0, roughness < 0.01);
        if (dot(s.n, rp.invView[3].xyz - s.world) < 0.0) {
            s.n = -s.n;
        }
        return s;
    }
    if (raw.w < 0.0) {
        // a metal (kansei_gbuffer_out_metal): its colour in the albedo
        s.metallic = clamp(-raw.w, 0.0, 1.0);
        s.f0 = mix(vec3f(0.04), textureLoad(albedoTex, px, 0).rgb, s.metallic);
    } else {
        s.f0 = vec3f(clamp(1.0 - raw.w, 0.0, 1.0));
    }
    s.valid = max(s.f0.r, max(s.f0.g, s.f0.b)) > 1e-3;
    s.roughness = clamp(2.0 * (1.0 - a), 0.0, 1.0);
    return s;
}

// The reflectance of a smooth dielectric surface for unpolarized light, from a medium of index
// etaI into one of etaT at the incidence cosine cosI (1 past the critical angle).
fn rtFresnelDielectric(cosI: f32, etaI: f32, etaT: f32) -> f32 {
    let sinT = etaI / etaT * sqrt(max(1.0 - cosI * cosI, 0.0));
    if (sinT >= 1.0) {
        return 1.0;
    }
    let cosT = sqrt(max(1.0 - sinT * sinT, 0.0));
    let rs = (etaI * cosI - etaT * cosT) / (etaI * cosI + etaT * cosT);
    let rpar = (etaT * cosI - etaI * cosT) / (etaT * cosI + etaI * cosT);
    return 0.5 * (rs * rs + rpar * rpar);
}

// The half-angle's tangent of a rough surface's reflection lobe (GGX's alpha, roughness squared).
fn rtLobeTan(roughness: f32) -> f32 {
    return min(roughness * roughness, 2.0);
}
