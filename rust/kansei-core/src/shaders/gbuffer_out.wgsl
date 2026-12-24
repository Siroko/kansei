// The GBuffer's four colour targets, for materials drawn through a PostProcessingVolume
// (`MaterialOptions::mrt_output_count = Some(4)`): the shaded colour, the emitted part of it, the
// world normal and the albedo, which screen-space and voxel GI read. Prepend
// `materials::GBUFFER_OUT_WGSL` and return `kansei_gbuffer_out(..)` from the fragment shader
// (`kansei_gbuffer_out_specular(..)` for one that reflects, `kansei_gbuffer_out_metal(..)` a metal, `kansei_gbuffer_out_glass(..)` for
// glass; `kansei_gbuffer_with_specular(..)` round the first for a specular factor under 1).

struct KanseiGBufferOut {
    @location(0) color    : vec4f,   // shaded radiance (HDR)
    @location(1) emissive : vec4f,   // the emitted part of it; alpha 0 (1 marks the fluid surface)
    @location(2) normal   : vec4f,   // world normal, encoded n * 0.5 + 0.5
    @location(3) albedo   : vec4f,   // diffuse albedo
}

fn kansei_gbuffer_out(color: vec3f, emissive: vec3f, N: vec3f, albedo: vec3f) -> KanseiGBufferOut {
    var out: KanseiGBufferOut;
    out.color = vec4f(color, 1.0);
    // alpha 0: FluidMask::EmissiveAlpha takes an alpha of 0.5 and over for the fluid's surface
    out.emissive = vec4f(emissive, 0.0);
    out.normal = vec4f(N * 0.5 + 0.5, 1.0);
    out.albedo = vec4f(albedo, 1.0);
    return out;
}

// `kansei_gbuffer_out` for a surface that reflects (rt::RtReflectionsEffect traces the
// reflections of the surfaces that call this): its reflectance at normal incidence `f0` (0.02 for
// water, 0.04 for most dielectrics) is kept in the normal target's alpha as 1 - f0, and its
// `roughness` (0 a mirror, 1 matte) in the albedo's as 1 - roughness / 2. Both alphas are 1
// otherwise (no reflection), and both average sensibly where MSAA resolves an edge. An `f0` of 0
// reflects nothing: the surface is written as a matte one (`kansei_gbuffer_with_specular` at 0).
fn kansei_gbuffer_out_specular(color: vec3f, emissive: vec3f, N: vec3f, albedo: vec3f, f0: f32, roughness: f32) -> KanseiGBufferOut {
    var out = kansei_gbuffer_out(color, emissive, N, albedo);
    out.normal.w = select(1.0 - clamp(f0, 0.0, 1.0), 2.0, f0 <= 0.0);
    out.albedo.a = 1.0 - 0.5 * clamp(roughness, 0.0, 1.0);
    return out;
}

// `kansei_gbuffer_out_specular` for a metal, whose reflections have its colour: `base` (a metal's
// reflectance at normal incidence, the glTF base colour) goes in the albedo target, and the share
// `metallic` of it (0, not at all, is a surface for `kansei_gbuffer_out_specular`) below zero in the
// normal's alpha. Its F0 is mix(0.04, base, metallic) and its diffuse albedo base x (1 - metallic),
// which the passes that add diffuse light from the GBuffer take from the two.
fn kansei_gbuffer_out_metal(color: vec3f, emissive: vec3f, N: vec3f, base: vec3f, metallic: f32, roughness: f32) -> KanseiGBufferOut {
    var out = kansei_gbuffer_out(color, emissive, N, base);
    out.normal.w = -clamp(metallic, 1e-3, 1.0);
    out.albedo.a = 1.0 - 0.5 * clamp(roughness, 0.0, 1.0);
    return out;
}

// A surface's specular factor (glTF's KHR_materials_specular `specularFactor`): 1, the default,
// keeps the dielectric's Fresnel (F0 0.04, rising to 1 at grazing angles); 0 removes it, a matte
// surface with no highlight or sheen at any angle. The passes that light a surface from the
// GBuffer (rt::RtShadowsEffect's GGX) scale its Fresnel by it. It goes in the normal target's
// alpha as 2 - specular, over the 1 a surface the reflections don't trace leaves there, so 1 is
// today's surface; a reflective surface carries it in its F0 instead (scale the `f0` passed to
// `kansei_gbuffer_out_specular` by it), and glass keeps its own.
fn kansei_gbuffer_with_specular(gbuffer: KanseiGBufferOut, specular: f32) -> KanseiGBufferOut {
    var out = gbuffer;
    if (out.normal.w >= 0.999 && out.albedo.a >= 0.475) {
        out.normal.w = 2.0 - clamp(specular, 0.0, 1.0);
    }
    return out;
}

// `kansei_gbuffer_out` for glass, which rt::RtReflectionsEffect draws (with `set_glass`): the
// light it reflects and refracts through the scene replaces the colour. Its `tint` (the light left
// after a metre inside, linear rgb) is the albedo; the albedo's alpha marks glass, 0.45 - 0.4 x
// `roughness` (frosted, 0 clear to 1), below the 0.5 to 1 a reflective surface writes; the normal's
// alpha holds 1 / `ior`. Glass has no diffuse light of its own: the GI composites over it go under.
fn kansei_gbuffer_out_glass(N: vec3f, tint: vec3f, ior: f32, roughness: f32) -> KanseiGBufferOut {
    var out = kansei_gbuffer_out(vec3f(0.0), vec3f(0.0), N, clamp(tint, vec3f(0.0), vec3f(1.0)));
    out.normal.w = 1.0 / max(ior, 1.0);
    out.albedo.a = 0.45 - 0.4 * clamp(roughness, 0.0, 1.0);
    return out;
}
