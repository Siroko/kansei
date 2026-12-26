//! A frame's matrices as its GBuffer was drawn with them: `DrawnView`.

use crate::cameras::Camera;

/// What a pass needs to rebuild the surfaces of this frame's GBuffer from their depth and to find where
/// they were last frame.
///
/// The GBuffer is drawn with the camera's sub-pixel jitter. A point rebuilt as if it weren't lies up to
/// half a pixel beside its surface, which for a surface seen at a slant is over it or under it: from as
/// far as a pixel is wider than a ray's start is off the surface, a flat floor shadows itself, all of it
/// at once, in the frames whose jitter goes that way.
pub(crate) struct DrawnView {
    pub inv_proj: glam::Mat4,
    pub inv_view: glam::Mat4,
    /// World to this frame's clip space: a rebuilt point to the pixel it came from.
    pub view_proj: glam::Mat4,
    /// A point rebuilt from this frame to last frame's clip space, by the middle of its pixel: as
    /// between two frames that weren't jittered, so a still view's pixels find their own history, not
    /// a mix of their neighbours'.
    pub prev_view_proj: glam::Mat4,
}

impl DrawnView {
    /// `prev`: last frame's unjittered view-projection (`Camera::view_projection`), where the pass has
    /// a history.
    pub fn new(camera: &Camera, prev: Option<glam::Mat4>) -> Self {
        let proj = camera.jittered_projection().to_glam();
        let view = camera.view_matrix.to_glam();
        let view_proj = proj * view;
        // (in f64: a projection's inverse has little left in f32)
        let prev_view_proj = prev.map_or(view_proj, |prev| (prev.as_dmat4() * camera.view_projection().to_glam().as_dmat4().inverse() * view_proj.as_dmat4()).as_mat4());
        Self { inv_proj: proj.inverse(), inv_view: view.inverse(), view_proj, prev_view_proj }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;
    use glam::{Vec2, Vec3 as GVec3, Vec4};

    const SIZE: Vec2 = Vec2::new(1280.0, 720.0);

    fn camera(eye: GVec3) -> Camera {
        let mut c = Camera::new(50.0, 0.01, 100.0, SIZE.x / SIZE.y);
        c.set_position(eye.x, eye.y, eye.z);
        c.look_at(&Vec3::new(0.0, 0.0, 0.0));
        c.update_projection_matrix();
        c
    }

    fn ndc(clip: Vec4) -> GVec3 {
        clip.truncate() / clip.w
    }

    /// The point of the floor (y = 0) a pixel at `at` (-1 to 1) shows, and its depth, drawn by `proj`.
    fn floor(at: Vec2, view_proj: glam::Mat4, eye: GVec3) -> (GVec3, f32) {
        let far = view_proj.as_dmat4().inverse() * at.extend(0.9).extend(1.0).as_dvec4();
        let d = (far.truncate() / far.w).as_vec3() - eye;
        let p = eye - d * (eye.y / d.y);
        (p, ndc(view_proj * p.extend(1.0)).z)
    }

    #[test]
    fn a_floor_seen_at_a_slant_is_rebuilt_where_it_is_whatever_the_jitter() {
        let eye = GVec3::new(0.3, 0.75, 1.5);
        let mut c = camera(eye);
        for jitter in [Vec2::ZERO, Vec2::new(0.4, 0.45), Vec2::new(-0.3, -0.45)] {
            c.jitter = (jitter * 2.0 / SIZE).to_array();
            let drawn = DrawnView::new(&c, None);
            for at in [Vec2::new(0.013, 0.021), Vec2::new(-0.6, 0.3), Vec2::new(0.7, -0.8)] {
                let (p, depth) = floor(at, drawn.view_proj, eye);
                let view = drawn.inv_proj * at.extend(depth).extend(1.0);
                let rebuilt = drawn.inv_view * (view / view.w);
                assert!(rebuilt.truncate().distance(p) < 2e-5 * eye.length() + 1e-5 * p.distance(eye), "{jitter} {at}: {rebuilt} for {p}");
                // (as if it weren't jittered: off the floor by a good part of a pixel, 2 mm there)
                let steady = c.projection_matrix.to_glam().inverse() * at.extend(depth).extend(1.0);
                let off = (drawn.inv_view * (steady / steady.w)).y.abs();
                assert!(jitter == Vec2::ZERO || off > 3e-4, "{jitter} {at}: {off}");
            }
        }
    }

    #[test]
    fn pixels_find_their_history_as_between_two_frames_without_jitter() {
        let eye = GVec3::new(0.3, 0.75, 1.5);
        let mut c = camera(eye);
        let prev = c.view_projection().to_glam();
        let was = camera(eye + GVec3::new(0.05, 0.0, 0.02)).view_projection().to_glam();
        for jitter in [Vec2::ZERO, Vec2::new(0.4, 0.45), Vec2::new(-0.3, -0.45)] {
            c.jitter = (jitter * 2.0 / SIZE).to_array();
            for at in [Vec2::new(0.013, 0.021), Vec2::new(-0.6, 0.3), Vec2::new(0.7, -0.8)] {
                let still = DrawnView::new(&c, Some(prev));
                let (p, depth) = floor(at, still.view_proj, eye);
                let found = ndc(still.prev_view_proj * p.extend(1.0)).truncate();
                assert!(((found - at) * SIZE / 2.0).length() < 0.01, "a still view's find themselves, {jitter} {at}: {found}");
                // the pixel's middle at its depth, as if it weren't jittered, seen from where the camera was
                let q = prev.as_dmat4().inverse() * at.extend(depth).extend(1.0).as_dvec4();
                let (found, there) = (ndc(DrawnView::new(&c, Some(was)).prev_view_proj * p.extend(1.0)).truncate(), ndc(was * (q / q.w).as_vec4()).truncate());
                assert!(((found - there) * SIZE / 2.0).length() < 0.002, "a moving one's, {jitter} {at}: {found} for {there}");
            }
        }
    }
}
