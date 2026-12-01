use glam::{Mat4, Vec3, camera::rh};

/// Orbit camera looking at the origin, with +Z up to match the sim frame.
pub struct OrbitCamera {
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_y: f32,
    pub aspect: f32,
}

impl OrbitCamera {
    pub fn new(distance: f32, aspect: f32) -> Self {
        OrbitCamera {
            distance,
            yaw: 0.6,
            pitch: 0.4,
            fov_y: 45f32.to_radians(),
            aspect,
        }
    }

    /// Unit vector from the origin towards the camera.
    fn direction(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(cp * cy, cp * sy, sp)
    }

    pub fn eye(&self) -> Vec3 {
        self.distance * self.direction()
    }

    /// Move along the current view direction to the closest distance at which every
    /// sphere (center, radius) is entirely in view.
    pub fn fit(&mut self, spheres: &[(Vec3, f32)]) {
        let back = self.direction();
        let right = (-back).cross(Vec3::Z).normalize();
        let up = right.cross(-back);
        let half_y = self.fov_y / 2.0;
        let half_x = (half_y.tan() * self.aspect).atan();
        self.distance = spheres
            .iter()
            .map(|&(center, radius)| {
                // a sphere at depth z and sideways offset y stays inside the frustum
                // plane at half angle a when z >= |y| / tan(a) + radius / sin(a), and
                // z = distance - center . back
                let needed = |offset: f32, half: f32| {
                    center.dot(back) + offset.abs() / half.tan() + radius / half.sin()
                };
                needed(center.dot(up), half_y).max(needed(center.dot(right), half_x))
            })
            .fold(0.0, f32::max);
    }

    pub fn rotate(&mut self, d_yaw: f32, d_pitch: f32) {
        self.yaw += d_yaw;
        self.pitch = (self.pitch + d_pitch).clamp(-1.5, 1.5);
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance *= factor;
    }

    pub fn view_proj(&self) -> Mat4 {
        let view = rh::view::look_at_mat4(self.eye(), Vec3::ZERO, Vec3::Z);
        let near = self.distance * 1e-3;
        // wgpu clip space matches directx: z in [0, 1], y up
        let proj =
            rh::proj::directx::perspective(self.fov_y, self.aspect, near, self.distance * 100.0);
        proj * view
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Scene;

    #[test]
    fn fit_just_contains_the_orbit() {
        for scene in [Scene::comet(), Scene::earth_and_one_satellite()] {
            for aspect in [0.5, 1.0, 16.0 / 9.0] {
                // markers as points, so the extremes land exactly on the frustum edge
                let points: Vec<_> = scene
                    .framing_spheres()
                    .into_iter()
                    .skip(1)
                    .map(|(c, _)| (c, 0.0))
                    .collect();
                let mut camera = OrbitCamera::new(1.0, aspect);
                camera.fit(&points);
                let view_proj = camera.view_proj();
                let extent = points
                    .iter()
                    .map(|&(c, _)| {
                        let ndc = view_proj.project_point3(c);
                        ndc.x.abs().max(ndc.y.abs())
                    })
                    .fold(0.0, f32::max);
                assert!((extent - 1.0).abs() < 1e-3, "extent {extent} at aspect {aspect}");
            }
        }
    }
}
