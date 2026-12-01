use crate::{
    dynamics::{Dynamics, six_dof::SixDof3DTwoBody},
    propagators::{Observe, Propagator, Timestamped},
};

pub type SixDofPropagator = Propagator<SixDof3DTwoBody, SixDofOutput>;

#[derive(Debug)]
pub struct SixDofOutput {
    pub time: f64,
    pub position: [f32; 3],
    pub rotation: [f32; 4],
}

impl Timestamped for SixDofOutput {
    fn time(&self) -> f64 {
        self.time
    }
}

impl Observe<SixDof3DTwoBody> for SixDofOutput {
    fn observe(t: f64, s: &<SixDof3DTwoBody as Dynamics>::State, _: &SixDof3DTwoBody) -> Self {
        // the integrator renormalizes every accepted step, so this is already unit length
        let q = s.quaternion;
        SixDofOutput {
            time: t,
            position: [
                s.position.x as f32,
                s.position.y as f32,
                s.position.z as f32,
            ],
            rotation: [q.i as f32, q.j as f32, q.k as f32, q.w as f32],
        }
    }
}
