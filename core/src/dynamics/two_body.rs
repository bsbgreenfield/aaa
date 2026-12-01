use crate::{dynamics::Dynamics, state_models::three_DOF_grav_3d::Gravity3DState};

pub struct TwoBody {
    pub mu: f64,
}
impl Dynamics for TwoBody {
    type State = Gravity3DState;
    fn derivative(&self, _t: f64, s: &Gravity3DState) -> Gravity3DState {
        let r3 = (s.x * s.x + s.y * s.y + s.z * s.z).powf(1.5);
        let k = -self.mu / r3;
        Gravity3DState {
            x: s.vx,
            y: s.vy,
            z: s.vz,
            vx: k * s.x,
            vy: k * s.y,
            vz: k * s.z,
        }
    }
}
