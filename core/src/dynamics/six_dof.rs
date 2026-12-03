use std::sync::Arc;

use nalgebra::Vector3;

use crate::{dynamics::Dynamics, environment::Earth, state_models::six_dof_3d::SixDofGravState};

pub struct SixDof3DTwoBody {
    pub satellite_area: f64,
    pub satellite_mass: f64,
    pub main_body: Arc<Earth>,
    pub inertia_tensor: nalgebra::Matrix3<f64>,
    pub inertia_inv: nalgebra::Matrix3<f64>,
}

impl SixDof3DTwoBody {
    fn grav_gradient_torque(&self, pos: Vector3<f64>, pos_norm: f64) -> Vector3<f64> {
        let r_hat = pos / pos_norm;
        let coeff = 3. * self.main_body.mu_km3_s2 / pos_norm.powi(3);
        coeff * r_hat.cross(&(self.inertia_tensor * r_hat))
    }
}

impl Dynamics for SixDof3DTwoBody {
    type State = SixDofGravState;

    fn derivative(&self, t: f64, s: &Self::State) -> Self::State {
        let pos_norm = s.position.norm();

        let a_grav = -self.main_body.mu_km3_s2 * s.position / pos_norm.powi(3);

        let attitude = nalgebra::UnitQuaternion::from_quaternion(s.quaternion);

        let pos_body = attitude.inverse_transform_vector(&s.position);

        let omega_dot = self.inertia_inv
            * (self.grav_gradient_torque(pos_body, pos_norm)
                - s.omega_0.cross(&(self.inertia_tensor * s.omega_0)));

        let omega_quat = nalgebra::Quaternion::from_imag(s.omega_0);
        let q_dot = 0.5 * (attitude.into_inner() * omega_quat);
        SixDofGravState {
            position: s.velocity,
            velocity: a_grav,
            quaternion: q_dot,
            omega_0: omega_dot,
        }
    }
}
