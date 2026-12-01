use nalgebra::{Quaternion, Vector3};

use crate::state_models::ODEState;

#[derive(Copy, Clone)]
pub struct SixDofGravState {
    pub position: Vector3<f64>,
    pub quaternion: Quaternion<f64>,
    pub velocity: Vector3<f64>,
    pub omega_0: Vector3<f64>,
}

impl std::ops::Sub for SixDofGravState {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            position: self.position - rhs.position,
            quaternion: self.quaternion - rhs.quaternion,
            velocity: self.velocity - rhs.velocity,
            omega_0: self.omega_0 - rhs.omega_0,
        }
    }
}

impl std::ops::Add for SixDofGravState {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            position: self.position + rhs.position,
            quaternion: self.quaternion + rhs.quaternion,
            velocity: self.velocity + rhs.velocity,
            omega_0: self.omega_0 + rhs.omega_0,
        }
    }
}

impl std::ops::Mul<f64> for SixDofGravState {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self::Output {
        Self {
            position: self.position * rhs,
            quaternion: self.quaternion * rhs,
            velocity: self.velocity * rhs,
            omega_0: self.omega_0 * rhs,
        }
    }
}

impl SixDofGravState {
    /// Flattens the state into [position, quaternion (i, j, k, w), velocity, omega_0].
    fn components(&self) -> impl Iterator<Item = f64> + '_ {
        self.position
            .iter()
            .chain(self.quaternion.coords.iter())
            .chain(self.velocity.iter())
            .chain(self.omega_0.iter())
            .copied()
    }
}

impl ODEState for SixDofGravState {
    fn param_count() -> usize {
        13
    }
    fn scaled_error_norm(
        err: &Self,
        y_old: &Self,
        y_new: &Self,
        abs_tol: f64,
        rel_tol: f64,
    ) -> f64 {
        let sum: f64 = err
            .components()
            .zip(y_old.components())
            .zip(y_new.components())
            .map(|((e, o), n)| Self::err_factor(e, o, n, abs_tol, rel_tol))
            .sum();

        (sum / Self::param_count() as f64).sqrt()
    }
    fn normalize(&mut self) {
        self.quaternion = self.quaternion.normalize();
    }
    fn zero() -> Self {
        Self {
            position: Vector3::zeros(),
            quaternion: Quaternion::new(0., 0., 0., 0.),
            velocity: Vector3::zeros(),
            omega_0: Vector3::zeros(),
        }
    }
}
