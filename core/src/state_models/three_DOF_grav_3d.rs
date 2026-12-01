use crate::{integrator::STAGES, state_models::ODEState};

#[derive(Copy, Clone)]
pub struct Gravity3DState {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
}
impl std::ops::Sub for Gravity3DState {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
            z: self.z - rhs.z,
            vx: self.vx - rhs.vx,
            vy: self.vy - rhs.vy,
            vz: self.vz - rhs.vz,
        }
    }
}

impl std::ops::Add for Gravity3DState {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
            z: self.z + rhs.z,
            vx: self.vx + rhs.vx,
            vy: self.vy + rhs.vy,
            vz: self.vz + rhs.vz,
        }
    }
}
impl std::ops::Mul<f64> for Gravity3DState {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self::Output {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
            z: self.z * rhs,
            vx: self.vx * rhs,
            vy: self.vy * rhs,
            vz: self.vz * rhs,
        }
    }
}
impl Gravity3DState {
    pub fn new(p: &[f64; 6]) -> Self {
        Self {
            x: p[0],
            y: p[1],
            z: p[2],
            vx: p[3],
            vy: p[4],
            vz: p[5],
        }
    }
}
impl ODEState for Gravity3DState {
    fn param_count() -> usize {
        6
    }
    fn scaled_error_norm(
        err: &Self,
        y_old: &Self,
        y_new: &Self,
        abs_tol: f64,
        rel_tol: f64,
    ) -> f64 {
        let mut sum = 0.0;

        sum += Self::err_factor(err.x, y_old.x, y_new.x, abs_tol, rel_tol);
        sum += Self::err_factor(err.y, y_old.y, y_new.y, abs_tol, rel_tol);
        sum += Self::err_factor(err.z, y_old.z, y_new.z, abs_tol, rel_tol);
        sum += Self::err_factor(err.vx, y_old.vx, y_new.vx, abs_tol, rel_tol);
        sum += Self::err_factor(err.vy, y_old.vy, y_new.vy, abs_tol, rel_tol);
        sum += Self::err_factor(err.vz, y_old.vz, y_new.vz, abs_tol, rel_tol);

        (sum / Self::param_count() as f64).sqrt()
    }
    fn zero() -> Self {
        Self {
            x: 0.,
            y: 0.,
            z: 0.,
            vx: 0.,
            vy: 0.,
            vz: 0.,
        }
    }
    
    fn normalize(&mut self) {
    }
}
