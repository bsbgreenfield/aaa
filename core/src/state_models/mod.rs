pub mod six_dof_3d;
pub mod three_DOF_grav_3d;

pub trait ODEState:
    Clone
    + Copy
    + std::ops::Sub<Output = Self>
    + std::ops::Add<Output = Self>
    + std::ops::Mul<f64, Output = Self>
{
    fn param_count() -> usize;
    fn zero() -> Self;

    /// Pull the state back onto any constraint the integrator doesn't preserve on its own
    /// (e.g. unit-norm quaternions). Called after every accepted step.
    fn normalize(&mut self);

    fn err_factor(err_val: f64, old_val: f64, new_val: f64, abs_tol: f64, rel_tol: f64) -> f64 {
        let scale_x = abs_tol + rel_tol * old_val.abs().max(new_val.abs());
        let ratio_x = err_val / scale_x;
        ratio_x.powi(2)
    }

    fn scaled_error_norm(err: &Self, y_old: &Self, y_new: &Self, abs_tol: f64, rel_tol: f64)
    -> f64;
}
