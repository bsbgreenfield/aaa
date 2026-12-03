use std::{
    process::Output,
    time::{Duration, Instant},
};

use crate::{
    dynamics::{Dynamics, two_body::TwoBody},
    integrator::{IntegrationError, RungeKuttaSettings, rk78::integrate},
    state_models::three_DOF_grav_3d::Gravity3DState,
};

pub mod dynamics;
pub mod environment;
pub mod integrator;
pub mod propagators;
pub mod state_models;

/// km, kg and seconds, to match ANISE
pub(crate) mod Constants {
    const G: f64 = 6.67430e-20; // km^3 / (kg s^2)
    const M_Earth: f64 = 5.972e24;
    const R_Earth: f64 = 6371.0;
    const mu: f64 = G * M_Earth;
    const rho: f64 = 1.225e-9;
    const solor_constant: u32 = 1361;
}
