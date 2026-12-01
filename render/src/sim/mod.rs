//! Bridges a `sim_core` propagator to the renderer: integration chunks are run
//! ahead of time and resampled into evenly spaced frames.

mod adaptor;
mod worker;

use std::time::Duration;

pub use adaptor::{Frame, PropagatorAdaptor, RenderSample};
use nalgebra::{Matrix3, Quaternion, Vector3};
use sim_core::{
    dynamics::{six_dof::SixDof3DTwoBody, two_body::TwoBody},
    integrator::RungeKuttaSettings,
    propagators::{six_dof_propagator::SixDofPropagator, three_dof::TwoBody3DOFPropagator},
    state_models::{six_dof_3d::SixDofGravState, three_DOF_grav_3d::Gravity3DState},
};

use crate::scene::{Satellite, Scene};

pub type ThreeDofAdaptor = PropagatorAdaptor<TwoBody3DOFPropagator>;
pub type SixDofAdaptor = PropagatorAdaptor<SixDofPropagator>;

/// The adaptor the app drives.
pub type SceneAdaptor = SixDofAdaptor;

/// simulated seconds integrated per request to the propagator
const CHUNK: Duration = Duration::from_secs(1);

/// Propagate the scene's first satellite around its central body, with no end time.
pub fn adaptor_for_scene(scene: &Scene, frame_rate: f64) -> SceneAdaptor {
    six_dof_adaptor_for_scene(scene, frame_rate)
}

/// Point-mass orbit of the scene's first satellite; attitude stays fixed.
pub fn three_dof_adaptor_for_scene(scene: &Scene, frame_rate: f64) -> ThreeDofAdaptor {
    let sat = propagated_satellite(scene);
    let [x, y, z] = sat.position;
    let [vx, vy, vz] = sat.velocity;
    let start = Gravity3DState::new(&[x, y, z, vx, vy, vz]);

    let dynamics = TwoBody {
        mu: scene.central_body.mu,
    };
    let propagator = TwoBody3DOFPropagator::new(settings(frame_rate), dynamics, None, start);
    let initial = propagator.current_output();
    PropagatorAdaptor::new(propagator, initial, frame_rate, scene.time_scale, CHUNK)
}

/// Orbit and attitude of the scene's first satellite, including gravity-gradient torque.
pub fn six_dof_adaptor_for_scene(scene: &Scene, frame_rate: f64) -> SixDofAdaptor {
    let sat = propagated_satellite(scene);
    let [qx, qy, qz, qw] = sat.attitude;
    // the propagator normalizes the starting quaternion
    let start = SixDofGravState {
        position: Vector3::from(sat.position),
        velocity: Vector3::from(sat.velocity),
        quaternion: Quaternion::new(qw, qx, qy, qz),
        omega_0: Vector3::from(sat.angular_velocity),
    };

    let inertia = Matrix3::from_diagonal(&Vector3::from(sat.inertia));
    let dynamics = SixDof3DTwoBody {
        // unused by the current dynamics, which only model gravity
        satellite_area: 1.0,
        satellite_mass: 1.0,
        main_body_mu: scene.central_body.mu,
        inertia_tensor: inertia,
        inertia_inv: inertia
            .try_inverse()
            .expect("satellite inertia moments must all be non-zero"),
    };
    let propagator = SixDofPropagator::new(settings(frame_rate), dynamics, None, start);
    let initial = propagator.current_output();
    PropagatorAdaptor::new(propagator, initial, frame_rate, scene.time_scale, CHUNK)
}

fn propagated_satellite(scene: &Scene) -> &Satellite {
    if scene.satellites.len() > 1 {
        log::warn!("only the first satellite is propagated; the rest stay where they start");
    }
    scene
        .satellites
        .first()
        .expect("scene needs at least one satellite to propagate")
}

fn settings(frame_rate: f64) -> RungeKuttaSettings {
    RungeKuttaSettings {
        // keep raw samples no further apart than frames, so straight-line
        // interpolation between them doesn't visibly cut corners
        max_step_size: 1.0 / frame_rate,
        max_steps: 100_000_000,
        ..Default::default()
    }
}
