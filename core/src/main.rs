use std::{sync::Arc, time::Duration};

use anise::time::Epoch;
use nalgebra::{Matrix3, Quaternion, Vector3};
use sim_core::{
    dynamics::{six_dof::SixDof3DTwoBody, two_body::TwoBody},
    environment::Earth,
    integrator::RungeKuttaSettings,
    propagators::{
        Propagate, Timestamped, six_dof_propagator::SixDofPropagator,
        three_dof::TwoBody3DOFPropagator,
    },
    state_models::{six_dof_3d::SixDofGravState, three_DOF_grav_3d::Gravity3DState},
};

fn main() {
    //demo_3_comet();
    demo_4_six_dof();
}

fn demo_4_six_dof() {
    use sim_core::environment::orientation::AniseOrientation;
    println!("=== Demo 4: tumbling satellite in a 400 km circular orbit (6DOF) ===");
    // km, km/s and seconds throughout, to match ANISE
    let mu: f64 = 398_600.441_8; // Earth, km^3/s^2
    let orientation = AniseOrientation::iau_earth();
    let earth = Earth::new(mu, Arc::new(orientation));
    let r0: f64 = 6_378.137 + 400.0; // equatorial radius + altitude, km
    let v0 = (mu / r0).sqrt(); // circular speed, ~7.67 km/s
    let period = 2.0 * std::f64::consts::PI * (r0.powi(3) / mu).sqrt(); // ~92 min

    // a ~100 kg smallsat with three distinct principal moments, so the tumble is non-trivial
    let inertia = Matrix3::from_diagonal(&Vector3::new(10.0, 12.0, 8.0)); // kg m^2
    let dynamics = SixDof3DTwoBody {
        satellite_area: 1.0,
        satellite_mass: 100.0,
        main_body: Arc::new(earth),
        inertia_tensor: inertia,
        inertia_inv: inertia
            .try_inverse()
            .expect("inertia tensor must be invertible"),
    };

    let start_state = SixDofGravState {
        position: Vector3::new(r0, 0.0, 0.0),
        velocity: Vector3::new(0.0, v0, 0.0),
        // body frame aligned with inertial to start
        quaternion: Quaternion::identity(),
        // spinning mostly about body z with a small wobble on x, rad/s
        omega_0: Vector3::new(0.01, 0.0, 0.05),
    };

    let settings = RungeKuttaSettings {
        // 1e-12 km is the 1e-9 m this demo used before the switch to km
        absolute_tolerance: 1e-12,
        relattive_tolerance: 1e-10,
        max_step_size: 10.0,
        ..Default::default()
    };

    let start_epoch = Epoch::from_gregorian_utc_hms(2026, 12, 3, 12, 0, 0);
    let mut propagator =
        SixDofPropagator::new(settings, dynamics, start_epoch, Some(period), start_state);
    let earth = propagator.dynamics().main_body.clone();

    // one minute of simulated time per chunk
    let chunk = Duration::from_secs(60);
    let mut outputs = vec![propagator.current_output()];
    loop {
        let batch = propagator.simulate(chunk).expect("integration fail");
        let Some(last) = batch.last() else {
            break;
        };
        let epoch = propagator.epoch_at(last.time);
        let r = Vector3::from(last.position);
        let geo = earth.geodetic(epoch, r).expect("geodetic conversion");
        println!(
            "chunk: {} steps, {}, |r| - r0 = {:+.3e} km, lat {:+7.3}, long {:+8.3}, alt {:.3} km",
            batch.len(),
            epoch,
            r.norm() - r0,
            geo.lat,
            geo.long,
            geo.alt,
        );
        outputs.extend(batch);
    }
    println!("{:?}", outputs.len());
    println!("{:?}", outputs.last());
}

fn demo_3_comet() {
    println!("=== Demo 3: adaptive steps on a comet orbit (eccentricity 0.9) ===");
    let e: f64 = 0.9;
    // Start at the closest point to the sun (perihelion), moving sideways.
    let r_peri = 1.0 - e;
    let v_peri = ((1.0 + e) / (1.0 - e)).sqrt();
    let start_state = Gravity3DState::new(&[r_peri, 0.0, 0.0, 0.0, 0.0, v_peri]);

    let period = 2.0 * std::f64::consts::PI; // one full orbit (Kepler's third law, a=1)

    let settings = RungeKuttaSettings {
        absolute_tolerance: 1e-12,
        relattive_tolerance: 1e-12,
        intitial_step_size: Some(0.00001),
        max_steps: 100_000_000,
        max_step_size: 0.00001,
        ..Default::default()
    };

    // canonical units have no calendar; J2000 is as good a t = 0 as any
    let mut propagator = TwoBody3DOFPropagator::new(
        settings,
        TwoBody { mu: 1.0 },
        Epoch::from_tdb_seconds(0.0),
        Some(period),
        start_state,
    );

    // drive the propagator forward in fixed chunks, the way a renderer would each frame;
    // the final chunk is clamped to the period, after which simulate returns nothing
    let chunk = Duration::from_secs(1);
    // simulate never returns the starting state, so record it up front
    let mut outputs = vec![propagator.current_output()];
    loop {
        let batch = propagator.simulate(chunk).expect("integration fail");
        if batch.is_empty() {
            break;
        }
        println!(
            "chunk: {} steps, t = {:.6}",
            batch.len(),
            batch.last().unwrap().time()
        );
        outputs.extend(batch);
    }
    println!("{:?}", outputs.len());
    println!("{:?}", outputs.last());
}
