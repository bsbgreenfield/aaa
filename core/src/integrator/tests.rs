use std::f64::consts::PI;

use super::{
    IntegrationError, RungeKuttaSettings, STAGES,
    rk78::{integrate, rk_step},
    tableau::{BUTCHER_A, BUTCHER_B7, BUTCHER_B8, BUTCHER_C},
};
use crate::{
    dynamics::{Dynamics, two_body::TwoBody},
    state_models::{ODEState, three_DOF_grav_3d::Gravity3DState},
};

/// canonical units: mu = 1
fn model() -> TwoBody {
    TwoBody { mu: 1.0 }
}

fn settings(tol: f64) -> RungeKuttaSettings {
    RungeKuttaSettings {
        absolute_tolerance: tol,
        relattive_tolerance: tol,
        ..Default::default()
    }
}

fn pos_distance(a: &Gravity3DState, b: &Gravity3DState) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2) + (a.z - b.z).powi(2)).sqrt()
}

/// specific orbital energy (mu = 1)
fn energy(s: &Gravity3DState) -> f64 {
    let r = (s.x * s.x + s.y * s.y + s.z * s.z).sqrt();
    0.5 * (s.vx * s.vx + s.vy * s.vy + s.vz * s.vz) - 1.0 / r
}

/// specific angular momentum vector r x v
fn angular_momentum(s: &Gravity3DState) -> [f64; 3] {
    [
        s.y * s.vz - s.z * s.vy,
        s.z * s.vx - s.x * s.vz,
        s.x * s.vy - s.y * s.vx,
    ]
}

/// circular orbit, r = 1, v = 1, period 2*pi, in the x-z plane
fn circular() -> Gravity3DState {
    Gravity3DState::new(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
}

/// the comet from main.rs: a = 1, starts at perihelion
fn comet(e: f64) -> Gravity3DState {
    let r_peri = 1.0 - e;
    let v_peri = ((1.0 + e) / (1.0 - e)).sqrt();
    Gravity3DState::new(&[r_peri, 0.0, 0.0, 0.0, 0.0, v_peri])
}

// ---------------------------------------------------------------- tableau

#[test]
fn tableau_rows_sum_to_nodes() {
    for i in 0..STAGES {
        let row_sum: f64 = BUTCHER_A[i].iter().sum();
        assert!(
            (row_sum - BUTCHER_C[i]).abs() < 1e-14,
            "row {i}: sum(a) = {row_sum}, c = {}",
            BUTCHER_C[i]
        );
    }
}

#[test]
fn tableau_is_explicit() {
    for i in 0..STAGES {
        for j in i..STAGES {
            assert_eq!(BUTCHER_A[i][j], 0.0, "a[{i}][{j}] must be zero");
        }
    }
}

#[test]
fn tableau_satisfies_quadrature_order_conditions() {
    // sum b_i c_i^k = 1/(k+1) is necessary for order k+1.
    // b7 must hold through order 7, b8 through order 8.
    for (name, b, order) in [("b7", BUTCHER_B7, 7), ("b8", BUTCHER_B8, 8)] {
        for k in 0..order {
            let lhs: f64 = (0..STAGES)
                .map(|i| b[i] * BUTCHER_C[i].powi(k as i32))
                .sum();
            let rhs = 1.0 / (k as f64 + 1.0);
            assert!(
                (lhs - rhs).abs() < 1e-14,
                "{name}, k = {k}: got {lhs}, expected {rhs}"
            );
        }
    }
}

// ---------------------------------------------------------------- one step

#[test]
fn rk_step_matches_exact_circular_orbit() {
    let h = 0.1;
    let step = rk_step(&model(), 0.0, circular(), h);
    // exact: (cos t, 0, sin t) with velocity (-sin t, 0, cos t)
    let exact = Gravity3DState::new(&[h.cos(), 0.0, h.sin(), -h.sin(), 0.0, h.cos()]);
    assert!(pos_distance(&step.y8, &exact) < 1e-13);
    assert!((step.y8.vx - exact.vx).abs() < 1e-13);
    assert!((step.y8.vz - exact.vz).abs() < 1e-13);
    // the untouched axis stays untouched
    assert_eq!(step.y8.y, 0.0);
    assert_eq!(step.y8.vy, 0.0);
}

#[test]
fn rk_step_error_scales_with_order() {
    // local error of an order-p method scales like h^(p+1)
    let err_at = |h: f64, pick8: bool| {
        let step = rk_step(&model(), 0.0, circular(), h);
        let y = if pick8 { step.y8 } else { step.y7 };
        let exact = Gravity3DState::new(&[h.cos(), 0.0, h.sin(), -h.sin(), 0.0, h.cos()]);
        pos_distance(&y, &exact)
    };

    // y7 is order 7: halving h should shrink the error by ~2^8 = 256
    let ratio7 = err_at(0.8, false) / err_at(0.4, false);
    assert!(ratio7 > 100.0 && ratio7 < 1000.0, "y7 ratio = {ratio7}");

    // y8 is order 8: halving h should shrink the error by ~2^9 = 512.
    // Large h keeps us clear of roundoff.
    let ratio8 = err_at(1.6, true) / err_at(0.8, true);
    assert!(ratio8 > 200.0 && ratio8 < 2000.0, "y8 ratio = {ratio8}");
}

#[test]
fn error_estimate_is_y8_minus_y7() {
    let step = rk_step(&model(), 0.0, comet(0.5), 0.1);
    let est = step.error_estimate();
    assert_eq!(est.x, step.y8.x - step.y7.x);
    assert_eq!(est.z, step.y8.z - step.y7.z);
    assert_eq!(est.vz, step.y8.vz - step.y7.vz);
}

#[test]
fn scaled_error_norm_is_one_at_tolerance() {
    // every component's error equals the absolute tolerance, relative part off
    let tol = 1e-6;
    let err = Gravity3DState::new(&[tol; 6]);
    let y = Gravity3DState::new(&[1.0; 6]);
    let n = Gravity3DState::scaled_error_norm(&err, &y, &y, tol, 0.0);
    assert!((n - 1.0).abs() < 1e-12, "norm = {n}");
}

#[test]
fn scaled_error_norm_sees_every_component() {
    // each component alone must register, including z and the velocities
    let y = Gravity3DState::new(&[1.0; 6]);
    for i in 0..6 {
        let mut p = [0.0; 6];
        p[i] = 1e-6;
        let n = Gravity3DState::scaled_error_norm(&Gravity3DState::new(&p), &y, &y, 1e-6, 0.0);
        assert!(n > 0.1, "component {i} was ignored (norm = {n})");
    }
}

#[test]
fn scaled_error_norm_uses_magnitude_of_new_value() {
    // large negative new value must widen the tolerance scale
    let err = Gravity3DState::new(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let old = Gravity3DState::new(&[0.0; 6]);
    // every component needs a nonzero scale, otherwise 0/0 = NaN with abs_tol = 0
    let new = Gravity3DState::new(&[-1000.0; 6]);
    let n = Gravity3DState::scaled_error_norm(&err, &old, &new, 0.0, 1e-3);
    // scale = 1e-3 * 1000 = 1 everywhere, so only x contributes: norm = sqrt(1/6)
    assert!((n - (1.0f64 / 6.0).sqrt()).abs() < 1e-12, "norm = {n}");
}

#[test]
fn sub_is_componentwise() {
    let a = Gravity3DState::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Gravity3DState::new(&[0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    let d = a - b;
    assert_eq!(
        [d.x, d.y, d.z, d.vx, d.vy, d.vz],
        [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    );
}

// ---------------------------------------------------------------- integrate

#[test]
fn circular_orbit_closes_after_one_period() {
    let start = circular();
    let sol = integrate(&model(), 0.0, start, 2.0 * PI, &settings(1e-12)).unwrap();
    let end = sol.positions.last().unwrap();
    assert!(
        pos_distance(end, &start) < 1e-9,
        "miss = {}",
        pos_distance(end, &start)
    );
    assert!((end.vz - start.vz).abs() < 1e-9);
}

#[test]
fn circular_orbit_matches_exact_solution_at_end_time() {
    let t_end = 1.7;
    let sol = integrate(&model(), 0.0, circular(), t_end, &settings(1e-12)).unwrap();
    let end = sol.positions.last().unwrap();
    let exact = Gravity3DState::new(&[
        t_end.cos(),
        0.0,
        t_end.sin(),
        -t_end.sin(),
        0.0,
        t_end.cos(),
    ]);
    assert!(pos_distance(end, &exact) < 1e-10);
}

#[test]
fn comet_orbit_closes_after_one_period() {
    let start = comet(0.9);
    let sol = integrate(&model(), 0.0, start, 2.0 * PI, &settings(1e-12)).unwrap();
    let end = sol.positions.last().unwrap();
    // global error accumulates; main.rs sees ~1e-9 at this tolerance
    assert!(
        pos_distance(end, &start) < 1e-7,
        "miss = {}",
        pos_distance(end, &start)
    );
}

#[test]
fn comet_orbit_conserves_energy_and_angular_momentum() {
    let start = comet(0.9);
    let e0 = energy(&start);
    let h0 = angular_momentum(&start);
    // a = 1 means E = -1/2
    assert!((e0 + 0.5).abs() < 1e-12);

    let sol = integrate(&model(), 0.0, start, 2.0 * PI, &settings(1e-12)).unwrap();
    for s in &sol.positions {
        assert!(
            (energy(s) - e0).abs() < 1e-8,
            "energy drift {}",
            energy(s) - e0
        );
        let h = angular_momentum(s);
        for k in 0..3 {
            assert!((h[k] - h0[k]).abs() < 1e-8, "L[{k}] drift {}", h[k] - h0[k]);
        }
    }
}

#[test]
fn comet_orbit_is_symmetric_about_the_apsis_line() {
    // perihelion at t = 0, aphelion at t = pi: distance should be a(1+e) = 1.9
    let e = 0.9;
    let sol = integrate(&model(), 0.0, comet(e), PI, &settings(1e-12)).unwrap();
    let end = sol.positions.last().unwrap();
    let r = (end.x * end.x + end.y * end.y + end.z * end.z).sqrt();
    assert!((r - (1.0 + e)).abs() < 1e-8, "aphelion r = {r}");
    // and there the velocity is perpendicular to the radius
    assert!((end.x * end.vx + end.y * end.vy + end.z * end.vz).abs() < 1e-8);
}

#[test]
fn orbit_is_rotation_invariant() {
    // same physics in the x-z plane vs. the x-y plane must give the same distance
    let in_xz = Gravity3DState::new(&[0.1, 0.0, 0.0, 0.0, 0.0, 19.0f64.sqrt()]);
    let in_xy = Gravity3DState::new(&[0.1, 0.0, 0.0, 0.0, 19.0f64.sqrt(), 0.0]);
    let a = integrate(&model(), 0.0, in_xz, 3.0, &settings(1e-12)).unwrap();
    let b = integrate(&model(), 0.0, in_xy, 3.0, &settings(1e-12)).unwrap();
    let (ea, eb) = (a.positions.last().unwrap(), b.positions.last().unwrap());
    assert!((ea.x - eb.x).abs() < 1e-9);
    assert!((ea.z - eb.y).abs() < 1e-9);
    assert!(ea.y.abs() < 1e-12 && eb.z.abs() < 1e-12);
}

#[test]
fn inclined_orbit_stays_in_its_plane() {
    // general 3D initial condition: the orbit plane is fixed by r x v
    let start = Gravity3DState::new(&[1.0, 0.0, 0.0, 0.0, 0.6, 0.8]);
    let h0 = angular_momentum(&start);
    let sol = integrate(&model(), 0.0, start, 5.0, &settings(1e-12)).unwrap();
    for s in &sol.positions {
        // position must remain perpendicular to the (constant) angular momentum
        let dot = s.x * h0[0] + s.y * h0[1] + s.z * h0[2];
        assert!(dot.abs() < 1e-9, "left the orbit plane by {dot}");
    }
}

#[test]
fn solution_times_start_at_t0_end_at_t_end_and_increase() {
    let (t0, t_end) = (0.5, 4.0);
    let sol = integrate(&model(), t0, circular(), t_end, &settings(1e-10)).unwrap();
    assert_eq!(sol.times.len(), sol.positions.len());
    assert_eq!(sol.times[0], t0);
    assert_eq!(*sol.times.last().unwrap(), t_end);
    assert!(sol.times.windows(2).all(|w| w[1] > w[0]));
}

#[test]
fn first_position_is_the_initial_state() {
    let start = comet(0.5);
    let sol = integrate(&model(), 0.0, start, 1.0, &settings(1e-10)).unwrap();
    assert_eq!(pos_distance(&sol.positions[0], &start), 0.0);
    assert_eq!(sol.positions[0].vz, start.vz);
}

#[test]
fn tighter_tolerance_means_smaller_error_and_more_steps() {
    let start = comet(0.9);
    let run = |tol: f64| {
        let sol = integrate(&model(), 0.0, start, 2.0 * PI, &settings(tol)).unwrap();
        let miss = pos_distance(sol.positions.last().unwrap(), &start);
        (miss, sol.times.len())
    };
    let (loose_err, loose_steps) = run(1e-6);
    let (tight_err, tight_steps) = run(1e-12);
    assert!(tight_err < loose_err);
    assert!(tight_steps > loose_steps);
}

#[test]
fn steps_are_smallest_near_perihelion() {
    let sol = integrate(&model(), 0.0, comet(0.9), 2.0 * PI, &settings(1e-10)).unwrap();
    let steps: Vec<f64> = sol.times.windows(2).map(|w| w[1] - w[0]).collect();
    let peri = steps[2]; // early, near r = 0.1 (skip step 0, the untuned initial guess)
    let mid = steps[steps.len() / 2]; // near aphelion
    assert!(mid > 10.0 * peri, "peri step {peri}, aphelion step {mid}");
}

#[test]
fn max_step_size_is_respected() {
    let cap = 0.05;
    let s = RungeKuttaSettings {
        max_step_size: cap,
        ..settings(1e-10)
    };
    let sol = integrate(&model(), 0.0, circular(), 2.0, &s).unwrap();
    for w in sol.times.windows(2) {
        assert!(
            w[1] - w[0] <= cap + 1e-15,
            "step {} exceeds cap",
            w[1] - w[0]
        );
    }
}

#[test]
fn explicit_initial_step_size_is_used() {
    let s = RungeKuttaSettings {
        intitial_step_size: Some(0.01),
        ..settings(1e-10)
    };
    let sol = integrate(&model(), 0.0, circular(), 1.0, &s).unwrap();
    assert!((sol.times[1] - 0.01).abs() < 1e-15);
}

#[test]
fn too_many_steps_is_reported() {
    let s = RungeKuttaSettings {
        max_steps: 5,
        ..settings(1e-12)
    };
    let res = integrate(&model(), 0.0, comet(0.9), 2.0 * PI, &s);
    assert!(matches!(res, Err(IntegrationError::TooManySteps)));
}

#[test]
fn step_size_too_small_is_reported() {
    let s = RungeKuttaSettings {
        min_step_size: 10.0, // far larger than any step this problem will take
        ..settings(1e-10)
    };
    let res = integrate(&model(), 0.0, comet(0.9), 2.0 * PI, &s);
    assert!(matches!(res, Err(IntegrationError::StepSizeTooSmall)));
}

#[test]
fn integrating_a_tiny_interval_works() {
    // the default first guess is (t_end - t0)/100, which takes a few steps to grow out of
    // the interval; ask for the whole thing in one go
    let s = RungeKuttaSettings {
        intitial_step_size: Some(1.0),
        ..settings(1e-12)
    };
    let sol = integrate(&model(), 0.0, circular(), 1e-6, &s).unwrap();
    assert_eq!(*sol.times.last().unwrap(), 1e-6);
    assert_eq!(sol.times.len(), 2);
}

#[test]
#[should_panic]
fn rejects_empty_time_window() {
    let _ = integrate(&model(), 1.0, circular(), 1.0, &settings(1e-10));
}

#[test]
#[should_panic]
fn rejects_backwards_time_window() {
    let _ = integrate(&model(), 2.0, circular(), 1.0, &settings(1e-10));
}

#[test]
#[should_panic]
fn rejects_zero_tolerances() {
    let _ = integrate(&model(), 0.0, circular(), 1.0, &settings(0.0));
}

// ---------------------------------------------------------------- two-body model

#[test]
fn two_body_derivative_is_velocity_and_inverse_square_gravity() {
    let mu = 4.0;
    let s = Gravity3DState::new(&[2.0, 0.0, 0.0, 0.1, 0.2, 0.3]);
    let d = TwoBody { mu }.derivative(0.0, &s);
    assert_eq!([d.x, d.y, d.z], [0.1, 0.2, 0.3]);
    // a = -mu / r^2 toward the origin: -4 / 4 = -1
    assert!((d.vx + 1.0).abs() < 1e-15);
    assert_eq!(d.vy, 0.0);
    assert_eq!(d.vz, 0.0);
}

#[test]
fn two_body_derivative_ignores_time() {
    let s = comet(0.5);
    let a = model().derivative(0.0, &s);
    let b = model().derivative(123.0, &s);
    assert_eq!(a.vx, b.vx);
    assert_eq!(a.vz, b.vz);
}

#[test]
fn period_follows_keplers_third_law_for_other_mu() {
    // circular orbit at radius r: v = sqrt(mu/r), period = 2*pi*sqrt(r^3/mu)
    let (mu, r): (f64, f64) = (3.986e5, 7000.0); // km, km^3/s^2: low Earth orbit
    let v = (mu / r).sqrt();
    let start = Gravity3DState::new(&[r, 0.0, 0.0, 0.0, 0.0, v]);
    let period = 2.0 * PI * (r.powi(3) / mu).sqrt();
    let sol = integrate(&TwoBody { mu }, 0.0, start, period, &settings(1e-12)).unwrap();
    let end = sol.positions.last().unwrap();
    // relative to the orbit radius
    assert!(
        pos_distance(end, &start) / r < 1e-9,
        "miss = {}",
        pos_distance(end, &start)
    );
}

#[test]
fn doubling_mu_speeds_up_the_orbit_by_sqrt_two() {
    // same circular geometry, mu = 2: angular rate = sqrt(2), so after t the
    // angle is sqrt(2) t instead of t
    let mu: f64 = 2.0;
    let v = mu.sqrt();
    let start = Gravity3DState::new(&[1.0, 0.0, 0.0, 0.0, 0.0, v]);
    let t_end = 1.3;
    let sol = integrate(&TwoBody { mu }, 0.0, start, t_end, &settings(1e-12)).unwrap();
    let end = sol.positions.last().unwrap();
    let theta = mu.sqrt() * t_end;
    assert!((end.x - theta.cos()).abs() < 1e-10);
    assert!((end.z - theta.sin()).abs() < 1e-10);
}

// ---------------------------------------------------------------- state arithmetic

#[test]
fn state_add_mul_zero_are_componentwise() {
    let a = Gravity3DState::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Gravity3DState::new(&[6.0, 5.0, 4.0, 3.0, 2.0, 1.0]);
    let s = a + b;
    assert_eq!([s.x, s.y, s.z, s.vx, s.vy, s.vz], [7.0; 6]);
    let m = a * 2.0;
    assert_eq!(
        [m.x, m.y, m.z, m.vx, m.vy, m.vz],
        [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    );
    let z = Gravity3DState::zero();
    let p = a + z;
    assert_eq!(
        [p.x, p.y, p.z, p.vx, p.vy, p.vz],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
    assert_eq!(Gravity3DState::param_count(), 6);
}

// ---------------------------------------------------------------- integrator independent of orbits

/// 1-D state so the integrator can be tested against closed-form solutions
#[derive(Copy, Clone, Debug)]
struct Scalar(f64);
impl std::ops::Add for Scalar {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        Scalar(self.0 + r.0)
    }
}
impl std::ops::Sub for Scalar {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        Scalar(self.0 - r.0)
    }
}
impl std::ops::Mul<f64> for Scalar {
    type Output = Self;
    fn mul(self, r: f64) -> Self {
        Scalar(self.0 * r)
    }
}
impl ODEState for Scalar {
    fn normalize(&mut self) {
        
    }
    fn param_count() -> usize {
        1
    }
    fn zero() -> Self {
        Scalar(0.0)
    }
    fn scaled_error_norm(err: &Self, old: &Self, new: &Self, abs_tol: f64, rel_tol: f64) -> f64 {
        Self::err_factor(err.0, old.0, new.0, abs_tol, rel_tol).sqrt()
    }
}

/// y' = y, so y(t) = y0 e^t
struct Exponential;
impl Dynamics for Exponential {
    type State = Scalar;
    fn derivative(&self, _t: f64, y: &Scalar) -> Scalar {
        *y
    }
}

/// y' = t^p, so y(t) = y0 + t^(p+1)/(p+1). Depends only on time, so it is
/// exact for an RK method only if every stage is evaluated at t + c_i h.
struct TimePower(i32);
impl Dynamics for TimePower {
    type State = Scalar;
    fn derivative(&self, t: f64, _y: &Scalar) -> Scalar {
        Scalar(t.powi(self.0))
    }
}

#[test]
fn exponential_growth_matches_closed_form() {
    let sol = integrate(&Exponential, 0.0, Scalar(1.0), 2.0, &settings(1e-13)).unwrap();
    let y = sol.positions.last().unwrap().0;
    assert!((y - 2.0f64.exp()).abs() / 2.0f64.exp() < 1e-11, "y = {y}");
}

#[test]
fn stages_are_evaluated_at_stage_times() {
    // a method of order 8 integrates y' = t^p exactly (to roundoff) for p <= 7,
    // but only if the dynamics are handed t + c_i * h at each stage
    for p in 0..=7 {
        let (t0, h) = (0.7, 0.9);
        let step = rk_step(&TimePower(p), t0, Scalar(2.0), h);
        let exact = 2.0 + ((t0 + h).powi(p + 1) - t0.powi(p + 1)) / (p as f64 + 1.0);
        assert!(
            (step.y8.0 - exact).abs() < 1e-13,
            "p = {p}: {} vs {exact}",
            step.y8.0
        );
    }
}

#[test]
fn y7_is_exact_up_to_degree_six() {
    let (t0, h) = (0.7, 0.9);
    for p in 0..=6 {
        let step = rk_step(&TimePower(p), t0, Scalar(0.0), h);
        let exact = ((t0 + h).powi(p + 1) - t0.powi(p + 1)) / (p as f64 + 1.0);
        assert!((step.y7.0 - exact).abs() < 1e-13, "p = {p}");
    }
}

#[test]
fn integrate_advances_from_the_current_state_not_the_initial_one() {
    // a long integration of y' = y: if every step restarted from y0 the result
    // would be nowhere near e^t
    let sol = integrate(&Exponential, 0.0, Scalar(1.0), 5.0, &settings(1e-10)).unwrap();
    assert!(sol.times.len() > 3);
    for (t, y) in sol.times.iter().zip(&sol.positions) {
        assert!(
            (y.0 - t.exp()).abs() / t.exp() < 1e-8,
            "t = {t}, y = {}",
            y.0
        );
    }
}
