use anise::time::Epoch;

use crate::{
    dynamics::{Dynamics, six_dof::SixDof3DTwoBody},
    propagators::{Observe, Propagator, Timestamped},
};

pub type SixDofPropagator = Propagator<SixDof3DTwoBody, SixDofOutput>;

/// One integrator step, kept small: Earth orientation and geodetic coordinates are
/// derived from `time` and `position` on demand (see `Earth::rotation` and
/// `Earth::geodetic`), not stored here.
#[derive(Clone, Copy, Debug)]
pub struct SixDofOutput {
    /// seconds since the propagator's start epoch
    pub time: f64,
    /// inertial (EARTH_J2000) position, full precision so geodetic queries stay accurate
    pub position: [f64; 3],
    /// body-to-inertial attitude as [x, y, z, w]; f32 since it's only drawn
    pub rotation: [f32; 4],
}

impl Timestamped for SixDofOutput {
    fn time(&self) -> f64 {
        self.time
    }
}

impl Observe<SixDof3DTwoBody> for SixDofOutput {
    fn observe(
        _: Epoch,
        t: f64,
        s: &<SixDof3DTwoBody as Dynamics>::State,
        _: &SixDof3DTwoBody,
    ) -> Self {
        // the integrator renormalizes every accepted step, so this is already unit length
        let q = s.quaternion;
        SixDofOutput {
            time: t,
            position: s.position.into(),
            rotation: [q.i as f32, q.j as f32, q.k as f32, q.w as f32],
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{f64::consts::PI, sync::Arc, time::Duration};

    use anise::time::{Epoch, Unit};
    use nalgebra::{Matrix3, Quaternion, Vector3};

    use super::{SixDofOutput, SixDofPropagator};
    use crate::{
        dynamics::six_dof::SixDof3DTwoBody,
        environment::{
            Earth, GeodeticCoordinates,
            orientation::{AniseOrientation, EarthOrientation, NonRotating},
        },
        integrator::RungeKuttaSettings,
        propagators::Propagate,
        state_models::six_dof_3d::SixDofGravState,
    };

    const MU: f64 = 398_600.441_8;
    const R_KM: f64 = 6378.137 + 400.0;

    fn start_epoch() -> Epoch {
        Epoch::from_gregorian_utc_hms(2026, 12, 3, 12, 0, 0)
    }

    fn period() -> f64 {
        2.0 * PI * (R_KM.powi(3) / MU).sqrt()
    }

    /// circular equatorial (in J2000) orbit, starting on the inertial x axis
    fn propagator(orientation: Arc<dyn EarthOrientation>) -> SixDofPropagator {
        let inertia = Matrix3::from_diagonal(&Vector3::new(10.0, 12.0, 8.0));
        let dynamics = SixDof3DTwoBody {
            satellite_area: 1.0,
            satellite_mass: 100.0,
            main_body: Arc::new(Earth::new(MU, orientation)),
            inertia_tensor: inertia,
            inertia_inv: inertia.try_inverse().unwrap(),
        };
        let start = SixDofGravState {
            position: Vector3::new(R_KM, 0.0, 0.0),
            velocity: Vector3::new(0.0, (MU / R_KM).sqrt(), 0.0),
            quaternion: Quaternion::identity(),
            omega_0: Vector3::zeros(),
        };
        let settings = RungeKuttaSettings {
            max_step_size: 30.0,
            ..Default::default()
        };
        SixDofPropagator::new(settings, dynamics, start_epoch(), Some(period()), start)
    }

    /// difference b - a, wrapped into [-180, 180)
    fn lon_delta(a: f64, b: f64) -> f64 {
        (b - a + 540.0) % 360.0 - 180.0
    }

    fn geodetic(p: &SixDofPropagator, earth: &Earth, out: &SixDofOutput) -> GeodeticCoordinates {
        earth
            .geodetic(p.epoch_at(out.time), Vector3::from(out.position))
            .unwrap()
    }

    #[test]
    fn output_times_map_to_start_epoch_plus_elapsed_time() {
        let mut p = propagator(Arc::new(NonRotating::sphere(6378.137)));
        assert_eq!(p.epoch_at(p.current_output().time), start_epoch());
        for out in p.simulate(Duration::from_secs(120)).unwrap() {
            let elapsed = (p.epoch_at(out.time) - start_epoch()).to_seconds();
            assert!((elapsed - out.time).abs() < 1e-6, "{elapsed} vs {}", out.time);
        }
    }

    #[test]
    fn geodetic_over_a_non_rotating_earth_follows_the_orbit() {
        let mut p = propagator(Arc::new(NonRotating::sphere(6378.137)));
        let earth = p.dynamics().main_body.clone();
        let quarter = Duration::from_secs_f64(period() / 4.0);
        let out = p.simulate(quarter).unwrap().pop().unwrap();
        let geo = geodetic(&p, &earth, &out);
        // a quarter of a prograde equatorial orbit: from 0 to 90 deg east, still at 400 km
        assert!(geo.lat.abs() < 1e-6, "lat {}", geo.lat);
        assert!((geo.long - 90.0).abs() < 1e-6, "long {}", geo.long);
        assert!((geo.alt - 400.0).abs() < 1e-6, "alt {}", geo.alt);
    }

    #[test]
    fn earth_turns_under_the_orbit_between_passes() {
        let mut p = propagator(Arc::new(AniseOrientation::iau_earth()));
        let earth = p.dynamics().main_body.clone();
        let first = geodetic(&p, &earth, &p.current_output());
        let mut last = None;
        while let Some(out) = p.simulate(Duration::from_secs(600)).unwrap().pop() {
            last = Some(out);
        }
        let last = last.unwrap();
        // one orbit later the satellite is back over the same inertial point, but the
        // Earth has turned east by period / sidereal day of a revolution
        let expected = -360.0 * period() / (Unit::Day * 0.997_269_566).to_seconds();
        let shift = lon_delta(first.long, geodetic(&p, &earth, &last).long);
        assert!((shift - expected).abs() < 1e-3, "shift {shift}, expected {expected}");
    }
}
