use std::{
    error::Error,
    fmt::{Debug, Display},
    sync::Arc,
};

use anise::{
    almanac::planetary::PlanetaryDataError, astro::orbit::Orbit, constants::frames::EARTH_J2000,
    math::rotation::DCM, orientations::OrientationError, time::Epoch,
};
use nalgebra::Vector3;

use crate::environment::orientation::EarthOrientation;

pub mod kernels;
pub mod orientation;

/// Degrees of latitude and longitude, and altitude in the body's length unit.
#[derive(Clone, Copy, Debug)]
pub struct GeodeticCoordinates {
    pub lat: f64,
    pub long: f64,
    pub alt: f64,
}

impl From<(f64, f64, f64)> for GeodeticCoordinates {
    fn from(value: (f64, f64, f64)) -> Self {
        Self {
            lat: value.0,
            long: value.1,
            alt: value.2,
        }
    }
}
pub enum EnvError {
    PhysicsError(anise::errors::PhysicsError),
    PlaneraryError(PlanetaryDataError),
    OrientationError(OrientationError),
    NotJ200,
}

impl From<anise::errors::PhysicsError> for EnvError {
    fn from(value: anise::errors::PhysicsError) -> Self {
        Self::PhysicsError(value)
    }
}
impl From<PlanetaryDataError> for EnvError {
    fn from(value: PlanetaryDataError) -> Self {
        Self::PlaneraryError(value)
    }
}
impl From<OrientationError> for EnvError {
    fn from(value: OrientationError) -> Self {
        Self::OrientationError(value)
    }
}

impl Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EnvError::OrientationError(oe) => std::fmt::Display::fmt(&oe, f),
            EnvError::PlaneraryError(ple) => std::fmt::Display::fmt(&ple, f),
            EnvError::PhysicsError(pe) => std::fmt::Display::fmt(&pe, f),
            EnvError::NotJ200 => f.write_str("Inertial frame is not set to J200"),
        }
    }
}

impl Debug for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OrientationError(oe) => f.debug_tuple("orientation error").field(oe).finish(),
            Self::PlaneraryError(ple) => f.debug_tuple("planetary error").field(ple).finish(),
            Self::PhysicsError(arg0) => f.debug_tuple("PhysicsError").field(arg0).finish(),
            Self::NotJ200 => write!(f, "NotJ200"),
        }
    }
}
impl Error for EnvError {}

pub struct Earth {
    pub mu_km3_s2: f64,
    pub orientation: Arc<dyn EarthOrientation>,
}

impl Earth {
    pub fn new(mu_km3_s2: f64, orientation: Arc<dyn EarthOrientation>) -> Self {
        Self {
            mu_km3_s2,
            orientation,
        }
    }

    /// Rotation from EARTH_J2000 into the Earth-fixed frame at `epoch`. Depends on time
    /// alone, so it can be queried at any rate independent of the propagator.
    pub fn rotation(&self, epoch: Epoch) -> Result<DCM, EnvError> {
        self.orientation.inertial_to_fixed(epoch)
    }

    /// The point below `r_inertial` at `epoch`. `r_inertial` must be Earth-centered
    /// EARTH_J2000; only position matters, so no full state is needed.
    pub fn geodetic(
        &self,
        epoch: Epoch,
        r_inertial: Vector3<f64>,
    ) -> Result<GeodeticCoordinates, EnvError> {
        let r = self.rotation(epoch)? * r_inertial;
        let fixed = Orbit::from_position(r.x, r.y, r.z, epoch, self.orientation.fixed_frame());
        Ok(fixed.latlongalt()?.into())
    }

    /// `geodetic` for a full state, checking that it is in EARTH_J2000.
    pub fn geodetic_of(&self, inertial: &Orbit) -> Result<GeodeticCoordinates, EnvError> {
        // origin alone isn't enough: an Earth-centered state in IAU_EARTH would pass and be
        // rotated a second time
        if !(inertial.frame.ephem_origin_match(EARTH_J2000)
            && inertial.frame.orient_origin_match(EARTH_J2000))
        {
            return Err(EnvError::NotJ200);
        }
        self.geodetic(inertial.epoch, inertial.radius_km)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use anise::{
        constants::frames::{EARTH_J2000, IAU_EARTH_FRAME},
        prelude::Orbit,
        time::{Epoch, Unit},
    };

    use super::{
        Earth, EnvError,
        kernels::embedded_almanac,
        orientation::{AniseOrientation, NonRotating},
    };

    const MU: f64 = 398_600.441_8;
    const R_KM: f64 = 6378.137 + 400.0;

    fn epoch() -> Epoch {
        Epoch::from_gregorian_utc_hms(2026, 12, 3, 12, 0, 0)
    }

    fn iau_earth() -> Earth {
        Earth::new(MU, Arc::new(AniseOrientation::iau_earth()))
    }
    fn on_x_axis(epoch: Epoch) -> Orbit {
        Orbit::from_position(R_KM, 0.0, 0.0, epoch, EARTH_J2000)
    }

    #[test]
    fn geodetic_matches_anise_transform_to() {
        // independent path: let ANISE do the whole frame change itself
        let expected = embedded_almanac()
            .transform_to(on_x_axis(epoch()), IAU_EARTH_FRAME, None)
            .unwrap()
            .latlongalt()
            .unwrap();
        let geo = iau_earth().geodetic_of(&on_x_axis(epoch())).unwrap();
        assert!((geo.lat - expected.0).abs() < 1e-9);
        assert!((geo.long - expected.1).abs() < 1e-9);
        assert!((geo.alt - expected.2).abs() < 1e-9);
    }

    #[test]
    fn ground_track_moves_west_under_a_fixed_inertial_point() {
        let earth = iau_earth();
        let a = earth.geodetic_of(&on_x_axis(epoch())).unwrap();
        let b = earth
            .geodetic_of(&on_x_axis(epoch() + Unit::Minute * 10))
            .unwrap();
        // 10 minutes of Earth rotation is ~2.5 deg
        let drift = (b.long - a.long + 540.0) % 360.0 - 180.0;
        assert!((drift + 2.5068).abs() < 1e-3, "drift {drift}");
    }

    #[test]
    fn non_rotating_earth_is_a_sphere_fixed_to_inertial_axes() {
        let earth = Earth::new(MU, Arc::new(NonRotating::sphere(6378.137)));
        for t in [epoch(), epoch() + Unit::Hour * 6] {
            let geo = earth.geodetic_of(&on_x_axis(t)).unwrap();
            assert!(geo.lat.abs() < 1e-12);
            assert!(geo.long.abs() < 1e-12);
            assert!((geo.alt - 400.0).abs() < 1e-9);
        }
        let over_pole = Orbit::from_position(0.0, 0.0, R_KM, epoch(), EARTH_J2000);
        let geo = earth.geodetic_of(&over_pole).unwrap();
        assert!((geo.lat - 90.0).abs() < 1e-9);
        assert!((geo.alt - 400.0).abs() < 1e-9);
    }

    #[test]
    fn geodetic_rejects_states_not_in_earth_j2000() {
        let fixed = Orbit::from_position(R_KM, 0.0, 0.0, epoch(), IAU_EARTH_FRAME);
        assert!(matches!(
            iau_earth().geodetic_of(&fixed),
            Err(EnvError::NotJ200),
        ));
    }
}
