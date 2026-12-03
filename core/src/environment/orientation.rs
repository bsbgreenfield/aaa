use std::error::Error;

use anise::{
    almanac::Almanac,
    constants::frames::{EARTH_J2000, IAU_EARTH_FRAME},
    frames::Frame,
    math::{Matrix3, rotation::DCM},
    structure::planetocentric::ellipsoid::Ellipsoid,
    time::Epoch,
};

use crate::environment::EnvError;

pub trait EarthOrientation: Send + Sync {
    fn inertial_to_fixed(&self, epoch: Epoch) -> Result<DCM, EnvError>;
    fn fixed_frame(&self) -> Frame;
}
/// Orientation looked up from ANISE kernels. Which model you get depends only on the
/// frame (and that its kernel is in the almanac): IAU_EARTH_FRAME from pck11.pca,
/// or EARTH_ITRF93 once a high-precision BPC is loaded.
pub struct AniseOrientation {
    almanac: Almanac,
    fixed: Frame,
}

impl AniseOrientation {
    /// `fixed` is filled in from the almanac's planetary data, so it carries the shape.
    pub fn new(almanac: Almanac, fixed: Frame) -> Result<Self, EnvError> {
        let fixed = almanac.frame_info(fixed)?;
        Ok(Self { almanac, fixed })
    }

    /// IAU_EARTH from the embedded pck11.pca: no files, no expiry, fine for ground tracks.
    pub fn iau_earth() -> Self {
        Self::new(
            crate::environment::kernels::embedded_almanac(),
            IAU_EARTH_FRAME,
        )
        .expect("embedded pck11.pca should describe IAU_EARTH")
    }
}

impl EarthOrientation for AniseOrientation {
    fn inertial_to_fixed(&self, epoch: Epoch) -> Result<DCM, EnvError> {
        Ok(self.almanac.rotate(EARTH_J2000, self.fixed, epoch)?)
    }

    fn fixed_frame(&self) -> Frame {
        self.fixed
    }
}

/// A spherical Earth that doesn't spin: "fixed" coordinates are just inertial ones.
/// Needs no kernels, so tests and canonical-unit scenes can use it.
pub struct NonRotating {
    fixed: Frame,
}

impl NonRotating {
    pub fn sphere(radius_km: f64) -> Self {
        Self {
            fixed: EARTH_J2000.with_ellipsoid(Ellipsoid::from_sphere(radius_km)),
        }
    }
}

impl EarthOrientation for NonRotating {
    fn inertial_to_fixed(&self, _epoch: Epoch) -> Result<DCM, EnvError> {
        let id = EARTH_J2000.orientation_id;
        Ok(DCM {
            rot_mat: Matrix3::identity(),
            // explicitly zero rather than None: the frame is known not to rotate
            rot_mat_dt: Some(Matrix3::zeros()),
            from: id,
            to: id,
        })
    }

    fn fixed_frame(&self) -> Frame {
        self.fixed
    }
}
