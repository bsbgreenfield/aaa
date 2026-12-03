use anise::almanac::Almanac;
use bytes::BytesMut;

pub static PCK11: &[u8] = include_bytes!("../../data/pck11.pca");

pub fn embedded_almanac() -> Almanac {
    Almanac::default()
        .load_from_bytes(BytesMut::from(PCK11))
        .expect("embedded PCK11 parse failure")
}

mod tests {
    use anise::{
        constants::frames::{EARTH_J2000, IAU_EARTH_FRAME},
        prelude::Orbit,
        time::{Epoch, Unit},
    };
    use nalgebra::{Matrix3, Vector3};

    use crate::environment::GeodeticCoordinates;

    use super::embedded_almanac;

    /// 400 km above the equatorial radius, on the inertial x axis
    const R_KM: f64 = 6378.137 + 400.0;
    fn epoch() -> Epoch {
        Epoch::from_gregorian_utc_hms(2026, 12, 3, 12, 0, 0)
    }

    fn geodetic(r_inertial: Vector3<f64>, epoch: Epoch) -> GeodeticCoordinates {
        let almanac = embedded_almanac();
        let dcm = almanac.rotate(EARTH_J2000, IAU_EARTH_FRAME, epoch).unwrap();
        let fixed = almanac.frame_info(IAU_EARTH_FRAME).unwrap();
        let r = dcm * r_inertial;
        Orbit::from_position(r.x, r.y, r.z, epoch, fixed)
            .latlongalt()
            .unwrap()
            .into()
    }

    #[test]
    fn embedded_kernel_has_earth_shape() {
        let fixed = embedded_almanac().frame_info(IAU_EARTH_FRAME).unwrap();
        let shape = fixed.shape.expect("IAU_EARTH should carry an ellipsoid");
        assert!((shape.semi_major_equatorial_radius_km - 6378.137).abs() < 1e-2);
        assert!((shape.polar_radius_km - 6356.752).abs() < 1e-2);
    }

    #[test]
    fn rotation_is_orthonormal() {
        let dcm = embedded_almanac()
            .rotate(EARTH_J2000, IAU_EARTH_FRAME, epoch())
            .unwrap();
        let err = (dcm.rot_mat * dcm.rot_mat.transpose() - Matrix3::identity()).norm();
        assert!(err < 1e-12, "R R^T - I = {err}");
    }

    #[test]
    fn inertial_point_drifts_west_at_the_sidereal_rate() {
        let r = Vector3::new(R_KM, 0.0, 0.0);
        let geo0 = geodetic(r, epoch());
        let geo1 = geodetic(r, epoch() + Unit::Hour * 1);
        // Earth turns east 360 deg per sidereal day (23.9344696 h)
        let expected = -360.0 / 23.934_469_6;
        let drift = (geo1.long - geo0.long + 540.0) % 360.0 - 180.0;
        assert!((drift - expected).abs() < 1e-3, "drift {drift} deg/h");
    }

    #[test]
    fn altitude_over_the_equator_is_radius_minus_earth_radius() {
        let geo = geodetic(Vector3::new(R_KM, 0.0, 0.0), epoch());
        // J2000's equator is not today's (precession), so the point is slightly off it
        assert!(geo.lat.abs() < 0.5, "lat {}", geo.lat);
        assert!((geo.alt - 400.0).abs() < 1e-2, "alt {}", geo.alt);
    }

    #[test]
    fn pole_is_at_ninety_degrees_latitude() {
        let geo = geodetic(Vector3::new(0.0, 0.0, 7000.0), epoch());
        assert!((geo.lat - 90.0).abs() < 0.5, "lat {}", geo.lat);
        assert!(
            (geo.alt - (7000.0 - 6356.752)).abs() < 1.0,
            "alt {}",
            geo.alt
        );
    }

    #[test]
    fn transform_to_needs_no_ephemeris_for_earth_centered_frames() {
        // both frames are centered on Earth, so the translation part is zero and
        // ANISE does not look for an SPK; this is why de440s.bsp isn't embedded
        let almanac = embedded_almanac();
        let state = Orbit::from_position(R_KM, 0.0, 0.0, epoch(), EARTH_J2000);
        let fixed = almanac.transform_to(state, IAU_EARTH_FRAME, None).unwrap();
        let by_hand = geodetic(Vector3::new(R_KM, 0.0, 0.0), epoch());
        let (lat, lon, alt) = fixed.latlongalt().unwrap();
        assert!((lat - by_hand.lat).abs() < 1e-9);
        assert!((lon - by_hand.long).abs() < 1e-9);
        assert!((alt - by_hand.alt).abs() < 1e-9);
    }
}
