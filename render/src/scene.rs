//! Declarative description of what to simulate and draw.
//!
//! Units just need to be consistent (e.g. km, s and km^3/s^2). A `Scene` is plain
//! data: build it in Rust or deserialize it from JSON (which is how the web entry
//! point receives it). Simulated time plays back at `time_scale` simulated seconds
//! per wall second.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scene {
    pub central_body: CentralBody,
    /// only the first satellite is propagated for now; any others are drawn where they start
    #[serde(default)]
    pub satellites: Vec<Satellite>,
    /// simulated seconds shown per wall second. Playback only: the integration is the
    /// same at any value, it just has to run further ahead to keep up.
    #[serde(default = "default_time_scale")]
    pub time_scale: f64,
}

fn default_time_scale() -> f64 {
    1.0
}

/// The body everything orbits. It is fixed at the origin.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CentralBody {
    pub name: String,
    /// gravitational parameter
    pub mu: f64,
    pub radius: f64,
    #[serde(default = "default_body_color")]
    pub color: [f32; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Satellite {
    pub name: String,
    /// inertial position relative to the central body
    pub position: [f64; 3],
    /// inertial velocity relative to the central body
    pub velocity: [f64; 3],
    /// body -> inertial rotation as a quaternion [x, y, z, w]; need not be normalized
    #[serde(default = "default_attitude")]
    pub attitude: [f64; 4],
    /// angular velocity in the body frame, rad/s
    #[serde(default)]
    pub angular_velocity: [f64; 3],
    /// principal moments of inertia about the body x, y and z axes. Only their ratios
    /// affect the motion, so any consistent mass and length units will do.
    #[serde(default = "default_inertia")]
    pub inertia: [f64; 3],
    /// size the marker is drawn at; real satellites would be sub-pixel
    #[serde(default = "default_marker_radius")]
    pub display_radius: f64,
    #[serde(default = "default_satellite_color")]
    pub color: [f32; 3],
}

fn default_body_color() -> [f32; 3] {
    [0.2, 0.4, 0.9]
}

fn default_marker_radius() -> f64 {
    250.0
}

fn default_satellite_color() -> [f32; 3] {
    [1.0, 0.8, 0.2]
}

fn default_attitude() -> [f64; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

/// three distinct moments, so a spinning body visibly tumbles rather than just spins
fn default_inertia() -> [f64; 3] {
    [10.0, 12.0, 8.0]
}

impl Satellite {
    /// Body -> world transform at the starting state.
    pub fn initial_pose(&self) -> glam::Mat4 {
        let [x, y, z, w] = self.attitude.map(|c| c as f32);
        glam::Mat4::from_rotation_translation(
            glam::Quat::from_xyzw(x, y, z, w).normalize(),
            glam::Vec3::from_array(self.position.map(|c| c as f32)),
        )
    }
}

pub const EARTH_MU: f64 = 398_600.4418;
pub const EARTH_RADIUS: f64 = 6_378.137;

impl Scene {
    pub fn from_json(json: &str) -> Result<Scene, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Spheres (center, radius) the initial view should just contain: the central body,
    /// plus the first satellite's marker at points all the way round its orbit.
    pub fn framing_spheres(&self) -> Vec<(glam::Vec3, f32)> {
        let mut spheres = vec![(glam::Vec3::ZERO, self.central_body.radius as f32)];
        let Some(sat) = self.satellites.first() else {
            return spheres;
        };
        let marker = sat.display_radius as f32;
        let mu = self.central_body.mu;
        let r_vec = glam::DVec3::from_array(sat.position);
        let v_vec = glam::DVec3::from_array(sat.velocity);
        let h_vec = r_vec.cross(v_vec);
        let p = h_vec.length_squared() / mu;
        // eccentricity vector points at periapsis
        let e_vec = ((v_vec.length_squared() - mu / r_vec.length()) * r_vec
            - r_vec.dot(v_vec) * v_vec)
            / mu;
        let e = e_vec.length();
        if e >= 1.0 || p == 0.0 {
            // unbound or radial: no closed orbit to frame, so just frame where it starts
            spheres.push((r_vec.as_vec3(), marker));
            return spheres;
        }
        // perifocal axes; a circular orbit has no periapsis, so measure from the start
        let p_hat = if e > 1e-9 {
            e_vec / e
        } else {
            r_vec.normalize()
        };
        let q_hat = h_vec.normalize().cross(p_hat);
        const SAMPLES: usize = 720;
        spheres.extend((0..SAMPLES).map(|i| {
            let nu = std::f64::consts::TAU * i as f64 / SAMPLES as f64;
            let (sin, cos) = nu.sin_cos();
            let point = p / (1.0 + e * cos) * (cos * p_hat + sin * q_hat);
            (point.as_vec3(), marker)
        }));
        spheres
    }

    /// A comet on an eccentricity-0.7 orbit (a = 1, mu = 1) starting at perihelion.
    /// One orbit takes 2π simulated seconds.
    pub fn comet() -> Scene {
        let e: f64 = 0.7;
        let r_peri = 1.0 - e;
        let v_peri = ((1.0 + e) / (1.0 - e)).sqrt();
        Scene {
            central_body: CentralBody {
                name: "Sun".into(),
                mu: 1.0,
                radius: 0.2,
                color: [0.3, 0.7, 1.0],
            },
            satellites: vec![Satellite {
                name: "comet".into(),
                position: [r_peri, 0.0, 0.0],
                velocity: [0.0, 0.0, v_peri],
                attitude: default_attitude(),
                // mostly about body z with an x wobble; one orbit takes ~6 s, so this
                // has to be quick to show more than a slow drift
                angular_velocity: [0.5, 0.0, 2.0],
                inertia: default_inertia(),
                display_radius: 0.3,
                color: [1.0, 0.0, 0.0],
            }],
            time_scale: default_time_scale(),
        }
    }

    /// Earth with a single satellite in a circular LEO at 400 km, inclined 51.6 deg.
    pub fn earth_and_one_satellite() -> Scene {
        let r = EARTH_RADIUS + 400.0;
        let v = (EARTH_MU / r).sqrt();
        let inc = 51.6_f64.to_radians();
        Scene {
            central_body: CentralBody {
                name: "Earth".into(),
                mu: EARTH_MU,
                radius: EARTH_RADIUS,
                color: default_body_color(),
            },
            satellites: vec![Satellite {
                name: "sat-1".into(),
                position: [r, 0.0, 0.0],
                velocity: [0.0, v * inc.cos(), v * inc.sin()],
                attitude: default_attitude(),
                angular_velocity: [0.01, 0.0, 0.05],
                inertia: default_inertia(),
                display_radius: default_marker_radius(),
                color: default_satellite_color(),
            }],
            // one ~92 minute orbit in about a minute and a half
            time_scale: 60.0,
        }
    }
}
