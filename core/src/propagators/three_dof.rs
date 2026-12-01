use crate::{
    dynamics::{Dynamics, two_body::TwoBody},
    propagators::{Observe, Propagator, Timestamped},
};

pub type TwoBody3DOFPropagator = Propagator<TwoBody, ThreeDOFOutput>;

#[derive(Debug)]
pub struct ThreeDOFOutput {
    time: f64,
    position: [f32; 3],
}

impl ThreeDOFOutput {
    pub fn position(&self) -> [f32; 3] {
        self.position
    }
}

impl Timestamped for ThreeDOFOutput {
    fn time(&self) -> f64 {
        self.time
    }
}

impl Observe<TwoBody> for ThreeDOFOutput {
    fn observe(t: f64, s: &<TwoBody as Dynamics>::State, _: &TwoBody) -> Self {
        ThreeDOFOutput {
            time: t,
            position: [s.x as f32, s.y as f32, s.z as f32],
        }
    }
}
