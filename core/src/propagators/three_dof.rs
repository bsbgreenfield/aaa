use anise::time::Epoch;

use crate::{
    dynamics::{Dynamics, two_body::TwoBody},
    propagators::{Observe, Propagator, Timestamped},
};

pub type TwoBody3DOFPropagator = Propagator<TwoBody, ThreeDOFOutput>;

#[derive(Clone, Copy, Debug)]
pub struct ThreeDOFOutput {
    time: f64,
    position: [f64; 3],
}

impl ThreeDOFOutput {
    pub fn position(&self) -> [f64; 3] {
        self.position
    }
}

impl Timestamped for ThreeDOFOutput {
    fn time(&self) -> f64 {
        self.time
    }
}

impl Observe<TwoBody> for ThreeDOFOutput {
    fn observe(_: Epoch, t: f64, s: &<TwoBody as Dynamics>::State, _: &TwoBody) -> Self {
        ThreeDOFOutput {
            time: t,
            position: [s.x, s.y, s.z],
        }
    }
}
