use crate::state_models::ODEState;

pub mod six_dof;
pub mod two_body;
pub trait Dynamics {
    type State: ODEState;
    fn derivative(&self, t: f64, s: &Self::State) -> Self::State;
}
