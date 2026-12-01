use crate::state_models::ODEState;

pub mod rk78;
pub(crate) mod tableau;
#[cfg(test)]
mod tests;
pub struct RungeKuttaSettings {
    /// smallest error beyond which any tighter tolerances are meaningless
    pub absolute_tolerance: f64,

    /// the largest acceptable error
    pub relattive_tolerance: f64,

    /// first step to try
    pub intitial_step_size: Option<f64>,

    pub max_step_size: f64,

    pub min_step_size: f64,

    /// number of steps after which we should kill the program
    /// if it hasnt found an acceptable step result
    pub max_steps: usize,

    /// a value which should be just below 0, such that we are making slightly coservative
    /// step predictions to improve efficiency
    pub safety: f64,

    /// minimum acceptable amount to shrink a step size
    pub min_factor: f64,

    /// maximum acceptable amount to grow a step size
    pub max_factor: f64,
}
impl Default for RungeKuttaSettings {
    fn default() -> Self {
        RungeKuttaSettings {
            absolute_tolerance: 1e-12,
            relattive_tolerance: 1e-12,
            intitial_step_size: None,
            max_step_size: f64::INFINITY,
            min_step_size: 0.0,
            max_steps: 1_000_000,
            safety: 0.9,
            min_factor: 0.2,
            max_factor: 5.0,
        }
    }
}

pub const STAGES: usize = 13;

pub struct RKStep<State: ODEState> {
    pub y7: State,
    pub y8: State,
}

#[derive(Debug)]
pub enum IntegrationError {
    StepSizeTooSmall,
    TooManySteps,
}

impl<State: ODEState> RKStep<State> {
    pub fn error_estimate(&self) -> State {
        self.y8 - self.y7
    }
}

#[derive(Debug)]
pub struct Solution<State: ODEState> {
    pub times: Vec<f64>,
    pub positions: Vec<State>,
    pub meta: SolutionMetadata,
}

impl<State: ODEState> Solution<State> {
    pub fn iter(&self) -> impl Iterator<Item = (f64, State)> + '_ {
        self.times
            .iter()
            .copied()
            .zip(self.positions.iter().copied())
    }
}

impl<State: ODEState> IntoIterator for Solution<State> {
    type Item = (f64, State);
    type IntoIter = std::iter::Zip<std::vec::IntoIter<f64>, std::vec::IntoIter<State>>;

    fn into_iter(self) -> Self::IntoIter {
        self.times.into_iter().zip(self.positions)
    }
}

#[derive(Default, Debug)]
pub struct SolutionMetadata {
    accepted_step_count: usize,
    rejected_step_count: usize,
    function_eval_count: usize,
}
