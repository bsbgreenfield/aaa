use std::{marker::PhantomData, time::Duration};

use anise::time::{Epoch, Unit};

use crate::{
    dynamics::Dynamics,
    integrator::{IntegrationError, RungeKuttaSettings, rk78::integrate},
    state_models::ODEState,
};

pub mod six_dof_propagator;
pub mod three_dof;

pub trait Timestamped {
    fn time(&self) -> f64;
}

/// How a scenario turns integrator state into the samples it hands out.
pub trait Observe<D: Dynamics>: Timestamped {
    /// `t` is seconds since the propagator's start epoch; `epoch` is the same instant
    /// as an absolute time
    fn observe(epoch: Epoch, t: f64, state: &D::State, dynamics: &D) -> Self;
}

/// Something that can be stepped forward in chunks of simulated time.
pub trait Propagate {
    /// the discrete unit of sim output that is provided by this propagator
    type Output: Timestamped;

    /// advance by `duration` (clamped to the end time), returning the steps in (t0, t1];
    /// the starting state is never included, so consecutive calls don't repeat points
    fn simulate(&mut self, duration: Duration) -> Result<Vec<Self::Output>, IntegrationError>;
}

/// Integrates `D` and reports each accepted step as an `O`.
pub struct Propagator<D: Dynamics, O> {
    settings: RungeKuttaSettings,
    dynamics_model: D,
    /// absolute time of t = 0; the integrator itself only sees seconds since this
    start_epoch: Epoch,
    curr_state: D::State,
    curr_time: f64,
    end_time: f64,
    _output: PhantomData<fn() -> O>,
}

impl<D: Dynamics, O: Observe<D>> Propagator<D, O> {
    pub fn new(
        settings: RungeKuttaSettings,
        dynamics: D,
        start_epoch: Epoch,
        period: Option<f64>,
        mut start: D::State,
    ) -> Self {
        // the integrator only normalizes the steps it takes, not the state it's handed
        start.normalize();
        Self {
            settings,
            dynamics_model: dynamics,
            start_epoch,
            curr_state: start,
            curr_time: 0.0,
            end_time: period.unwrap_or(f64::MAX), // probably should force a limit, or have a
            // smarter way to define the time span
            _output: PhantomData,
        }
    }

    /// The sample for the state the propagator is currently sitting at, which `simulate`
    /// won't return; use it to seed consumers before the first call.
    pub fn current_output(&self) -> O {
        self.observe(self.curr_time, &self.curr_state)
    }

    /// The model being integrated, e.g. to reach the Earth it shares with other satellites.
    pub fn dynamics(&self) -> &D {
        &self.dynamics_model
    }

    pub fn start_epoch(&self) -> Epoch {
        self.start_epoch
    }

    /// The absolute time `t` seconds after the start epoch.
    pub fn epoch_at(&self, t: f64) -> Epoch {
        self.start_epoch + Unit::Second * t
    }

    fn observe(&self, t: f64, state: &D::State) -> O {
        O::observe(self.epoch_at(t), t, state, &self.dynamics_model)
    }
}

impl<D: Dynamics, O: Observe<D>> Propagate for Propagator<D, O> {
    type Output = O;

    fn simulate(&mut self, duration: Duration) -> Result<Vec<O>, IntegrationError> {
        let t0 = self.curr_time;
        // already at the end of the configured window; integrate asserts t_end > t0
        if t0 >= self.end_time {
            return Ok(Vec::new());
        }
        // don't step past the configured end of the simulation
        let t1 = (t0 + duration.as_secs_f64()).min(self.end_time);
        let res = integrate(
            &self.dynamics_model,
            t0,
            self.curr_state,
            t1,
            &self.settings,
        )?;

        self.curr_state = *res
            .positions
            .last()
            .expect("should have at least one position");
        self.curr_time = *res.times.last().unwrap();

        // the first point is the state we started from, which the previous call already returned
        Ok(res
            .into_iter()
            .skip(1)
            .map(|(t, s)| self.observe(t, &s))
            .collect())
    }
}
