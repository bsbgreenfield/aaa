//! Runs a propagator's integration steps off the render path.
//!
//! On native targets the propagator lives on its own thread, so a step can run
//! while the previous step's frames are still being drawn. wasm has no threads,
//! so there the step runs inline when requested and is handed back on the next poll.

use std::time::Duration;

use sim_core::{integrator::IntegrationError, propagators::Propagate};

pub type StepResult<O> = Result<Vec<O>, IntegrationError>;

#[cfg(not(target_arch = "wasm32"))]
pub struct Worker<P: Propagate> {
    requests: std::sync::mpsc::Sender<Duration>,
    results: std::sync::mpsc::Receiver<StepResult<P::Output>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl<P> Worker<P>
where
    P: Propagate + Send + 'static,
    P::Output: Send,
{
    pub fn spawn(mut propagator: P) -> Self {
        let (request_tx, request_rx) = std::sync::mpsc::channel::<Duration>();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        // exits once the adaptor drops its end of either channel
        std::thread::spawn(move || {
            for duration in request_rx {
                if result_tx.send(propagator.simulate(duration)).is_err() {
                    break;
                }
            }
        });
        Worker {
            requests: request_tx,
            results: result_rx,
        }
    }

    pub fn request(&mut self, duration: Duration) {
        // a send only fails if the thread died, which the next poll reports
        let _ = self.requests.send(duration);
    }

    /// Non-blocking: the result of the oldest outstanding request, if it is done.
    pub fn poll(&mut self) -> Option<StepResult<P::Output>> {
        match self.results.try_recv() {
            Ok(result) => Some(result),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            // the only way the thread exits while we hold the sender is a panic in the
            // propagator; surface it here as it would have been if run inline
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                panic!("propagator worker thread panicked")
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub struct Worker<P: Propagate> {
    propagator: P,
    /// results of requests run but not yet polled, oldest first
    ready: std::collections::VecDeque<StepResult<P::Output>>,
}

#[cfg(target_arch = "wasm32")]
impl<P> Worker<P>
where
    P: Propagate + Send + 'static,
    P::Output: Send,
{
    pub fn spawn(propagator: P) -> Self {
        Worker {
            propagator,
            ready: Default::default(),
        }
    }

    pub fn request(&mut self, duration: Duration) {
        self.ready.push_back(self.propagator.simulate(duration));
    }

    pub fn poll(&mut self) -> Option<StepResult<P::Output>> {
        self.ready.pop_front()
    }
}
