//! Owns a propagator and turns its unevenly spaced output into frames spaced
//! `time_scale / frame_rate` simulated seconds apart.

use std::{collections::VecDeque, time::Duration};

use glam::{Mat4, Quat, Vec3};
use sim_core::{
    integrator::IntegrationError,
    propagators::{
        Propagate, Timestamped, six_dof_propagator::SixDofOutput, three_dof::ThreeDOFOutput,
    },
};

use super::worker::{StepResult, Worker};

pub trait RenderSample: Timestamped {
    /// Transform at `t`, where `self.time() <= t <= next.time()`.
    fn interpolate(&self, next: &Self, t: f64) -> Mat4;
}

/// Fraction of the way from `a` to `b` that `t` lies.
fn alpha(a: &impl Timestamped, b: &impl Timestamped, t: f64) -> f32 {
    let span = b.time() - a.time();
    // a zero-length step has nothing to interpolate across
    if span > 0.0 {
        ((t - a.time()) / span) as f32
    } else {
        1.0
    }
}

impl RenderSample for ThreeDOFOutput {
    fn interpolate(&self, next: &Self, t: f64) -> Mat4 {
        let a = Vec3::from_array(self.position());
        let b = Vec3::from_array(next.position());
        Mat4::from_translation(a.lerp(b, alpha(self, next, t)))
    }
}

impl RenderSample for SixDofOutput {
    fn interpolate(&self, next: &Self, t: f64) -> Mat4 {
        let alpha = alpha(self, next, t);
        let position = Vec3::from_array(self.position).lerp(Vec3::from_array(next.position), alpha);
        // both ends are unit quaternions (the integrator renormalizes every step), and
        // slerp takes the short way round even if the sign flipped between steps
        let rotation =
            Quat::from_array(self.rotation).slerp(Quat::from_array(next.rotation), alpha);
        Mat4::from_rotation_translation(rotation, position)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// simulated time this frame shows
    pub time: f64,
    pub transform: Mat4,
}

pub struct PropagatorAdaptor<P: Propagate> {
    worker: Worker<P>,
    /// simulated seconds requested from the propagator per integration step
    chunk: Duration,
    start_time: f64,
    /// simulated seconds per wall second; only sets frame spacing and how many chunks
    /// are requested, never anything about the integration itself
    time_scale: f64,
    /// simulated seconds between frames, `time_scale / frame_rate`
    frame_interval: f64,
    /// index of the next frame to generate; frame k is at `start_time + k * frame_interval`
    next_frame_index: u64,
    /// newest raw sample, kept so frames can be interpolated across step boundaries
    last_sample: P::Output,
    frames: VecDeque<Frame>,
    /// frames one chunk yields; below 1 when a frame spans more than a chunk
    frames_per_chunk: f64,
    /// request more chunks once this few frames are left, so steps run while earlier
    /// frames are drawn
    low_water: usize,
    /// requests sent to the worker and not yet collected
    in_flight: usize,
    finished: bool,
    error: Option<IntegrationError>,
}

impl<P> PropagatorAdaptor<P>
where
    P: Propagate + Send + 'static,
    P::Output: RenderSample + Send,
{
    /// `initial` is the propagator's starting point, which `simulate` never returns.
    /// `frame_rate` is frames per wall second and `time_scale` simulated seconds per
    /// wall second. The first integration steps are requested immediately.
    pub fn new(
        propagator: P,
        initial: P::Output,
        frame_rate: f64,
        time_scale: f64,
        chunk: Duration,
    ) -> Self {
        assert!(frame_rate > 0.0, "frame rate must be positive");
        assert!(time_scale > 0.0, "time scale must be positive");
        assert!(!chunk.is_zero(), "integration chunk must be non-zero");
        let frame_interval = time_scale / frame_rate;
        let frames_per_chunk = chunk.as_secs_f64() / frame_interval;
        let low_water = (frames_per_chunk.ceil() as usize).max(1);
        let mut adaptor = PropagatorAdaptor {
            worker: Worker::spawn(propagator),
            chunk,
            start_time: initial.time(),
            time_scale,
            frame_interval,
            next_frame_index: 0,
            last_sample: initial,
            frames: VecDeque::with_capacity(2 * low_water),
            frames_per_chunk,
            low_water,
            in_flight: 0,
            finished: false,
            error: None,
        };
        adaptor.request_if_low();
        adaptor
    }

    /// Frames per wall second.
    pub fn frame_rate(&self) -> f64 {
        self.time_scale / self.frame_interval
    }

    /// Simulated seconds per wall second.
    pub fn time_scale(&self) -> f64 {
        self.time_scale
    }

    /// Pop the next frame. `None` means either the propagator has not caught up yet
    /// (keep showing the previous frame) or the run is over; see `is_finished`.
    pub fn next_frame(&mut self) -> Option<Frame> {
        self.collect();
        let frame = self.frames.pop_front();
        self.request_if_low();
        frame
    }

    /// Frames generated but not yet taken.
    pub fn buffered(&self) -> usize {
        self.frames.len()
    }

    /// True once the propagator has nothing more to give and every frame has been taken.
    pub fn is_finished(&self) -> bool {
        self.finished && self.frames.is_empty()
    }

    /// The error that stopped propagation, if any.
    pub fn error(&self) -> Option<&IntegrationError> {
        self.error.as_ref()
    }

    /// Take every result the worker has finished, in request order.
    fn collect(&mut self) {
        while self.in_flight > 0 {
            let Some(result) = self.worker.poll() else {
                return;
            };
            self.in_flight -= 1;
            // requests queued behind the one that stopped the run have nothing to add
            if !self.finished {
                self.handle(result);
            }
        }
    }

    fn handle(&mut self, result: StepResult<P::Output>) {
        match result {
            // the propagator reached its end time
            Ok(samples) if samples.is_empty() => self.finished = true,
            Ok(samples) => self.resample(samples),
            Err(e) => {
                log::error!("propagation stopped: {e:?}");
                self.error = Some(e);
                self.finished = true;
            }
        }
    }

    /// Once the buffer is down to the low-water mark, queue chunks until a low-water
    /// mark's worth of frames is on its way. When a frame spans many chunks (a high
    /// time scale) that is many requests per frame; if the propagator can't keep up,
    /// frames simply stall until it does.
    fn request_if_low(&mut self) {
        while !self.finished
            && self.frames.len() <= self.low_water
            && (self.in_flight as f64 * self.frames_per_chunk) < self.low_water as f64
        {
            self.worker.request(self.chunk);
            self.in_flight += 1;
        }
    }

    /// Emit every frame that falls between the last sample seen and the newest one.
    fn resample(&mut self, samples: Vec<P::Output>) {
        for sample in samples {
            loop {
                // computed from the index rather than accumulated, so spacing never drifts
                let t = self.start_time + self.next_frame_index as f64 * self.frame_interval;
                if t > sample.time() {
                    break;
                }
                self.frames.push_back(Frame {
                    time: t,
                    transform: self.last_sample.interpolate(&sample, t),
                });
                self.next_frame_index += 1;
            }
            self.last_sample = sample;
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use sim_core::{
        dynamics::two_body::TwoBody, integrator::RungeKuttaSettings,
        state_models::three_DOF_grav_3d::Gravity3DState,
    };
    use web_time::Instant;

    use super::*;

    /// Moves along x at unit speed using deliberately uneven steps, so every frame
    /// has to be interpolated and the exact answer is x == t.
    struct LinearPropagator {
        time: f64,
        end_time: f64,
        step: usize,
    }

    struct LinearOutput {
        time: f64,
        x: f64,
    }

    impl Timestamped for LinearOutput {
        fn time(&self) -> f64 {
            self.time
        }
    }

    impl RenderSample for LinearOutput {
        fn interpolate(&self, next: &Self, t: f64) -> Mat4 {
            let alpha = (t - self.time) / (next.time - self.time);
            let x = self.x + (next.x - self.x) * alpha;
            Mat4::from_translation(Vec3::new(x as f32, 0.0, 0.0))
        }
    }

    impl LinearPropagator {
        fn new(end_time: f64) -> Self {
            LinearPropagator {
                time: 0.0,
                end_time,
                step: 0,
            }
        }
    }

    impl Propagate for LinearPropagator {
        type Output = LinearOutput;

        fn simulate(&mut self, duration: Duration) -> Result<Vec<LinearOutput>, IntegrationError> {
            let t1 = (self.time + duration.as_secs_f64()).min(self.end_time);
            let mut out = Vec::new();
            while self.time < t1 {
                let h = [0.37, 0.05, 0.61, 0.13][self.step % 4];
                self.step += 1;
                self.time = (self.time + h).min(t1);
                out.push(LinearOutput {
                    time: self.time,
                    x: self.time,
                });
            }
            Ok(out)
        }
    }

    /// Drain the adaptor, spinning while the worker thread catches up.
    fn drain<P>(adaptor: &mut PropagatorAdaptor<P>) -> Vec<Frame>
    where
        P: Propagate + Send + 'static,
        P::Output: RenderSample + Send,
    {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut frames = Vec::new();
        while !adaptor.is_finished() {
            assert!(Instant::now() < deadline, "adaptor never finished");
            match adaptor.next_frame() {
                Some(frame) => frames.push(frame),
                None => std::thread::yield_now(),
            }
        }
        frames
    }

    #[test]
    fn frames_are_evenly_spaced_and_interpolated_across_chunks() {
        let propagator = LinearPropagator::new(3.0);
        let initial = LinearOutput { time: 0.0, x: 0.0 };
        let mut adaptor = PropagatorAdaptor::new(propagator, initial, 10.0, 1.0, Duration::from_secs(1));

        let frames = drain(&mut adaptor);

        assert!(adaptor.error().is_none());
        // 0.0, 0.1, ..., 3.0 inclusive
        assert_eq!(frames.len(), 31);
        for (k, frame) in frames.iter().enumerate() {
            let expected = k as f64 * 0.1;
            assert!(
                (frame.time - expected).abs() < 1e-12,
                "frame {k} at {}",
                frame.time
            );
            let x = frame.transform.w_axis.x as f64;
            assert!((x - expected).abs() < 1e-5, "frame {k}: x = {x}");
        }
    }

    #[test]
    fn time_scale_spaces_frames_and_queues_chunks() {
        let propagator = LinearPropagator::new(100.0);
        let initial = LinearOutput { time: 0.0, x: 0.0 };
        // 10 fps at 50x: frames are 5 simulated seconds apart, i.e. five 1 s chunks each
        let mut adaptor =
            PropagatorAdaptor::new(propagator, initial, 10.0, 50.0, Duration::from_secs(1));
        assert!(adaptor.in_flight > 1, "only {} chunk requested", adaptor.in_flight);
        assert_eq!(adaptor.frame_rate(), 10.0);

        let frames = drain(&mut adaptor);

        assert!(adaptor.error().is_none());
        // 0, 5, ..., 100 inclusive
        assert_eq!(frames.len(), 21);
        for (k, frame) in frames.iter().enumerate() {
            let expected = k as f64 * 5.0;
            assert!((frame.time - expected).abs() < 1e-9, "frame {k} at {}", frame.time);
            let x = frame.transform.w_axis.x as f64;
            assert!((x - expected).abs() < 1e-4, "frame {k}: x = {x}");
        }
    }

    #[test]
    fn next_step_is_requested_while_frames_remain() {
        let propagator = LinearPropagator::new(100.0);
        let initial = LinearOutput { time: 0.0, x: 0.0 };
        let mut adaptor = PropagatorAdaptor::new(propagator, initial, 10.0, 1.0, Duration::from_secs(1));

        let deadline = Instant::now() + Duration::from_secs(10);
        while adaptor.next_frame().is_none() {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        // the first chunk landed and a frame was taken; the buffer is now at or below
        // one chunk's worth, so the follow-up step must already be in flight
        assert!(adaptor.buffered() > 0);
        assert!(adaptor.in_flight > 0);
    }

    #[test]
    fn drives_two_body_propagator() {
        use sim_core::propagators::three_dof::TwoBody3DOFPropagator;

        let start = Gravity3DState::new(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let period = 2.0 * std::f64::consts::PI;
        let propagator = TwoBody3DOFPropagator::new(
            RungeKuttaSettings::default(),
            TwoBody { mu: 1.0 },
            Some(period),
            start,
        );
        let initial = propagator.current_output();
        let mut adaptor = PropagatorAdaptor::new(propagator, initial, 30.0, 1.0, Duration::from_secs(1));

        let frames = drain(&mut adaptor);

        assert!(adaptor.error().is_none());
        assert_eq!(frames.len(), (period * 30.0).floor() as usize + 1);
        for frame in &frames {
            // the circular orbit stays at unit radius, give or take the chord sag of
            // linear interpolation between integrator steps
            let r = frame.transform.w_axis.truncate().length();
            assert!((r - 1.0).abs() < 1e-2, "r = {r} at t = {}", frame.time);
        }
    }

    #[test]
    fn drives_six_dof_propagator() {
        use nalgebra::{Matrix3, Quaternion, Vector3};
        use sim_core::{
            dynamics::six_dof::SixDof3DTwoBody, propagators::six_dof_propagator::SixDofPropagator,
            state_models::six_dof_3d::SixDofGravState,
        };

        // symmetric body, so torque-free spin about z stays about z, and the
        // gravity-gradient torque vanishes
        let inertia = Matrix3::identity();
        let spin = 0.5;
        let dynamics = SixDof3DTwoBody {
            satellite_area: 1.0,
            satellite_mass: 1.0,
            main_body_mu: 1.0,
            inertia_tensor: inertia,
            inertia_inv: inertia,
        };
        let start = SixDofGravState {
            position: Vector3::new(1.0, 0.0, 0.0),
            velocity: Vector3::new(0.0, 1.0, 0.0),
            quaternion: Quaternion::identity(),
            omega_0: Vector3::new(0.0, 0.0, spin),
        };
        let propagator =
            SixDofPropagator::new(RungeKuttaSettings::default(), dynamics, Some(3.0), start);
        let initial = propagator.current_output();
        let mut adaptor = PropagatorAdaptor::new(propagator, initial, 30.0, 1.0, Duration::from_secs(1));

        let frames = drain(&mut adaptor);

        assert!(adaptor.error().is_none());
        assert_eq!(frames.len(), 91);
        for frame in &frames {
            let (_, rotation, translation) = frame.transform.to_scale_rotation_translation();
            assert!((translation.length() - 1.0).abs() < 1e-2);
            let expected = Quat::from_rotation_z((spin * frame.time) as f32);
            assert!(
                rotation.angle_between(expected) < 1e-3,
                "rotation off by {} at t = {}",
                rotation.angle_between(expected),
                frame.time
            );
        }
    }
}
