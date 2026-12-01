use web_time::{Duration, Instant};

/// Paces redraws to a target frame rate. Works on native and wasm because
/// `web_time::Instant` maps to `performance.now()` in the browser.
pub struct FrameClock {
    frame_interval: Duration,
    next_frame: Instant,
    last_frame: Instant,
}

impl FrameClock {
    pub fn new(target_fps: f64) -> Self {
        let now = Instant::now();
        FrameClock {
            frame_interval: Duration::from_secs_f64(1.0 / target_fps),
            next_frame: now,
            last_frame: now,
        }
    }

    pub fn target_fps(&self) -> f64 {
        1.0 / self.frame_interval.as_secs_f64()
    }

    pub fn next_frame(&self) -> Instant {
        self.next_frame
    }

    pub fn is_due(&self) -> bool {
        Instant::now() >= self.next_frame
    }

    /// Mark the start of a frame. Returns the wall time since the previous frame.
    pub fn tick(&mut self) -> f64 {
        let now = Instant::now();
        let dt = now - self.last_frame;
        self.last_frame = now;
        self.next_frame += self.frame_interval;
        // after a long stall, resync instead of firing a burst of catch-up frames
        if self.next_frame < now {
            self.next_frame = now + self.frame_interval;
        }
        dt.as_secs_f64()
    }
}
