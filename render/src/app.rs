//! winit application: owns the window, frame pacing, propagator adaptor and renderer.

use std::sync::Arc;

use winit::{
    application::ApplicationHandler,
    dpi::PhysicalPosition,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy},
    window::{Window, WindowId},
};

use crate::{
    frame_clock::FrameClock,
    gpu::{Renderer, satellite_transform},
    scene::Scene,
    sim::{SceneAdaptor, adaptor_for_scene},
};

/// Sent back to the event loop once async GPU setup finishes (needed on wasm,
/// where we can't block on the future).
pub enum UserEvent {
    RendererReady(Box<Renderer>),
}

pub struct App {
    scene: Scene,
    proxy: EventLoopProxy<UserEvent>,
    #[cfg(target_arch = "wasm32")]
    canvas: Option<web_sys::HtmlCanvasElement>,
    clock: FrameClock,
    /// produces one frame per render tick, so it runs at the clock's rate
    adaptor: SceneAdaptor,
    renderer: Option<Renderer>,
    window_requested: bool,
    dragging: bool,
    last_cursor: Option<PhysicalPosition<f64>>,
}

impl App {
    pub fn new(scene: Scene, target_fps: f64, proxy: EventLoopProxy<UserEvent>) -> Self {
        App {
            adaptor: adaptor_for_scene(&scene, target_fps),
            scene,
            proxy,
            #[cfg(target_arch = "wasm32")]
            canvas: None,
            clock: FrameClock::new(target_fps),
            renderer: None,
            window_requested: false,
            dragging: false,
            last_cursor: None,
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub fn with_canvas(mut self, canvas: web_sys::HtmlCanvasElement) -> Self {
        self.canvas = Some(canvas);
        self
    }

    fn window_attributes(&self) -> winit::window::WindowAttributes {
        let attrs = Window::default_attributes().with_title("sim2");
        #[cfg(target_arch = "wasm32")]
        let attrs = {
            use winit::platform::web::WindowAttributesExtWebSys;
            attrs.with_canvas(self.canvas.clone())
        };
        attrs
    }

    fn frame(&mut self) {
        self.clock.tick();
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        // instance 0 is the central body at the origin; instance 1 is the propagated
        // satellite. On underrun, or once propagation stops, keep drawing the last frame.
        if let Some(frame) = self.adaptor.next_frame() {
            renderer.instances[1].transform =
                satellite_transform(&self.scene.satellites[0], frame.transform);

            // derived on demand from the frame's time and position, not carried in the
            // propagator's output
            match (
                self.adaptor.earth_rotation(frame.time),
                self.adaptor.geodetic(&frame),
            ) {
                (Ok(earth), Ok(geo)) => log::info!(
                    "t {:9.2} s  lat {:+8.3}  long {:+9.3}  alt {:10.3}  earth rotation {:.3} rad",
                    frame.time,
                    geo.lat,
                    geo.long,
                    geo.alt,
                    earth.to_axis_angle().1,
                ),
                (Err(e), _) | (_, Err(e)) => log::warn!("earth query failed: {e}"),
            }
        }
        renderer.render();
    }
}

impl ApplicationHandler<UserEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window_requested {
            return;
        }
        self.window_requested = true;

        let window = Arc::new(
            event_loop
                .create_window(self.window_attributes())
                .expect("failed to create window"),
        );
        let display = event_loop.owned_display_handle();
        let scene = self.scene.clone();
        let proxy = self.proxy.clone();
        let init = async move {
            let renderer = Renderer::new(window, display, &scene).await;
            let _ = proxy.send_event(UserEvent::RendererReady(Box::new(renderer)));
        };

        #[cfg(not(target_arch = "wasm32"))]
        pollster::block_on(init);
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(init);
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::RendererReady(renderer) => {
                // the window may have been resized while the GPU was initializing
                let mut renderer = *renderer;
                let size = renderer.window().inner_size();
                renderer.resize(size.width, size.height);
                // the fit depends on the aspect ratio, so redo it at the real size
                renderer.fit_camera();
                self.renderer = Some(renderer);
                self.clock = FrameClock::new(self.clock.target_fps());
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => renderer.resize(size.width, size.height),
            WindowEvent::RedrawRequested => self.frame(),
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.dragging = state == ElementState::Pressed;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let (true, Some(last)) = (self.dragging, self.last_cursor) {
                    let dx = (position.x - last.x) as f32;
                    let dy = (position.y - last.y) as f32;
                    renderer.camera.rotate(-dx * 0.005, dy * 0.005);
                }
                self.last_cursor = Some(position);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 50.0,
                };
                renderer.camera.zoom((-scroll * 0.1).exp());
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(renderer) = &self.renderer else {
            return;
        };
        if self.clock.is_due() {
            renderer.window().request_redraw();
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(self.clock.next_frame()));
    }
}
