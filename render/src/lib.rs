mod app;
mod frame_clock;
mod gpu;
pub mod scene;
pub mod sim;

use winit::event_loop::EventLoop;

use app::{App, UserEvent};
pub use scene::Scene;

/// Native entry point: opens a window and blocks until it is closed. `target_fps`
/// is both the redraw rate and the adaptor's frames per simulated second.
#[cfg(not(target_arch = "wasm32"))]
pub fn run(scene: Scene, target_fps: f64) {
    let event_loop = EventLoop::<UserEvent>::with_user_event()
        .build()
        .expect("failed to create event loop");
    let mut app = App::new(scene, target_fps, event_loop.create_proxy());
    event_loop.run_app(&mut app).expect("event loop error");
}

#[cfg(target_arch = "wasm32")]
mod web {
    use wasm_bindgen::{JsCast, prelude::*};
    use winit::platform::web::EventLoopExtWebSys;

    use super::*;

    /// Web entry point. `scene_json` is a serialized `Scene`; when omitted the
    /// comet scene is used. `target_fps` is both the redraw rate and the adaptor's
    /// frames per simulated second.
    #[wasm_bindgen]
    pub fn start(
        canvas_id: &str,
        scene_json: Option<String>,
        target_fps: f64,
    ) -> Result<(), JsValue> {
        console_error_panic_hook::set_once();
        let _ = console_log::init_with_level(log::Level::Info);

        let scene = match scene_json {
            Some(json) => Scene::from_json(&json).map_err(|e| JsValue::from_str(&e.to_string()))?,
            None => Scene::comet(),
        };

        let canvas = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id(canvas_id))
            .ok_or_else(|| JsValue::from_str(&format!("no element with id `{canvas_id}`")))?
            .dyn_into::<web_sys::HtmlCanvasElement>()?;

        let event_loop = EventLoop::<UserEvent>::with_user_event()
            .build()
            .map_err(|e| JsValue::from_str(&e.to_string()))?;
        let app = App::new(scene, target_fps, event_loop.create_proxy()).with_canvas(canvas);
        event_loop.spawn_app(app);
        Ok(())
    }
}
