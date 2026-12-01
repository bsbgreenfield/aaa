use render::Scene;

/// frames per simulated second, and the render rate, so one frame is shown per tick
const FRAME_RATE: f64 = 30.0;

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    // optional first argument: path to a scene JSON file
    let scene = match std::env::args().nth(1) {
        Some(path) => {
            let json = std::fs::read_to_string(&path).expect("failed to read scene file");
            Scene::from_json(&json).expect("invalid scene file")
        }
        None => Scene::earth_and_one_satellite(),
    };

    render::run(scene, FRAME_RATE);
}
