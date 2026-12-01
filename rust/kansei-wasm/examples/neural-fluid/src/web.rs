//! The page: `start` runs the example on a canvas; the page's buttons call `set_mode`,
//! `show_still`, `show_live` and `set_paused`.
//!
//! Query parameters: `?mode=neural|unlit|reference`, `?res=<height>` (the network's rows, 288 by
//! default, its width following the canvas), `?still=<name>`, `?orbit=0` (no slow orbit),
//! `?sponza=<base URL>` (where Sponza's glTF is; the Khronos repository by default; `0` for none),
//! `?perf=1` (Kansei's performance overlay).
//!
//! Dragging turns the camera, the wheel zooms, a right or shift drag pans, all within the range
//! of the training cameras (`scene::random_view`); moving the pointer across the water (Kansei's
//! `MouseVectors`) drags a fingertip through it (`water::Finger`).

use std::cell::RefCell;

use kansei_core::controls::{CameraControls, MouseVectors};
use kansei_core::math::{Vec3, Vec4};
use kansei_core::renderers::RendererConfig;
use kansei_wasm::{fetch_bytes, flag, param, param_or, set_text, Canvas};
use wasm_bindgen::prelude::*;

use crate::scene::{View, DISTANCE, ELEVATION, NET_HEIGHT, ORBIT_TARGET, TARGET_RISE, TARGET_SHIFT, VIEW_AZIMUTH_SPREAD};
use crate::sponza::{Sponza, SPONZA_URL};
use crate::unet::Network;
use crate::view::Mode;
use crate::water::{Finger, FINGER_RADIUS};
use crate::{NeuralFluid, Still};

enum Command {
    Mode(Mode),
    Still(Option<Still>),
    Paused(bool),
}

thread_local! {
    static COMMANDS: RefCell<Vec<Command>> = const { RefCell::new(Vec::new()) };
}

fn push(c: Command) {
    COMMANDS.with(|q| q.borrow_mut().push(c));
}

/// Show the network's frame (`neural`), its inputs (`unlit`) or a still's Cycles render
/// (`reference`).
#[wasm_bindgen]
pub fn set_mode(name: &str) {
    if let Some(m) = Mode::parse(name) {
        push(Command::Mode(m));
    }
}

#[wasm_bindgen]
pub fn set_paused(paused: bool) {
    push(Command::Paused(paused));
}

/// Back to the live scene.
#[wasm_bindgen]
pub fn show_live() {
    push(Command::Still(None));
}

/// Load a still of the held-out sequence (`stills/<name>.json`, `.h.bin`, `.png`) and show it.
#[wasm_bindgen]
pub async fn show_still(name: String) -> Result<(), JsValue> {
    let json = fetch_bytes(&format!("stills/{name}.json")).await?;
    let heights = fetch_bytes(&format!("stills/{name}.h.bin")).await?;
    let mut still = Still::from_dump(&json, &heights).map_err(|e| JsValue::from_str(&e))?;
    if let Ok(png) = fetch_bytes(&format!("stills/{name}.png")).await {
        if let Ok(img) = image::load_from_memory(&png) {
            let rgba = img.to_rgba8();
            still.reference = Some((rgba.width(), rgba.height(), rgba.into_raw()));
        }
    }
    push(Command::Still(Some(still)));
    Ok(())
}

/// The network's resolution for a canvas: `rows` high, as wide as the canvas's aspect makes it.
fn net_size((w, h): (u32, u32), rows: u32) -> (u32, u32) {
    let aspect = w.max(1) as f32 / h.max(1) as f32;
    (((rows as f32 * aspect).round() as u32).max(16), rows)
}

#[wasm_bindgen]
pub async fn start(canvas_id: &str) -> Result<(), JsValue> {
    let canvas = Canvas::find(canvas_id)?;
    let mut renderer = canvas.renderer(RendererConfig { sample_count: 1, clear_color: Vec4::new(0.0, 0.0, 0.0, 0.0), ..Default::default() }).await;
    let network = match fetch_bytes("weights/neural_fluid.nfw").await {
        Ok(bytes) => match Network::parse(&bytes) {
            Ok(n) => Some(n),
            Err(e) => {
                log::error!("weights: {e}");
                None
            }
        },
        Err(e) => {
            log::error!("weights: {e:?}");
            None
        }
    };
    // Sponza, fetched (about 50 MB) and decoded before the scene starts
    let sponza = match param("sponza").as_deref() {
        Some("0") => None,
        other => {
            let base = other.unwrap_or(SPONZA_URL).to_string();
            match Sponza::fetch(&base, &|m| set_text("hud", m)).await {
                Ok(s) => Some(s),
                Err(e) => {
                    log::error!("Sponza: {e}");
                    set_text("hud", &format!("Sponza did not load ({e}): the pool on a plain floor"));
                    None
                }
            }
        }
    };
    let rows = param_or("res", NET_HEIGHT);
    let (w, h) = net_size(canvas.size(), rows);
    let mut app = NeuralFluid::new(&renderer, renderer.presentation_format(), network, w, h, sponza);
    if let Some(m) = param("mode").as_deref().and_then(Mode::parse) {
        app.mode = m;
    }
    if let Some(name) = param("still") {
        wasm_bindgen_futures::spawn_local(async move {
            if let Err(e) = show_still(name).await {
                log::error!("still: {e:?}");
            }
        });
    }
    let target = Vec3::new(ORBIT_TARGET[0], ORBIT_TARGET[1], ORBIT_TARGET[2]);
    let mut controls = CameraControls::from_canvas(canvas.element(), target, 5.0).with_mouse_pan(canvas.element());
    // (the controls keep what the mouse does in a state of their own: `update` reads it in)
    let mut synced = crate::camera(1.0);
    controls.set_elevation(0.42);
    // (the controls' azimuth runs from +z toward +x: this looks along the nave from its +x end)
    controls.set_azimuth(std::f32::consts::FRAC_PI_2);
    let mut orbit = flag("orbit", true);
    let mut mouse = MouseVectors::from_canvas(canvas.element());
    let mut finger = Finger::default();
    // seconds since the pointer last turned the camera (no stirring while it does)
    let mut since_turned = f32::INFINITY;
    renderer.set_profiling(true);
    let (mut frames, mut since, mut gpu) = (0u32, 0.0f64, None::<(f64, f64)>);

    kansei_wasm::run(&canvas, move |frame| {
        if let Some(size) = frame.resized {
            renderer.resize(size.0, size.1);
            let (w, h) = net_size(size, rows);
            app.set_size(&renderer, w, h);
        }
        for c in COMMANDS.with(|q| std::mem::take(&mut *q.borrow_mut())) {
            match c {
                Command::Mode(m) => app.mode = m,
                Command::Paused(p) => app.paused = p,
                Command::Still(s) => app.set_still(&renderer, s),
            }
        }
        // the camera: dragged (which stops the slow orbit), zoomed and panned, within the range
        // of the training cameras (from the nave's +x end, which the controls' azimuth pi/2 faces)
        let dt = frame.dt.min(1.0 / 20.0) as f32;
        since_turned += dt;
        controls.update(&mut synced, dt);
        if controls.is_dirty() {
            orbit = false;
            since_turned = 0.0;
        }
        if orbit {
            // a slow swing from side to side
            controls.set_azimuth(std::f32::consts::FRAC_PI_2 + 0.3 * (0.1 * frame.time as f32).sin());
        }
        let half_pi = std::f32::consts::FRAC_PI_2;
        controls.set_azimuth(controls.azimuth().clamp(half_pi - VIEW_AZIMUTH_SPREAD, half_pi + VIEW_AZIMUTH_SPREAD));
        controls.set_elevation(controls.elevation().clamp(ELEVATION[0], ELEVATION[1]));
        let r = controls.radius.clamp(DISTANCE[0], DISTANCE[1]);
        controls.zoom(controls.radius - r);
        let look = controls.look_target();
        let held = Vec3::new(
            look.x.clamp(target.x - TARGET_SHIFT[0], target.x + TARGET_SHIFT[0]),
            look.y.clamp(target.y + TARGET_RISE[0], target.y + TARGET_RISE[1]),
            look.z.clamp(target.z - TARGET_SHIFT[1], target.z + TARGET_SHIFT[1]),
        );
        if held.x != look.x || held.y != look.y || held.z != look.z {
            controls.set_view(held, r, controls.azimuth(), controls.elevation());
        }
        let (az, el) = (controls.azimuth(), controls.elevation());
        let view = View {
            position: [held.x + r * az.sin() * el.cos(), held.y + r * el.sin(), held.z + r * az.cos() * el.cos()],
            target: [held.x, held.y, held.z],
        }
        .in_nave();

        // the fingertip: where the pointer meets the water (y down in MouseVectors' NDC)
        mouse.update(dt);
        let (nw, nh) = app.size();
        let ndc = [mouse.position.x, -mouse.position.y];
        let pointed = (since_turned > 0.3 && app.still().is_none()).then(|| view.water_point(ndc, nw as f32 / nh as f32, FINGER_RADIUS + 0.02)).flatten();
        finger.follow(pointed, mouse.strength > 1e-4, dt);
        app.lab.water.finger = finger.sphere;

        app.advance(&renderer, dt);
        let Some(surface) = renderer.acquire_surface_texture() else { return };
        let out = surface.texture.create_view(&Default::default());
        app.render(&mut renderer, view, &out);
        renderer.queue().present(surface);
        renderer.end_profiled_frame();

        // the HUD, twice a second: frame interval, and the network's and the inputs' GPU time
        frames += 1;
        if frame.time - since >= 0.5 {
            let profile = renderer.take_profile();
            let pass = |label: &str| {
                let ms: Vec<f64> = profile.gpu.iter().filter(|p| p.label == label).map(|p| p.busy_ms).collect();
                (!ms.is_empty()).then(|| ms.iter().sum::<f64>() / ms.len() as f64)
            };
            if let (Some(net), Some(pack)) = (pass("NeuralFluid/UNet"), pass("NeuralFluid/Pack")) {
                gpu = Some((net, pack));
            }
            let interval = (frame.time - since) * 1000.0 / frames as f64;
            let (nw, nh) = app.size();
            let gpu_text = match (app.mode, gpu) {
                (Mode::Neural, Some((n, p))) => format!("network {n:.2} ms · packing {p:.2} ms (GPU)"),
                (Mode::Neural, None) => "GPU time: n/a".into(),
                _ => "network not run in this view".into(),
            };
            if app.mode != Mode::Neural {
                gpu = None;
            }
            let state = match app.still() {
                Some(s) => format!("still {}", s.name),
                None if app.paused => "paused".into(),
                None => "live".into(),
            };
            let net = app.unet.as_ref().map_or("no weights".into(), |u| format!("{nw}×{nh}, {:.1} GMAC", u.macs as f64 / 1e9));
            set_text("hud", &format!("{} · {state}\n{interval:.1} ms a frame\n{gpu_text}\nnetwork {net}", app.mode.name()));
            frames = 0;
            since = frame.time;
        }
        kansei_wasm::perf::profile(&mut renderer);
    });
    Ok(())
}
