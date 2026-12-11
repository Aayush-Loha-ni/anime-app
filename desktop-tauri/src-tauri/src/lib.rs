use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent};

const HEALTH_TIMEOUT: Duration = Duration::from_secs(60);
const REPROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Sidecar child we spawned (if any). Killed on window destroy; `None` when
/// we attached to an already-running instance, which we must not touch.
struct Sidecar(Mutex<Option<Child>>);

impl Sidecar {
    fn kill(&self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(mut child) = guard.take() {
                // The server spawns producer/dashboard grandchildren; kill
                // the whole tree so a mid-render close cannot orphan them.
                #[cfg(windows)]
                {
                    let _ = Command::new("taskkill")
                        .args(["/PID", &child.id().to_string(), "/T", "/F"])
                        .status();
                }
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn server_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/")
}

/// ANIME_APP_PORT, default 8010. Invalid values exit the process with code 2.
fn preferred_port() -> u16 {
    match std::env::var("ANIME_APP_PORT") {
        Ok(value) => match value.trim().parse::<u16>() {
            Ok(port) => port,
            Err(_) => {
                eprintln!("error: ANIME_APP_PORT {value:?} must be an integer in 0..=65535");
                std::process::exit(2);
            }
        },
        Err(_) => 8010,
    }
}

/// Pure health-response check: HTTP 200 plus both JSON markers in the body.
fn is_healthy_response(response: &str) -> bool {
    let Some(status_line) = response.lines().next() else {
        return false;
    };
    if status_line.split_whitespace().nth(1) != Some("200") {
        return false;
    }
    let body = response
        .splitn(2, "\r\n\r\n")
        .nth(1)
        .unwrap_or(response);
    body.contains("llm") && body.contains("comfyui")
}

/// True only if a healthy Anime Creator server answers on `port`.
/// Std-only: TcpStream connect + manual HTTP/1.1 GET.
fn probe_healthy(port: u16) -> bool {
    let addr = SocketAddr::new(IpAddr::from([127, 0, 0, 1]), port);
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_secs(1)) {
        Ok(stream) => stream,
        Err(_) => return false,
    };
    // Cold /api/health can take ~6s (it probes LLM/ComfyUI/TTS serially);
    // a 5s read timeout made every startup probe fail. 20s gives margin.
    let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(20)));
    let request = "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if raw.len() > 65_536 {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    is_healthy_response(&String::from_utf8_lossy(&raw))
}

/// The preferred port if it is free, else an ephemeral free port
/// (bind 127.0.0.1:0, read the assigned port, drop the listener).
fn pick_port(preferred: u16) -> Option<u16> {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        return Some(listener.local_addr().ok()?.port());
    }
    TcpListener::bind(("127.0.0.1", 0))
        .ok()?
        .local_addr()
        .ok()
        .map(|addr| addr.port())
}

fn target_triple() -> &'static str {
    if cfg!(all(windows, target_arch = "x86_64")) {
        "x86_64-pc-windows-msvc"
    } else if cfg!(all(windows, target_arch = "aarch64")) {
        "aarch64-pc-windows-msvc"
    } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        "x86_64-apple-darwin"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "aarch64-apple-darwin"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "x86_64-unknown-linux-gnu"
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "aarch64-unknown-linux-gnu"
    } else {
        ""
    }
}

/// Locate `anime-server-<target-triple>[.exe]`: next to the main executable
/// first (where Tauri puts externalBin in a packaged install), then in
/// `src-tauri/binaries/` relative to the exe/current dir ancestors (dev).
fn resolve_sidecar() -> Option<PathBuf> {
    let suffix = if cfg!(windows) { ".exe" } else { "" };
    let triple = target_triple();
    let names: Vec<String> = if triple.is_empty() {
        vec![format!("anime-server{suffix}")]
    } else {
        vec![
            format!("anime-server-{triple}{suffix}"),
            format!("anime-server{suffix}"),
        ]
    };

    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for ancestor in cwd.ancestors() {
            dirs.push(ancestor.join("src-tauri").join("binaries"));
            dirs.push(ancestor.join("binaries"));
        }
    }
    for dir in &dirs {
        for name in &names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// An `anime_app` dir holding server.py, in priority order: $ANIME_APP_DIR
/// override, `<exe_dir>/anime_app` (packaged/staged embedded layout, and the
/// usual Tauri resource_dir on Windows), `<resource_dir>/anime_app`, then the
/// dev cwd-walk fallback. The returned dir's parent is the "runtime parent":
/// the embedded interpreter lives at `<parent>/python` next to it.
fn resolve_runtime_dir(resource_dir: Option<PathBuf>) -> Option<PathBuf> {
    let has_server = |dir: &Path| dir.join("server.py").is_file();
    if let Ok(value) = std::env::var("ANIME_APP_DIR") {
        if !value.trim().is_empty() {
            let candidate = PathBuf::from(value.trim());
            if has_server(&candidate) {
                return Some(candidate);
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("anime_app");
            if has_server(&candidate) {
                return Some(candidate);
            }
        }
    }
    if let Some(resource_dir) = &resource_dir {
        let candidate = resource_dir.join("anime_app");
        if has_server(&candidate) {
            return Some(candidate);
        }
    }
    find_dev_server_cwd()
}

/// `<runtime_parent>/python` when it looks like an extracted embedded
/// CPython (has Lib/); that dir becomes PYTHONHOME. Absent in dev, where the
/// system python fallback runs and PYTHONHOME must not be set.
fn python_home_for(runtime_dir: &Path) -> Option<PathBuf> {
    let candidate = runtime_dir.parent()?.join("python");
    candidate.join("Lib").is_dir().then_some(candidate)
}

// DEV ONLY: find an `anime_app` folder containing server.py by walking up
// from the exe dir / current dir, so the bare uvicorn fallback can run it.
fn find_dev_server_cwd() -> Option<PathBuf> {
    let mut starts: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            starts.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    for start in &starts {
        for ancestor in start.ancestors() {
            let candidate = ancestor.join("anime_app");
            if candidate.join("server.py").is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn spawn_server(port: u16, resource_dir: Option<PathBuf>) -> Child {
    let runtime_dir = resolve_runtime_dir(resource_dir);
    let python_home = runtime_dir.as_deref().and_then(python_home_for);
    // Embedded layout (<runtime_parent>/python with Lib/): run its real
    // python.exe with uvicorn, PYTHONHOME at the extracted tree and
    // PYTHONPATH at anime_app so `server` imports; grandchildren spawned via
    // sys.executable (episode_producer.py etc.) inherit both. The externalBin
    // copy is only a fallback exe -- it sits outside python/, so without the
    // PYTHONHOME layout it cannot find its stdlib and must not be spawned.
    let embedded = match (&runtime_dir, &python_home) {
        (Some(runtime), Some(home)) => {
            let exe_name = if cfg!(windows) { "python.exe" } else { "python" };
            let exe = home.join(exe_name);
            let exe = if exe.is_file() { Some(exe) } else { resolve_sidecar() };
            exe.map(|exe| {
                let mut cmd = Command::new(exe);
                cmd.args([
                    "-m",
                    "uvicorn",
                    "server:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                ])
                .current_dir(runtime)
                .env("ANIME_APP_PORT", port.to_string())
                .env("ANIME_APP_DIR", runtime)
                .env("PYTHONHOME", home)
                .env("PYTHONPATH", runtime);
                // Packaged builds have no console: send server logs to a
                // file next to the runtime instead of inheriting stdio.
                if let Ok(log) = std::fs::File::create(runtime.join("anime-server.log")) {
                    if let Ok(dup) = log.try_clone() {
                        cmd.stderr(Stdio::from(dup));
                    }
                    cmd.stdout(Stdio::from(log));
                }
                cmd
            })
        }
        _ => None,
    };
    let mut command = match embedded {
        Some(cmd) => cmd,
        None => {
            // DEV ONLY fallback (no embedded layout): system python +
            // uvicorn from the anime_app folder, no PYTHONHOME.
            let Some(cwd) = runtime_dir.or_else(find_dev_server_cwd) else {
                eprintln!(
                    "error: no embedded runtime found (expected anime_app/server.py with \
                     a sibling python/ tree, e.g. next to anime-server-{}), \
                     and no anime_app/server.py found for the dev fallback",
                    target_triple()
                );
                std::process::exit(1);
            };
            let mut cmd = Command::new("python");
            cmd.args([
                "-m",
                "uvicorn",
                "server:app",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
            ])
            .current_dir(cwd)
            .env("ANIME_APP_PORT", port.to_string());
            cmd
        }
    };
    match command.spawn() {
        Ok(child) => child,
        Err(e) => {
            eprintln!("error: could not start the Anime Creator server: {e}");
            std::process::exit(1);
        }
    }
}

/// Attach to a healthy instance on the preferred port, or spawn the sidecar,
/// poll health for up to 60s, and — if it dies instantly (e.g. another
/// instance holds the singleton lock) — re-probe the preferred port for
/// ~10s and attach if that instance comes up. Returns (window URL, child);
/// the child is `None` when attaching, so nothing is killed on exit.
fn ensure_server(preferred: u16, resource_dir: Option<PathBuf>) -> (String, Option<Child>) {
    if probe_healthy(preferred) {
        return (server_url(preferred), None);
    }

    let Some(port) = pick_port(preferred) else {
        eprintln!("error: no free TCP port on 127.0.0.1");
        std::process::exit(1);
    };
    let mut child = spawn_server(port, resource_dir);

    let deadline = Instant::now() + HEALTH_TIMEOUT;
    loop {
        if probe_healthy(port) {
            return (server_url(port), Some(child));
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                eprintln!("error: server exited during startup ({status}); \
                           re-probing http://127.0.0.1:{preferred}/api/health");
                break;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("error: could not check server process: {e}");
                break;
            }
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            eprintln!("error: server did not become healthy on \
                       http://127.0.0.1:{port}/api/health within 60s");
            std::process::exit(1);
        }
        std::thread::sleep(Duration::from_millis(250));
    }

    // Sidecar died instantly: another instance may still be starting on the
    // preferred port (singleton). Attach if it comes up healthy. Kill/wait is
    // a no-op for an already-exited child but covers the try_wait-error path,
    // so the error exit below can never orphan a live sidecar.
    let _ = child.kill();
    let _ = child.wait();
    let reprobe_deadline = Instant::now() + REPROBE_TIMEOUT;
    while Instant::now() < reprobe_deadline {
        if probe_healthy(preferred) {
            return (server_url(preferred), None);
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    eprintln!("error: server did not become healthy (another Anime Creator \
               instance may already be running)");
    std::process::exit(1);
}

pub fn run() {
    let preferred = preferred_port();

    tauri::Builder::default()
        .on_window_event(|window, event| {
            if matches!(event, WindowEvent::Destroyed) {
                if let Some(sidecar) = window.app_handle().try_state::<Sidecar>() {
                    sidecar.kill();
                }
            }
        })
        .setup(move |app| {
            // Spawn/attach inside setup so the Tauri resource_dir is
            // available for runtime resolution; manage the child before the
            // window exists so Destroyed can always reach it.
            let resource_dir = app.handle().path().resource_dir().ok();
            let (url, child) = ensure_server(preferred, resource_dir);
            app.manage(Sidecar(Mutex::new(child)));
            WebviewWindowBuilder::new(
                app,
                "main",
                WebviewUrl::External(url.parse().expect("server URL is valid")),
            )
            .title("Anime Creator")
            .inner_size(1320.0, 860.0)
            .min_inner_size(900.0, 600.0)
            // Open maximized like the browser window would, so layout
            // breakpoints and scroll behavior match the webpage exactly.
            .maximized(true)
            .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running Anime Creator");
}

#[cfg(test)]
mod tests {
    use super::is_healthy_response;

    #[test]
    fn healthy_200_with_markers() {
        let response = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n\
                        {\"llm\": {\"ok\": true}, \"comfyui\": {\"ok\": false}}";
        assert!(is_healthy_response(response));
    }

    #[test]
    fn rejects_non_200_and_missing_markers() {
        assert!(!is_healthy_response("HTTP/1.1 404 Not Found\r\n\r\n{}"));
        assert!(!is_healthy_response(
            "HTTP/1.1 200 OK\r\n\r\n{\"status\": \"ok\"}"
        ));
        assert!(!is_healthy_response(""));
    }
}
