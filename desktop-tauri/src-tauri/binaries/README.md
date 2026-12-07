# Sidecar binary

Place the built server binary here as `anime-server-<target-triple>[.exe]`
(e.g. `anime-server-x86_64-pc-windows-msvc.exe`), matching
`bundle.externalBin` in `tauri.conf.json`. The binary is a build artifact
and is git-ignored; in a packaged install Tauri places it next to the main
executable, where `src/lib.rs` also looks for it.
