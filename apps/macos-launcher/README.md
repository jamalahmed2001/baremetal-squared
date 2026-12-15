# The tester launcher (macOS)

A SwiftUI app for testers: pick your game folder once, pick a build, a preset or a few simple settings, and press Play. It drives the repository's own scripts and the built `baremetal` binary (`tools/macos/run-native.sh`, `run-summary.sh`, `tester-report.sh`, `lift-all.sh`, `baremetal translate --cache`); it does not reimplement them. It has no dependencies beyond the Xcode command line tools.

It is a Swift package, not a Cargo crate: the workspace's `Cargo.toml` excludes this folder.

## Build and open

```bash
apps/macos-launcher/build-app.sh          # builds "BareMetalVI Launcher.app" in apps/macos-launcher/build/
open "apps/macos-launcher/build/BareMetalVI Launcher.app"
```

`swift build` in this folder builds the bare executable for development. The app needs macOS 14 or newer.

On first launch, click **Select Game Folder…**. Choose the folder containing the game executable to unlock Settings and **Play**. The runtime checks compatibility when you start the game. To change the folder later, open **Settings → General**. If macOS asks for access to Downloads, Desktop, or Documents, allow the launcher to read the folder. The launcher keeps the game folder read-only during runs by default.

Choose a build in **General**. If the list is empty, use **Settings → Builds** to build a branch, pull request, or local worktree. Runtime builds need the prerequisites in the [repository setup guide](../../README.md#get-it-running).

## The main screen

- **Presets** use the selected build's switch registry. **Play** uses the build's defaults. **Best picture** applies the workarounds from step 3 at 720p and full render scale. **Max FPS** sets 720p output at full render scale. **Ray tracing** enables the experimental structure builder. **Debug / tester** mutes audio and enables statistics, frame timing logs, and screenshots every 15 seconds.
- Hover the preset dropdown to see the active preset's switches. The launcher hides presets that require switches missing from the selected build. Choose **Custom** to open the Switches page. Save your own preset in **Settings → Switches**. The built-in presets live in [`presets/`](presets/).
- **Play / Stop.** Stop sends one SIGTERM to `run-native.sh`, which passes it to the game: the game wakes and drains its GPU work, frees the GPU memory it holds, and exits. The launcher never sends a second signal or SIGKILL.
- **Saves**, between **Runs** and **Settings**, opens the save picker. Choose **Add Save…**, select a BareMetalVI data folder with saves or an extracted VIctory `SARC` slot folder, and enter a name. The launcher imports a copy of a SARC slot into its save library. Play reads and updates the selected saves and uses the usual folder for other game data.
- **Quick settings** shows the controls supported by the selected build. Use the sliders button to toggle it, and pin switches from **Add switch…** or the **Switches** page. The panel opens automatically for **Custom**, **Debug / tester**, or when a switch is pinned. Changing a switch makes the run **Custom**.
- **Details drawer** (bottom, while and after a run): live FPS from the log's 64-frame counters, the log tail, then `run-summary.sh`, the run's screenshots and **Copy tester report**, which runs `tools/macos/tester-report.sh`, copies the issue body and shows the scrubbed `.gz` in Finder.

The backdrop uses `xbs_splash.png` from your game folder by default (falling back to the active theme's vertical gradient when unavailable), or you can choose **Theme gradient** or a **Custom picture** in **Settings → General** (three themes: Dusk, Ocean Drive, Titanium). If your game folder's package config names a display name and logo, the launcher reads them from your folder at run time; nothing of the game is in this repository or copied anywhere.

## Settings (the gear)

- **General**: game folder, build, console, mute, keep the game folder read-only during the run (the run starts under `sandbox-exec` with writes to the game folder denied; on by default), a window screenshot every N seconds (`screencapture`; macOS asks for Screen Recording permission the first time), the runtime's own window settings panel (`run-native.sh --settings`), and the theme.
- **Builds**: the repository clone, then a branch, an open pull request (`gh pr list`) or a local worktree. **Fetch and build** fetches, creates or updates a detached worktree under the launcher's folder (it refuses a worktree with local changes), and builds it under `nice -n 15`: `tools/macos/lift-all.sh <game folder> <lift folder>` (about 40 minutes the first time, then incremental), then a native `cargo build --release --locked -p baremetal`. The table lists every checkout with a built binary, its commit, build date, and whether its arm64 host and lift are ready. A checkout from before the arm64 path ran only under Rosetta, which the launcher no longer runs (#196).
- **Switches**: every `BAREMETAL_*` switch of the selected build, read from its `docs/switches.md` (generated from the registry), searchable and filterable by status, with its kind, default, on-rule and purpose. Bool switches are Default / On / Off (Off only where `0` turns them off); others take a value. A value set here wins over the quick settings.
- **Saves and cache**: the saves folder (`BAREMETAL_DATA_DIR`) and shader cache folder (`BAREMETAL_CACHE_DIR`), their sizes, **Warm the shader cache** (`baremetal translate --cache <game folder>`), cleaning the shader cache, and the size and cleaning of macOS's own GPU archive.
- **Runs**: every run started from the launcher with its build, switches, exit code, `run-summary.sh`, screenshots and the tester report.

The Wine route is not offered: the game no longer runs under Wine (`tools/macos/test-wine.sh` only runs the Windows tests).

## Where it keeps things

`~/Library/Application Support/BareMetalVI Launcher/`: `settings.json`, `runs.json`, `worktrees/` (branch and pull request checkouts), `lift/` (the recompiled title for the arm64 runtime: game-derived, never share it) and `shots/`. The window mode is written to the runtime's own settings folder (`~/Library/Application Support/BareMetalVI/WindowMode`), as `run-native.sh --settings` does.

## Test hooks

`--theme <neonSunset|oceanDrive|midnightChrome>` and `--appearance <dark|light|system>` set the look for screenshots. `--page <general|builds|switches|storage|runs>` opens Settings on that page and `--page saves` opens the save picker. `--autoplay <seconds>` presses Play when the launcher is ready and Stop after that many seconds, through the same calls as the buttons.
