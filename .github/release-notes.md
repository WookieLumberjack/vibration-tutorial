{changes}

## Downloads

The app is written in Rust with an [egui](https://www.egui.rs/) interface: 39 pages, a small download, quick to
start. Download the one for your system, unpack it and run it; it needs no Python install.
The notes open in your browser (F1, or **Notes**). The builds are not code-signed, so the operating system warns
the first time you open one.

| System | File | How to run |
|---|---|---|
| Windows 10/11 (64-bit) | `vib-tutorial-*-windows-x64.zip` | Unzip, then run `vib-tutorial\vib-tutorial-egui.exe`. If SmartScreen says "Windows protected your PC", click **More info → Run anyway**. It draws with Direct3D 12, or Windows's software renderer (WARP) where there's no graphics driver. |
| macOS (Apple Silicon) | `vib-tutorial-*-macos-arm64.zip` | Unzip to get **Vibration Tutorial.app**. If macOS says the app "is damaged" or "can't be opened", run `xattr -dr com.apple.quarantine "Vibration Tutorial.app"` in Terminal once, then open it. |
| Linux (x86-64) | `vib-tutorial-*-linux-x86_64.tar.gz` | `tar xzf vib-tutorial-*-linux-x86_64.tar.gz`, then run `vib-tutorial/vib-tutorial-egui`. Needs an X11 or Wayland desktop, and `libxkbcommon-x11-0` on X11 (`sudo apt install libxkbcommon-x11-0` on Debian or Ubuntu). |

To check a download, put it beside `SHA256SUMS` and run `sha256sum -c SHA256SUMS --ignore-missing` (Linux),
`shasum -a 256 -c SHA256SUMS --ignore-missing` (macOS), or compare `Get-FileHash <file>` with its line (Windows).

**Coming from the Python app (v0.3.0 or earlier)?** Your progress there (the pages you've seen, the Things to try
you've tried, the problems you've solved) isn't carried over: this app keeps its own, from the first time you open it.

If a build doesn't run on your system (for example an Intel Mac), build it from source with
[Rust](https://rustup.rs/): in a clone of the repository at this release's tag, run
`cargo run --release -p vib-app` in `native/`.

This software is for educational use only, with no warranty; see the README's disclaimer.
