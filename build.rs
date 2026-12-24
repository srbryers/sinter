use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_PKG_VERSION");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = match env::var("OUT_DIR") {
        Ok(dir) => PathBuf::from(dir),
        Err(err) => {
            println!("cargo:warning=OUT_DIR unavailable, skipping Info.plist embed: {err}");
            return;
        }
    };
    let version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_string());
    let plist_path = out_dir.join("Info.plist");

    let plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>Sinter</string>
    <key>CFBundleExecutable</key>
    <string>sinter</string>
    <key>CFBundleIdentifier</key>
    <string>dev.showerthoughts.sinter</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Sinter</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>{version}</string>
    <key>CFBundleVersion</key>
    <string>{version}</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSRemovableVolumesUsageDescription</key>
    <string>Sinter reads model weights and writes generated media on attached storage volumes.</string>
</dict>
</plist>
"#
    );

    if let Err(err) = fs::write(&plist_path, plist) {
        println!("cargo:warning=Failed to write embedded Info.plist: {err}");
        return;
    }

    println!(
        "cargo:rustc-link-arg-bin=sinter=-Wl,-sectcreate,__TEXT,__info_plist,{}",
        plist_path.display()
    );
}
