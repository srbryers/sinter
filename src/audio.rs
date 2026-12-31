//! Native audio frontend for Qwen3-ASR in Sinter.
//!
//! Pure-Rust, zero-external-audio-crate decoding for WAV (8/16/24/32-bit PCM &
//! 32/64-bit IEEE float, mono/multi-channel), raw 16 kHz PCM (`pcm_s16le` /
//! `pcm_f32le`), optional compressed container decoding via `afconvert`/`ffmpeg`,
//! windowed-sinc resampling to 16 kHz mono, and exact HuggingFace
//! `WhisperFeatureExtractor` (Slaney 128-bin) log-mel spectrogram extraction.

use std::f64::consts::PI;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// Canonical sample rate expected by Qwen3-ASR (`16 kHz`).
pub const QWEN3_ASR_SAMPLE_RATE: u32 = 16_000;
/// Minimum audio length padded for very short chunks (0.5 s @ 16 kHz).
pub const MIN_ASR_SAMPLES: usize = 8_000;
/// Default maximum single-chunk audio duration before low-energy splitting (30 s).
pub const DEFAULT_MAX_CHUNK_SECS: f32 = 30.0;

static TMP_AUDIO_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Configuration matching `preprocessor_config.json` (`WhisperFeatureExtractor`).
#[derive(Clone, Debug)]
pub struct LogMelConfig {
    pub sampling_rate: u32,
    pub n_fft: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub min_freq: f64,
    pub max_freq: f64,
}

impl Default for LogMelConfig {
    fn default() -> Self {
        Self::qwen3_asr()
    }
}

impl LogMelConfig {
    /// Exact defaults from `Qwen/Qwen3-ASR-0.6B` & `Qwen/Qwen3-ASR-1.7B` `preprocessor_config.json`.
    pub fn qwen3_asr() -> Self {
        Self {
            sampling_rate: QWEN3_ASR_SAMPLE_RATE,
            n_fft: 400,
            hop_length: 160,
            n_mels: 128,
            min_freq: 0.0,
            max_freq: 8_000.0,
        }
    }

    /// Parse `preprocessor_config.json` from a Qwen3-ASR model directory (falling back to defaults).
    pub fn from_model_dir(model_dir: &Path) -> Self {
        let mut cfg = Self::qwen3_asr();
        let path = model_dir.join("preprocessor_config.json");
        if let Ok(raw) = std::fs::read_to_string(&path)
            && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
        {
            if let Some(sr) = v.get("sampling_rate").and_then(|x| x.as_u64()) {
                cfg.sampling_rate = sr as u32;
            }
            if let Some(n_fft) = v.get("n_fft").and_then(|x| x.as_u64()) {
                cfg.n_fft = n_fft as usize;
            }
            if let Some(hop) = v.get("hop_length").and_then(|x| x.as_u64()) {
                cfg.hop_length = hop as usize;
            }
            if let Some(mels) = v.get("feature_size").and_then(|x| x.as_u64()) {
                cfg.n_mels = mels as usize;
            }
            cfg.max_freq = (cfg.sampling_rate as f64) * 0.5;
        }
        cfg
    }
}

/// Extracted log-mel spectrogram in `[n_mels, n_frames]` row-major layout.
#[derive(Clone, Debug)]
pub struct MelSpectrogram {
    pub n_mels: usize,
    pub n_frames: usize,
    /// Row-major `[n_mels, n_frames]`: bin `m`, frame `t` lives at `data[m * n_frames + t]`.
    pub data: Vec<f32>,
}

/// Decoded audio payload normalized to 16 kHz mono float32 in `[-1.0, 1.0]`.
#[derive(Clone, Debug)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    #[allow(dead_code)]
    pub sample_rate: u32,
    #[allow(dead_code)]
    pub orig_sample_rate: u32,
    #[allow(dead_code)]
    pub orig_channels: u16,
}

impl DecodedAudio {
    #[allow(dead_code)]
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.samples.len() as f32 / self.sample_rate as f32
        }
    }
}

/// Exact Qwen3-ASR `_get_feat_extract_output_lengths(input_lengths)` formula.
///
/// Matches `qwen_asr/core/transformers_backend/modeling_qwen3_asr.py`:
/// each full 100-frame (`2 * n_window`) chunk maps to 13 CNN output frames after
/// three stride-2 `Conv2d(k=3, s=2, p=1)` layers, and any remainder `rem = len % 100`
/// undergoes `ceil(ceil(ceil(rem / 2) / 2) / 2)`.
pub fn feat_extract_output_len(input_frames: usize) -> usize {
    if input_frames == 0 {
        return 0;
    }
    let full_chunks = input_frames / 100;
    let rem = input_frames % 100;
    let rem_out = if rem == 0 {
        0
    } else {
        let t1 = (rem - 1) / 2 + 1;
        let t2 = (t1 - 1) / 2 + 1;
        (t2 - 1) / 2 + 1
    };
    full_chunks * 13 + rem_out
}

/// Decode WAV, raw PCM (`pcm_s16le`/`pcm_f32le`), or compressed audio bytes (MP4/M4A/WebM/OGG/MP3/FLAC)
/// into 16 kHz mono float32 samples normalized to `[-1.0, 1.0]`.
pub fn decode_audio_bytes(
    bytes: &[u8],
    format_hint: Option<&str>,
    sample_rate_hint: Option<u32>,
    channels_hint: Option<u16>,
) -> Result<DecodedAudio, String> {
    if bytes.is_empty() {
        return Err("Audio payload is empty".to_string());
    }
    let fmt = format_hint
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches('.')
        .to_string();

    let (raw_samples, orig_sr, orig_ch) = match fmt.as_str() {
        "pcm_s16le" | "s16le" | "pcm16" | "pcm" => {
            let sr = sample_rate_hint.unwrap_or(QWEN3_ASR_SAMPLE_RATE);
            let ch = channels_hint.unwrap_or(1).max(1);
            let samples = decode_pcm_s16le(bytes, ch)?;
            (samples, sr, ch)
        }
        "pcm_f32le" | "f32le" | "pcm32f" | "float32" => {
            let sr = sample_rate_hint.unwrap_or(QWEN3_ASR_SAMPLE_RATE);
            let ch = channels_hint.unwrap_or(1).max(1);
            let samples = decode_pcm_f32le(bytes, ch)?;
            (samples, sr, ch)
        }
        _ => {
            if is_wav_bytes(bytes) || fmt == "wav" || fmt == "wave" {
                decode_wav_bytes(bytes)?
            } else {
                decode_via_external_tool(bytes, &fmt)?
            }
        }
    };

    let mut mono = if orig_sr != QWEN3_ASR_SAMPLE_RATE {
        resample_sinc(&raw_samples, orig_sr, QWEN3_ASR_SAMPLE_RATE)
    } else {
        raw_samples
    };
    normalize_audio_range(&mut mono);

    Ok(DecodedAudio {
        samples: mono,
        sample_rate: QWEN3_ASR_SAMPLE_RATE,
        orig_sample_rate: orig_sr,
        orig_channels: orig_ch,
    })
}

/// Decode an audio file on disk into 16 kHz mono float32 samples.
pub fn decode_audio_file(path: &Path) -> Result<DecodedAudio, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed reading audio file {}: {e}", path.display()))?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    decode_audio_bytes(&bytes, ext.as_deref(), None, None)
}

#[inline]
pub fn is_wav_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
}

/// Decode raw interleaved signed 16-bit little-endian PCM to mono `f32`.
pub fn decode_pcm_s16le(bytes: &[u8], channels: u16) -> Result<Vec<f32>, String> {
    let ch = channels.max(1) as usize;
    let frame_bytes = ch * 2;
    if bytes.len() < frame_bytes {
        return Err("PCM s16le payload shorter than one audio frame".to_string());
    }
    let n_frames = bytes.len() / frame_bytes;
    let inv_ch = 1.0f32 / (ch as f32 * 32768.0f32);
    let mut out = Vec::with_capacity(n_frames);
    for frame in bytes[..n_frames * frame_bytes].chunks_exact(frame_bytes) {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]) as f32;
            acc += s;
        }
        out.push(acc * inv_ch);
    }
    Ok(out)
}

/// Decode raw interleaved 32-bit little-endian IEEE float PCM to mono `f32`.
pub fn decode_pcm_f32le(bytes: &[u8], channels: u16) -> Result<Vec<f32>, String> {
    let ch = channels.max(1) as usize;
    let frame_bytes = ch * 4;
    if bytes.len() < frame_bytes {
        return Err("PCM f32le payload shorter than one audio frame".to_string());
    }
    let n_frames = bytes.len() / frame_bytes;
    let inv_ch = 1.0f32 / ch as f32;
    let mut out = Vec::with_capacity(n_frames);
    for frame in bytes[..n_frames * frame_bytes].chunks_exact(frame_bytes) {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let off = c * 4;
            let v = f32::from_le_bytes([frame[off], frame[off + 1], frame[off + 2], frame[off + 3]]);
            acc += if v.is_finite() { v } else { 0.0 };
        }
        out.push(acc * inv_ch);
    }
    Ok(out)
}

/// Decode standard RIFF/WAVE bytes (PCM 8/16/24/32-bit, IEEE float 32/64-bit, EXTENSIBLE)
/// into mono `f32` samples along with `(orig_sample_rate, orig_channels)`.
pub fn decode_wav_bytes(bytes: &[u8]) -> Result<(Vec<f32>, u32, u16), String> {
    if !is_wav_bytes(bytes) {
        return Err("Invalid WAV header (missing RIFF/WAVE magic)".to_string());
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: u16 = 0;
    let mut sample_rate: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        let available = bytes.len().saturating_sub(pos);
        // Streaming WAVs occasionally put 0xFFFF_FFFF in `data` chunk length; clamp to remaining bytes.
        let eff_size = if chunk_id == b"data" && chunk_size > available {
            available
        } else if chunk_size > available {
            return Err(format!(
                "Truncated WAV chunk `{}` (declared {} bytes, only {} remaining)",
                String::from_utf8_lossy(chunk_id),
                chunk_size,
                available
            ));
        } else {
            chunk_size
        };
        let payload = &bytes[pos..pos + eff_size];
        if chunk_id == b"fmt " {
            if payload.len() < 16 {
                return Err("WAV `fmt ` chunk shorter than 16 bytes".to_string());
            }
            let mut fmt_tag = u16::from_le_bytes([payload[0], payload[1]]);
            channels = u16::from_le_bytes([payload[2], payload[3]]);
            sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);
            // WAVE_FORMAT_EXTENSIBLE (0xFFFE): real subformat tag is at bytes 24..26.
            if fmt_tag == 0xFFFE && payload.len() >= 26 {
                fmt_tag = u16::from_le_bytes([payload[24], payload[25]]);
            }
            audio_format = Some(fmt_tag);
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
        }
        // RIFF chunks are word-aligned (padded with 1 byte if chunk_size is odd).
        pos = pos.saturating_add(eff_size);
        if (eff_size & 1) == 1 && pos < bytes.len() {
            pos += 1;
        }
    }

    let fmt_tag = audio_format.ok_or("WAV missing `fmt ` chunk")?;
    let data = data_slice.ok_or("WAV missing `data` chunk")?;
    if channels == 0 || sample_rate == 0 {
        return Err(format!(
            "Invalid WAV format parameters: channels={channels}, sample_rate={sample_rate}"
        ));
    }

    let ch = channels as usize;
    let inv_ch = 1.0f32 / ch as f32;
    let samples = match (fmt_tag, bits_per_sample) {
        (1, 8) => {
            let n_frames = data.len() / ch;
            let mut out = Vec::with_capacity(n_frames);
            for frame in data[..n_frames * ch].chunks_exact(ch) {
                let mut acc = 0.0f32;
                for &b in frame {
                    acc += (b as f32 - 128.0) / 128.0;
                }
                out.push(acc * inv_ch);
            }
            out
        }
        (1, 16) => decode_pcm_s16le(data, channels)?,
        (1, 24) => {
            let fb = ch * 3;
            let n_frames = data.len() / fb;
            let mut out = Vec::with_capacity(n_frames);
            for frame in data[..n_frames * fb].chunks_exact(fb) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let b0 = frame[c * 3] as u32;
                    let b1 = frame[c * 3 + 1] as u32;
                    let b2 = frame[c * 3 + 2] as u32;
                    let mut v = b0 | (b1 << 8) | (b2 << 16);
                    if (v & 0x0080_0000) != 0 {
                        v |= 0xFF00_0000;
                    }
                    acc += (v as i32) as f32 / 8_388_608.0;
                }
                out.push(acc * inv_ch);
            }
            out
        }
        (1, 32) => {
            let fb = ch * 4;
            let n_frames = data.len() / fb;
            let mut out = Vec::with_capacity(n_frames);
            for frame in data[..n_frames * fb].chunks_exact(fb) {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = c * 4;
                    let v = i32::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                    ]);
                    acc += v as f32 / 2_147_483_648.0;
                }
                out.push(acc * inv_ch);
            }
            out
        }
        (3, 32) => decode_pcm_f32le(data, channels)?,
        (3, 64) => {
            let fb = ch * 8;
            let n_frames = data.len() / fb;
            let mut out = Vec::with_capacity(n_frames);
            for frame in data[..n_frames * fb].chunks_exact(fb) {
                let mut acc = 0.0f64;
                for c in 0..ch {
                    let off = c * 8;
                    let v = f64::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                        frame[off + 4],
                        frame[off + 5],
                        frame[off + 6],
                        frame[off + 7],
                    ]);
                    acc += if v.is_finite() { v } else { 0.0 };
                }
                out.push((acc / ch as f64) as f32);
            }
            out
        }
        _ => {
            return Err(format!(
                "Unsupported WAV encoding: format_tag={fmt_tag}, bits_per_sample={bits_per_sample}"
            ));
        }
    };

    Ok((samples, sample_rate, channels))
}

struct TempFileGuard(std::path::PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct ChildKillGuard(Option<std::process::Child>);
impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Run an external audio converter subprocess with a strict 15s timeout and kill-on-drop safety.
fn run_converter_bounded(program: &str, args: &[&str]) -> Result<std::process::Output, String> {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Failed spawning `{program}`: {e}"))?;
    let mut guard = ChildKillGuard(Some(child));
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if let Some(ref mut c) = guard.0 {
            match c.try_wait() {
                Ok(Some(_status)) => {
                    let done_child = guard.0.take().ok_or("converter child missing")?;
                    return done_child
                        .wait_with_output()
                        .map_err(|e| format!("Failed collecting `{program}` output: {e}"));
                }
                Ok(None) => {
                    if Instant::now() >= deadline {
                        // Drop guard kills and reaps the child.
                        return Err(format!("`{program}` timed out after 15s"));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(format!("Failed polling `{program}`: {e}")),
            }
        } else {
            return Err(format!("`{program}` process handle missing"));
        }
    }
}

/// Fallback decoder for compressed containers (MP4/M4A/WebM/OGG/MP3/FLAC/AAC/Opus)
/// using macOS `afconvert` (when available) or `ffmpeg` with bounded 15s timeout & kill-on-drop.
fn decode_via_external_tool(bytes: &[u8], ext: &str) -> Result<(Vec<f32>, u32, u16), String> {
    let seq = TMP_AUDIO_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let safe_ext = if !ext.is_empty() && ext.chars().all(|c| c.is_ascii_alphanumeric()) {
        ext
    } else {
        "bin"
    };
    let tmp_dir = std::env::temp_dir();
    let in_path = tmp_dir.join(format!("sinter-audio-in-{pid}-{seq}.{safe_ext}"));
    let out_path = tmp_dir.join(format!("sinter-audio-out-{pid}-{seq}.wav"));
    let _in_guard = TempFileGuard(in_path.clone());
    let _out_guard = TempFileGuard(out_path.clone());

    std::fs::write(&in_path, bytes)
        .map_err(|e| format!("Failed writing temp audio file: {e}"))?;

    let in_str = in_path.to_str().unwrap_or("");
    let out_str = out_path.to_str().unwrap_or("");

    // Try macOS native `afconvert` first for CoreAudio containers (m4a, mp4, aac, mp3, flac, caf, aiff).
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = run_converter_bounded(
            "/usr/bin/afconvert",
            &["-f", "WAVE", "-d", "LEI16@16000", "-c", "1", in_str, out_str],
        ) && out.status.success()
            && out_path.is_file()
        {
            let wav = std::fs::read(&out_path)
                .map_err(|e| format!("Failed reading afconvert output: {e}"))?;
            return decode_wav_bytes(&wav);
        }
    }

    // Fallback to `ffmpeg` (handles webm, ogg/opus, mp4, m4a, mp3, flac cross-platform).
    let ff_out = run_converter_bounded(
        "ffmpeg",
        &[
            "-y",
            "-v",
            "error",
            "-i",
            in_str,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            out_str,
        ],
    )
    .map_err(|e| format!("Audio format `{safe_ext}` requires `afconvert` or `ffmpeg`: {e}"))?;
    if !ff_out.status.success() || !out_path.is_file() {
        let stderr = String::from_utf8_lossy(&ff_out.stderr);
        return Err(format!(
            "Failed decoding `{safe_ext}` audio via ffmpeg: {}",
            stderr.trim()
        ));
    }
    let wav = std::fs::read(&out_path)
        .map_err(|e| format!("Failed reading ffmpeg WAV output: {e}"))?;
    decode_wav_bytes(&wav)
}

/// Encode mono float32 samples into a standard 16-bit PCM WAV byte buffer.
#[allow(dead_code)]
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let q = (clamped * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

/// Anti-aliased Blackman-windowed sinc resampler from `src_sr` to `dst_sr`.
pub fn resample_sinc(input: &[f32], src_sr: u32, dst_sr: u32) -> Vec<f32> {
    if input.is_empty() || src_sr == 0 || dst_sr == 0 {
        return Vec::new();
    }
    if src_sr == dst_sr {
        return input.to_vec();
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let half_taps: isize = 16;
    let half_width = (half_taps as f64) / cutoff;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let k_start = (center - half_width).ceil() as isize;
        let k_end = (center + half_width).floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in k_start..=k_end {
            if k < 0 || (k as usize) >= input.len() {
                continue;
            }
            let x = center - (k as f64);
            let ax = x.abs();
            if ax >= half_width {
                continue;
            }
            // Blackman window over [-half_width, half_width]
            let u = 0.5 * (1.0 + x / half_width);
            let win = 0.42 - 0.5 * (2.0 * PI * u).cos() + 0.08 * (4.0 * PI * u).cos();
            let sx = cutoff * x;
            let sinc = if sx.abs() < 1e-12 {
                1.0
            } else {
                let p = PI * sx;
                p.sin() / p
            };
            let w = sinc * win;
            acc += (input[k as usize] as f64) * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}

/// Conservative range normalization matching `qwen_asr/inference/utils.py::float_range_normalize`.
pub fn normalize_audio_range(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let mut peak = 0.0f32;
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        } else {
            peak = peak.max(s.abs());
        }
    }
    if peak > 1.0 {
        let inv = 1.0 / peak;
        for s in samples.iter_mut() {
            *s = (*s * inv).clamp(-1.0, 1.0);
        }
    } else {
        for s in samples.iter_mut() {
            *s = s.clamp(-1.0, 1.0);
        }
    }
}

/// Split long 16 kHz audio at low-energy boundaries into chunks `<= max_chunk_secs`
/// (matching `qwen_asr/inference/utils.py::split_audio_into_chunks`).
pub fn split_audio_into_chunks(
    samples: &[f32],
    sample_rate: u32,
    max_chunk_secs: f32,
) -> Vec<(Vec<f32>, f32)> {
    if samples.is_empty() {
        return Vec::new();
    }
    let sr = sample_rate.max(1) as usize;
    let max_len = ((max_chunk_secs.max(1.0)) * sr as f32) as usize;
    if samples.len() <= max_len {
        let mut chunk = samples.to_vec();
        if chunk.len() < MIN_ASR_SAMPLES {
            chunk.resize(MIN_ASR_SAMPLES, 0.0);
        }
        return vec![(chunk, 0.0)];
    }

    let expand = 5 * sr;
    let win = ((0.1 * sr as f32) as usize).max(4);
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut offset_sec = 0.0f32;

    while samples.len() - start > max_len {
        let cut = start + max_len;
        let left = cut.saturating_sub(expand).max(start);
        let right = (cut + expand).min(samples.len());
        let boundary = if right - left <= win {
            cut
        } else {
            let seg = &samples[left..right];
            let mut running = 0.0f32;
            for &s in &seg[..win] {
                running += s.abs();
            }
            let mut best_sum = running;
            let mut best_pos = 0usize;
            for i in 1..=(seg.len() - win) {
                running += seg[i + win - 1].abs() - seg[i - 1].abs();
                if running < best_sum {
                    best_sum = running;
                    best_pos = i;
                }
            }
            let mut inner_idx = 0usize;
            let mut inner_min = f32::INFINITY;
            for (j, &s) in seg[best_pos..best_pos + win].iter().enumerate() {
                let a = s.abs();
                if a < inner_min {
                    inner_min = a;
                    inner_idx = j;
                }
            }
            (left + best_pos + inner_idx).clamp(start + 1, samples.len())
        };

        let mut chunk = samples[start..boundary].to_vec();
        if chunk.len() < MIN_ASR_SAMPLES {
            chunk.resize(MIN_ASR_SAMPLES, 0.0);
        }
        out.push((chunk, offset_sec));
        offset_sec += (boundary - start) as f32 / sr as f32;
        start = boundary;
    }

    if start < samples.len() {
        let mut tail = samples[start..].to_vec();
        if tail.len() < MIN_ASR_SAMPLES {
            tail.resize(MIN_ASR_SAMPLES, 0.0);
        }
        out.push((tail, offset_sec));
    }
    out
}

#[inline]
fn hertz_to_mel_slaney(freq: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / (6.4f64).ln();
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

#[inline]
fn mel_to_hertz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = (6.4f64).ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Build the Slaney-normalized triangular mel filterbank matching HuggingFace
/// `transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney")`.
///
/// Returned matrix has shape `[n_mels, n_fft / 2 + 1]` row-major (`f64`).
pub fn build_slaney_mel_filterbank(cfg: &LogMelConfig) -> Vec<f64> {
    let n_bins = cfg.n_fft / 2 + 1;
    let n_mels = cfg.n_mels;
    let mel_min = hertz_to_mel_slaney(cfg.min_freq);
    let mel_max = hertz_to_mel_slaney(cfg.max_freq);

    let mut filter_freqs = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = (i as f64) / ((n_mels + 1) as f64);
        filter_freqs.push(mel_to_hertz_slaney(mel_min + frac * (mel_max - mel_min)));
    }

    let nyquist = (cfg.sampling_rate / 2) as f64;
    let mut fft_freqs = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        let frac = if n_bins > 1 {
            (k as f64) / ((n_bins - 1) as f64)
        } else {
            0.0
        };
        fft_freqs.push(frac * nyquist);
    }

    let mut fb = vec![0.0f64; n_mels * n_bins];
    for m in 0..n_mels {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let left_diff = f_center - f_left;
        let right_diff = f_right - f_center;
        let enorm = 2.0 / (f_right - f_left);
        for (k, &fk) in fft_freqs.iter().enumerate() {
            let down = (fk - f_left) / left_diff;
            let up = (f_right - fk) / right_diff;
            let w = down.min(up).max(0.0) * enorm;
            fb[m * n_bins + k] = w;
        }
    }
    fb
}

/// Precomputed reusable extractor for zero-recomputation Whisper / Qwen3-ASR log-mel spectrograms.
pub struct LogMelExtractor {
    pub cfg: LogMelConfig,
    /// Periodic Hann window of length `n_fft`.
    window: Vec<f64>,
    /// Slaney mel filterbank `[n_mels, n_bins]` stored as sparse non-zero `(bin, weight)` runs
    /// so mel projection is ~12x faster than a dense `128 x 201` dot product!
    mel_sparse: Vec<Vec<(usize, f64)>>,
    /// Precomputed twiddle tables for exact mixed-radix FFT of length `n_fft` (fast path for 400 = 16 * 25).
    fft_plan: FftPlan,
}

struct Fast400Tables {
    /// Twiddles `exp(-2*pi*i * r * k / 400)` for `r in 0..16, k in 0..25`.
    tw_re: [[f64; 25]; 16],
    tw_im: [[f64; 25]; 16],
    /// 25-point DFT cos/sin table (`5x5` or direct 25x25 — 625 ops, cache-resident!).
    w25_re: [[f64; 25]; 25],
    w25_im: [[f64; 25]; 25],
    /// 16-point radix-2 FFT twiddles.
    w16_re: [f64; 8],
    w16_im: [f64; 8],
}

// universal-law:stateless(immutable precomputed FFT twiddle plan)
enum FftPlan {
    /// Fast Cooley-Tukey factorization `N = 16 * 25 = 400` (Whisper / Qwen3-ASR standard).
    Fast400(Box<Fast400Tables>),
    /// General exact real-input DFT for arbitrary `n_fft`.
    GeneralDft {
        n_fft: usize,
        cos_tbl: Vec<f64>, // [n_bins * n_fft]
        sin_tbl: Vec<f64>, // [n_bins * n_fft]
    },
}

impl FftPlan {
    fn new(n_fft: usize) -> Self {
        if n_fft == 400 {
            let mut tw_re = [[0.0f64; 25]; 16];
            let mut tw_im = [[0.0f64; 25]; 16];
            for r in 0..16 {
                for k in 0..25 {
                    let ang = -2.0 * PI * ((r * k) as f64) / 400.0;
                    tw_re[r][k] = ang.cos();
                    tw_im[r][k] = ang.sin();
                }
            }
            let mut w25_re = [[0.0f64; 25]; 25];
            let mut w25_im = [[0.0f64; 25]; 25];
            for k in 0..25 {
                for n in 0..25 {
                    let ang = -2.0 * PI * ((k * n) as f64) / 25.0;
                    w25_re[k][n] = ang.cos();
                    w25_im[k][n] = ang.sin();
                }
            }
            let mut w16_re = [0.0f64; 8];
            let mut w16_im = [0.0f64; 8];
            for k in 0..8 {
                let ang = -2.0 * PI * (k as f64) / 16.0;
                w16_re[k] = ang.cos();
                w16_im[k] = ang.sin();
            }
            Self::Fast400(Box::new(Fast400Tables {
                tw_re,
                tw_im,
                w25_re,
                w25_im,
                w16_re,
                w16_im,
            }))
        } else {
            let n_bins = n_fft / 2 + 1;
            let mut cos_tbl = vec![0.0f64; n_bins * n_fft];
            let mut sin_tbl = vec![0.0f64; n_bins * n_fft];
            for k in 0..n_bins {
                for n in 0..n_fft {
                    let ang = 2.0 * PI * ((k * n) as f64) / (n_fft as f64);
                    cos_tbl[k * n_fft + n] = ang.cos();
                    sin_tbl[k * n_fft + n] = -ang.sin();
                }
            }
            Self::GeneralDft {
                n_fft,
                cos_tbl,
                sin_tbl,
            }
        }
    }

    /// Compute one-sided power spectrum `|RFFT(x)|^2` into `power_out[0..n_fft/2 + 1]`.
    fn rfft_power(&self, x: &[f64], power_out: &mut [f64]) {
        match self {
            Self::Fast400(tbl) => {
                let Fast400Tables {
                    tw_re,
                    tw_im,
                    w25_re,
                    w25_im,
                    w16_re,
                    w16_im,
                } = tbl.as_ref();
                // Cooley-Tukey N = N1 * N2 = 16 * 25:
                // X[k1 + 16*k2] = sum_{r=0..15} (sum_{m=0..24} x[r + 16*m] W_25^{m*k2}) W_400^{r*k2} W_16^{r*k1}
                // Step 1: 16 real-input 25-point DFTs -> t_re[r][k2], t_im[r][k2], then multiply by W_400^{r*k2}
                let mut stage_re = [[0.0f64; 16]; 25];
                let mut stage_im = [[0.0f64; 16]; 25];
                for r in 0..16 {
                    let mut col = [0.0f64; 25];
                    for m in 0..25 {
                        col[m] = x[r + 16 * m];
                    }
                    // Real-input 25-pt DFT is conjugate-symmetric: k2=0 is real, k2=1..=12 mirrors 25-k2!
                    let mut s0 = 0.0f64;
                    for &v in &col {
                        s0 += v;
                    }
                    stage_re[0][r] = s0;
                    stage_im[0][r] = 0.0;
                    for k2 in 1..=12 {
                        let mut re = 0.0f64;
                        let mut im = 0.0f64;
                        let wr = &w25_re[k2];
                        let wi = &w25_im[k2];
                        for m in 0..25 {
                            let v = col[m];
                            re += v * wr[m];
                            im += v * wi[m];
                        }
                        // k2
                        let tr = tw_re[r][k2];
                        let ti = tw_im[r][k2];
                        stage_re[k2][r] = re * tr - im * ti;
                        stage_im[k2][r] = re * ti + im * tr;
                        // 25 - k2 (conjugate of 25-pt DFT output)
                        let mk2 = 25 - k2;
                        let tr2 = tw_re[r][mk2];
                        let ti2 = tw_im[r][mk2];
                        stage_re[mk2][r] = re * tr2 + im * ti2;
                        stage_im[mk2][r] = re * ti2 - im * tr2;
                    }
                }

                // Step 2: 25 complex 16-point radix-2 FFTs -> collect bins `bin = k2 + 25 * k1 <= 200`
                // since (r + 16*m)*(k2 + 25*k1) = r*k2 + 25*r*k1 + 16*m*k2 + 400*m*k1.
                const BITREV16: [usize; 16] =
                    [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
                for k2 in 0..25 {
                    let mut a_re = [0.0f64; 16];
                    let mut a_im = [0.0f64; 16];
                    for i in 0..16 {
                        let br = BITREV16[i];
                        a_re[i] = stage_re[k2][br];
                        a_im[i] = stage_im[k2][br];
                    }
                    // Stage len = 2, 4, 8, 16
                    let mut half = 1usize;
                    let mut step = 8usize;
                    while half < 16 {
                        let len = half * 2;
                        let mut base = 0usize;
                        while base < 16 {
                            for j in 0..half {
                                let wr = w16_re[j * step];
                                let wi = w16_im[j * step];
                                let u_re = a_re[base + j];
                                let u_im = a_im[base + j];
                                let v_re = a_re[base + j + half];
                                let v_im = a_im[base + j + half];
                                let t_re = v_re * wr - v_im * wi;
                                let t_im = v_re * wi + v_im * wr;
                                a_re[base + j] = u_re + t_re;
                                a_im[base + j] = u_im + t_im;
                                a_re[base + j + half] = u_re - t_re;
                                a_im[base + j + half] = u_im - t_im;
                            }
                            base += len;
                        }
                        half = len;
                        step >>= 1;
                    }
                    for k1 in 0..=8 {
                        let bin = k2 + 25 * k1;
                        if bin <= 200 {
                            power_out[bin] = a_re[k1] * a_re[k1] + a_im[k1] * a_im[k1];
                        }
                    }
                }
            }
            Self::GeneralDft {
                n_fft,
                cos_tbl,
                sin_tbl,
            } => {
                let n = *n_fft;
                let n_bins = n / 2 + 1;
                for k in 0..n_bins {
                    let c_row = &cos_tbl[k * n..(k + 1) * n];
                    let s_row = &sin_tbl[k * n..(k + 1) * n];
                    let mut re = 0.0f64;
                    let mut im = 0.0f64;
                    for i in 0..n {
                        re += x[i] * c_row[i];
                        im += x[i] * s_row[i];
                    }
                    power_out[k] = re * re + im * im;
                }
            }
        }
    }
}

impl LogMelExtractor {
    pub fn new(cfg: LogMelConfig) -> Self {
        let mut window = Vec::with_capacity(cfg.n_fft);
        for i in 0..cfg.n_fft {
            // Periodic Hann window: np.hanning(n_fft + 1)[:-1] = 0.5 * (1 - cos(2*pi*i / n_fft))
            window.push(0.5 * (1.0 - (2.0 * PI * (i as f64) / (cfg.n_fft as f64)).cos()));
        }
        let n_bins = cfg.n_fft / 2 + 1;
        let fb = build_slaney_mel_filterbank(&cfg);
        let mut mel_sparse = Vec::with_capacity(cfg.n_mels);
        for m in 0..cfg.n_mels {
            let mut entries = Vec::new();
            for k in 0..n_bins {
                let w = fb[m * n_bins + k];
                if w > 0.0 {
                    entries.push((k, w));
                }
            }
            mel_sparse.push(entries);
        }
        let fft_plan = FftPlan::new(cfg.n_fft);
        Self {
            cfg,
            window,
            mel_sparse,
            fft_plan,
        }
    }

    /// Extract exact Whisper / Qwen3-ASR log-mel spectrogram `[n_mels, n_frames]` from 16 kHz mono audio.
    pub fn extract(&self, waveform: &[f32]) -> Result<MelSpectrogram, String> {
        if waveform.is_empty() {
            return Err("Cannot compute log-mel spectrogram of empty waveform".to_string());
        }
        let n_fft = self.cfg.n_fft;
        let hop = self.cfg.hop_length;
        let n_mels = self.cfg.n_mels;
        let n_bins = n_fft / 2 + 1;
        let pad = n_fft / 2;

        // Centered reflect padding (matching torch.stft(..., center=True, pad_mode="reflect")).
        let n_in = waveform.len();
        let padded_len = n_in + 2 * pad;
        let mut padded = Vec::with_capacity(padded_len);

        let reflect_idx = |idx: isize, len: usize| -> usize {
            if len <= 1 {
                return 0;
            }
            let max_i = (len - 1) as isize;
            let mut p = idx;
            while p < 0 || p > max_i {
                if p < 0 {
                    p = -p;
                }
                if p > max_i {
                    p = 2 * max_i - p;
                }
            }
            p as usize
        };

        for i in 0..pad {
            let src = reflect_idx((i as isize) - (pad as isize), n_in);
            padded.push(waveform[src] as f64);
        }
        for &s in waveform {
            padded.push(s as f64);
        }
        for i in 0..pad {
            let src = reflect_idx((n_in + i) as isize, n_in);
            padded.push(waveform[src] as f64);
        }

        let stft_frames = if padded_len >= n_fft {
            1 + (padded_len - n_fft) / hop
        } else {
            0
        };
        // WhisperFeatureExtractor drops the trailing frame (`log_spec = log_spec[:, :-1]`),
        // producing exactly `waveform.len() / hop_length` frames.
        let n_frames = stft_frames.saturating_sub(1);
        if n_frames == 0 {
            return Err(format!(
                "Audio waveform too short ({} samples) to form a single mel frame (hop={hop})",
                waveform.len()
            ));
        }

        let mut data = vec![0.0f32; n_mels * n_frames];
        let mut frame_buf = vec![0.0f64; n_fft];
        let mut power = vec![0.0f64; n_bins];
        let mut max_log = f64::NEG_INFINITY;

        for t in 0..n_frames {
            let start = t * hop;
            for i in 0..n_fft {
                frame_buf[i] = padded[start + i] * self.window[i];
            }
            self.fft_plan.rfft_power(&frame_buf, &mut power);

            for (m, sparse) in self.mel_sparse.iter().enumerate() {
                let mut e = 0.0f64;
                for &(k, w) in sparse {
                    e += power[k] * w;
                }
                let log_val = e.max(1e-10).log10();
                if log_val > max_log {
                    max_log = log_val;
                }
                data[m * n_frames + t] = log_val as f32;
            }
        }

        let floor_val = (max_log - 8.0) as f32;
        for v in &mut data {
            let clamped = (*v).max(floor_val);
            *v = (clamped + 4.0) * 0.25;
        }

        Ok(MelSpectrogram {
            n_mels,
            n_frames,
            data,
        })
    }
}

/// Convenience one-shot helper computing the default Qwen3-ASR 128-bin log-mel spectrogram.
#[allow(dead_code)]
pub fn compute_qwen3_asr_log_mel(waveform_16k: &[f32]) -> Result<MelSpectrogram, String> {
    let ext = LogMelExtractor::new(LogMelConfig::qwen3_asr());
    ext.extract(waveform_16k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_pcm16_pcm32f_and_stereo_downmix_decode_cleanly() {
        // 1. Mono PCM16 roundtrip
        let src: Vec<f32> = (0..1600)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16000.0).sin())
            .collect();
        let wav = encode_wav_pcm16(&src, 16_000);
        let dec = decode_audio_bytes(&wav, Some("wav"), None, None).expect("decode mono wav");
        assert_eq!(dec.sample_rate, 16_000);
        assert_eq!(dec.orig_channels, 1);
        assert_eq!(dec.samples.len(), src.len());
        let max_err = src
            .iter()
            .zip(&dec.samples)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "PCM16 roundtrip error too high: {max_err}");

        // 2. Raw PCM s16le stereo downmix -> exact mean of L (+0.5) and R (-0.25) = +0.125
        let mut stereo_raw = Vec::new();
        for _ in 0..100 {
            stereo_raw.extend_from_slice(&(16384i16).to_le_bytes()); // +0.5
            stereo_raw.extend_from_slice(&(-8192i16).to_le_bytes()); // -0.25
        }
        let dec_st = decode_audio_bytes(&stereo_raw, Some("pcm_s16le"), Some(16_000), Some(2))
            .expect("decode stereo pcm_s16le");
        assert_eq!(dec_st.samples.len(), 100);
        assert!((dec_st.samples[0] - 0.125).abs() < 1e-4);

        // 3. Raw PCM f32le
        let mut f32_raw = Vec::new();
        for i in 0..64 {
            f32_raw.extend_from_slice(&((i as f32 / 64.0) - 0.5).to_le_bytes());
        }
        let dec_f32 = decode_audio_bytes(&f32_raw, Some("pcm_f32le"), Some(16_000), Some(1))
            .expect("decode pcm_f32le");
        assert_eq!(dec_f32.samples.len(), 64);
        assert!((dec_f32.samples[32] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn resampler_48khz_to_16khz_preserves_tone_frequency() {
        // Generate 0.25 s of 440 Hz tone at 48 kHz and resample to 16 kHz.
        let sr_in = 48_000u32;
        let n_in = 12_000usize;
        let wav_48k: Vec<f32> = (0..n_in)
            .map(|i| 0.7 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / (sr_in as f32)).sin())
            .collect();
        let wav_16k = resample_sinc(&wav_48k, sr_in, 16_000);
        assert_eq!(wav_16k.len(), 4_000);

        // Compare interior samples (away from boundary transient) against analytic 440 Hz @ 16 kHz.
        let mut max_err = 0.0f32;
        for (i, &sample) in wav_16k.iter().enumerate().take(3900).skip(100) {
            let expected = 0.7 * (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 16_000.0).sin();
            max_err = max_err.max((sample - expected).abs());
        }
        assert!(
            max_err < 1e-3,
            "48kHz->16kHz windowed-sinc resampler error too high: {max_err}"
        );
    }

    #[test]
    fn qwen3_asr_log_mel_matches_python_whisper_reference() {
        // Deterministic 0.5 s multi-tone signal verified against Python HuggingFace
        // `WhisperFeatureExtractor(feature_size=128, n_fft=400, hop_length=160, sampling_rate=16000)`.
        let wav: Vec<f32> = (0..8000)
            .map(|i| {
                let t = (i as f32) / 16_000.0;
                0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 1320.0 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 3500.0 * t).cos()
            })
            .collect();

        let mel = compute_qwen3_asr_log_mel(&wav).expect("compute log-mel");
        assert_eq!(mel.n_mels, 128);
        assert_eq!(mel.n_frames, 50);

        let min_v = mel.data.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = mel.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_v: f64 = mel.data.iter().map(|&x| x as f64).sum();
        let mean_v = sum_v / (mel.data.len() as f64);

        // Reference values from Python WhisperFeatureExtractor (tolerance < 1e-4):
        assert!((min_v - (-0.563_099f32)).abs() < 1e-4, "min mismatch: {min_v}");
        assert!((max_v - 1.436_901f32).abs() < 1e-4, "max mismatch: {max_v}");
        assert!((mean_v - (-0.339_173_88f64)).abs() < 1e-4, "mean mismatch: {mean_v}");

        let expected_pts: &[(usize, usize, f32)] = &[
            (0, 0, 0.898_852_8),
            (10, 0, 0.966_715_4),
            (25, 5, -0.563_099),
            (45, 10, -0.563_099),
            (70, 25, -0.563_099),
            (100, 40, -0.563_099),
            (127, 49, -0.237_157_9),
        ];
        for &(m, f, exp) in expected_pts {
            let got = mel.data[m * mel.n_frames + f];
            assert!(
                (got - exp).abs() < 1e-4,
                "mel[{m}][{f}] mismatch: got={got:.7}, expected={exp:.7}"
            );
        }

        // Cross-check Fast400 Cooley-Tukey FFT against GeneralDft to < 1e-6!
        let general = FftPlan::GeneralDft {
            n_fft: 400,
            cos_tbl: {
                let mut v = vec![0.0; 201 * 400];
                for k in 0..201 {
                    for n in 0..400 {
                        v[k * 400 + n] = (2.0 * PI * (k * n) as f64 / 400.0).cos();
                    }
                }
                v
            },
            sin_tbl: {
                let mut v = vec![0.0; 201 * 400];
                for k in 0..201 {
                    for n in 0..400 {
                        v[k * 400 + n] = -(2.0 * PI * (k * n) as f64 / 400.0).sin();
                    }
                }
                v
            },
        };
        let fast = FftPlan::new(400);
        let sample_frame: Vec<f64> = wav[..400].iter().map(|&x| x as f64).collect();
        let mut p_fast = vec![0.0f64; 201];
        let mut p_gen = vec![0.0f64; 201];
        fast.rfft_power(&sample_frame, &mut p_fast);
        general.rfft_power(&sample_frame, &mut p_gen);
        let max_fft_diff = p_fast
            .iter()
            .zip(&p_gen)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_fft_diff < 1e-9,
            "Fast400 FFT diverged from reference DFT: {max_fft_diff}"
        );
    }

    #[test]
    fn feat_extract_output_len_matches_python_qwen3_asr_formula() {
        // Verified against Python:
        //   def _get_feat_extract_output_lengths(x):
        //       r = x % 100
        //       f = (r - 1) // 2 + 1
        //       return ((f - 1) // 2 + 1 - 1) // 2 + 1 + (x // 100) * 13
        let cases: &[(usize, usize)] = &[
            (0, 0),
            (1, 1),
            (2, 1),
            (8, 1),
            (9, 2),
            (50, 7),
            (99, 13),
            (100, 13),
            (101, 14),
            (150, 20),
            (200, 26),
            (500, 65),
            (3000, 390),
        ];
        for &(inp, exp) in cases {
            assert_eq!(
                feat_extract_output_len(inp),
                exp,
                "feat_extract_output_len({inp}) mismatch"
            );
        }
    }
}
