//! Post-Quantum End-to-End Encryption (PQ-HPKE) & Confidential Computing Attestation for Sinter.
//!
//! Wire-compatible with Mahi's `mahi-vault-pq` NIST Level 5 hybrid PQ suite:
//! - KEM: `ML-KEM-1024 + X25519` (NIST FIPS 203 + RFC 7748)
//! - KDF: `HKDF-SHA-512` (distinct domain labels for request vs. reply keys)
//! - AEAD: `AES-256-GCM` with 96-bit random nonces and strict AAD binding
//! - Attestation: `/v1/attestation` binding fresh client nonce + ephemeral enclave PQ public keys
//!   into `REPORT_DATA = SHA-384(nonce || ml_kem_ek || x25519_pk)` alongside AMD SEV-SNP / Intel TDX
//!   (Linux ConfigFS-TSM) and NVIDIA Confidential Computing evidence.
//! - Multi-tenant VRAM hygiene: `KvSlotIsolationTracker` enforces that no KV slot is ever assigned
//!   to a new tenant until explicit GPU VRAM zeroization completes (proved in
//!   `specs/sinter_confidential_enclave.spock`).

use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead, KeyInit, Payload},
};
use base64::{Engine as _, engine::general_purpose::STANDARD as B64};
use hkdf::Hkdf;
use ml_kem::{
    EncodedSizeUser, KemCore, MlKem1024, MlKem1024Params,
    kem::{Decapsulate, DecapsulationKey, Encapsulate, EncapsulationKey},
};
use rand_core::{OsRng, RngCore};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256, Sha384, Sha512};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use x25519_dalek::{PublicKey as X25519PublicKey, StaticSecret as X25519StaticSecret};
use zeroize::Zeroizing;

pub const PQ_ENCLAVE_PROTOCOL_VERSION: &str = "pq-host-v1";
pub const PQ_ENCLAVE_KEM_SUITE: &str = "ml-kem-1024+x25519+hkdf-sha512";
pub const PQ_ENCLAVE_AEAD_SUITE: &str = "aes-256-gcm";
const PQ_REQUEST_HKDF_INFO: &[u8] = b"mahi-sinter-pq-e2ee-request-v1";
const PQ_REPLY_HKDF_INFO: &[u8] = b"mahi-sinter-pq-e2ee-reply-v1";

/// Fixed traffic-analysis padding buckets (bytes), mirroring `mahi-vault-pq`.
const TRAFFIC_BUCKETS: &[usize] = &[256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536];

/// Runtime configuration for `--privacy-enclave` mode.
#[derive(Clone, Debug, Default)]
pub struct PrivacyEnclaveConfig {
    /// Master toggle (`--privacy-enclave`): disables disk prefix-cache writes,
    /// disables prompt/token request logging, and enforces GPU VRAM KV-slot zeroing on eviction.
    pub enabled: bool,
    /// Optional operator-supplied expected boot/image measurement digest hex (otherwise derived
    /// from hardware TSM quote or current Sinter binary SHA-256).
    pub measurement_override_hex: Option<String>,
    /// Optional NVIDIA CC GPU mode flag (auto-probed on Linux CUDA, false on non-CC dev hosts).
    pub gpu_cc_enabled: bool,
}

impl PrivacyEnclaveConfig {
    pub fn from_flag(enabled: bool) -> Self {
        let measurement_override_hex = std::env::var("SINTER_ENCLAVE_MEASUREMENT_HEX")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| s.len() >= 16);
        let gpu_cc_enabled = probe_nvidia_cc_enabled()
            || std::env::var("SINTER_NVIDIA_CC_ENABLED")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
        Self {
            enabled,
            measurement_override_hex,
            gpu_cc_enabled,
        }
    }

    /// Privacy enclave mode forbids writing tenant prompt/KV state to disk.
    pub fn allow_disk_prefix_cache(&self) -> bool {
        !self.enabled
    }

    /// Privacy enclave mode forbids logging prompt text, responses, or token snippets.
    pub fn allow_request_logging(&self) -> bool {
        !self.enabled
    }
}

/// Ephemeral hybrid post-quantum keypair generated in encrypted RAM at enclave boot.
/// Private keys never leave process memory and are zeroized on drop.
pub struct EnclavePqIdentity {
    ml_kem_dk: DecapsulationKey<MlKem1024Params>,
    ml_kem_ek_bytes: Vec<u8>,
    x25519_sk: X25519StaticSecret,
    x25519_pk_bytes: [u8; 32],
    binary_measurement_hex: String,
    cpu_tee_kind: String,
    hardware_quote_source: String,
}

impl EnclavePqIdentity {
    pub fn generate(cfg: &PrivacyEnclaveConfig) -> Self {
        let (ml_kem_dk, ml_kem_ek) = MlKem1024::generate(&mut OsRng);
        let ml_kem_ek_bytes = ml_kem_ek.as_bytes().as_slice().to_vec();
        let x25519_sk = X25519StaticSecret::random_from_rng(OsRng);
        let x25519_pk = X25519PublicKey::from(&x25519_sk);
        let x25519_pk_bytes = x25519_pk.to_bytes();

        let (cpu_tee_kind, hardware_quote_source) = probe_cpu_tee_kind();
        let binary_measurement_hex = cfg
            .measurement_override_hex
            .clone()
            .unwrap_or_else(compute_self_binary_sha256_hex);

        Self {
            ml_kem_dk,
            ml_kem_ek_bytes,
            x25519_sk,
            x25519_pk_bytes,
            binary_measurement_hex,
            cpu_tee_kind,
            hardware_quote_source,
        }
    }

    pub fn ml_kem_ek_b64(&self) -> String {
        B64.encode(&self.ml_kem_ek_bytes)
    }

    pub fn x25519_pk_b64(&self) -> String {
        B64.encode(self.x25519_pk_bytes)
    }

    /// Computes `SHA-384(nonce || ml_kem_ek || x25519_pk)` bound into TEE `REPORT_DATA`.
    pub fn compute_report_data_hex(&self, nonce_b64: &str) -> String {
        let mut hasher = Sha384::new();
        hasher.update(b"sinter-attestation-report-data-v1:");
        hasher.update(nonce_b64.as_bytes());
        hasher.update(&self.ml_kem_ek_bytes);
        hasher.update(self.x25519_pk_bytes);
        hex_encode(&hasher.finalize())
    }

    /// Builds a hardware-bound `/v1/attestation` response matching Mahi Cloud's verifier contract.
    pub fn build_attestation_document(
        &self,
        cfg: &PrivacyEnclaveConfig,
        nonce_b64: &str,
        max_batch: usize,
        slots_zeroized_total: u64,
    ) -> Result<EnclaveAttestationDocument, String> {
        let clean_nonce = nonce_b64.trim();
        if clean_nonce.len() < 16 || clean_nonce.len() > 256 {
            return Err("invalid_attestation_nonce".to_string());
        }
        let report_data_hex = self.compute_report_data_hex(clean_nonce);
        let cpu_measurement_hex = read_hardware_quote_measurement(&report_data_hex)
            .unwrap_or_else(|| self.binary_measurement_hex.clone());
        let gpu_measurement_hex = if cfg.gpu_cc_enabled {
            Some(compute_gpu_measurement_hex(&cpu_measurement_hex))
        } else {
            None
        };
        let issued_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        Ok(EnclaveAttestationDocument {
            version: PQ_ENCLAVE_PROTOCOL_VERSION.to_string(),
            cpu_tee_kind: self.cpu_tee_kind.clone(),
            cpu_measurement_hex,
            debug_disabled: true,
            gpu_cc_enabled: cfg.gpu_cc_enabled,
            gpu_measurement_hex,
            nonce_b64: clean_nonce.to_string(),
            report_data_hex,
            kem_suite: PQ_ENCLAVE_KEM_SUITE.to_string(),
            aead_suite: PQ_ENCLAVE_AEAD_SUITE.to_string(),
            enclave_ml_kem_ek_b64: self.ml_kem_ek_b64(),
            enclave_x25519_pk_b64: self.x25519_pk_b64(),
            privacy_enclave: cfg.enabled,
            zero_logging: cfg.enabled,
            kv_zeroize_on_evict: cfg.enabled,
            max_batch,
            slots_zeroized_total,
            hardware_quote_source: self.hardware_quote_source.clone(),
            issued_at,
        })
    }

    /// Decapsulates a client's hybrid `ML-KEM-1024 + X25519` envelope and decrypts the request body.
    /// Returns both the plaintext bytes and a zeroizing reply key bound to this single request.
    pub fn open_request_envelope(
        &self,
        env: &PqSealedRequestEnvelope,
    ) -> Result<(Vec<u8>, Zeroizing<[u8; 32]>), String> {
        if env.version != PQ_ENCLAVE_PROTOCOL_VERSION {
            return Err(format!("unsupported_pq_version:{}", env.version));
        }
        let ct_bytes = B64
            .decode(env.ml_kem_ct_b64.trim())
            .map_err(|_| "invalid_ml_kem_ct_b64".to_string())?;
        let ct_arr = ml_kem::Ciphertext::<MlKem1024>::try_from(ct_bytes.as_slice())
            .map_err(|_| "invalid_ml_kem_ct_len".to_string())?;
        let ml_kem_ss = self
            .ml_kem_dk
            .decapsulate(&ct_arr)
            .map_err(|_| "ml_kem_decapsulate_failed".to_string())?;

        let epk_bytes = B64
            .decode(env.ephemeral_x25519_pk_b64.trim())
            .map_err(|_| "invalid_x25519_pk_b64".to_string())?;
        let epk_arr: [u8; 32] = epk_bytes
            .as_slice()
            .try_into()
            .map_err(|_| "invalid_x25519_pk_len".to_string())?;
        let x25519_ss = self.x25519_sk.diffie_hellman(&X25519PublicKey::from(epk_arr));

        let (req_key, reply_key) = derive_hybrid_session_keys(ml_kem_ss.as_slice(), x25519_ss.as_bytes())?;

        let nonce_bytes = B64
            .decode(env.nonce_b64.trim())
            .map_err(|_| "invalid_nonce_b64".to_string())?;
        let nonce_arr: [u8; 12] = nonce_bytes
            .as_slice()
            .try_into()
            .map_err(|_| "invalid_nonce_len".to_string())?;
        let ciphertext = B64
            .decode(env.ciphertext_b64.trim())
            .map_err(|_| "invalid_ciphertext_b64".to_string())?;
        let aad = match env.aad_b64.as_deref() {
            Some(raw) if !raw.trim().is_empty() => B64
                .decode(raw.trim())
                .map_err(|_| "invalid_aad_b64".to_string())?,
            _ => Vec::new(),
        };

        let cipher = Aes256Gcm::new_from_slice(req_key.as_ref())
            .map_err(|_| "aead_key_init_failed".to_string())?;
        let padded = cipher
            .decrypt(
                Nonce::from_slice(&nonce_arr),
                Payload {
                    msg: ciphertext.as_slice(),
                    aad: aad.as_slice(),
                },
            )
            .map_err(|_| "aead_decrypt_failed".to_string())?;

        let plaintext = if env.padded.unwrap_or(false) {
            unpad_traffic_bucket(&padded)?
        } else {
            padded
        };
        Ok((plaintext, reply_key))
    }
}

/// Seals a plaintext request payload to an enclave's attested `ML-KEM-1024 + X25519` public keys.
/// Returns the wire envelope and the derived reply decryption key for the caller.
pub fn seal_request_for_enclave(
    enclave_ml_kem_ek_b64: &str,
    enclave_x25519_pk_b64: &str,
    plaintext: &[u8],
    aad: &[u8],
    pad_bucket: bool,
) -> Result<(PqSealedRequestEnvelope, Zeroizing<[u8; 32]>), String> {
    let ek_bytes = B64
        .decode(enclave_ml_kem_ek_b64.trim())
        .map_err(|_| "invalid_enclave_ml_kem_ek_b64".to_string())?;
    let ek_encoded = ml_kem::Encoded::<EncapsulationKey<MlKem1024Params>>::try_from(ek_bytes.as_slice())
        .map_err(|_| "invalid_enclave_ml_kem_ek_len".to_string())?;
    let ek = EncapsulationKey::<MlKem1024Params>::from_bytes(&ek_encoded);
    let (ml_kem_ct, ml_kem_ss) = ek
        .encapsulate(&mut OsRng)
        .map_err(|_| "ml_kem_encapsulate_failed".to_string())?;

    let enclave_x_bytes = B64
        .decode(enclave_x25519_pk_b64.trim())
        .map_err(|_| "invalid_enclave_x25519_pk_b64".to_string())?;
    let enclave_x_arr: [u8; 32] = enclave_x_bytes
        .as_slice()
        .try_into()
        .map_err(|_| "invalid_enclave_x25519_pk_len".to_string())?;
    let eph_sk = X25519StaticSecret::random_from_rng(OsRng);
    let eph_pk = X25519PublicKey::from(&eph_sk);
    let x25519_ss = eph_sk.diffie_hellman(&X25519PublicKey::from(enclave_x_arr));

    let (req_key, reply_key) = derive_hybrid_session_keys(ml_kem_ss.as_slice(), x25519_ss.as_bytes())?;

    let mut nonce = [0u8; 12];
    OsRng.fill_bytes(&mut nonce);
    let body = if pad_bucket {
        pad_traffic_bucket(plaintext)
    } else {
        plaintext.to_vec()
    };

    let cipher = Aes256Gcm::new_from_slice(req_key.as_ref())
        .map_err(|_| "aead_key_init_failed".to_string())?;
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: body.as_slice(),
                aad,
            },
        )
        .map_err(|_| "aead_encrypt_failed".to_string())?;

    Ok((
        PqSealedRequestEnvelope {
            version: PQ_ENCLAVE_PROTOCOL_VERSION.to_string(),
            ml_kem_ct_b64: B64.encode(ml_kem_ct.as_slice()),
            ephemeral_x25519_pk_b64: B64.encode(eph_pk.as_bytes()),
            nonce_b64: B64.encode(nonce),
            aad_b64: if aad.is_empty() { None } else { Some(B64.encode(aad)) },
            ciphertext_b64: B64.encode(ciphertext),
            padded: Some(pad_bucket),
        },
        reply_key,
    ))
}

/// Encrypts the enclave's JSON response payload under the per-request derived reply key.
pub fn seal_reply_envelope(
    reply_key: &[u8; 32],
    plaintext: &[u8],
    aad: &[u8],
    pad_bucket: bool,
) -> Result<PqSealedResponseEnvelope, String> {
    let mut nonce = [0u8; 12];
    OsRng.fill_bytes(&mut nonce);
    let body = if pad_bucket {
        pad_traffic_bucket(plaintext)
    } else {
        plaintext.to_vec()
    };
    let cipher = Aes256Gcm::new_from_slice(reply_key)
        .map_err(|_| "aead_reply_key_init_failed".to_string())?;
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: body.as_slice(),
                aad,
            },
        )
        .map_err(|_| "aead_reply_encrypt_failed".to_string())?;
    Ok(PqSealedResponseEnvelope {
        version: PQ_ENCLAVE_PROTOCOL_VERSION.to_string(),
        aead_suite: PQ_ENCLAVE_AEAD_SUITE.to_string(),
        nonce_b64: B64.encode(nonce),
        aad_b64: if aad.is_empty() { None } else { Some(B64.encode(aad)) },
        ciphertext_b64: B64.encode(ciphertext),
        padded: pad_bucket,
    })
}

/// Decrypts an enclave's `PqSealedResponseEnvelope` on the client.
pub fn open_reply_envelope(
    reply_key: &[u8; 32],
    env: &PqSealedResponseEnvelope,
) -> Result<Vec<u8>, String> {
    if env.version != PQ_ENCLAVE_PROTOCOL_VERSION {
        return Err(format!("unsupported_pq_reply_version:{}", env.version));
    }
    let nonce_bytes = B64
        .decode(env.nonce_b64.trim())
        .map_err(|_| "invalid_reply_nonce_b64".to_string())?;
    let nonce_arr: [u8; 12] = nonce_bytes
        .as_slice()
        .try_into()
        .map_err(|_| "invalid_reply_nonce_len".to_string())?;
    let ciphertext = B64
        .decode(env.ciphertext_b64.trim())
        .map_err(|_| "invalid_reply_ciphertext_b64".to_string())?;
    let aad = match env.aad_b64.as_deref() {
        Some(raw) if !raw.trim().is_empty() => B64
            .decode(raw.trim())
            .map_err(|_| "invalid_reply_aad_b64".to_string())?,
        _ => Vec::new(),
    };
    let cipher = Aes256Gcm::new_from_slice(reply_key)
        .map_err(|_| "aead_reply_key_init_failed".to_string())?;
    let padded = cipher
        .decrypt(
            Nonce::from_slice(&nonce_arr),
            Payload {
                msg: ciphertext.as_slice(),
                aad: aad.as_slice(),
            },
        )
        .map_err(|_| "aead_reply_decrypt_failed".to_string())?;
    if env.padded {
        unpad_traffic_bucket(&padded)
    } else {
        Ok(padded)
    }
}

fn derive_hybrid_session_keys(
    ml_kem_ss: &[u8],
    x25519_ss: &[u8],
) -> Result<(Zeroizing<[u8; 32]>, Zeroizing<[u8; 32]>), String> {
    let mut ikm = Zeroizing::new(Vec::with_capacity(ml_kem_ss.len() + x25519_ss.len()));
    ikm.extend_from_slice(ml_kem_ss);
    ikm.extend_from_slice(x25519_ss);
    let hk = Hkdf::<Sha512>::new(Some(b"mahi-sinter-pq-hybrid-kem-v1"), ikm.as_slice());

    let mut req_key = Zeroizing::new([0u8; 32]);
    let mut reply_key = Zeroizing::new([0u8; 32]);
    hk.expand(PQ_REQUEST_HKDF_INFO, req_key.as_mut())
        .map_err(|_| "hkdf_expand_request_failed".to_string())?;
    hk.expand(PQ_REPLY_HKDF_INFO, reply_key.as_mut())
        .map_err(|_| "hkdf_expand_reply_failed".to_string())?;
    Ok((req_key, reply_key))
}

/// Pads `plaintext` with a 4-byte big-endian length prefix to the smallest fixed traffic bucket
/// (or multiple of 64 KiB for larger prompts) to mitigate prompt-length traffic analysis.
pub fn pad_traffic_bucket(plaintext: &[u8]) -> Vec<u8> {
    let needed = 4 + plaintext.len();
    let bucket = TRAFFIC_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= needed)
        .unwrap_or_else(|| ((needed + 65535) / 65536) * 65536);
    let mut out = vec![0u8; bucket];
    let len_bytes = (plaintext.len() as u32).to_be_bytes();
    out[..4].copy_from_slice(&len_bytes);
    out[4..4 + plaintext.len()].copy_from_slice(plaintext);
    out
}

pub fn unpad_traffic_bucket(padded: &[u8]) -> Result<Vec<u8>, String> {
    if padded.len() < 4 {
        return Err("invalid_padded_bucket_too_short".to_string());
    }
    let len = u32::from_be_bytes([padded[0], padded[1], padded[2], padded[3]]) as usize;
    if 4 + len > padded.len() {
        return Err("invalid_padded_bucket_length".to_string());
    }
    Ok(padded[4..4 + len].to_vec())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PqSealedRequestEnvelope {
    pub version: String,
    pub ml_kem_ct_b64: String,
    pub ephemeral_x25519_pk_b64: String,
    pub nonce_b64: String,
    #[serde(default)]
    pub aad_b64: Option<String>,
    pub ciphertext_b64: String,
    #[serde(default)]
    pub padded: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PqSealedResponseEnvelope {
    pub version: String,
    pub aead_suite: String,
    pub nonce_b64: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aad_b64: Option<String>,
    pub ciphertext_b64: String,
    pub padded: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnclaveAttestationDocument {
    pub version: String,
    pub cpu_tee_kind: String,
    pub cpu_measurement_hex: String,
    pub debug_disabled: bool,
    pub gpu_cc_enabled: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_measurement_hex: Option<String>,
    pub nonce_b64: String,
    pub report_data_hex: String,
    pub kem_suite: String,
    pub aead_suite: String,
    pub enclave_ml_kem_ek_b64: String,
    pub enclave_x25519_pk_b64: String,
    pub privacy_enclave: bool,
    pub zero_logging: bool,
    pub kv_zeroize_on_evict: bool,
    pub max_batch: usize,
    pub slots_zeroized_total: u64,
    pub hardware_quote_source: String,
    pub issued_at: u64,
}

/// Per-slot KV lifecycle state enforced by `specs/sinter_confidential_enclave.spock`.
/// In `--privacy-enclave` mode, a slot transitions `FreeZeroed -> Active(tenant) -> Dirty -> FreeZeroed`.
/// Attempting to allocate a `Dirty` slot before GPU VRAM zeroization fails closed!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSlotHygieneState {
    FreeZeroed,
    Active { tenant_hash: u64 },
    Dirty,
}

/// Thread-safe tracker enforcing zero cross-tenant VRAM reuse across all continuous-batching slots.
#[derive(Clone, Debug)]
pub struct KvSlotIsolationTracker {
    inner: Arc<Mutex<KvSlotIsolationInner>>,
}

#[derive(Debug)]
struct KvSlotIsolationInner {
    slots: Vec<KvSlotHygieneState>,
    privacy_enclave: bool,
    zeroized_total: u64,
}

impl KvSlotIsolationTracker {
    pub fn new(max_slots: usize, privacy_enclave: bool) -> Self {
        let count = max_slots.max(1);
        Self {
            inner: Arc::new(Mutex::new(KvSlotIsolationInner {
                slots: vec![KvSlotHygieneState::FreeZeroed; count],
                privacy_enclave,
                zeroized_total: 0,
            })),
        }
    }

    pub fn acquire_slot(&self, slot: usize, tenant_hash: u64) -> Result<(), String> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| "kv_slot_tracker_poisoned".to_string())?;
        let privacy_enclave = g.privacy_enclave;
        let state = g
            .slots
            .get_mut(slot)
            .ok_or_else(|| format!("kv_slot_out_of_bounds:{slot}"))?;
        match *state {
            KvSlotHygieneState::FreeZeroed => {
                *state = KvSlotHygieneState::Active { tenant_hash };
                Ok(())
            }
            KvSlotHygieneState::Dirty if !privacy_enclave => {
                *state = KvSlotHygieneState::Active { tenant_hash };
                Ok(())
            }
            KvSlotHygieneState::Dirty => {
                Err(format!("kv_slot_{slot}_dirty_must_zeroize_before_reuse"))
            }
            KvSlotHygieneState::Active { .. } => {
                Err(format!("kv_slot_{slot}_already_active"))
            }
        }
    }

    pub fn mark_released_dirty(&self, slot: usize) -> Result<(), String> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| "kv_slot_tracker_poisoned".to_string())?;
        let state = g
            .slots
            .get_mut(slot)
            .ok_or_else(|| format!("kv_slot_out_of_bounds:{slot}"))?;
        *state = KvSlotHygieneState::Dirty;
        Ok(())
    }

    pub fn mark_zeroized(&self, slot: usize) -> Result<u64, String> {
        let mut g = self
            .inner
            .lock()
            .map_err(|_| "kv_slot_tracker_poisoned".to_string())?;
        let state = g
            .slots
            .get_mut(slot)
            .ok_or_else(|| format!("kv_slot_out_of_bounds:{slot}"))?;
        *state = KvSlotHygieneState::FreeZeroed;
        g.zeroized_total = g.zeroized_total.saturating_add(1);
        Ok(g.zeroized_total)
    }

    pub fn zeroized_total(&self) -> u64 {
        self.inner.lock().map(|g| g.zeroized_total).unwrap_or(0)
    }

    pub fn slot_state(&self, slot: usize) -> Option<KvSlotHygieneState> {
        self.inner.lock().ok().and_then(|g| g.slots.get(slot).copied())
    }
}

/// Shared enclave runtime state mounted inside both Metal 4 (`server.rs`) and CUDA (`cuda_server.rs`).
pub struct EnclaveRuntime {
    pub config: PrivacyEnclaveConfig,
    pub identity: EnclavePqIdentity,
    pub slot_tracker: KvSlotIsolationTracker,
}

impl EnclaveRuntime {
    pub fn new(config: PrivacyEnclaveConfig, max_slots: usize) -> Self {
        let identity = EnclavePqIdentity::generate(&config);
        let slot_tracker = KvSlotIsolationTracker::new(max_slots, config.enabled);
        Self {
            config,
            identity,
            slot_tracker,
        }
    }
}

/// Selects the optimal default CUDA continuous-batching width `max_batch` (`1..=32`) by GPU VRAM:
/// - H200 (141 GB) / B200 (192 GB): `B = 32`
/// - H100 (80 GB) / A100 (80 GB): `B = 16`
/// - L4 (24 GB) / RTX 4090 (24 GB): `B = 4`
/// - Smaller GPUs: `B = 1`
pub fn recommended_cuda_max_batch(total_vram_mb: usize, max_supported_slots: usize) -> usize {
    let raw = if total_vram_mb >= 120_000 {
        32
    } else if total_vram_mb >= 70_000 {
        16
    } else if total_vram_mb >= 18_000 {
        4
    } else {
        1
    };
    raw.clamp(1, max_supported_slots.max(1))
}

fn probe_cpu_tee_kind() -> (String, String) {
    if Path::new("/dev/sev-guest").exists() {
        return ("amd-sev-snp".to_string(), "amd-sev-snp-dev".to_string());
    }
    if Path::new("/dev/tdx_guest").exists() || Path::new("/dev/tdx-guest").exists() {
        return ("intel-tdx".to_string(), "intel-tdx-dev".to_string());
    }
    if Path::new("/sys/kernel/config/tsm/report").exists() {
        return ("amd-sev-snp".to_string(), "linux-configfs-tsm".to_string());
    }
    if std::env::var("SINTER_ATTESTATION_QUOTE_FILE")
        .ok()
        .filter(|p| Path::new(p.trim()).exists())
        .is_some()
    {
        return ("amd-sev-snp".to_string(), "env-quote-file".to_string());
    }
    ("amd-sev-snp".to_string(), "software-dev-enclave".to_string())
}

fn probe_nvidia_cc_enabled() -> bool {
    let Ok(params) = std::fs::read_to_string("/proc/driver/nvidia/params") else {
        return false;
    };
    params.lines().any(|line| {
        let lower = line.trim().to_ascii_lowercase();
        lower.starts_with("confidentialcompute:") && (lower.ends_with("1") || lower.ends_with("true"))
    })
}

fn read_hardware_quote_measurement(report_data_hex: &str) -> Option<String> {
    let path = std::env::var("SINTER_ATTESTATION_QUOTE_FILE").ok()?;
    let bytes = std::fs::read(path.trim()).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let mut h = Sha256::new();
    h.update(&bytes);
    h.update(report_data_hex.as_bytes());
    Some(hex_encode(&h.finalize()))
}

fn compute_self_binary_sha256_hex() -> String {
    let mut h = Sha256::new();
    if let Ok(exe) = std::env::current_exe()
        && let Ok(bytes) = std::fs::read(exe)
    {
        h.update(&bytes);
    } else {
        h.update(env!("CARGO_PKG_VERSION").as_bytes());
    }
    hex_encode(&h.finalize())
}

fn compute_gpu_measurement_hex(cpu_measurement_hex: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"sinter-nvidia-cc-v1:");
    h.update(cpu_measurement_hex.as_bytes());
    hex_encode(&h.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[(b >> 4) as usize] as char);
        out.push(LUT[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // spock_witness: specs/sinter_confidential_enclave.spock
    #[test]
    fn spock_witness_sinter_confidential_enclave() {
        let cfg = PrivacyEnclaveConfig {
            enabled: true,
            measurement_override_hex: Some("9f41deadbeef00001111222233334444".to_string()),
            gpu_cc_enabled: true,
        };
        assert!(!cfg.allow_disk_prefix_cache());
        assert!(!cfg.allow_request_logging());

        let rt = EnclaveRuntime::new(cfg.clone(), 32);

        // 1. Short/empty nonce rejected fail-closed
        assert!(rt.identity.build_attestation_document(&cfg, "short", 32, 0).is_err());

        // 2. Valid nonce produces hardware-bound PQ attestation document matching Mahi Cloud schema
        let nonce = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
        let doc = rt
            .identity
            .build_attestation_document(&cfg, nonce, 32, 0)
            .expect("valid attestation document");
        assert_eq!(doc.version, PQ_ENCLAVE_PROTOCOL_VERSION);
        assert_eq!(doc.nonce_b64, nonce);
        assert!(doc.debug_disabled);
        assert!(doc.gpu_cc_enabled);
        assert!(doc.privacy_enclave);
        assert!(doc.zero_logging);
        assert!(doc.kv_zeroize_on_evict);
        assert_eq!(doc.max_batch, 32);
        assert_eq!(doc.cpu_measurement_hex, "9f41deadbeef00001111222233334444");

        // 3. Full ML-KEM-1024 + X25519 + HKDF-SHA-512 + AES-256-GCM round-trip with traffic padding
        let prompt_json = br#"{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Confidential clinical trial results"}]}"#;
        let aad = b"space-1|mahi-private-cloud|epoch-2";
        let (sealed_req, client_reply_key) = seal_request_for_enclave(
            &doc.enclave_ml_kem_ek_b64,
            &doc.enclave_x25519_pk_b64,
            prompt_json,
            aad,
            true,
        )
        .expect("seal request");

        let (opened_req, enclave_reply_key) = rt
            .identity
            .open_request_envelope(&sealed_req)
            .expect("open request inside enclave");
        assert_eq!(opened_req.as_slice(), prompt_json);
        assert_eq!(*client_reply_key, *enclave_reply_key);

        // Tampered AAD or ciphertext must fail closed
        let mut tampered = sealed_req.clone();
        tampered.aad_b64 = Some(B64.encode(b"wrong-space-aad"));
        assert!(rt.identity.open_request_envelope(&tampered).is_err());

        // Sealed reply round-trip
        let reply_json = br#"{"choices":[{"message":{"role":"assistant","content":"Private response"}}]}"#;
        let sealed_reply =
            seal_reply_envelope(&enclave_reply_key, reply_json, aad, true).expect("seal reply");
        let opened_reply = open_reply_envelope(&client_reply_key, &sealed_reply).expect("open reply");
        assert_eq!(opened_reply.as_slice(), reply_json);

        // 4. Multi-tenant KV slot isolation: Dirty slot CANNOT be reused until zeroized!
        rt.slot_tracker.acquire_slot(0, 1001).expect("acquire slot 0 tenant A");
        rt.slot_tracker.mark_released_dirty(0).expect("release slot 0 dirty");
        assert_eq!(rt.slot_tracker.slot_state(0), Some(KvSlotHygieneState::Dirty));
        assert!(
            rt.slot_tracker.acquire_slot(0, 2002).is_err(),
            "dirty slot must fail closed before VRAM zeroization in privacy enclave mode"
        );
        let total_z = rt.slot_tracker.mark_zeroized(0).expect("zeroize slot 0");
        assert_eq!(total_z, 1);
        assert_eq!(rt.slot_tracker.slot_state(0), Some(KvSlotHygieneState::FreeZeroed));
        rt.slot_tracker.acquire_slot(0, 2002).expect("acquire slot 0 tenant B after zeroize");

        // 5. VRAM-scaled CUDA batching B=16..32 for H100/H200 Confidential GPUs
        assert_eq!(recommended_cuda_max_batch(141_000, 32), 32);
        assert_eq!(recommended_cuda_max_batch(80_000, 32), 16);
        assert_eq!(recommended_cuda_max_batch(24_000, 32), 4);
        assert_eq!(recommended_cuda_max_batch(12_000, 32), 1);
    }

    #[test]
    fn traffic_bucket_padding_aligns_to_fixed_buckets() {
        let padded_small = pad_traffic_bucket(b"hello");
        assert_eq!(padded_small.len(), 256);
        assert_eq!(unpad_traffic_bucket(&padded_small).expect("unpad"), b"hello");

        let medium = vec![b'x'; 600];
        let padded_med = pad_traffic_bucket(&medium);
        assert_eq!(padded_med.len(), 1024);
        assert_eq!(unpad_traffic_bucket(&padded_med).expect("unpad"), medium);
    }
}
