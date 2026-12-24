// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::future::Future;
use core::pin::Pin;

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use aes::cipher::inout::InOutBuf;
use aes::cipher::{Block, BlockDecryptMut, BlockEncryptMut, InnerIvInit, KeyInit};
use aes::{Aes128, Aes256};

use g2g_core::frame::Frame;
use g2g_core::log::{short_type_name, LogName, LogSource};
use g2g_core::memory::{DomainSet, MemoryDomainKind};
use g2g_core::{
    g2g_error, AsyncElement, Caps, CapsConstraint, ConfigureOutcome, ElementMetadata, FrameTiming,
    G2gError, HardwareError, OutputSink, PipelinePacket, PropError, PropKind, PropValue,
    PropertySpec,
};

use crate::textencoding::{hex_bytes, hex_decode, hex_encode};

const BLOCK_LEN: usize = 16;

type InitializationVector = [u8; BLOCK_LEN];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AesCipher {
    Aes128Cbc,
    Aes256Cbc,
}

const CIPHER_VALUES: &str = "aes-128-cbc | aes-256-cbc";

impl AesCipher {
    const ALL: [Self; 2] = [Self::Aes128Cbc, Self::Aes256Cbc];

    fn name(self) -> &'static str {
        match self {
            Self::Aes128Cbc => "aes-128-cbc",
            Self::Aes256Cbc => "aes-256-cbc",
        }
    }

    fn key_len(self) -> usize {
        match self {
            Self::Aes128Cbc => 16,
            Self::Aes256Cbc => 32,
        }
    }
}

type BlockChain = Box<dyn FnMut(&mut [u8]) + Send>;

fn whole_blocks(bytes: &mut [u8]) -> InOutBuf<'_, '_, Block<Aes128>> {
    InOutBuf::from(bytes).into_chunks().0
}

fn encryption_chain(
    cipher: AesCipher,
    key: &[u8],
    iv: &InitializationVector,
) -> Option<BlockChain> {
    Some(match cipher {
        AesCipher::Aes128Cbc => {
            let aes = Aes128::new_from_slice(key).ok()?;
            let mut cbc = cbc::Encryptor::inner_iv_init(aes, iv.into());
            Box::new(move |blocks| cbc.encrypt_blocks_inout_mut(whole_blocks(blocks)))
        }
        AesCipher::Aes256Cbc => {
            let aes = Aes256::new_from_slice(key).ok()?;
            let mut cbc = cbc::Encryptor::inner_iv_init(aes, iv.into());
            Box::new(move |blocks| cbc.encrypt_blocks_inout_mut(whole_blocks(blocks)))
        }
    })
}

fn decryption_chain(
    cipher: AesCipher,
    key: &[u8],
    iv: &InitializationVector,
) -> Option<BlockChain> {
    Some(match cipher {
        AesCipher::Aes128Cbc => {
            let aes = Aes128::new_from_slice(key).ok()?;
            let mut cbc = cbc::Decryptor::inner_iv_init(aes, iv.into());
            Box::new(move |blocks| cbc.decrypt_blocks_inout_mut(whole_blocks(blocks)))
        }
        AesCipher::Aes256Cbc => {
            let aes = Aes256::new_from_slice(key).ok()?;
            let mut cbc = cbc::Decryptor::inner_iv_init(aes, iv.into());
            Box::new(move |blocks| cbc.decrypt_blocks_inout_mut(whole_blocks(blocks)))
        }
    })
}

fn append_padding(plaintext: &mut Vec<u8>) {
    let padding = BLOCK_LEN - plaintext.len() % BLOCK_LEN;
    plaintext.resize(plaintext.len() + padding, padding as u8);
}

fn remove_padding(plaintext: &mut Vec<u8>) -> Result<(), &'static str> {
    const MALFORMED: &str = "the padding is malformed, so the key, the IV or the data is wrong";
    let padding = plaintext.last().copied().map(usize::from).unwrap_or(0);
    if padding == 0 || padding > BLOCK_LEN || padding > plaintext.len() {
        return Err(MALFORMED);
    }
    let end = plaintext.len() - padding;
    if plaintext[end..]
        .iter()
        .any(|&byte| usize::from(byte) != padding)
    {
        return Err(MALFORMED);
    }
    plaintext.truncate(end);
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Direction {
    Encrypt,
    Decrypt,
}

struct AesSettings {
    cipher: AesCipher,
    key: Vec<u8>,
    iv: Option<InitializationVector>,
    serialize_iv: bool,
    per_buffer_padding: bool,
}

impl core::fmt::Debug for AesSettings {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AesSettings")
            .field("cipher", &self.cipher)
            .field("has_key", &!self.key.is_empty())
            .field("serialize_iv", &self.serialize_iv)
            .field("per_buffer_padding", &self.per_buffer_padding)
            .finish_non_exhaustive()
    }
}

impl Default for AesSettings {
    fn default() -> Self {
        Self {
            cipher: AesCipher::Aes128Cbc,
            key: Vec::new(),
            iv: None,
            serialize_iv: false,
            per_buffer_padding: true,
        }
    }
}

impl AesSettings {
    fn chain(
        &self,
        direction: Direction,
        iv: &InitializationVector,
    ) -> Result<BlockChain, &'static str> {
        match direction {
            Direction::Encrypt => encryption_chain(self.cipher, &self.key, iv),
            Direction::Decrypt => decryption_chain(self.cipher, &self.key, iv),
        }
        .ok_or(match self.cipher {
            AesCipher::Aes128Cbc => "aes-128-cbc needs a key of 32 hex digits",
            AesCipher::Aes256Cbc => "aes-256-cbc needs a key of 64 hex digits",
        })
    }

    fn stated_iv(&self) -> Result<InitializationVector, &'static str> {
        self.iv.ok_or("no iv set")
    }

    fn set_property(&mut self, name: &str, value: &PropValue) -> Result<(), PropError> {
        let text = || value.as_str().ok_or(PropError::Type);
        let switch = || value.as_bool().ok_or(PropError::Type);
        match name {
            "cipher" => {
                let wanted = text()?;
                self.cipher = AesCipher::ALL
                    .into_iter()
                    .find(|cipher| cipher.name() == wanted)
                    .ok_or(PropError::Value)?;
            }
            "key" => {
                let key = hex_decode(text()?).ok_or(PropError::Value)?;
                if !AesCipher::ALL.iter().any(|c| c.key_len() == key.len()) {
                    return Err(PropError::Value);
                }
                self.key = key;
            }
            "iv" => self.iv = Some(hex_bytes(value)?),
            "serialize-iv" => self.serialize_iv = switch()?,
            "per-buffer-padding" => self.per_buffer_padding = switch()?,
            _ => return Err(PropError::Unknown),
        }
        Ok(())
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        Some(match name {
            "cipher" => PropValue::Str(self.cipher.name().to_string()),
            "key" => PropValue::Str(String::new()),
            "iv" => PropValue::Str(self.iv.map_or(String::new(), |iv| hex_encode(&iv))),
            "serialize-iv" => PropValue::Bool(self.serialize_iv),
            "per-buffer-padding" => PropValue::Bool(self.per_buffer_padding),
            _ => return None,
        })
    }
}

const CIPHER_PROPERTY: PropertySpec =
    PropertySpec::new("cipher", PropKind::Str, "cipher and chaining mode")
        .with_enum_values(CIPHER_VALUES)
        .with_default("aes-128-cbc");
const KEY_PROPERTY: PropertySpec = PropertySpec::new(
    "key",
    PropKind::Str,
    "AES key, 32 hex digits for aes-128-cbc and 64 for aes-256-cbc. Reads back empty",
);

static AESENC_PROPS: &[PropertySpec] = &[
    CIPHER_PROPERTY,
    KEY_PROPERTY,
    PropertySpec::new("iv", PropKind::Str, "initialization vector, 32 hex digits"),
    PropertySpec::new(
        "serialize-iv",
        PropKind::Bool,
        "write the initialization vector ahead of the first buffer",
    )
    .with_default("false"),
    PropertySpec::new(
        "per-buffer-padding",
        PropKind::Bool,
        "pad every buffer to whole blocks, false pads the end of the stream alone, as openssl enc does",
    )
    .with_default("true"),
];

static AESDEC_PROPS: &[PropertySpec] = &[
    CIPHER_PROPERTY,
    KEY_PROPERTY,
    PropertySpec::new(
        "iv",
        PropKind::Str,
        "initialization vector, 32 hex digits, unused with serialize-iv",
    ),
    PropertySpec::new(
        "serialize-iv",
        PropKind::Bool,
        "read the initialization vector from the first 16 bytes of the stream",
    )
    .with_default("false"),
    PropertySpec::new(
        "per-buffer-padding",
        PropKind::Bool,
        "every buffer is padded to whole blocks, false for a stream padded at its end alone, as openssl enc writes",
    )
    .with_default("true"),
];

/// AES-CBC over a byte stream, gst's `aesenc` and `aesdec`.
///
/// # Example
///
/// ```no_run
/// use g2g_core::{AsyncElement, PropValue};
/// use g2g_plugins::aescbc::AesCbc;
///
/// let mut decryptor = AesCbc::decryptor();
/// let key = "000102030405060708090a0b0c0d0e0f";
/// decryptor.set_property("key", PropValue::Str(key.into())).unwrap();
/// decryptor.set_property("serialize-iv", PropValue::Bool(true)).unwrap();
/// ```
pub struct AesCbc {
    direction: Direction,
    settings: AesSettings,
    // `None` until the first buffer, or until the IV it starts with is complete
    chain: Option<BlockChain>,
    // input that fills no whole block yet, or that ends in the padding
    held: Vec<u8>,
    sequence: u64,
    configured: bool,
    log_name: LogName,
}

impl core::fmt::Debug for AesCbc {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("AesCbc")
            .field("direction", &self.direction)
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

impl LogSource for AesCbc {
    fn log_category(&self) -> &'static str {
        short_type_name::<Self>()
    }
    fn log_instance(&self) -> Option<&str> {
        self.log_name.instance()
    }
    fn log_category_override(&self) -> Option<&str> {
        self.log_name.category()
    }
}

impl AesCbc {
    pub fn encryptor() -> Self {
        Self::new(Direction::Encrypt)
    }

    pub fn decryptor() -> Self {
        Self::new(Direction::Decrypt)
    }

    fn new(direction: Direction) -> Self {
        Self {
            direction,
            settings: AesSettings::default(),
            chain: None,
            held: Vec::new(),
            sequence: 0,
            configured: false,
            log_name: LogName::new(),
        }
    }

    fn check_settings(&self) -> Result<(), &'static str> {
        let iv_in_stream = self.direction == Direction::Decrypt && self.settings.serialize_iv;
        let iv = if iv_in_stream {
            InitializationVector::default()
        } else {
            self.settings.stated_iv()?
        };
        self.settings.chain(self.direction, &iv).map(|_| ())
    }

    fn encrypt(&mut self, plaintext: &[u8]) -> Result<Vec<u8>, &'static str> {
        let mut output = Vec::new();
        let chain = match &mut self.chain {
            Some(chain) => chain,
            None => {
                let iv = self.settings.stated_iv()?;
                if self.settings.serialize_iv {
                    output.extend_from_slice(&iv);
                }
                self.chain
                    .insert(self.settings.chain(Direction::Encrypt, &iv)?)
            }
        };
        self.held.extend_from_slice(plaintext);
        if self.settings.per_buffer_padding {
            append_padding(&mut self.held);
        }
        let whole = self.held.len() - self.held.len() % BLOCK_LEN;
        let mut blocks: Vec<u8> = self.held.drain(..whole).collect();
        chain(&mut blocks);
        output.extend_from_slice(&blocks);
        Ok(output)
    }

    fn decrypt(&mut self, ciphertext: &[u8]) -> Result<Vec<u8>, &'static str> {
        self.held.extend_from_slice(ciphertext);
        let chain = match &mut self.chain {
            Some(chain) => chain,
            None => {
                let iv = if self.settings.serialize_iv {
                    let Some(iv) = self.held.first_chunk::<BLOCK_LEN>().copied() else {
                        return Ok(Vec::new());
                    };
                    self.held.drain(..BLOCK_LEN);
                    iv
                } else {
                    self.settings.stated_iv()?
                };
                self.chain
                    .insert(self.settings.chain(Direction::Decrypt, &iv)?)
            }
        };
        if self.settings.per_buffer_padding {
            if !self.held.len().is_multiple_of(BLOCK_LEN) {
                return Err("a buffer is no whole number of AES blocks");
            }
            let mut plaintext = core::mem::take(&mut self.held);
            chain(&mut plaintext);
            remove_padding(&mut plaintext)?;
            return Ok(plaintext);
        }
        // the last block holds the padding when the stream ends here
        let ready = self.held.len().saturating_sub(1) / BLOCK_LEN * BLOCK_LEN;
        let mut plaintext: Vec<u8> = self.held.drain(..ready).collect();
        chain(&mut plaintext);
        Ok(plaintext)
    }

    fn finish(&mut self) -> Result<Vec<u8>, &'static str> {
        let chain = self.chain.take();
        let mut last = core::mem::take(&mut self.held);
        let Some(mut chain) = chain else {
            return match last.is_empty() {
                true => Ok(last),
                false => Err("the stream ends inside its IV"),
            };
        };
        if self.settings.per_buffer_padding {
            return Ok(last);
        }
        match self.direction {
            Direction::Encrypt => {
                append_padding(&mut last);
                chain(&mut last);
            }
            Direction::Decrypt => {
                if last.len() != BLOCK_LEN {
                    return Err("the stream is no whole number of AES blocks");
                }
                chain(&mut last);
                remove_padding(&mut last)?;
            }
        }
        Ok(last)
    }

    async fn push(
        &mut self,
        output: Result<Vec<u8>, &'static str>,
        frame: Option<Frame>,
        out: &mut dyn OutputSink,
    ) -> Result<(), G2gError> {
        let bytes = output.map_err(|message| {
            g2g_error!(self, "{message}");
            G2gError::Hardware(HardwareError::Other)
        })?;
        if bytes.is_empty() {
            return Ok(());
        }
        let timing = frame.as_ref().map_or(
            FrameTiming {
                pts_ns: FrameTiming::PTS_NONE,
                ..FrameTiming::default()
            },
            |frame| frame.timing,
        );
        let mut transformed = Frame::from_system_bytes(bytes, timing, self.sequence);
        if let Some(frame) = frame {
            transformed.meta = frame.meta;
        }
        self.sequence += 1;
        out.push(PipelinePacket::DataFrame(transformed)).await?;
        Ok(())
    }
}

impl AsyncElement for AesCbc {
    type ProcessFuture<'a>
        = Pin<Box<dyn Future<Output = Result<(), G2gError>> + 'a>>
    where
        Self: 'a;

    fn set_instance_name(&mut self, name: String) {
        self.log_name.set_instance(name);
    }

    fn set_log_category(&mut self, category: String) {
        self.log_name.set_category(category);
    }

    fn metadata(&self) -> ElementMetadata {
        let (long_name, description) = match self.direction {
            Direction::Encrypt => ("AES encryption", "Encrypts a stream with AES-CBC"),
            Direction::Decrypt => ("AES decryption", "Decrypts an AES-CBC stream"),
        };
        ElementMetadata::new(long_name, "Generic/Filter", description, crate::AARON_BOXER)
    }

    fn input_domains(&self) -> DomainSet {
        DomainSet::only(MemoryDomainKind::System)
    }

    fn intercept_caps(&self, upstream_caps: &Caps) -> Result<Caps, G2gError> {
        Ok(upstream_caps.clone())
    }

    fn caps_constraint_as_transform(&self) -> CapsConstraint<'_> {
        CapsConstraint::IdentityAny
    }

    fn configure_pipeline(&mut self, _absolute_caps: &Caps) -> Result<ConfigureOutcome, G2gError> {
        self.check_settings().map_err(|message| {
            g2g_error!(self, "{message}");
            G2gError::NotConfigured
        })?;
        self.configured = true;
        Ok(ConfigureOutcome::Accepted)
    }

    fn process<'a>(
        &'a mut self,
        packet: PipelinePacket,
        out: &'a mut dyn OutputSink,
    ) -> Self::ProcessFuture<'a> {
        Box::pin(async move {
            if !self.configured {
                return Err(G2gError::NotConfigured);
            }
            match packet {
                PipelinePacket::DataFrame(frame) => {
                    let input = frame
                        .domain
                        .require_system_slice(short_type_name::<Self>())?;
                    let output = match self.direction {
                        Direction::Encrypt => self.encrypt(input),
                        Direction::Decrypt => self.decrypt(input),
                    };
                    self.push(output, Some(frame), out).await
                }
                PipelinePacket::Eos => {
                    let last = self.finish();
                    self.push(last, None, out).await
                }
                PipelinePacket::Flush => {
                    self.chain = None;
                    self.held.clear();
                    out.push(PipelinePacket::Flush).await.map(|_| ())
                }
                // every AES-CBC block depends on the block before it, so plain bytes cannot be patched in
                PipelinePacket::Overwrite { .. } => Ok(()),
                other => out.push(other).await.map(|_| ()),
            }
        })
    }

    fn properties(&self) -> &'static [PropertySpec] {
        match self.direction {
            Direction::Encrypt => AESENC_PROPS,
            Direction::Decrypt => AESDEC_PROPS,
        }
    }

    fn set_property(&mut self, name: &str, value: PropValue) -> Result<(), PropError> {
        // the chain of the stream in progress has the settings it started with
        if self.chain.is_some() {
            return Err(PropError::NotWhileRunning);
        }
        self.settings.set_property(name, &value)
    }

    fn get_property(&self, name: &str) -> Option<PropValue> {
        self.settings.get_property(name)
    }
}
