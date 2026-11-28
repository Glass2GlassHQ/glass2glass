// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
// SPDX-License-Identifier: MPL-2.0

//! RTP packet boundaries on a serial byte stream. The RFC 4571 length prefix
//! catches truncated packets. SLIP escaping lets a reader resynchronize at the
//! next delimiter, including after a device reboots and prints its boot log.

use crate::rtp::RTP_HEADER_LEN;

const END: u8 = 0xc0;
const ESC: u8 = 0xdb;
const ESC_END: u8 = 0xdc;
const ESC_ESC: u8 = 0xdd;

/// Frame an RTP packet in `out`, returning the number of bytes written.
pub fn encode(header: &[u8; RTP_HEADER_LEN], payload: &[u8], out: &mut [u8]) -> Option<usize> {
    let length = u16::try_from(header.len().checked_add(payload.len())?).ok()?;
    *out.first_mut()? = END;
    let mut next = 1;
    for &byte in length.to_be_bytes().iter().chain(header).chain(payload) {
        match byte {
            END | ESC => {
                out.get_mut(next..next + 2)?
                    .copy_from_slice(&[ESC, if byte == END { ESC_END } else { ESC_ESC }]);
                next += 2;
            }
            _ => {
                *out.get_mut(next)? = byte;
                next += 1;
            }
        }
    }
    *out.get_mut(next)? = END;
    Some(next + 1)
}

/// A bounded receiver for the serial framing. `N` includes the two length bytes.
#[derive(Debug)]
pub struct Decoder<const N: usize> {
    bytes: [u8; N],
    len: usize,
    escaped: bool,
    discarded: bool,
}

impl<const N: usize> Default for Decoder<N> {
    fn default() -> Self {
        Self {
            bytes: [0; N],
            len: 0,
            escaped: false,
            discarded: false,
        }
    }
}

impl<const N: usize> Decoder<N> {
    /// Consume one serial byte and yield a complete length-checked RTP packet.
    pub fn push(&mut self, byte: u8) -> Option<&[u8]> {
        if byte == END {
            let len = core::mem::take(&mut self.len);
            let escaped = core::mem::take(&mut self.escaped);
            let discarded = core::mem::take(&mut self.discarded);
            if escaped || discarded || len < 2 + RTP_HEADER_LEN {
                return None;
            }
            let length = u16::from_be_bytes([self.bytes[0], self.bytes[1]]) as usize;
            return (length == len - 2 && self.bytes[2] >> 6 == 2).then(|| &self.bytes[2..len]);
        }
        if self.discarded {
            return None;
        }
        let decoded = if core::mem::take(&mut self.escaped) {
            match byte {
                ESC_END => END,
                ESC_ESC => ESC,
                _ => {
                    self.discarded = true;
                    return None;
                }
            }
        } else if byte == ESC {
            self.escaped = true;
            return None;
        } else {
            byte
        };
        if let Some(slot) = self.bytes.get_mut(self.len) {
            *slot = decoded;
            self.len += 1;
        } else {
            self.discarded = true;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_packet_recovers_after_noise_and_truncation() {
        let mut header = [0; RTP_HEADER_LEN];
        header[..2].copy_from_slice(&[0x80, 96]);
        let payload = [END, 5, ESC, 0];
        let mut framed = [0; 64];
        let len = encode(&header, &payload, &mut framed).unwrap();
        let mut decoder = Decoder::<32>::default();
        for &byte in b"boot log".iter().chain(&framed[..len - 3]) {
            assert!(decoder.push(byte).is_none());
        }
        for &byte in &framed[..len - 1] {
            assert!(decoder.push(byte).is_none());
        }
        let packet = decoder.push(END).expect("resynchronized packet");
        assert_eq!(&packet[..RTP_HEADER_LEN], &header);
        assert_eq!(&packet[RTP_HEADER_LEN..], &payload);
        assert!(encode(&header, &payload, &mut framed[..len - 1]).is_none());
    }
}
