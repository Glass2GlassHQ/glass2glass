// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use esp_println::Printer;
use g2g_core::error::G2gError;
use g2g_core::rtp::RTP_HEADER_LEN;
use g2g_core::rtpserial;
use g2g_mcu::PacketSender;

use crate::person::RTP_PACKET_BYTES;

pub struct UsbSender {
    framed: [u8; (RTP_PACKET_BYTES + 2) * 2 + 2],
}

impl UsbSender {
    pub fn new() -> Self {
        Self {
            framed: [0; (RTP_PACKET_BYTES + 2) * 2 + 2],
        }
    }
}

impl PacketSender for UsbSender {
    async fn send(
        &mut self,
        header: &[u8; RTP_HEADER_LEN],
        payload: &[u8],
    ) -> Result<(), G2gError> {
        let length =
            rtpserial::encode(header, payload, &mut self.framed).ok_or(G2gError::CapsMismatch)?;
        Printer::write_bytes(&self.framed[..length]);
        Ok(())
    }
}
