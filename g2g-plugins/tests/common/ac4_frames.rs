// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#![allow(dead_code)] // each test file uses a different part of this

// the leading bytes of an independent and a dependent raw frame of Dolby's encoder, their audio left out
pub(crate) struct Heads {
    pub(crate) independent: &'static str,
    pub(crate) dependent: &'static str,
}

// 2.0 at 29.97 frames per second
pub(crate) const STEREO: Heads = Heads {
    independent: "bfcee7984004a7012e2c20304d805c8458d0a0c06013b583",
    dependent: "801ee6984004e6002e0c200e48405c840510030008023250",
};
// 5.1.4 at 25 frames per second
pub(crate) const FIVE_ONE_FOUR: Heads = Heads {
    independent: "bfcee5994009d039cbc556012ff5cb104cadd012512080808139b60b60001807",
    dependent: "801ee49940098b29cc10e6002ff5c3104cadd00793e8409c8018000093660000",
};
// 5.1 at 25 frames per second
pub(crate) const FIVE_ONE: Heads = Heads {
    independent: "bfcee598c00994385a2525012f8b080c82d05c8458d003009dac1aa65b09c890",
    dependent: "801ee498c009da3487da83002f83080301f05c84001800400036628006014000",
};
// immersive stereo at 25 frames per second
pub(crate) const IMMERSIVE_STEREO: Heads = Heads {
    independent: "bfcee59c20020d8097e4b080d1e89861646d249104b470015b584a882b2d84e4",
    dependent: "801ee49c20024c8017e430801ae248040005bc5f857b82b11010040a80c68449",
};

pub(crate) const RAW_FRAME_LEN: usize = 1300;

impl Heads {
    // each `true` is an independent frame
    pub(crate) fn raw_frames(&self, independent: &[bool]) -> Vec<Vec<u8>> {
        independent
            .iter()
            .map(|independent| {
                let head = if *independent {
                    self.independent
                } else {
                    self.dependent
                };
                let mut frame = unhex(head);
                frame.resize(RAW_FRAME_LEN, 0);
                frame
            })
            .collect()
    }
}

pub(crate) fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

// ETSI TS 103 190-1 annex G
pub(crate) fn sync_frame(raw: &[u8]) -> Vec<u8> {
    let mut frame = vec![0xAC, 0x40];
    frame.extend((raw.len() as u16).to_be_bytes());
    frame.extend(raw);
    frame
}

// the same with the 24-bit frame size and a checksum, whose value no reader here looks at
pub(crate) fn long_sync_frame_with_crc(raw: &[u8]) -> Vec<u8> {
    let mut frame = vec![0xAC, 0x41, 0xFF, 0xFF];
    frame.extend(&(raw.len() as u32).to_be_bytes()[1..]);
    frame.extend(raw);
    frame.extend([0, 0]);
    frame
}
