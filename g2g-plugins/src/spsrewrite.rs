// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use core::ops::Range;

use alloc::vec::Vec;

use g2g_core::VideoCodec;

use crate::annexb::{
    add_emulation_prevention, h265_nal_layer_id, nal_units, nalu_type, vcl_start, BitReader,
    BitWriter,
};
use crate::h264parse::H264_NAL_SPS;
use crate::h265parse::SPS_NUT;

const START_CODE: [u8; 4] = [0, 0, 0, 1];

// `rewrite` maps each base layer SPS NAL unit, header included, to its replacement
pub(crate) fn rewrite_sps(
    codec: VideoCodec,
    access_unit: &[u8],
    rewrite: impl Fn(&[u8]) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    let sps_nal_type = match codec {
        VideoCodec::H265 => SPS_NUT,
        _ => H264_NAL_SPS,
    };
    // HEVC with alpha has a second SPS, which describes the alpha samples
    let is_base_layer = |nal: &[u8]| codec != VideoCodec::H265 || h265_nal_layer_id(nal) == 0;
    let is_sps = |nal: &[u8]| nalu_type(codec, nal) == sps_nal_type && is_base_layer(nal);
    let headers_end = vcl_start(access_unit, codec).unwrap_or(access_unit.len());
    let (headers, slices) = access_unit.split_at(headers_end);
    if !nal_units(headers).any(is_sps) {
        return Some(access_unit.to_vec());
    }
    let mut rewritten = Vec::with_capacity(access_unit.len());
    for nal in nal_units(headers) {
        rewritten.extend_from_slice(&START_CODE);
        if is_sps(nal) {
            rewritten.extend(rewrite(nal)?);
        } else {
            rewritten.extend_from_slice(nal);
        }
    }
    rewritten.extend_from_slice(slices);
    Some(rewritten)
}

// the escaped payload of `rbsp` with the bits of `replaced` swapped for what `write` writes
pub(crate) fn replace_rbsp_bits(
    rbsp: &[u8],
    replaced: Range<usize>,
    write: impl FnOnce(&mut BitWriter) -> Option<()>,
) -> Option<Vec<u8>> {
    let mut source = BitReader::new(rbsp);
    let mut writer = BitWriter::default();
    for _ in 0..replaced.start {
        writer.write_bit(source.read_bit()?);
    }
    write(&mut writer)?;
    source.skip_bits(replaced.len())?;
    for _ in replaced.end..rbsp_stop_bit(rbsp)? {
        writer.write_bit(source.read_bit()?);
    }
    writer.write_bit(1);
    writer.align_to_byte();
    Some(add_emulation_prevention(writer.as_bytes()))
}

// position of rbsp_stop_one_bit, the last set bit of the RBSP
pub(crate) fn rbsp_stop_bit(rbsp: &[u8]) -> Option<usize> {
    let last = rbsp.iter().rposition(|&byte| byte != 0)?;
    Some(last * 8 + 7 - rbsp[last].trailing_zeros() as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sps_of_another_layer_stays_as_coded() {
        // nal_unit_type 33 in layers 0 and 1, then an IDR slice
        let base_sps = [0x42, 0x01, 0xAA];
        let alpha_sps = [0x42, 0x09, 0xBB];
        let slice = [0x26, 0x01, 0xCC];
        let access_unit = [base_sps, alpha_sps, slice]
            .map(|nal| [&START_CODE[..], &nal].concat())
            .concat();
        let rewritten = rewrite_sps(VideoCodec::H265, &access_unit, |nal| {
            Some([nal, &[0xDD]].concat())
        })
        .unwrap();
        let nals: Vec<&[u8]> = nal_units(&rewritten).collect();
        assert_eq!(nals, [&[0x42, 0x01, 0xAA, 0xDD][..], &alpha_sps, &slice]);
    }
}
