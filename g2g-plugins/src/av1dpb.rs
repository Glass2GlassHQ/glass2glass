// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

use crate::annexb::BitReader;
use crate::av1frameheader::{
    av1_relative_dist, Av1FilmGrain, Av1InheritedParams, Av1SequenceHeader, Av1TileGroupBytes,
    AV1_FRAME_TYPE_KEY, AV1_NUM_REF_FRAMES,
};
use crate::av1parse::{Obu, OBU_FRAME, OBU_FRAME_HEADER, OBU_TEMPORAL_DELIMITER, OBU_TILE_GROUP};
use crate::streamrefused::StreamRefused;

pub(crate) const MALFORMED_AV1_FRAME_HEADER: StreamRefused =
    StreamRefused("malformed AV1 frame header");
const STRAY_AV1_TILE_GROUP: StreamRefused =
    StreamRefused("AV1 tile group without a frame header before it");

// the decoder decodes operating point 0, as dav1d and aomdec do by default
pub(crate) fn av1_operating_point_obus<'s>(
    obus: impl IntoIterator<Item = Obu<'s>>,
    seq: &Av1SequenceHeader,
) -> impl Iterator<Item = Obu<'s>> {
    let operating_point_idc = seq.operating_point_idc0;
    obus.into_iter()
        .filter(move |obu| obu.in_operating_point(operating_point_idc))
}

/// The leading fields of an AV1 frame header (spec 5.9.2), enough to classify a
/// coded frame by type and whether it is shown. The full uncompressed header
/// (frame size, tile info, quant, loop filter, ...) belongs to the DPB decode
/// path.
#[derive(Debug, Clone, Copy)]
pub struct Av1FrameLead {
    pub show_existing_frame: bool,
    /// Frame type when directly coded; `0xff` for a `show_existing_frame` (the
    /// type comes from the referenced slot, unknown from the header alone).
    pub frame_type: u8,
    pub show_frame: bool,
}

/// Parse the leading fields of a frame header / frame OBU payload. `seq` gives
/// the context (reduced header, frame-id presence) needed to place the reader.
pub fn parse_av1_frame_lead(payload: &[u8], seq: &Av1SequenceHeader) -> Option<Av1FrameLead> {
    let mut br = BitReader::new(payload);
    if seq.reduced_still_picture_header {
        return Some(Av1FrameLead {
            show_existing_frame: false,
            frame_type: AV1_FRAME_TYPE_KEY,
            show_frame: true,
        });
    }
    let show_existing_frame = br.read_bit()? == 1;
    if show_existing_frame {
        br.read_bits(3)?; // frame_to_show_map_idx
                          // decoder_model temporal_point_info is skipped: this classifier does
                          // not target streams that carry a decoder model.
        if seq.frame_id_numbers_present_flag {
            let id_len = seq.additional_frame_id_length_minus_1 as u32
                + seq.delta_frame_id_length_minus_2 as u32
                + 3;
            br.read_bits(id_len)?; // display_frame_id
        }
        return Some(Av1FrameLead {
            show_existing_frame: true,
            frame_type: 0xff,
            show_frame: true,
        });
    }
    let frame_type = br.read_bits(2)? as u8;
    let show_frame = br.read_bit()? == 1;
    Some(Av1FrameLead {
        show_existing_frame: false,
        frame_type,
        show_frame,
    })
}

/// Reference-slot bookkeeping for one physical DPB image holding a decoded AV1
/// frame usable as a reference.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Av1SlotState {
    pub(crate) order_hint: u8,
    pub(crate) frame_type: u8,
    pub(crate) saved_order_hints: [u8; AV1_NUM_REF_FRAMES],
    // bit n set when reference name n lies after this frame in display order
    pub(crate) ref_frame_sign_bias: u8,
    pub(crate) inherited: Av1InheritedParams,
    pub(crate) disable_frame_end_update_cdf: bool,
    pub(crate) segmentation_enabled: bool,
    pub(crate) upscaled_width: u32,
    pub(crate) frame_height: u32,
    pub(crate) render_width: u32,
    pub(crate) render_height: u32,
    /// The resolved (ref-copy applied) film grain for this decoded frame, used to
    /// synthesize grain when the frame is displayed directly or via
    /// `show_existing_frame`, and as the copy source for a later `update_grain == 0`.
    pub(crate) film_grain: Av1FilmGrain,
}

impl Av1SlotState {
    // the driver reads an AV1 frame's size from its picture resource extent only,
    // and dav1d outputs the frame at this size too
    pub(crate) fn coded_extent(&self) -> (u32, u32) {
        (self.upscaled_width, self.frame_height)
    }
}

/// One display-order-relevant operation from an AV1 bitstream walk. An `OBU_FRAME`,
/// or an `OBU_FRAME_HEADER` with the `OBU_TILE_GROUP`s after it, carries a coded
/// frame to decode; an `OBU_FRAME_HEADER` with `show_existing_frame` re-displays a
/// stored reference without decoding. `output` is set on the last shown frame of
/// each temporal unit, the only one emitted.
pub(crate) enum Av1Op<'s> {
    Decode {
        frame: Av1CodedFrame<'s>,
        output: bool,
    },
    ShowExisting {
        payload: &'s [u8],
        output: bool,
    },
}

pub(crate) enum Av1CodedFrame<'s> {
    // an `OBU_FRAME` payload, the tile group follows the byte-aligned header
    Combined(&'s [u8]),
    Split {
        header: &'s [u8],
        tile_groups: alloc::vec::Vec<&'s [u8]>,
    },
}

impl Av1Op<'_> {
    pub(crate) fn mark_output(&mut self) {
        match self {
            Av1Op::Decode { output, .. } | Av1Op::ShowExisting { output, .. } => *output = true,
        }
    }

    pub(crate) fn repeats_split_header(&self, header_payload: &[u8]) -> bool {
        match self {
            Av1Op::Decode {
                frame:
                    Av1CodedFrame::Split {
                        header,
                        tile_groups,
                    },
                ..
            } => tile_groups.is_empty() || *header == header_payload,
            _ => false,
        }
    }
}

impl<'s> Av1CodedFrame<'s> {
    pub(crate) fn header(&self) -> &'s [u8] {
        match self {
            Av1CodedFrame::Combined(payload) => payload,
            Av1CodedFrame::Split { header, .. } => header,
        }
    }

    // the byte ranges written to the bitstream buffer, back to back, and where
    // each tile group lands in it
    pub(crate) fn bitstream_layout(
        &self,
        header_byte_len: usize,
    ) -> Option<(
        alloc::vec::Vec<&'s [u8]>,
        alloc::vec::Vec<Av1TileGroupBytes<'s>>,
    )> {
        match self {
            Av1CodedFrame::Combined(payload) => {
                let group = Av1TileGroupBytes {
                    buffer_offset: header_byte_len,
                    bytes: payload.get(header_byte_len..)?,
                };
                Some((alloc::vec![*payload], alloc::vec![group]))
            }
            Av1CodedFrame::Split {
                header,
                tile_groups,
            } => {
                let mut units = alloc::vec::Vec::with_capacity(1 + tile_groups.len());
                units.push(*header);
                let mut groups = alloc::vec::Vec::with_capacity(tile_groups.len());
                let mut buffer_offset = header.len();
                for &bytes in tile_groups {
                    units.push(bytes);
                    groups.push(Av1TileGroupBytes {
                        buffer_offset,
                        bytes,
                    });
                    buffer_offset = buffer_offset.checked_add(bytes.len())?;
                }
                Some((units, groups))
            }
        }
    }
}

/// Walk the bitstream into an ordered op list (`OBU_FRAME`, or `OBU_FRAME_HEADER`
/// plus `OBU_TILE_GROUP`s -> `Decode`, an `OBU_FRAME_HEADER` with
/// `show_existing_frame` -> `ShowExisting`). The walk skips every OBU outside
/// operating point 0. Only the last shown frame of a temporal unit is
/// marked for output: in a scalable stream that is its highest spatial layer,
/// as aomdec and dav1d with `all_layers` off emit. A temporal unit ends at a
/// temporal delimiter or the end of `obus`.
pub(crate) fn av1_operations<'s>(
    obus: impl IntoIterator<Item = Obu<'s>>,
    seq: &Av1SequenceHeader,
) -> Result<alloc::vec::Vec<Av1Op<'s>>, StreamRefused> {
    let mut ops: alloc::vec::Vec<Av1Op<'s>> = alloc::vec::Vec::new();
    // index into `ops` of the split frame whose tile groups are still arriving
    let mut collecting: Option<usize> = None;
    // index into `ops` of the latest shown frame of the current temporal unit
    let mut last_shown: Option<usize> = None;
    for obu in av1_operating_point_obus(obus, seq) {
        match obu.obu_type {
            OBU_TEMPORAL_DELIMITER => {
                collecting = None;
                if let Some(index) = last_shown.take() {
                    ops[index].mark_output();
                }
            }
            OBU_FRAME => {
                collecting = None;
                let lead =
                    parse_av1_frame_lead(obu.payload, seq).ok_or(MALFORMED_AV1_FRAME_HEADER)?;
                if lead.show_frame {
                    last_shown = Some(ops.len());
                }
                ops.push(Av1Op::Decode {
                    frame: Av1CodedFrame::Combined(obu.payload),
                    output: false,
                });
            }
            OBU_FRAME_HEADER => {
                // spec 7.5: a frame header before the frame's last tile group
                // is a copy of it
                let repeats_collecting_header =
                    collecting.is_some_and(|index| ops[index].repeats_split_header(obu.payload));
                if repeats_collecting_header {
                    continue;
                }
                collecting = None;
                let lead =
                    parse_av1_frame_lead(obu.payload, seq).ok_or(MALFORMED_AV1_FRAME_HEADER)?;
                if lead.show_frame {
                    last_shown = Some(ops.len());
                }
                if lead.show_existing_frame {
                    ops.push(Av1Op::ShowExisting {
                        payload: obu.payload,
                        output: false,
                    });
                    continue;
                }
                collecting = Some(ops.len());
                ops.push(Av1Op::Decode {
                    frame: Av1CodedFrame::Split {
                        header: obu.payload,
                        tile_groups: alloc::vec::Vec::new(),
                    },
                    output: false,
                });
            }
            OBU_TILE_GROUP => {
                let Some(Av1Op::Decode {
                    frame: Av1CodedFrame::Split { tile_groups, .. },
                    ..
                }) = collecting.and_then(|index| ops.get_mut(index))
                else {
                    return Err(STRAY_AV1_TILE_GROUP);
                };
                tile_groups.push(obu.payload);
            }
            // OBU_REDUNDANT_FRAME_HEADER repeats a frame header already read
            _ => {}
        }
    }
    if let Some(index) = last_shown {
        ops[index].mark_output();
    }
    Ok(ops)
}

// RefFrameSignBias as the Vulkan bitmask, `order_hints` indexed by reference name
pub(crate) fn av1_ref_frame_sign_bias(
    order_hints: &[u8; AV1_NUM_REF_FRAMES],
    current_order_hint: u8,
    order_hint_bits: u32,
) -> u8 {
    let mut mask = 0u8;
    for (name, &hint) in order_hints.iter().enumerate().skip(1) {
        let distance = av1_relative_dist(
            order_hint_bits,
            i32::from(hint),
            i32::from(current_order_hint),
        );
        if distance > 0 {
            mask |= 1 << name;
        }
    }
    mask
}
