// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::av1frameheader::parse_av1_sequence_header;
use crate::av1frameheader::{
    parse_av1_frame_header, parse_av1_frame_lead, Av1FilmGrain, Av1FrameHeader, Av1InheritedParams,
    Av1RefFrames, Av1SequenceHeader, Av1TileGroupBytes, AV1_FRAME_TYPE_KEY, AV1_NUM_REF_FRAMES,
    AV1_REFS_PER_FRAME,
};
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
use crate::av1parse::OBU_SEQUENCE_HEADER;
use crate::av1parse::{Obu, OBU_FRAME, OBU_FRAME_HEADER, OBU_TEMPORAL_DELIMITER, OBU_TILE_GROUP};
use crate::streamrefused::StreamRefused;

pub(crate) const MALFORMED_AV1_FRAME_HEADER: StreamRefused =
    StreamRefused("malformed AV1 frame header");
pub(crate) const STRAY_AV1_TILE_GROUP: StreamRefused =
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

/// Reference-slot bookkeeping for one physical DPB image holding a decoded AV1
/// frame usable as a reference.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Av1SlotState {
    pub(crate) order_hint: u8,
    pub(crate) frame_type: u8,
    pub(crate) inherited: Av1InheritedParams,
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
#[derive(Debug)]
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

#[derive(Debug)]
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

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
#[derive(Debug)]
pub struct Av1Picture<'s> {
    pub(crate) sequence: alloc::sync::Arc<Av1SequenceHeader>,
    pub(crate) op: Av1Op<'s>,
}

pub(crate) const MISSING_AV1_SEQUENCE_HEADER: StreamRefused =
    StreamRefused("AV1 frame before the first sequence header");
#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
const MALFORMED_AV1_SEQUENCE_HEADER: StreamRefused = StreamRefused("malformed AV1 sequence header");
pub(crate) const MISSING_AV1_REFERENCE: StreamRefused =
    StreamRefused("AV1 frame names a reference frame the stream never sent");
// what a lost or corrupt packet leaves behind, which the next keyframe repairs
pub(crate) const AV1_DAMAGE_REFUSALS: [StreamRefused; 4] = [
    MALFORMED_AV1_FRAME_HEADER,
    STRAY_AV1_TILE_GROUP,
    MISSING_AV1_SEQUENCE_HEADER,
    MISSING_AV1_REFERENCE,
];

#[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
pub(crate) fn split_av1_pictures<'s>(
    sequence: &mut Option<alloc::sync::Arc<Av1SequenceHeader>>,
    stream: &'s [u8],
) -> Result<alloc::vec::Vec<Av1Picture<'s>>, StreamRefused> {
    let mut pictures = alloc::vec::Vec::new();
    let obus = crate::av1parse::obus(stream);
    for run in obus.chunk_by(|_, next| next.obu_type != OBU_SEQUENCE_HEADER) {
        if let Some(header) = run.iter().find(|obu| obu.obu_type == OBU_SEQUENCE_HEADER) {
            let parsed =
                parse_av1_sequence_header(header.payload).ok_or(MALFORMED_AV1_SEQUENCE_HEADER)?;
            *sequence = Some(alloc::sync::Arc::new(parsed));
        }
        let Some(sequence) = sequence.as_ref() else {
            let codes_a_frame = run
                .iter()
                .any(|obu| matches!(obu.obu_type, OBU_FRAME | OBU_FRAME_HEADER | OBU_TILE_GROUP));
            if codes_a_frame {
                return Err(MISSING_AV1_SEQUENCE_HEADER);
            }
            continue;
        };
        let ops = av1_operations(run.iter().copied(), sequence)?;
        pictures.extend(ops.into_iter().map(|op| Av1Picture {
            sequence: sequence.clone(),
            op,
        }));
    }
    Ok(pictures)
}

// `RefFrameName` LAST_FRAME..ALTREF_FRAME of an inter frame, as DPB slots
pub(crate) type Av1ReferenceNameSlots = [Option<usize>; AV1_REFS_PER_FRAME];

#[derive(Debug)]
pub(crate) struct Av1PictureSlots {
    pub(crate) target: usize,
    pub(crate) name_slots: Av1ReferenceNameSlots,
    pub(crate) state: Av1SlotState,
}

#[derive(Debug)]
pub(crate) struct Av1References {
    /// AV1 virtual reference slot (0..8) -> DPB slot (`None` = empty).
    frame_slots: [Option<usize>; AV1_NUM_REF_FRAMES],
    /// Per DPB slot, the decoded frame's reference bookkeeping (`None` = free).
    states: alloc::vec::Vec<Option<Av1SlotState>>,
}

impl Av1References {
    pub(crate) fn new(num_slots: usize) -> Self {
        Self {
            frame_slots: [None; AV1_NUM_REF_FRAMES],
            states: alloc::vec![None; num_slots],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.frame_slots.fill(None);
        self.states.fill(None);
    }

    #[cfg(all(target_os = "windows", feature = "d3d12-decode"))]
    pub(crate) fn frame_slots(&self) -> [Option<usize>; AV1_NUM_REF_FRAMES] {
        self.frame_slots
    }

    pub(crate) fn state(&self, slot: usize) -> &Av1SlotState {
        self.states[slot]
            .as_ref()
            .expect("a decoded slot has state")
    }

    /// Resolve a `show_existing_frame` header to the DPB slot it displays,
    /// applying the reference refresh AV1 requires when the shown frame is a key
    /// frame (`refresh_frame_flags = allFrames`; spec 7.4 / 5.9.2).
    pub(crate) fn show_existing_slot(
        &mut self,
        payload: &[u8],
        seq: &Av1SequenceHeader,
    ) -> Result<usize, StreamRefused> {
        let fh = parse_av1_frame_header(payload, seq, &self.ref_frames())
            .ok_or(MALFORMED_AV1_FRAME_HEADER)?;
        let slot = self
            .frame_slots
            .get(usize::from(fh.frame_to_show_map_idx))
            .copied()
            .flatten()
            .ok_or(MISSING_AV1_REFERENCE)?;
        // Showing a stored KEY_FRAME refreshes every reference slot to it.
        if fh.frame_type == AV1_FRAME_TYPE_KEY {
            self.frame_slots = [Some(slot); AV1_NUM_REF_FRAMES];
        }
        Ok(slot)
    }

    /// Build the reference-frame context the frame-header parse needs from the
    /// current DPB mapping.
    fn ref_frames(&self) -> Av1RefFrames {
        let mut r = Av1RefFrames::default();
        for (v, slot) in self.frame_slots.iter().enumerate() {
            let Some(st) = slot.and_then(|slot| self.states[slot]) else {
                continue;
            };
            r.valid[v] = true;
            r.order_hint[v] = st.order_hint;
            r.frame_type[v] = st.frame_type;
            r.upscaled_width[v] = st.upscaled_width;
            r.frame_height[v] = st.frame_height;
            r.render_width[v] = st.render_width;
            r.render_height[v] = st.render_height;
            r.inherited[v] = st.inherited;
        }
        r
    }

    fn copied_film_grain(&self, coded: &Av1FilmGrain) -> Option<Av1FilmGrain> {
        let slot = self.frame_slots[usize::from(coded.ref_idx)]?;
        // `load_grain_params` (AV1 spec 5.9.30) copies `apply_grain` too, so a reference without grain turns it off
        Some(Av1FilmGrain {
            seed: coded.seed,
            ..self.state(slot).film_grain
        })
    }

    pub(crate) fn parse_frame_header(
        &self,
        frame: &Av1CodedFrame<'_>,
        seq: &Av1SequenceHeader,
    ) -> Result<Av1FrameHeader, StreamRefused> {
        let mut fh = parse_av1_frame_header(frame.header(), seq, &self.ref_frames())
            .ok_or(MALFORMED_AV1_FRAME_HEADER)?;
        // Resolve film grain: an `update_grain == 0` frame copies its params from a
        // reference frame. Resolve against the stored per-slot grain so the params
        // are complete for synthesis and for a later frame that copies from this one.
        if fh.film_grain.apply_grain && !fh.film_grain.update_grain {
            fh.film_grain = self
                .copied_film_grain(&fh.film_grain)
                .ok_or(MISSING_AV1_REFERENCE)?;
        }
        // A coded frame carries tile data, so it can never be a show_existing_frame
        // (that is a bare OBU_FRAME_HEADER, routed to `show_existing_slot`).
        (!fh.show_existing_frame)
            .then_some(fh)
            .ok_or(MALFORMED_AV1_FRAME_HEADER)
    }

    pub(crate) fn begin_frame(
        &self,
        fh: &Av1FrameHeader,
    ) -> Result<Av1PictureSlots, StreamRefused> {
        // The slot for this frame: one not currently a reference.
        let target = (0..self.states.len())
            .find(|&slot| !self.holds(slot))
            .ok_or(MALFORMED_AV1_FRAME_HEADER)?;
        let mut name_slots = [None; AV1_REFS_PER_FRAME];
        if !fh.frame_is_intra {
            for (name_slot, &idx) in name_slots.iter_mut().zip(&fh.ref_frame_idx) {
                let slot = self.frame_slots[idx as usize].ok_or(MISSING_AV1_REFERENCE)?;
                *name_slot = Some(slot);
            }
        }
        Ok(Av1PictureSlots {
            target,
            name_slots,
            state: Av1SlotState {
                order_hint: fh.order_hint,
                frame_type: fh.frame_type,
                inherited: fh.inherited_params(),
                upscaled_width: fh.upscaled_width,
                frame_height: fh.frame_height,
                render_width: fh.render_width,
                render_height: fh.render_height,
                film_grain: fh.film_grain,
            },
        })
    }

    pub(crate) fn end_frame(&mut self, fh: &Av1FrameHeader, slots: &Av1PictureSlots) {
        self.states[slots.target] = Some(slots.state);
        for (v, frame_slot) in self.frame_slots.iter_mut().enumerate() {
            if fh.refresh_frame_flags & (1 << v) != 0 {
                *frame_slot = Some(slots.target);
            }
        }
    }

    fn holds(&self, slot: usize) -> bool {
        self.frame_slots.contains(&Some(slot))
    }
}

#[cfg(all(test, target_os = "windows", feature = "d3d12-decode"))]
mod tests {
    use super::*;

    const SMALL: &[u8] = include_bytes!("../tests/fixtures/av1_320x180_globalmotion.obu");
    const LARGE: &[u8] = include_bytes!("../tests/fixtures/av1_640x480.obu");

    #[test]
    fn frames_follow_the_sequence_header_before_them() {
        let joined = [SMALL, LARGE].concat();
        let mut sequence = None;
        let pictures = split_av1_pictures(&mut sequence, &joined).expect("split");
        let widths: alloc::vec::Vec<u32> = pictures
            .iter()
            .map(|picture| picture.sequence.max_frame_width_minus_1 + 1)
            .collect();
        let first_large = widths
            .iter()
            .position(|&width| width == 640)
            .expect("the second sequence");
        assert!(first_large > 0);
        assert!(widths[..first_large].iter().all(|&width| width == 320));
        assert!(widths[first_large..].iter().all(|&width| width == 640));

        // a later buffer without a sequence header keeps the newest one
        let without_header = crate::av1parse::obus(LARGE)
            .iter()
            .rfind(|obu| obu.obu_type == OBU_FRAME)
            .expect("a frame")
            .payload;
        let mut frame = alloc::vec![(OBU_FRAME << 3) | 0b10];
        crate::av1parse::write_leb128(without_header.len(), &mut frame);
        frame.extend_from_slice(without_header);
        let later = split_av1_pictures(&mut sequence, &frame).expect("split");
        assert_eq!(later[0].sequence.max_frame_width_minus_1 + 1, 640);
        assert_eq!(
            split_av1_pictures(&mut None, &frame).unwrap_err(),
            MISSING_AV1_SEQUENCE_HEADER
        );
    }
}

#[cfg(test)]
mod film_grain_tests {
    use super::*;

    const REFERENCE_SEED: u16 = 1;
    const CODED_SEED: u16 = 7;

    fn grain_copied_from(reference: Option<Av1FilmGrain>) -> Option<Av1FilmGrain> {
        let mut references = Av1References::new(1);
        if let Some(film_grain) = reference {
            references.frame_slots[0] = Some(0);
            references.states[0] = Some(Av1SlotState {
                order_hint: 0,
                frame_type: AV1_FRAME_TYPE_KEY,
                inherited: Av1RefFrames::default().inherited[0],
                upscaled_width: 0,
                frame_height: 0,
                render_width: 0,
                render_height: 0,
                film_grain,
            });
        }
        references.copied_film_grain(&Av1FilmGrain {
            apply_grain: true,
            seed: CODED_SEED,
            ..Av1FilmGrain::default()
        })
    }

    #[test]
    fn copied_grain_keeps_only_the_coded_seed() {
        let copied = grain_copied_from(Some(Av1FilmGrain {
            apply_grain: true,
            seed: REFERENCE_SEED,
            scaling_shift: 9,
            ..Av1FilmGrain::default()
        }))
        .expect("the reference exists");
        assert!(copied.apply_grain);
        assert_eq!((copied.seed, copied.scaling_shift), (CODED_SEED, 9));
    }

    #[test]
    fn a_reference_without_grain_turns_grain_off() {
        let copied =
            grain_copied_from(Some(Av1FilmGrain::default())).expect("the reference exists");
        assert!(!copied.apply_grain);
    }

    #[test]
    fn grain_from_a_missing_reference_is_refused() {
        assert!(grain_copied_from(None).is_none());
    }
}
