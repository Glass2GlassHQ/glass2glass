// Copyright (C) 2026 Aaron Boxer <boxerab@protonmail.com>
//
// SPDX-License-Identifier: MPL-2.0

//! CEA-608 / CEA-708 closed-caption decoding (`no_std`): mine the
//! `cc_data` byte triples from H.264 / H.265 SEI `user_data_registered_itu_t_t35`
//! messages (or MPEG-1 / MPEG-2 picture `user_data`), then decode them into
//! timed [`Cue`]s the existing overlay path
//! renders (`crate::textoverlay`). Pure byte / bit work with no OS dependency, so
//! it sits on the `no_std + alloc` baseline alongside `crate::subparse`; the
//! `crate::ccextract` element wraps it as a pipeline node.
//!
//! Closed captions ride *inside* the compressed video bitstream, not in a
//! container text track: each coded picture may carry an SEI message (or an
//! MPEG-2 `user_data` block) whose payload (ATSC A/53 / SCTE-128) is a `cc_data`
//! block of `(cc_type, cc_data_1,
//! cc_data_2)` triples. `cc_type` 0/1 are the two fields of legacy CEA-608
//! line-21 captions; 2/3 are CEA-708 DTVCC packet bytes. This module decodes the
//! CEA-608 field-1 path (pop-on captions, the basic North-American
//! character set, channel CC1); CEA-608 positioning / channels / roll-up and
//! CEA-708 are layered on in later milestones.
//!
//! **Never trust the stream.** Counts, lengths, and offsets come from an
//! attacker-controlled bitstream, so every read is bounds-checked and a malformed
//! SEI yields no triples rather than panicking.

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use g2g_core::{ClosedCaptionFormat, VideoCodec};

use crate::annexb::add_emulation_prevention;
#[cfg(feature = "metadata")]
use crate::cea708style::{Pen, WindowFill, WindowLook};
use crate::subparse::{span_style, Cue, CueSettings, TextAlign};

/// One closed-caption byte triple extracted from a `cc_data` block: a two-bit
/// `cc_type` and the two caption data bytes. `cc_type` 0/1 select CEA-608 line-21
/// field 1/2; 2 is a CEA-708 DTVCC packet continuation and 3 a packet start. Only
/// triples whose `cc_valid` bit was set are surfaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CcTriple {
    /// The two-bit data-channel type (0..=3).
    pub cc_type: u8,
    /// First caption data byte (`cc_data_1`), parity bit still present.
    pub b0: u8,
    /// Second caption data byte (`cc_data_2`), parity bit still present.
    pub b1: u8,
}

/// The frame-metadata form of a triple is the same three fields; converting lets
/// the parser attach what it extracted and an inserter re-author it, without
/// `g2g-core` depending on this crate.
#[cfg(feature = "metadata")]
impl From<CcTriple> for g2g_core::meta::CaptionTriple {
    fn from(t: CcTriple) -> Self {
        g2g_core::meta::CaptionTriple {
            cc_type: t.cc_type,
            b0: t.b0,
            b1: t.b1,
        }
    }
}

#[cfg(feature = "metadata")]
impl From<g2g_core::meta::CaptionTriple> for CcTriple {
    fn from(t: g2g_core::meta::CaptionTriple) -> Self {
        CcTriple {
            cc_type: t.cc_type,
            b0: t.b0,
            b1: t.b1,
        }
    }
}

/// ATSC A/53 user-identifier `GA94` marking a `cc_data` ATSC1 user-data SEI.
pub(crate) const USER_IDENTIFIER_GA94: [u8; 4] = *b"GA94";
/// `user_data_type_code` selecting `cc_data` within an ATSC1 user-data block.
const USER_DATA_TYPE_CC: u8 = 0x03;

/// Extract every valid `cc_data` triple one access unit (`au`) of `codec` carries
/// in band. H.264 / H.265 (Annex-B or AVCC framed) carry it in a
/// `user_data_registered_itu_t_t35` SEI message tagged `GA94`; MPEG-1 / MPEG-2
/// carry the same ATSC block in picture `user_data`. Returns triples in
/// transmission order; a malformed block is skipped.
pub fn extract_cc_data(au: &[u8], codec: VideoCodec) -> Vec<CcTriple> {
    if codec == VideoCodec::Mpeg2 {
        return extract_mpeg2_cc_data(au);
    }
    crate::sei::parse_au(au, codec, crate::sei::PicTimingContext::default()).captions
}

/// Extract every valid `cc_data` triple carried in the `user_data` blocks
/// (`00 00 01 B2`) of one MPEG-1 / MPEG-2 video access unit, the ATSC A/53 Part 4
/// caption carrier. Each block is an `ATSC_identifier` (`GA94`) then the same
/// `cc_data` structure the H.264 / H.265 SEI path parses, so only the wrapper
/// differs: the SEI form prefixes an ITU-T T.35 country / provider code, this one
/// starts at the identifier.
pub fn extract_mpeg2_cc_data(au: &[u8]) -> Vec<CcTriple> {
    let mut out = Vec::new();
    crate::mpeg2video::for_each_user_data(au, |block| parse_atsc_user_data(block, &mut out));
    out
}

pub(crate) fn cc_t35_payload(triples: &[CcTriple]) -> Vec<u8> {
    let cc_count = triples.len().min(0x1F);
    let mut payload = Vec::with_capacity(9 + cc_count * 3);
    payload.extend_from_slice(&crate::sei::ATSC_T35_HEADER);
    payload.extend_from_slice(&USER_IDENTIFIER_GA94);
    payload.push(USER_DATA_TYPE_CC); // user_data_type_code: cc_data
    payload.push(0xC0 | cc_count as u8); // reserved | process_cc_data_flag | cc_count
    payload.push(0xFF); // em_data
    payload.extend_from_slice(&write_cc_data(&triples[..cc_count]));
    payload.push(0xFF); // marker_bits trailer
    payload
}

/// Build an Annex-B SEI NAL carrying `triples` as an ATSC A/53 `GA94` `cc_data`
/// block, the inverse of [`extract_cc_data`]: the NAL an inserter prepends to an
/// access unit so a downstream decoder (or TV) recovers the captions. The SEI RBSP
/// is emulation-prevention escaped, and the NAL header is the codec's SEI form
/// (H.264 type 6, one byte; H.265 prefix-SEI type 39, two bytes). Returns the NAL
/// with a 4-byte start code. Up to 31 triples (the 5-bit `cc_count`); excess is
/// truncated.
pub fn build_cc_sei(triples: &[CcTriple], codec: VideoCodec) -> Vec<u8> {
    let payload = cc_t35_payload(triples);

    // SEI message: payloadType 4 (0xFF-extended), payloadSize (0xFF-extended), payload.
    let mut rbsp = Vec::new();
    use crate::sei::write_ff_extended;
    write_ff_extended(&mut rbsp, crate::sei::PAYLOAD_USER_DATA_REGISTERED);
    write_ff_extended(&mut rbsp, payload.len());
    rbsp.extend_from_slice(&payload);
    rbsp.push(0x80); // rbsp_trailing_bits

    let mut nal = alloc::vec![0x00, 0x00, 0x00, 0x01];
    match codec {
        // H.265 prefix-SEI: nal_unit_type 39, layer 0, tid 1 -> 0x4E 0x01.
        VideoCodec::H265 => nal.extend_from_slice(&[0x4E, 0x01]),
        // H.264 SEI: nal_unit_type 6.
        _ => nal.push(0x06),
    }
    nal.extend_from_slice(&add_emulation_prevention(&rbsp));
    nal
}

/// Serialize `triples` into the ATSC `cc_data` byte layout: three bytes each,
/// `(marker bits | cc_valid | cc_type, cc_data_1, cc_data_2)`. The form a caption
/// SEI carries, and the payload of a
/// [`Caps::ClosedCaption`](g2g_core::Caps::ClosedCaption) frame, so a container
/// raw-caption track and an in-band SEI feed one decoder.
pub fn write_cc_data(triples: &[CcTriple]) -> Vec<u8> {
    let mut out = Vec::with_capacity(triples.len() * 3);
    for t in triples {
        out.push(0xF8 | 0x04 | (t.cc_type & 0x03)); // marker | cc_valid | cc_type
        out.push(t.b0);
        out.push(t.b1);
    }
    out
}

/// Parse a packed `cc_data` triple stream (the inverse of [`write_cc_data`]),
/// keeping the triples whose `cc_valid` bit is set. A trailing partial triple is
/// ignored, so a truncated payload yields the complete triples it held.
pub fn parse_cc_data(data: &[u8]) -> Vec<CcTriple> {
    let mut out = Vec::with_capacity(data.len() / 3);
    append_cc_data(data, &mut out);
    out
}

/// Append the valid triples of a packed `cc_data` byte stream to `out`; the
/// allocation-free core of [`parse_cc_data`], shared with the ATSC user-data
/// parser.
fn append_cc_data(data: &[u8], out: &mut Vec<CcTriple>) {
    for t in data.as_chunks::<3>().0 {
        if t[0] & 0x04 != 0 {
            out.push(CcTriple {
                cc_type: t[0] & 0x03,
                b0: t[1],
                b1: t[2],
            });
        }
    }
}

/// Parse a `user_data_registered_itu_t_t35` payload, appending `cc_data` triples
/// when it is an ATSC1 `GA94` caption block. Layout: `itu_t_t35_country_code`
/// (0xB5 USA, with a 0xFF escape), `provider_code` (16 bits), then the ATSC
/// user-data block [`parse_atsc_user_data`] reads.
pub(crate) fn parse_caption_payload(p: &[u8], out: &mut Vec<CcTriple>) {
    if let Some(block) = atsc_user_data(p) {
        parse_atsc_user_data(block, out);
    }
}

fn atsc_user_data(t35: &[u8]) -> Option<&[u8]> {
    // A 0xFF country code is followed by an extension byte (T.35 escape).
    let country_len = if t35.first() == Some(&0xFF) { 2 } else { 1 };
    // provider_code (16 bits) sits between the country code and the identifier.
    t35.get(country_len + 2..)
}

#[cfg(feature = "metadata")]
pub(crate) fn is_cc_data_message(payload_type: usize, payload: &[u8]) -> bool {
    payload_type == crate::sei::PAYLOAD_USER_DATA_REGISTERED
        && atsc_user_data(payload).is_some_and(|block| {
            block.starts_with(&USER_IDENTIFIER_GA94) && block.get(4) == Some(&USER_DATA_TYPE_CC)
        })
}

/// Parse an ATSC A/53 user-data block from its `user_identifier` on, appending the
/// `cc_data` triples it carries. Layout: `user_identifier` (32 bits, `GA94`),
/// `user_data_type_code` (8 bits, 0x03 = `cc_data`), a flags byte holding
/// `process_cc_data_flag` and `cc_count`, an `em_data` byte, then `cc_count`
/// triples. Shared by the two wrappers that carry the block: an H.264 / H.265 SEI
/// (ITU-T T.35 prefixed) and MPEG-2 picture `user_data` (bare). A block whose
/// `cc_count` outruns the bytes present is malformed, so it yields no triples
/// rather than a partial read.
pub(crate) fn parse_atsc_user_data(p: &[u8], out: &mut Vec<CcTriple>) {
    if !p.starts_with(&USER_IDENTIFIER_GA94) {
        return;
    }
    if p.get(4) != Some(&USER_DATA_TYPE_CC) {
        return;
    }
    let Some(&flags) = p.get(5) else { return };
    // process_cc_data_flag (bit 6) must be set; cc_count is the low 5 bits.
    if flags & 0x40 == 0 {
        return;
    }
    let cc_count = (flags & 0x1F) as usize;
    // identifier (4) + type code (1) + flags (1) + em_data (1).
    const TRIPLES_OFFSET: usize = 7;
    let Some(triples) = cc_count
        .checked_mul(3)
        .and_then(|len| TRIPLES_OFFSET.checked_add(len))
        .and_then(|end| p.get(TRIPLES_OFFSET..end))
    else {
        return;
    };
    append_cc_data(triples, out);
}

/// The visible row count of a CEA-608 caption grid (rows 1..=15).
const ROWS: usize = 15;
/// The visible column count of a CEA-608 caption row.
const COLS: usize = 32;

/// Which of the four CEA-608 caption services to decode. Each line-21 field
/// carries two interleaved channels selected by the channel bit of the control
/// codes: CC1 / CC2 ride field 1 (`cc_type` 0), CC3 / CC4 field 2 (`cc_type` 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cea608Channel {
    /// Field 1, channel 1 (the primary captions).
    #[default]
    Cc1,
    /// Field 1, channel 2.
    Cc2,
    /// Field 2, channel 1.
    Cc3,
    /// Field 2, channel 2.
    Cc4,
}

impl Cea608Channel {
    /// The line-21 field (`cc_type`) this channel rides: 0 for CC1/CC2, 1 for CC3/CC4.
    pub fn field(self) -> u8 {
        match self {
            Cea608Channel::Cc1 | Cea608Channel::Cc2 => 0,
            Cea608Channel::Cc3 | Cea608Channel::Cc4 => 1,
        }
    }

    /// The in-field channel number (1 or 2) the control-code channel bit selects.
    fn channel(self) -> u8 {
        match self {
            Cea608Channel::Cc1 | Cea608Channel::Cc3 => 1,
            Cea608Channel::Cc2 | Cea608Channel::Cc4 => 2,
        }
    }
}

/// Caption presentation mode, set by the misc-control commands: pop-on loads a
/// hidden back buffer flipped on by EOC; roll-up types into the displayed window
/// and scrolls on CR; paint-on writes directly to the displayed buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    PopOn,
    RollUp,
    PaintOn,
}

/// True when every cell of a caption grid is blank (a space). Shared by the
/// CEA-608 `Screen` and CEA-708 `Window`, whose grids differ in backing storage
/// (fixed array vs `Vec`) but present the same rows-of-chars shape.
fn grid_is_empty<R: AsRef<[char]>>(rows: impl IntoIterator<Item = R>) -> bool {
    rows.into_iter()
        .all(|r| r.as_ref().iter().all(|&c| c == ' '))
}

/// Join the non-blank rows top-to-bottom into cue text: each row collected to a
/// string with its leading and trailing padding trimmed, blank rows dropped.
/// Shared by the CEA-608 `Screen` and CEA-708 `Window` grid renderers.
fn grid_text<R: AsRef<[char]>>(rows: impl IntoIterator<Item = R>) -> String {
    let mut out = String::new();
    for r in rows {
        let line: String = r.as_ref().iter().collect();
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(trimmed);
    }
    out
}

#[cfg(feature = "metadata")]
// One non-blank row of a caption that is on screen, placed by percent of the safe caption area.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ShownRow {
    pub(crate) text: String,
    pub(crate) line_percent: f32,
    pub(crate) position_percent: f32,
    pub(crate) align: TextAlign,
    pub(crate) color: Option<[u8; 4]>,
    pub(crate) pens: Vec<(core::ops::Range<usize>, Pen)>,
}

#[cfg(feature = "metadata")]
// the text of each non-blank row with its row number and the columns left blank ahead of it
fn indented_rows<R: AsRef<[char]>>(
    rows: impl IntoIterator<Item = R>,
) -> impl Iterator<Item = (usize, usize, String)> {
    rows.into_iter().enumerate().filter_map(|(row, cells)| {
        let cells = cells.as_ref();
        let indent = cells.iter().position(|cell| *cell != ' ')?;
        let text: String = cells[indent..].iter().collect();
        Some((row, indent, String::from(text.trim_end())))
    })
}

#[cfg(feature = "metadata")]
fn percent_of(value: usize, whole: usize) -> f32 {
    (value * 100) as f32 / whole as f32
}

/// A 15x32 character grid (the CEA-608 safe-caption area); empty cells are spaces.
#[derive(Debug, Clone)]
struct Screen {
    rows: [[char; COLS]; ROWS],
    row_colors: [Option<[u8; 4]>; ROWS],
}

impl Screen {
    fn new() -> Self {
        Self {
            rows: [[' '; COLS]; ROWS],
            row_colors: [None; ROWS],
        }
    }

    fn clear(&mut self) {
        *self = Self::new();
    }

    fn is_empty(&self) -> bool {
        grid_is_empty(self.rows)
    }

    /// Join the non-blank rows top-to-bottom into cue text (each row's leading and
    /// trailing padding trimmed; block placement is carried in [`Screen::settings`]).
    fn text(&self) -> String {
        grid_text(self.rows)
    }

    /// Derive cue placement: vertical from the topmost non-blank row, horizontal
    /// from the smallest leading-space count, alignment left (CEA-608 is left-set).
    fn settings(&self) -> CueSettings {
        let mut first_row = None;
        let mut min_indent = COLS;
        let mut colors = Vec::new();
        let mut spans = Vec::new();
        let mut text_len = 0;
        for (i, r) in self.rows.iter().enumerate() {
            let line: String = r.iter().collect();
            if line.trim().is_empty() {
                continue;
            }
            if first_row.is_none() {
                first_row = Some(i);
            }
            let indent = line.len() - line.trim_start().len();
            min_indent = min_indent.min(indent);
            let color = self.row_colors[i];
            let row_end = text_len + line.trim().len();
            if color.is_some() {
                let style = CueSettings {
                    color,
                    ..CueSettings::default()
                };
                spans.push(span_style(&style, text_len, row_end));
            }
            colors.push(color);
            // the line break after the row
            text_len = row_end + 1;
        }
        let mut color = None;
        if colors.windows(2).all(|pair| pair[0] == pair[1]) {
            color = colors.first().copied().flatten();
            spans.clear();
        }
        let line = first_row.map(|r| ((r as u32 * 100) / (ROWS as u32 - 1)) as u8);
        let position = (min_indent < COLS).then(|| ((min_indent as u32 * 100) / COLS as u32) as u8);
        CueSettings {
            position,
            line,
            align: TextAlign::Start,
            color,
            spans,
            ..CueSettings::default()
        }
    }
}

/// A CEA-608 line-21 caption decoder. Feed it the `(cc_data_1, cc_data_2)` byte
/// pairs of its channel's field, in presentation order, via [`Cea608::push_pair`];
/// finished cues accumulate and are drained with [`Cea608::take_cues`]. It decodes
/// the chosen channel of the field (the other channel's codes are tracked but not
/// rendered), pop-on / roll-up / paint-on modes, PAC row+indent positioning, the
/// basic / special / extended-Western-European character sets, mid-row style
/// codes, and colour.
#[derive(Debug)]
pub struct Cea608 {
    /// The channel this decoder renders (CC1..CC4).
    selected: Cea608Channel,
    /// The channel the most recent control code addressed (1 or 2).
    cur_channel: u8,
    mode: Mode,
    /// The displayed (on-air) grid: roll-up / paint-on write here, EOC flips into it.
    disp: Screen,
    /// The non-displayed (back) grid pop-on captions load into.
    back: Screen,
    /// Running time the current displayed content began, for the next cue's start.
    disp_start: Option<u64>,
    /// Roll-up window height (2, 3, or 4 rows).
    roll_rows: usize,
    /// Roll-up base (bottom) row, 1-based.
    base_row: usize,
    /// Current write row (1..=15) and column (0..=31).
    row: usize,
    col: usize,
    /// Current text colour (from a PAC / mid-row code), given to the row it is written on.
    color: Option<[u8; 4]>,
    /// PTS of the pair currently being decoded (so writes can stamp `disp_start`).
    cur_pts: u64,
    /// Last control pair, to drop the immediate doubled retransmission.
    last_ctrl: Option<(u8, u8)>,
    // inside an XDS packet, the program data that shares line-21 field 2 with CC3 and CC4
    in_extended_data: bool,
    out: Vec<Cue>,
}

impl Default for Cea608 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea608 {
    /// A fresh CC1 decoder in pop-on mode with empty buffers.
    pub fn new() -> Self {
        Self::for_channel(Cea608Channel::Cc1)
    }

    /// A fresh decoder rendering `channel` (CC1..CC4).
    pub fn for_channel(channel: Cea608Channel) -> Self {
        Self {
            selected: channel,
            cur_channel: channel.channel(),
            mode: Mode::PopOn,
            disp: Screen::new(),
            back: Screen::new(),
            disp_start: None,
            roll_rows: 4,
            base_row: 15,
            row: 15,
            col: 0,
            color: None,
            cur_pts: 0,
            last_ctrl: None,
            in_extended_data: false,
            out: Vec::new(),
        }
    }

    /// Take the cues finished so far, leaving the decoder ready for more pairs.
    pub fn take_cues(&mut self) -> Vec<Cue> {
        core::mem::take(&mut self.out)
    }

    #[cfg(feature = "metadata")]
    pub(crate) fn on_screen(&self) -> Vec<ShownRow> {
        indented_rows(self.disp.rows)
            .map(|(row, indent, text)| ShownRow {
                text,
                line_percent: percent_of(row, ROWS),
                position_percent: percent_of(indent, COLS),
                align: TextAlign::Start,
                color: self.disp.row_colors[row],
                pens: Vec::new(),
            })
            .collect()
    }

    /// Finalize any on-screen caption at running time `end_ns` (call at EOS).
    pub fn flush(&mut self, end_ns: u64) {
        self.snapshot(end_ns);
        self.disp_start = None;
    }

    fn restart_shown(&mut self, now: u64) {
        self.disp_start = (!self.disp.is_empty()).then_some(now);
    }

    fn visible_text(&self) -> Option<(String, CueSettings)> {
        (!self.disp.is_empty()).then(|| (self.disp.text(), self.disp.settings()))
    }

    /// Decode one `(cc_data_1, cc_data_2)` pair seen at running time `pts_ns`. The
    /// caller routes only this channel's field to it. Parity bits are stripped;
    /// control codes set the channel context and are interpreted for the selected
    /// channel, while printable bytes write to the active grid at the cursor.
    pub fn push_pair(&mut self, raw0: u8, raw1: u8, pts_ns: u64) {
        self.cur_pts = pts_ns;
        let b0 = raw0 & 0x7F;
        let b1 = raw1 & 0x7F;
        if b0 == 0 {
            // A null first byte is padding.
            return;
        }
        if self.selected.field() == CEA608_FIELD_2 {
            // CTA-608 ends an XDS packet with 0x0F, and a caption control code interrupts one
            match b0 {
                0x01..=0x0E => self.in_extended_data = true,
                0x0F..=0x1F => self.in_extended_data = false,
                _ if self.in_extended_data => return,
                _ => {}
            }
        }
        if (0x10..=0x1F).contains(&b0) {
            // Control codes are transmitted twice; act on the first, drop the
            // immediate identical repeat.
            if self.last_ctrl == Some((b0, b1)) {
                self.last_ctrl = None;
                return;
            }
            self.last_ctrl = Some((b0, b1));
            // The 0x08 bit of the base byte selects channel 2; normalize to the
            // channel-1 form for the command tables.
            self.cur_channel = if b0 <= 0x17 { 1 } else { 2 };
            let nb0 = if b0 >= 0x18 { b0 - 8 } else { b0 };
            if self.cur_channel == self.selected.channel() {
                self.handle_control(nb0, b1, pts_ns);
            }
        } else if b0 >= 0x20 && self.cur_channel == self.selected.channel() {
            self.last_ctrl = None;
            self.put_char(basic_char(b0));
            if b1 >= 0x20 {
                self.put_char(basic_char(b1));
            }
        } else {
            self.last_ctrl = None;
        }
    }

    /// Interpret a channel-normalized control pair: PAC (row + indent / style),
    /// mid-row style, special / extended characters, tab offset, and the
    /// misc-control commands.
    fn handle_control(&mut self, b0: u8, b1: u8, pts_ns: u64) {
        match b0 {
            0x11 => match b1 {
                0x20..=0x2F => self.mid_row(b1),
                0x30..=0x3F => self.put_char(special_char(b1)),
                0x40..=0x7F => self.pac(b0, b1),
                _ => {}
            },
            0x12 => match b1 {
                0x20..=0x3F => self.extended_char(extended_char_1(b1)),
                0x40..=0x7F => self.pac(b0, b1),
                _ => {}
            },
            0x13 => match b1 {
                0x20..=0x3F => self.extended_char(extended_char_2(b1)),
                0x40..=0x7F => self.pac(b0, b1),
                _ => {}
            },
            // CTA-608 field 2 has its miscellaneous control codes at 0x15
            0x14 | 0x15 => match b1 {
                0x20..=0x2F => self.misc_control(b1, pts_ns),
                0x40..=0x7F => self.pac(b0, b1),
                _ => {}
            },
            0x17 => match b1 {
                0x21..=0x23 => self.col = (self.col + (b1 - 0x20) as usize).min(COLS),
                0x40..=0x7F => self.pac(b0, b1),
                _ => {}
            },
            0x10 | 0x16 if (0x40..=0x7F).contains(&b1) => self.pac(b0, b1),
            _ => {}
        }
    }

    /// A Preamble Address Code: set the write row, then the column / colour from the
    /// indent (`0x10` bit set) or style form of the second byte.
    fn pac(&mut self, b0: u8, b1: u8) {
        let Some(row) = pac_row(b0, b1) else { return };
        self.row = row as usize;
        if self.mode == Mode::RollUp {
            self.move_roll_up_window(self.row.max(self.roll_rows));
        }
        if b1 & 0x10 != 0 {
            // Indent form: columns in groups of four, always white.
            self.col = (((b1 & 0x0E) >> 1) as usize) * 4;
            self.color = None;
        } else {
            // Style form: the second byte selects the colour.
            self.col = 0;
            self.color = pac_color((b1 & 0x0E) >> 1);
        }
    }

    // the captions on screen move with the base row
    fn move_roll_up_window(&mut self, base_row: usize) {
        if base_row != self.base_row {
            self.snapshot(self.cur_pts);
            let shown = core::mem::replace(&mut self.disp, Screen::new());
            let height = self.roll_rows.min(self.base_row).min(base_row);
            let from = self.base_row - height..self.base_row;
            let to = base_row - height..base_row;
            self.disp.rows[to.clone()].copy_from_slice(&shown.rows[from.clone()]);
            self.disp.row_colors[to].copy_from_slice(&shown.row_colors[from]);
            self.base_row = base_row;
            self.restart_shown(self.cur_pts);
        }
        self.row = base_row;
    }

    /// A mid-row style code sets the colour and occupies one cell (a space).
    fn mid_row(&mut self, b1: u8) {
        let style = (b1 & 0x0E) >> 1;
        if style != ITALICS {
            self.color = pac_color(style);
        }
        self.put_char(' ');
    }

    /// Misc-control command (`0x14`, second byte `0x20..=0x2F`).
    fn misc_control(&mut self, b1: u8, pts_ns: u64) {
        match b1 {
            0x20 => self.mode = Mode::PopOn, // RCL: resume caption loading
            0x21 => self.backspace(),        // BS
            0x25..=0x27 => {
                // RU2/RU3/RU4: enter roll-up with a 2/3/4-row window, or resize the one on screen.
                if self.mode != Mode::RollUp || self.disp.is_empty() {
                    self.mode = Mode::RollUp;
                    self.base_row = ROWS;
                    self.col = 0;
                    self.color = None;
                }
                self.roll_rows = (b1 - 0x23) as usize;
                self.move_roll_up_window(self.base_row.max(self.roll_rows));
            }
            0x29 => self.mode = Mode::PaintOn, // RDC: resume direct captioning
            0x2C => {
                // EDM: erase displayed memory.
                self.snapshot(pts_ns);
                self.disp.clear();
                self.disp_start = None;
            }
            0x2D => self.carriage_return(pts_ns), // CR
            0x2E => self.back.clear(),            // ENM: erase non-displayed memory
            0x2F => self.end_of_caption(pts_ns),  // EOC
            _ => {}
        }
    }

    /// EOC: end the on-screen caption and flip the loaded back buffer into view.
    fn end_of_caption(&mut self, now: u64) {
        self.snapshot(now);
        core::mem::swap(&mut self.disp, &mut self.back);
        self.back.clear();
        self.disp_start = (!self.disp.is_empty()).then_some(now);
    }

    /// CR (roll-up): emit the current window, scroll it up one row, and home the
    /// cursor to the base row.
    fn carriage_return(&mut self, now: u64) {
        if self.mode != Mode::RollUp {
            return;
        }
        self.snapshot(now);
        self.disp.rows.copy_within(1.., 0);
        self.disp.rows[ROWS - 1] = [' '; COLS];
        self.disp.row_colors.copy_within(1.., 0);
        self.disp.row_colors[ROWS - 1] = None;
        // CEA-608 roll-up erases a row once it scrolls above the 2, 3 or 4 row window
        let rows_above_window = self.base_row.saturating_sub(self.roll_rows);
        for row in &mut self.disp.rows[..rows_above_window] {
            *row = [' '; COLS];
        }
        self.col = 0;
        self.row = self.base_row;
        self.disp_start = (!self.disp.is_empty()).then_some(now);
    }

    /// Erase one cell to the left of the cursor.
    fn backspace(&mut self) {
        if self.col == 0 {
            return;
        }
        self.col -= 1;
        let r = self.row.clamp(1, ROWS) - 1;
        match self.mode {
            Mode::PopOn => self.back.rows[r][self.col] = ' ',
            _ => self.disp.rows[r][self.col] = ' ',
        }
    }

    /// An extended-character code overwrites the standard fallback glyph the encoder
    /// sent just before it, so step the cursor back one cell before writing.
    fn extended_char(&mut self, c: char) {
        if self.col > 0 {
            self.col -= 1;
        }
        self.put_char(c);
    }

    /// Write a glyph at the cursor of the active grid (back buffer in pop-on mode,
    /// displayed buffer otherwise) and advance the column.
    fn put_char(&mut self, c: char) {
        let r = self.row.clamp(1, ROWS) - 1;
        let col = self.col.min(COLS - 1);
        let screen = match self.mode {
            Mode::PopOn => &mut self.back,
            _ => {
                if self.disp_start.is_none() {
                    self.disp_start = Some(self.cur_pts);
                }
                &mut self.disp
            }
        };
        screen.rows[r][col] = c;
        if c != ' ' {
            screen.row_colors[r] = self.color;
        }
        self.col = (self.col + 1).min(COLS);
    }

    /// Push the current displayed content as a finished cue ending at `end_ns`, if
    /// it is non-empty and has a known start time. Does not mutate the grid.
    fn snapshot(&mut self, end_ns: u64) {
        let Some(start) = self.disp_start else { return };
        if end_ns <= start || self.disp.is_empty() {
            return;
        }
        self.out.push(Cue {
            start_ns: start,
            end_ns,
            text: self.disp.text(),
            settings: self.disp.settings(),
        });
    }
}

/// Map a CEA-608 Preamble Address Code to its 1-based row (1..=15) for data
/// channel 1, or `None` if `(b0, b1)` is not a channel-1 PAC. The base byte
/// selects a row pair and the second byte's `0x20` bit picks the lower row; base
/// `0x10` addresses row 11 alone.
fn pac_row(b0: u8, b1: u8) -> Option<u8> {
    let base = match b0 {
        0x11 => 1,
        0x12 => 3,
        0x15 => 5,
        0x16 => 7,
        0x17 => 9,
        0x10 => return Some(11),
        0x13 => 12,
        0x14 => 14,
        _ => return None,
    };
    let second = if b1 & 0x20 != 0 { 1 } else { 0 };
    Some(base + second)
}

// the CEA-608 style index after the seven colours
const ITALICS: u8 = 7;

/// Map a CEA-608 colour index (PAC / mid-row style bits) to an opaque RGBA, or
/// `None` for white / italics (no override; the overlay uses its default).
fn pac_color(idx: u8) -> Option<[u8; 4]> {
    Some(match idx {
        1 => [0, 255, 0, 255],   // green
        2 => [0, 0, 255, 255],   // blue
        3 => [0, 255, 255, 255], // cyan
        4 => [255, 0, 0, 255],   // red
        5 => [255, 255, 0, 255], // yellow
        6 => [255, 0, 255, 255], // magenta
        _ => return None,        // 0 = white, 7 = italics
    })
}

/// Map a CEA-608 basic North-American character byte (0x20..=0x7F, parity
/// stripped) to its Unicode glyph. Most are ASCII; a handful of code points carry
/// accented Latin letters and symbols per the standard.
fn basic_char(c: u8) -> char {
    match c {
        0x2A => 'á',
        0x5C => 'é',
        0x5E => 'í',
        0x5F => 'ó',
        0x60 => 'ú',
        0x7B => 'ç',
        0x7C => '÷',
        0x7D => 'Ñ',
        0x7E => 'ñ',
        0x7F => '█',
        // Printable ASCII passes through; anything else renders as a space.
        0x20..=0x7E => c as char,
        _ => ' ',
    }
}

/// Map a CEA-608 special North-American character (`0x11`, second byte
/// `0x30..=0x3F`) to its glyph.
fn special_char(b1: u8) -> char {
    match b1 {
        0x30 => '®',
        0x31 => '°',
        0x32 => '½',
        0x33 => '¿',
        0x34 => '™',
        0x35 => '¢',
        0x36 => '£',
        0x37 => '♪',
        0x38 => 'à',
        0x39 => ' ', // transparent space
        0x3A => 'è',
        0x3B => 'â',
        0x3C => 'ê',
        0x3D => 'î',
        0x3E => 'ô',
        0x3F => 'û',
        _ => ' ',
    }
}

/// Map a CEA-608 extended Western-European character, set 1 (`0x12`, Spanish /
/// French), second byte `0x20..=0x3F`, to its glyph.
fn extended_char_1(b1: u8) -> char {
    match b1 {
        0x20 => 'Á',
        0x21 => 'É',
        0x22 => 'Ó',
        0x23 => 'Ú',
        0x24 => 'Ü',
        0x25 => 'ü',
        0x26 => '´',
        0x27 => '¡',
        0x28 => '*',
        0x29 => '\'',
        0x2A => '—',
        0x2B => '©',
        0x2C => '℠',
        0x2D => '•',
        0x2E => '“',
        0x2F => '”',
        0x30 => 'À',
        0x31 => 'Â',
        0x32 => 'Ç',
        0x33 => 'È',
        0x34 => 'Ê',
        0x35 => 'Ë',
        0x36 => 'ë',
        0x37 => 'Î',
        0x38 => 'Ï',
        0x39 => 'ï',
        0x3A => 'Ô',
        0x3B => 'Ù',
        0x3C => 'ù',
        0x3D => 'Û',
        0x3E => '«',
        0x3F => '»',
        _ => ' ',
    }
}

/// Map a CEA-608 extended Western-European character, set 2 (`0x13`, Portuguese /
/// German / Danish), second byte `0x20..=0x3F`, to its glyph.
fn extended_char_2(b1: u8) -> char {
    match b1 {
        0x20 => 'Ã',
        0x21 => 'ã',
        0x22 => 'Í',
        0x23 => 'Ì',
        0x24 => 'ì',
        0x25 => 'Ò',
        0x26 => 'ò',
        0x27 => 'Õ',
        0x28 => 'õ',
        0x29 => '{',
        0x2A => '}',
        0x2B => '\\',
        0x2C => '^',
        0x2D => '_',
        0x2E => '|',
        0x2F => '~',
        0x30 => 'Ä',
        0x31 => 'ä',
        0x32 => 'Ö',
        0x33 => 'ö',
        0x34 => 'ß',
        0x35 => '¥',
        0x36 => '¤',
        0x37 => '│',
        0x38 => 'Å',
        0x39 => 'å',
        0x3A => 'Ø',
        0x3B => 'ø',
        0x3C => '┌',
        0x3D => '┐',
        0x3E => '└',
        0x3F => '┘',
        _ => ' ',
    }
}

// ---------------------------------------------------------------------------
// CEA-608 encode (the inverse of `Cea608`)
// ---------------------------------------------------------------------------

/// The CEA-608 null / padding byte (odd parity of 0x00); the decoder masks the
/// parity bit, reading it back as 0 (padding). A `(CC_NULL, CC_NULL)` pair is an
/// idle frame (no caption byte), the value [`Cc608Enc::next_pair`] returns when its
/// queue is empty.
pub const CC_NULL: u8 = 0x80;

/// Set odd parity on a 7-bit CEA-608 byte (the line-21 wire format; the decoder
/// masks the parity bit off, so it is cosmetic for our own round trip but required
/// by a conformant decoder / TV).
fn odd_parity(b: u8) -> u8 {
    if (b & 0x7F).count_ones().is_multiple_of(2) {
        (b & 0x7F) | 0x80
    } else {
        b & 0x7F
    }
}

/// Map a Unicode glyph back to its CEA-608 basic-set byte (the inverse of
/// [`basic_char`]); characters outside the set fold to a space. Parity is added
/// separately.
fn char_to_608(c: char) -> u8 {
    match c {
        'á' => 0x2A,
        'é' => 0x5C,
        'í' => 0x5E,
        'ó' => 0x5F,
        'ú' => 0x60,
        'ç' => 0x7B,
        '÷' => 0x7C,
        'Ñ' => 0x7D,
        'ñ' => 0x7E,
        // Printable ASCII passes through; anything else becomes a space.
        ' '..='~' => c as u8,
        _ => 0x20,
    }
}

/// Encode a 1-based row (1..=15) and a column indent into a channel-1 Preamble
/// Address Code `(b0, b1)`, the inverse of [`pac_row`] and the indent form of
/// `Cea608::pac`. The indent is rounded down to the nearest group of four columns.
fn pac_encode(row: u8, indent_col: usize) -> (u8, u8) {
    let (b0, second) = match row {
        1 => (0x11, 0),
        2 => (0x11, 1),
        3 => (0x12, 0),
        4 => (0x12, 1),
        5 => (0x15, 0),
        6 => (0x15, 1),
        7 => (0x16, 0),
        8 => (0x16, 1),
        9 => (0x17, 0),
        10 => (0x17, 1),
        11 => (0x10, 0),
        12 => (0x13, 0),
        13 => (0x13, 1),
        14 => (0x14, 0),
        _ => (0x14, 1), // row 15 (and any out-of-range row) -> bottom
    };
    let group = (indent_col / 4).min(7) as u8;
    // 0x40 base | row-pair bit | indent-form bit (0x10) | (group << 1).
    let b1 = 0x40 | (second << 5) | 0x10 | (group << 1);
    (b0, b1)
}

/// A CEA-608 line-21 caption *encoder*: the inverse of [`Cea608`]. Feed it cues
/// (text + placement) via [`push_cue`](Cc608Enc::push_cue) and clear the screen
/// with [`erase`](Cc608Enc::erase); it builds the pop-on command sequence (RCL to
/// load the back buffer, a PAC per row, the row text, EOC to flip it on; EDM to
/// erase) and queues the resulting `(cc_data_1, cc_data_2)` byte pairs, doubling
/// the control codes and setting odd parity the way a conformant stream does.
///
/// The caption channel carries two bytes per video frame, so the queued pairs are
/// drained one per frame with [`next_pair`](Cc608Enc::next_pair) (a null pair when
/// the queue is empty), the pacing an inserter applies against the video frame
/// rate. Channel 1 (CC1) only.
#[derive(Debug, Default)]
pub struct Cc608Enc {
    /// Pending byte pairs (with parity), drained one per video frame.
    queue: VecDeque<(u8, u8)>,
    /// The cursor column on the base row while a roll-up caption is on screen.
    roll_up_column: Option<usize>,
}

/// The height of a CEA-608 roll-up caption window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cea608RollUpRows {
    Two,
    Three,
    Four,
}

impl Cea608RollUpRows {
    fn command(self) -> u8 {
        match self {
            Self::Two => 0x25,
            Self::Three => 0x26,
            Self::Four => 0x27,
        }
    }
}

const MOST_POP_ON_ROWS: usize = 4;

// a line that fits is kept as it is
fn wrap_to_row(line: &str) -> Vec<String> {
    let width = |text: &str| text.chars().count();
    if width(line) <= COLS {
        return Vec::from([String::from(line)]);
    }
    let mut rows: Vec<String> = Vec::new();
    for word in line.split_whitespace() {
        match rows.last_mut() {
            Some(row) if width(row) + 1 + width(word) <= COLS => {
                row.push(' ');
                row.push_str(word);
            }
            _ => {
                let glyphs: Vec<char> = word.chars().collect();
                rows.extend(
                    glyphs
                        .chunks(COLS)
                        .map(|part| part.iter().collect::<String>()),
                );
            }
        }
    }
    rows
}

impl Cc608Enc {
    /// A fresh encoder with an empty transmit queue.
    pub fn new() -> Self {
        Self::default()
    }

    /// Queue the pop-on command sequence that displays `cue`. The text rows are
    /// placed from the cue's `line` (vertical) / `position` (indent) settings, or
    /// the bottom row when unset; at most four rows are emitted (the practical
    /// caption window), a line of more than 32 characters taking several. Returns nothing; the bytes are drained via `next_pair`.
    pub fn push_cue(&mut self, cue: &Cue) {
        self.ctrl(0x14, 0x20); // RCL: resume caption loading (write the back buffer)
        let rows: Vec<String> = cue
            .text
            .lines()
            .flat_map(wrap_to_row)
            .take(MOST_POP_ON_ROWS)
            .collect();
        let longest = rows.iter().map(|row| row.chars().count()).max();
        // line/position are percentages; map back to a 1-based row and a column.
        let of_percent = |percent: u8, whole: usize| (usize::from(percent) * whole + 50) / 100;
        let base_row = cue
            .settings
            .line
            .map_or(ROWS, |percent| of_percent(percent, ROWS - 1) + 1)
            .min(ROWS + 1 - rows.len());
        let indent = cue
            .settings
            .position
            .map_or(0, |percent| of_percent(percent, COLS))
            .min(COLS - longest.unwrap_or(0));
        for (i, row) in rows.iter().enumerate() {
            let (p0, p1) = pac_encode((base_row + i) as u8, indent);
            self.ctrl(p0, p1);
            self.write_text(row);
        }
        self.ctrl(0x14, 0x2F); // EOC: end of caption, flip the back buffer on
    }

    /// Queue an erase (EDM) that clears the displayed caption.
    pub fn erase(&mut self) {
        self.ctrl(0x14, 0x2C); // EDM: erase displayed memory
        self.roll_up_column = None;
    }

    // what is still to be sent is dropped, and the receiver loses the part it already has
    pub(crate) fn restart(&mut self) {
        self.queue.clear();
        self.erase();
        self.ctrl(0x14, 0x2E); // ENM: erase non-displayed memory
    }

    /// Queue `text` as roll-up captions: words are typed onto the bottom row as they
    /// come, and a carriage return scrolls the window up a row when the next word
    /// does not fit the 32 columns.
    pub fn push_roll_up(&mut self, text: &str, rows: Cea608RollUpRows) {
        for word in text.split_whitespace() {
            let column = match self.roll_up_column {
                Some(column) => column,
                None => {
                    self.ctrl(0x14, rows.command());
                    let (p0, p1) = pac_encode(ROWS as u8, 0);
                    self.ctrl(p0, p1);
                    0
                }
            };
            let glyphs: String = word.chars().take(COLS).collect();
            let width = glyphs.chars().count();
            let column = if column > 0 && column + 1 + width > COLS {
                self.ctrl(0x14, 0x2D); // CR: scroll the window up a row
                0
            } else {
                column
            };
            let typed = if column == 0 {
                glyphs
            } else {
                alloc::format!(" {glyphs}")
            };
            self.roll_up_column = Some(column + typed.chars().count());
            self.write_text(&typed);
        }
    }

    /// The next `(cc_data_1, cc_data_2)` pair to transmit this video frame; a null
    /// (padding) pair once the queue is drained.
    pub fn next_pair(&mut self) -> (u8, u8) {
        self.queue.pop_front().unwrap_or((CC_NULL, CC_NULL))
    }

    /// Whether bytes remain to transmit (a caption still mid-send).
    pub fn pending(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Queue a control-code pair, doubled (CEA-608 transmits control codes twice
    /// so a decoder can recover a single bit error), with odd parity.
    fn ctrl(&mut self, b0: u8, b1: u8) {
        let pair = (odd_parity(b0), odd_parity(b1));
        self.queue.push_back(pair);
        self.queue.push_back(pair);
    }

    /// Queue a row of text as character pairs (two glyphs per pair; a lone trailing
    /// glyph pairs with a null byte).
    fn write_text(&mut self, line: &str) {
        let bytes: Vec<u8> = line.chars().map(char_to_608).collect();
        for chunk in bytes.chunks(2) {
            let b0 = odd_parity(chunk[0]);
            let b1 = if chunk.len() == 2 {
                odd_parity(chunk[1])
            } else {
                CC_NULL
            };
            self.queue.push_back((b0, b1));
        }
    }
}

// ---------------------------------------------------------------------------
// CEA-708 (DTVCC)
// ---------------------------------------------------------------------------

/// The maximum number of CEA-708 caption windows.
const NUM_WINDOWS: usize = 8;

#[cfg(feature = "metadata")]
// the columns of a CEA-708 screen at a 16:9 aspect ratio, which has CEA-608's 15 rows
const DTVCC_COLUMNS: usize = 42;

/// One CEA-708 caption window: a defined region with its own anchor / size, pen
/// position, and a character grid. Text is written into the current window at the
/// pen; the window is shown / hidden by the DisplayWindows family of commands.
#[derive(Debug, Clone)]
struct Window {
    defined: bool,
    // the parameters of the DefineWindow command in effect
    definition: [u8; 6],
    visible: bool,
    priority: u8,
    /// Vertical / horizontal placement as a percent (0..=100), resolved at define
    /// time from the anchor (absolute or relative).
    line_pct: u8,
    pos_pct: u8,
    #[cfg(feature = "metadata")]
    // the point of the window at `line_pct` and `pos_pct`, 0 top left to 8 bottom right by rows
    anchor_id: u8,
    #[cfg(feature = "metadata")]
    look: WindowLook,
    pen_row: usize,
    pen_col: usize,
    /// `row_count` x `col_count` character cells; empty cells are spaces.
    grid: Vec<Vec<char>>,
}

impl Window {
    fn new() -> Self {
        Self {
            defined: false,
            definition: [0; 6],
            visible: false,
            priority: 0,
            line_pct: 0,
            pos_pct: 0,
            #[cfg(feature = "metadata")]
            anchor_id: 0,
            #[cfg(feature = "metadata")]
            look: WindowLook::default(),
            pen_row: 0,
            pen_col: 0,
            grid: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        grid_is_empty(&self.grid)
    }

    // a window too short for the pen's row loses its oldest rows
    fn resize(&mut self, row_count: usize, col_count: usize) {
        let rolled_up = (self.pen_row + 1)
            .saturating_sub(row_count)
            .min(self.grid.len());
        self.grid.drain(..rolled_up);
        self.pen_row -= rolled_up;
        self.grid.resize_with(row_count, Vec::new);
        for row in &mut self.grid {
            row.resize(col_count, ' ');
        }
        #[cfg(feature = "metadata")]
        self.look.resize(rolled_up, row_count, col_count);
    }

    #[cfg(feature = "metadata")]
    fn area(&self) -> WindowFill {
        let from_anchor = |anchor_percent: u8, size_percent: f32, parts_before_anchor: u8| -> f32 {
            let before_anchor = size_percent * f32::from(parts_before_anchor) / 2.0;
            (f32::from(anchor_percent) - before_anchor).max(0.0)
        };
        let columns = self.grid.first().map_or(0, Vec::len);
        let height_percent = percent_of(self.grid.len(), ROWS);
        let width_percent = percent_of(columns, DTVCC_COLUMNS);
        WindowFill {
            line_percent: from_anchor(self.line_pct, height_percent, self.anchor_id / 3),
            position_percent: from_anchor(self.pos_pct, width_percent, self.anchor_id % 3),
            height_percent,
            width_percent,
            rgba: self.look.style.fill,
        }
    }

    #[cfg(feature = "metadata")]
    fn on_screen(&self) -> impl Iterator<Item = ShownRow> + '_ {
        let area = self.area();
        let align = self.look.style.justify;
        indented_rows(&self.grid).map(move |(row, indent, text)| ShownRow {
            line_percent: (area.line_percent + percent_of(row, ROWS)).min(100.0),
            position_percent: match align {
                TextAlign::Start => area.position_percent + percent_of(indent, DTVCC_COLUMNS),
                TextAlign::Center => area.position_percent + area.width_percent / 2.0,
                TextAlign::End => area.position_percent + area.width_percent,
            }
            .min(100.0),
            align,
            color: None,
            pens: self.look.pens(row, indent, &text),
            text,
        })
    }

    /// The window's visible text, blank rows dropped and each row trimmed.
    fn text(&self) -> String {
        grid_text(&self.grid)
    }
}

/// A CEA-708 DTVCC caption decoder for one service (service 1 by default). Feed it
/// the `cc_type` 2 / 3 caption triples in order via [`Cea708::push_triple`]: it
/// reassembles the DTVCC packets, splits them into service blocks, runs the
/// chosen service's window / pen command stream, and emits a [`Cue`] each time the
/// displayed window set changes. The window command set (DefineWindow,
/// SetCurrentWindow, the DisplayWindows family, SetPenLocation, pen / window
/// attributes) drives positioning; G0 / G1 bytes are the text.
#[derive(Debug)]
pub struct Cea708 {
    /// The service number to render (1 = primary caption service).
    service: u8,
    /// The DTVCC packet being reassembled (header byte first).
    buf: Vec<u8>,
    /// PTS of the packet's start triple, the time its commands take effect.
    pts: u64,
    windows: [Window; NUM_WINDOWS],
    current_window: usize,
    /// The text currently on screen (joined visible windows) with its start time
    /// and placement, awaiting the change that ends it.
    shown: Option<(String, u64, CueSettings)>,
    out: Vec<Cue>,
}

impl Default for Cea708 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea708 {
    /// A fresh decoder rendering service 1.
    pub fn new() -> Self {
        Self::for_service(1)
    }

    /// A fresh decoder rendering `service` (1 = primary, 2 = secondary, ...).
    pub fn for_service(service: u8) -> Self {
        Self {
            service,
            buf: Vec::new(),
            pts: 0,
            windows: core::array::from_fn(|_| Window::new()),
            current_window: 0,
            shown: None,
            out: Vec::new(),
        }
    }

    /// Take the cues finished so far, leaving the decoder ready for more triples.
    pub fn take_cues(&mut self) -> Vec<Cue> {
        core::mem::take(&mut self.out)
    }

    /// Finalize any on-screen caption at running time `end_ns` (call at EOS).
    pub fn flush(&mut self, end_ns: u64) {
        if let Some((text, start, settings)) = self.shown.take() {
            if end_ns > start && !text.is_empty() {
                self.out.push(Cue {
                    start_ns: start,
                    end_ns,
                    text,
                    settings,
                });
            }
        }
    }

    #[cfg(feature = "metadata")]
    fn window_fills(&self) -> Vec<WindowFill> {
        let windows = self.visible_windows().into_iter();
        windows.map(Window::area).collect()
    }

    #[cfg(feature = "metadata")]
    pub(crate) fn on_screen(&self) -> Vec<ShownRow> {
        self.visible_windows()
            .into_iter()
            .flat_map(Window::on_screen)
            .collect()
    }

    /// Feed one caption triple. `cc_type` 3 starts a new DTVCC packet and 2
    /// continues it; 0 / 1 (CEA-608) are ignored. A completed packet is decoded.
    pub fn push_triple(&mut self, cc_type: u8, b0: u8, b1: u8, pts_ns: u64) {
        match cc_type {
            3 => {
                // A new packet starts; abandon any incomplete one.
                self.buf.clear();
                self.pts = pts_ns;
                self.buf.push(b0);
                self.buf.push(b1);
            }
            2 => {
                if self.buf.is_empty() {
                    return;
                }
                self.buf.push(b0);
                self.buf.push(b1);
            }
            _ => return,
        }
        self.try_decode_packet();
    }

    /// Decode the reassembled packet once enough bytes have arrived. The header
    /// byte's `packet_size_code` gives the data length; the data is a sequence of
    /// service blocks.
    fn try_decode_packet(&mut self) {
        let Some(&header) = self.buf.first() else {
            return;
        };
        let size_code = header & 0x3F;
        let data_size = if size_code == 0 {
            127
        } else {
            size_code as usize * 2 - 1
        };
        let total = 1 + data_size;
        if self.buf.len() < total {
            return;
        }
        let now = self.pts;
        let data: Vec<u8> = self.buf[1..total].to_vec();
        self.buf.clear();
        self.decode_service_blocks(&data, now);
        self.update_display(now);
    }

    /// Split a packet's data into service blocks and run the selected service's.
    fn decode_service_blocks(&mut self, data: &[u8], now: u64) {
        let mut i = 0;
        while i < data.len() {
            let hdr = data[i];
            i += 1;
            let mut service = (hdr >> 5) & 0x07;
            let block_size = (hdr & 0x1F) as usize;
            if service == 0 {
                // NULL service block: end of the packet's blocks.
                break;
            }
            if service == 7 {
                // Extended service number in the next byte.
                let Some(&ext) = data.get(i) else { break };
                i += 1;
                service = ext & 0x3F;
            }
            let end = (i + block_size).min(data.len());
            if service == self.service {
                self.run_service(&data[i..end], now);
            }
            i = end;
        }
    }

    /// Run a service block's command stream against the window model.
    fn run_service(&mut self, block: &[u8], now: u64) {
        let mut i = 0;
        while i < block.len() {
            let c = block[i];
            match c {
                // C0 control codes (1 / 2 / 3 bytes by range).
                0x00..=0x1F => {
                    self.handle_c0(c);
                    i += match c {
                        0x00..=0x0F => 1,
                        0x10..=0x17 => 2,
                        _ => 3,
                    };
                }
                // G0: ASCII, with 0x7F the music note.
                0x20..=0x7F => {
                    self.put_char(if c == 0x7F { '♪' } else { c as char });
                    i += 1;
                }
                // C1 caption commands (length by code).
                0x80..=0x9F => {
                    let len = c1_len(c);
                    let params = &block[(i + 1).min(block.len())..(i + len).min(block.len())];
                    self.handle_c1(c, params, now);
                    i += len;
                }
                // G1: ISO 8859-1 Latin-1.
                0xA0..=0xFF => {
                    self.put_char(c as char);
                    i += 1;
                }
            }
        }
    }

    /// Handle a C0 control code (only the layout-affecting ones matter here).
    fn handle_c0(&mut self, c: u8) {
        let w = &mut self.windows[self.current_window];
        match c {
            0x08 => w.pen_col = w.pen_col.saturating_sub(1), // BS
            0x0C => {
                // FF: clear the window and home the pen.
                for row in &mut w.grid {
                    row.iter_mut().for_each(|cell| *cell = ' ');
                }
                #[cfg(feature = "metadata")]
                w.look.clear();
                w.pen_row = 0;
                w.pen_col = 0;
            }
            0x0D => {
                // CR: next row, first column, scrolling the window up from its last row.
                if w.pen_row + 1 < w.grid.len() {
                    w.pen_row += 1;
                } else if let Some(first) = w.grid.first_mut() {
                    first.fill(' ');
                    w.grid.rotate_left(1);
                    #[cfg(feature = "metadata")]
                    w.look.scroll_up();
                }
                w.pen_col = 0;
            }
            0x0E => w.pen_col = 0, // HCR: home the pen on the current row
            _ => {}
        }
    }

    /// Handle a C1 caption command.
    fn handle_c1(&mut self, c: u8, params: &[u8], _now: u64) {
        match c {
            0x80..=0x87 => self.current_window = (c & 0x07) as usize, // CWx
            0x88 => self.for_each_window(params, |w| {
                w.grid
                    .iter_mut()
                    .for_each(|r| r.iter_mut().for_each(|c| *c = ' '));
                #[cfg(feature = "metadata")]
                w.look.clear();
            }), // CLW
            0x89 => self.for_each_window(params, |w| w.visible = true), // DSW
            0x8A => self.for_each_window(params, |w| w.visible = false), // HDW
            0x8B => self.for_each_window(params, |w| w.visible = !w.visible), // TGW
            0x8C => self.for_each_window(params, |w| {
                *w = Window::new();
            }), // DLW
            0x8F => self.windows = core::array::from_fn(|_| Window::new()), // RST
            #[cfg(feature = "metadata")]
            0x90 => self.current_look().pen.set_attributes(params), // SPA
            #[cfg(feature = "metadata")]
            0x91 => self.current_look().pen.set_color(params), // SPC
            0x92 => self.set_pen_location(params),                    // SPL
            #[cfg(feature = "metadata")]
            0x97 => self.current_look().style.set_attributes(params), // SWA
            0x98..=0x9F => self.define_window((c & 0x07) as usize, params), // DFx
            // CLW/DSW/... handled above; DLY/DLC carry no text effect here.
            _ => {}
        }
    }

    #[cfg(feature = "metadata")]
    fn current_look(&mut self) -> &mut WindowLook {
        &mut self.windows[self.current_window].look
    }

    /// Apply `f` to each window whose bit is set in the 1-byte window bitmap.
    fn for_each_window(&mut self, params: &[u8], f: impl Fn(&mut Window)) {
        let Some(&bitmap) = params.first() else {
            return;
        };
        for (i, w) in self.windows.iter_mut().enumerate() {
            if bitmap & (1 << i) != 0 {
                f(w);
            }
        }
    }

    /// SetPenLocation: move the current window's pen to `(row, column)`.
    fn set_pen_location(&mut self, params: &[u8]) {
        if params.len() < 2 {
            return;
        }
        let w = &mut self.windows[self.current_window];
        w.pen_row = (params[0] & 0x0F) as usize;
        w.pen_col = (params[1] & 0x3F) as usize;
    }

    /// DefineWindow: set the window's visibility, anchor (resolved to percent),
    /// size and priority; make it the current window. A window that exists keeps its
    /// text and pen, and a repeated definition changes nothing.
    fn define_window(&mut self, id: usize, p: &[u8]) {
        let Some(&definition) = p.first_chunk() else {
            return;
        };
        self.current_window = id;
        let window = &mut self.windows[id];
        if window.defined && window.definition == definition {
            return;
        }
        let visible = p[0] & 0x20 != 0;
        let priority = p[0] & 0x07;
        let relative = p[1] & 0x80 != 0;
        let anchor_v = p[1] & 0x7F;
        let anchor_h = p[2];
        let row_count = ((p[3] & 0x0F) as usize) + 1;
        let col_count = ((p[4] & 0x3F) as usize) + 1;
        // Resolve the anchor to a percent of the safe area (absolute ranges are
        // 0..=74 vertical, 0..=209 horizontal; relative anchors are already 0..=99).
        let line_pct = if relative {
            anchor_v.min(100)
        } else {
            ((anchor_v as u32 * 100) / 74).min(100) as u8
        };
        let pos_pct = if relative {
            anchor_h.min(100)
        } else {
            ((anchor_h as u32 * 100) / 209).min(100) as u8
        };
        if !window.defined {
            *window = Window::new();
        }
        window.defined = true;
        window.definition = definition;
        window.visible = visible;
        window.priority = priority;
        window.line_pct = line_pct;
        window.pos_pct = pos_pct;
        #[cfg(feature = "metadata")]
        {
            window.anchor_id = (p[3] >> 4).min(8);
            window.look.redefine(p[5]);
        }
        window.resize(row_count, col_count);
    }

    /// Write a glyph into the current window at the pen and advance the column.
    fn put_char(&mut self, ch: char) {
        let w = &mut self.windows[self.current_window];
        if !w.defined {
            return;
        }
        if let Some(row) = w.grid.get_mut(w.pen_row) {
            if let Some(cell) = row.get_mut(w.pen_col) {
                *cell = ch;
                #[cfg(feature = "metadata")]
                w.look.write(w.pen_row, w.pen_col);
            }
            w.pen_col += 1;
        }
    }

    /// Recompute the displayed text from the visible windows and, if it changed,
    /// finalize the previous caption (ending now) and start the new one.
    fn update_display(&mut self, now: u64) {
        let new = self.visible_text();
        let changed = new.as_ref().map(|(t, _)| t) != self.shown.as_ref().map(|(t, _, _)| t);
        if !changed {
            return;
        }
        if let Some((text, start, settings)) = self.shown.take() {
            if now > start && !text.is_empty() {
                self.out.push(Cue {
                    start_ns: start,
                    end_ns: now,
                    text,
                    settings,
                });
            }
        }
        self.shown = new.map(|(text, settings)| (text, now, settings));
    }

    fn visible_windows(&self) -> Vec<&Window> {
        let mut windows: Vec<&Window> = self
            .windows
            .iter()
            .filter(|w| w.defined && w.visible && !w.is_empty())
            .collect();
        windows.sort_by_key(|w| (w.line_pct, w.priority));
        windows
    }

    /// Join the text of the visible, non-empty windows (top-to-bottom by anchor,
    /// then priority) and derive placement from the topmost window.
    fn visible_text(&self) -> Option<(String, CueSettings)> {
        let wins = self.visible_windows();
        if wins.is_empty() {
            return None;
        }
        let mut text = String::new();
        for w in &wins {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&w.text());
        }
        let top = wins[0];
        let settings = CueSettings {
            line: Some(top.line_pct),
            position: Some(top.pos_pct),
            align: TextAlign::Start,
            ..CueSettings::default()
        };
        Some((text, settings))
    }
}

/// Total length in bytes (command + parameters) of a CEA-708 C1 caption command.
fn c1_len(code: u8) -> usize {
    match code {
        0x80..=0x87 => 1, // CW0-CW7
        0x88..=0x8D => 2, // CLW / DSW / HDW / TGW / DLW / DLY (1 param)
        0x8E | 0x8F => 1, // DLC / RST
        0x90 => 3,        // SPA (2 params)
        0x91 => 4,        // SPC (3 params)
        0x92 => 3,        // SPL (2 params)
        0x93..=0x96 => 1, // reserved
        0x97 => 5,        // SWA (4 params)
        0x98..=0x9F => 7, // DF0-DF7 (6 params)
        _ => 1,
    }
}

// ---------------------------------------------------------------------------
// CEA-708 encode (the inverse of `Cea708`)
// ---------------------------------------------------------------------------

/// Map a Unicode glyph to a CEA-708 G0 (ASCII) byte; `0x7F` is the music note and
/// anything outside the printable ASCII range folds to a space.
fn char_to_g0(ch: char) -> u8 {
    match ch {
        '♪' => 0x7F,
        ' '..='~' => ch as u8,
        _ => 0x20,
    }
}

/// The maximum bytes of caption command data in one DTVCC service block (the
/// 5-bit `block_size`).
const MAX_BLOCK: usize = 31;

/// A CEA-708 (DTVCC) caption *encoder*: the inverse of [`Cea708`]. Feed it cues via
/// [`push_cue`](Cc708Enc::push_cue) and clear the screen with
/// [`erase`](Cc708Enc::erase); it builds the window command stream (DefineWindow a
/// hidden window sized to the text, SetPenLocation per row, the G0 text, then
/// DisplayWindows to show it atomically; HideWindows to erase), packs the commands
/// into service blocks, wraps each in a DTVCC packet, and queues the `(cc_type,
/// cc_data_1, cc_data_2)` triples (`cc_type` 3 starts a packet, 2 continues it).
///
/// The triples are drained one per video frame with [`next_triple`](Cc708Enc::next_triple)
/// (an ignored padding triple when idle), the pacing an inserter applies against
/// the video frame rate. Renders into window 0 of one service (service 1 by
/// default).
#[derive(Debug)]
pub struct Cc708Enc {
    /// The service the caption is written to (1 = primary).
    service: u8,
    /// Queued triples, drained one per frame.
    queue: VecDeque<(u8, u8, u8)>,
    /// DTVCC packet sequence number (2 bits), incremented per packet.
    seq: u8,
}

impl Default for Cc708Enc {
    fn default() -> Self {
        Self::for_service(1)
    }
}

impl Cc708Enc {
    /// A fresh encoder writing service 1.
    pub fn new() -> Self {
        Self::default()
    }

    /// A fresh encoder writing `service` (1 = primary; clamped to 1..=6, the range
    /// the single-byte service-block header carries without an extension).
    pub fn for_service(service: u8) -> Self {
        Self {
            service: service.clamp(1, 6),
            queue: VecDeque::new(),
            seq: 0,
        }
    }

    /// Queue the command sequence that displays `cue` in window 0: delete the one of
    /// the last cue, whose text a new definition keeps, define the
    /// window (hidden, sized to the text, anchored from the cue placement), write
    /// each text row at its pen location, then DisplayWindows to reveal it.
    pub fn push_cue(&mut self, cue: &Cue) {
        let lines: Vec<&str> = cue.text.lines().collect();
        let rows = lines.len().clamp(1, 16) as u8;
        let cols = lines
            .iter()
            .map(|l| l.chars().count())
            .max()
            .unwrap_or(1)
            .clamp(1, 64) as u8;
        // Relative anchor: the decoder reads the percent directly. Default near the
        // bottom-left when the cue carries no placement.
        let line = cue.settings.line.unwrap_or(90).min(100);
        let pos = cue.settings.position.unwrap_or(10).min(100);

        // Command units (each atomic: a control command, or one G0 glyph byte).
        let mut units: Vec<Vec<u8>> = Vec::new();
        units.push(alloc::vec![0x8C, 0x01]); // DeleteWindows window 0
        units.push(alloc::vec![
            0x98,              // DefineWindow 0
            0x00,              // hidden (no 0x20 visible bit), priority 0
            0x80 | line,       // relative positioning | anchor vertical
            pos,               // anchor horizontal
            (rows - 1) & 0x0F, // anchor id 0 | row_count - 1
            (cols - 1) & 0x3F, // column_count - 1
            0x09,              // window style 1 | pen style 1 (a standard popup)
        ]);
        for (r, line) in lines.iter().enumerate() {
            units.push(alloc::vec![0x92, (r as u8) & 0x0F, 0x00]); // SetPenLocation(row, 0)
            for ch in line.chars() {
                units.push(alloc::vec![char_to_g0(ch)]);
            }
        }
        units.push(alloc::vec![0x89, 0x01]); // DisplayWindows window 0
        self.enqueue_units(&units);
    }

    /// Queue a HideWindows command that clears the displayed caption (window 0).
    pub fn erase(&mut self) {
        self.enqueue_units(&[alloc::vec![0x8A, 0x01]]); // HideWindows window 0
    }

    // what is still to be sent is dropped
    pub(crate) fn restart(&mut self) {
        self.queue.clear();
        self.erase();
    }

    /// The next `(cc_type, cc_data_1, cc_data_2)` triple to transmit this frame; an
    /// ignored padding triple (a `cc_type` 2 continuation with no open packet) once
    /// the queue is drained.
    pub fn next_triple(&mut self) -> (u8, u8, u8) {
        self.queue.pop_front().unwrap_or((2, 0, 0))
    }

    /// Whether triples remain to transmit (a caption still mid-send).
    pub fn pending(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Pack command units into service blocks (never splitting a unit across a
    /// block), wrapping each block in its own DTVCC packet of triples.
    fn enqueue_units(&mut self, units: &[Vec<u8>]) {
        let mut block: Vec<u8> = Vec::new();
        for u in units {
            if block.len() + u.len() > MAX_BLOCK {
                self.enqueue_block(&block);
                block.clear();
            }
            block.extend_from_slice(u);
        }
        if !block.is_empty() {
            self.enqueue_block(&block);
        }
    }

    /// Wrap one service block's command bytes in a DTVCC packet and queue its
    /// triples. The packet data is padded to an odd length (so a `packet_size_code`
    /// of `(len + 1) / 2` describes it), the trailing pad byte reading as a NULL
    /// service block (end of blocks).
    fn enqueue_block(&mut self, cmds: &[u8]) {
        let mut data = alloc::vec![((self.service & 0x07) << 5) | (cmds.len() as u8 & 0x1F)];
        data.extend_from_slice(cmds);
        if data.len() % 2 == 0 {
            data.push(0x00); // NULL service block padding -> odd data length
        }
        let size_code = (data.len().div_ceil(2)) as u8 & 0x3F;
        let mut pkt = alloc::vec![(self.seq << 6) | size_code];
        pkt.extend_from_slice(&data);
        self.seq = (self.seq + 1) & 0x03;

        let mut i = 0;
        let mut first = true;
        while i < pkt.len() {
            let b0 = pkt[i];
            let b1 = if i + 1 < pkt.len() { pkt[i + 1] } else { 0 };
            // cc_type 3 starts the DTVCC packet, 2 continues it.
            self.queue.push_back((if first { 3 } else { 2 }, b0, b1));
            first = false;
            i += 2;
        }
    }
}

// ---------------------------------------------------------------------------
// Caption decoder driver (shared by CcExtract and the ST 2110-40 source)
// ---------------------------------------------------------------------------

/// Which in-band caption service to render. A stream commonly carries both legacy
/// CEA-608 line-21 captions and CEA-708 DTVCC at once; this selects the one to
/// surface. The default is CEA-608 CC1 (the primary captions, present in
/// essentially every captioned stream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CcSource {
    /// A CEA-608 channel (CC1..CC4), each a line-21 field plus in-field channel.
    Cea608(Cea608Channel),
    /// A CEA-708 service number (1 = the primary caption service).
    Cea708(u8),
}

impl Default for CcSource {
    fn default() -> Self {
        CcSource::Cea608(Cea608Channel::Cc1)
    }
}

impl CcSource {
    /// Parse a caption-service name (`cc1`..`cc4`, a bare `1`..`4`, `on`/`true` for
    /// CC1, or a CEA-708 `service-N` / `708-N` with N >= 1) into a [`CcSource`].
    /// The vocabulary shared by `uridecodebin`'s `#closed-captions=` and the
    /// ST 2110-40 source's `service` property.
    pub fn parse(v: &str) -> Option<Self> {
        match v.to_ascii_lowercase().as_str() {
            "cc1" | "1" | "on" | "true" => Some(CcSource::Cea608(Cea608Channel::Cc1)),
            "cc2" | "2" => Some(CcSource::Cea608(Cea608Channel::Cc2)),
            "cc3" | "3" => Some(CcSource::Cea608(Cea608Channel::Cc3)),
            "cc4" | "4" => Some(CcSource::Cea608(Cea608Channel::Cc4)),
            other => {
                // CEA-708 service: `service-N` or `708-N`, N >= 1.
                let svc = other
                    .strip_prefix("service-")
                    .or_else(|| other.strip_prefix("708-"))?;
                svc.parse::<u8>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .map(CcSource::Cea708)
            }
        }
    }
}

/// The decoder state machine for the selected [`CcSource`]. Both variants are
/// large (the CEA-608 front / back 15x32 screens, the CEA-708 eight-window list),
/// so each is boxed to keep the enum a single pointer.
#[derive(Debug)]
enum Decoder {
    Cea608(Box<Cea608>),
    Cea708(Box<Cea708>),
}

/// Drives a CEA-608 or CEA-708 decoder for one selected service from caption
/// triples: the shared core behind [`crate::ccextract::CcExtract`] (triples mined
/// from H.264 / H.265 SEI) and the ST 2110-40 source (triples carried in a CDP on
/// the wire). Feed it triples in display order with
/// [`push_triples`](Self::push_triples), then drain finished cues with
/// [`take_cues`](Self::take_cues).
#[derive(Debug)]
pub struct CaptionDecoder {
    source: CcSource,
    decoder: Decoder,
    open_ended: Option<OpenEndedCues>,
    // the caption on screen starts a new cue at the next picture
    shown_caption_restarts: bool,
}

// a cue whenever the text on screen changes, its end unset (equal to its start), and one without text when it is erased
#[derive(Debug, Default)]
pub(crate) struct OpenEndedCues {
    on_screen: Option<(String, CueSettings)>,
    pub(crate) cues: Vec<Cue>,
    decoded_through_ns: Option<u64>,
}

impl OpenEndedCues {
    pub(crate) fn update(&mut self, visible: Option<(String, CueSettings)>, pts_ns: u64) {
        self.decoded_through_ns = self.decoded_through_ns.max(Some(pts_ns));
        // CEA-608 has one pen colour, so a caption being loaded recolours the settings of the one on screen
        let is_same = match (&visible, &self.on_screen) {
            (Some((text, new)), Some((shown_text, shown))) => {
                text == shown_text && new.line == shown.line && new.position == shown.position
            }
            (new, shown) => new.is_none() && shown.is_none(),
        };
        if is_same {
            return;
        }
        let (text, settings) = visible.clone().unwrap_or_default();
        self.cues.push(Cue {
            start_ns: pts_ns,
            end_ns: pts_ns,
            text,
            settings,
        });
        self.on_screen = visible;
    }
}

impl CaptionDecoder {
    /// A driver rendering `source`.
    pub fn new(source: CcSource) -> Self {
        let decoder = match source {
            CcSource::Cea608(ch) => Decoder::Cea608(Box::new(Cea608::for_channel(ch))),
            CcSource::Cea708(svc) => Decoder::Cea708(Box::new(Cea708::for_service(svc))),
        };
        Self {
            source,
            decoder,
            open_ended: None,
            shown_caption_restarts: false,
        }
    }

    pub fn with_open_ended(mut self, open_ended: bool) -> Self {
        self.open_ended = open_ended.then(OpenEndedCues::default);
        self
    }

    pub fn is_open_ended(&self) -> bool {
        self.open_ended.is_some()
    }

    pub(crate) fn decoded_through_ns(&self) -> Option<u64> {
        self.open_ended.as_ref()?.decoded_through_ns
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new(self.source).with_open_ended(self.is_open_ended());
    }

    /// The service this driver renders.
    pub fn source(&self) -> CcSource {
        self.source
    }

    /// Feed already-extracted caption triples (e.g. a -40 CDP's ccdata section) in
    /// display order, each cue stamped with `pts`.
    pub fn push_triples(&mut self, triples: &[CcTriple], pts: u64) {
        if core::mem::take(&mut self.shown_caption_restarts) {
            match &mut self.decoder {
                Decoder::Cea608(dec) => dec.restart_shown(pts),
                Decoder::Cea708(dec) => dec.update_display(pts),
            }
        }
        match &mut self.decoder {
            Decoder::Cea608(dec) => {
                // CEA-608 push_pair takes the channel's field only: CC1/CC2 ride
                // field 1 (`cc_type` 0), CC3/CC4 field 2 (`cc_type` 1).
                let field = match self.source {
                    CcSource::Cea608(ch) => ch.field(),
                    _ => 0,
                };
                for t in triples {
                    if t.cc_type == field {
                        dec.push_pair(t.b0, t.b1, pts);
                    }
                }
            }
            Decoder::Cea708(dec) => {
                // CEA-708 DTVCC rides `cc_type` 2 (packet continuation) / 3 (start).
                for t in triples {
                    dec.push_triple(t.cc_type, t.b0, t.b1, pts);
                }
            }
        }
        if let Some(open_ended) = &mut self.open_ended {
            let visible = match &mut self.decoder {
                Decoder::Cea608(dec) => {
                    dec.out.clear();
                    dec.visible_text()
                }
                Decoder::Cea708(dec) => {
                    dec.out.clear();
                    dec.visible_text()
                }
            };
            open_ended.update(visible, pts);
        }
    }

    /// Drain the cues the decoder has finished, or the open-ended ones.
    pub fn take_cues(&mut self) -> Vec<Cue> {
        if let Some(open_ended) = &mut self.open_ended {
            return core::mem::take(&mut open_ended.cues);
        }
        match &mut self.decoder {
            Decoder::Cea608(dec) => dec.take_cues(),
            Decoder::Cea708(dec) => dec.take_cues(),
        }
    }

    #[cfg(feature = "metadata")]
    pub(crate) fn on_screen(&self) -> Vec<ShownRow> {
        match &self.decoder {
            Decoder::Cea608(decoder) => decoder.on_screen(),
            Decoder::Cea708(decoder) => decoder.on_screen(),
        }
    }

    #[cfg(feature = "metadata")]
    pub(crate) fn window_fills(&self) -> Vec<WindowFill> {
        match &self.decoder {
            Decoder::Cea608(_) => Vec::new(),
            Decoder::Cea708(decoder) => decoder.window_fills(),
        }
    }

    /// Finalize any still-shown caption at running time `end_ns` (call at EOS).
    pub fn flush(&mut self, end_ns: u64) {
        match &mut self.decoder {
            Decoder::Cea608(dec) => dec.flush(end_ns),
            Decoder::Cea708(dec) => dec.flush(end_ns),
        }
    }

    // a caption shown across a new segment is one cue on each side of it
    pub(crate) fn end_shown_caption(&mut self, end_ns: u64) {
        self.flush(end_ns);
        self.shown_caption_restarts = true;
    }

    pub(crate) fn erase_shown_caption(&mut self, end_ns: u64) {
        self.flush(end_ns);
        if let Some(open_ended) = &mut self.open_ended {
            open_ended.update(None, end_ns);
        }
    }

    pub(crate) fn restart_timeline(&mut self) {
        if let Some(open_ended) = &mut self.open_ended {
            open_ended.decoded_through_ns = None;
        }
    }
}

// ---------------------------------------------------------------------------
// Caption Distribution Packet (CDP, CEA-708 / SMPTE ST 334-2)
// ---------------------------------------------------------------------------
//
// The payload of a DID 0x61 / SDID 0x01 ancillary packet (ST 2110-40 / SMPTE
// 334-1) is a CDP: a header (0x9669 id, length, frame-rate code, flags, a 16-bit
// sequence counter), then sections (only the ccdata section, id 0x72, carries the
// caption triples), then a footer (0x74, the sequence counter repeated, a
// packet-wide checksum). The ccdata triple byte format is identical to the SEI
// `cc_data` triple (marker | cc_valid | cc_type, then the two data bytes), so this
// just wraps the same triples the SEI path uses.

/// CDP identifier, the first two bytes of every Caption Distribution Packet.
const CDP_IDENTIFIER: u16 = 0x9669;
/// ccdata section id within a CDP.
const CDP_CCDATA_ID: u8 = 0x72;
/// footer id within a CDP.
const CDP_FOOTER_ID: u8 = 0x74;
/// time-code section id (skipped on decode).
const CDP_TIMECODE_ID: u8 = 0x71;

/// Build a Caption Distribution Packet carrying `triples` (up to 31, the 5-bit
/// `cc_count`), the payload of a -40 DID 0x61 caption ANC packet. `frame_rate_code`
/// is the CEA-708 frame-rate nibble (4 = 29.97, 5 = 30, 8 = 60, ...); `seq` is the
/// CDP sequence counter (header and footer must match). The footer's
/// `packet_checksum` makes the byte sum zero mod 256.
pub fn build_cdp(triples: &[CcTriple], frame_rate_code: u8, seq: u16) -> Vec<u8> {
    let cc_count = triples.len().min(0x1F) as u8;
    let mut cdp = Vec::with_capacity(11 + cc_count as usize * 3);
    cdp.extend_from_slice(&CDP_IDENTIFIER.to_be_bytes());
    cdp.push(0); // cdp_length placeholder (index 2), filled in below
    cdp.push((frame_rate_code << 4) | 0x0F); // frame_rate | reserved marker
                                             // cdp_flags: ccdata_present (0x40) | caption_service_active (0x02) | reserved (0x01).
    cdp.push(0x40 | 0x02 | 0x01);
    cdp.extend_from_slice(&seq.to_be_bytes()); // cdp_hdr_sequence_counter
                                               // ccdata_section.
    cdp.push(CDP_CCDATA_ID);
    cdp.push(0xE0 | cc_count); // marker (111) | cc_count
    for t in triples.iter().take(0x1F) {
        cdp.push(0xF8 | 0x04 | (t.cc_type & 0x03)); // marker | cc_valid | cc_type
        cdp.push(t.b0);
        cdp.push(t.b1);
    }
    // cdp_footer.
    cdp.push(CDP_FOOTER_ID);
    cdp.extend_from_slice(&seq.to_be_bytes()); // cdp_ftr_sequence_counter
                                               // cdp_length counts the whole packet including the checksum byte to follow.
    cdp[2] = (cdp.len() + 1).min(0xFF) as u8;
    let sum = cdp.iter().fold(0u8, |a, &b| a.wrapping_add(b));
    cdp.push(0u8.wrapping_sub(sum)); // packet_checksum: total == 0 mod 256
    cdp
}

/// Parse a CDP back into its caption triples, or `None` if it is too short, is not
/// a CDP (bad identifier), its declared length overruns the buffer, or its
/// checksum does not verify. Bounds-checked throughout (never trust the stream):
/// walks the sections from the header, reading the ccdata section and skipping the
/// fixed time-code section, stopping at the footer or any unknown section.
pub fn parse_cdp(data: &[u8]) -> Option<Vec<CcTriple>> {
    // Header (7 bytes) + footer (3) + checksum (1) is the minimum well-formed CDP.
    if data.len() < 11 || u16::from_be_bytes([data[0], data[1]]) != CDP_IDENTIFIER {
        return None;
    }
    let length = usize::from(data[2]);
    // The declared length must fit the datagram; bound the parse to it.
    let data = data.get(..length)?;
    // packet_checksum makes the whole packet sum to zero mod 256.
    if data.iter().fold(0u8, |a, &b| a.wrapping_add(b)) != 0 {
        return None;
    }
    let mut i = 7usize; // past the 7-byte header, at the first section
    let mut out = Vec::new();
    while i < data.len() {
        match data[i] {
            CDP_CCDATA_ID => {
                let count_byte = *data.get(i + 1)?;
                let cc_count = usize::from(count_byte & 0x1F);
                i += 2;
                for _ in 0..cc_count {
                    let triple = data.get(i..i + 3)?;
                    // Only surface valid triples (cc_valid bit set), like the SEI path.
                    if triple[0] & 0x04 != 0 {
                        out.push(CcTriple {
                            cc_type: triple[0] & 0x03,
                            b0: triple[1],
                            b1: triple[2],
                        });
                    }
                    i += 3;
                }
            }
            // The time-code section is a fixed 5 bytes (id + 4); skip it.
            CDP_TIMECODE_ID => i += 5,
            // Footer or anything unrecognized ends the sections we read.
            _ => break,
        }
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Caption transports
// ---------------------------------------------------------------------------
//
// The same triples travel in four byte layouts, the set
// [`ClosedCaptionFormat`] names and a `ccconverter` moves between: packed ATSC
// `cc_data` (above), a CDP (above), SMPTE ST 334-1 Annex A triplets, and bare
// CEA-608 byte pairs. The two remaining layouts and the layout-keyed dispatch
// both sides of a converter call are here.

/// The field flag in an ST 334-1 Annex A triplet's first byte: set for line-21
/// field 1 (`cc_type` 0), clear for field 2. The low bits are a line offset from
/// the standard caption line, which g2g writes as zero and ignores on read.
const S334_FIELD_1_FLAG: u8 = 0x80;

/// `cc_type` of the CEA-608 line-21 field a [`ClosedCaptionFormat::Cea608Raw`]
/// stream may carry. Bare byte pairs have no type byte, so the field travels
/// beside the data.
pub const CEA608_FIELD_1: u8 = 0;
/// See [`CEA608_FIELD_1`].
pub const CEA608_FIELD_2: u8 = 1;

/// The CEA-708 `cdp_frame_rate` nibble [`build_cdp`] writes for 29.97 fps, the
/// rate a caption distribution packet most often carries.
pub const CDP_FRAME_RATE_29_97: u8 = 4;

/// The `cdp_frame_rate` nibble for a `numerator / denominator` frame rate. The
/// standard enumerates the broadcast rates only; any other rate falls back to
/// [`CDP_FRAME_RATE_29_97`], so a caption packet is still well formed.
pub fn cdp_frame_rate_code(numerator: u32, denominator: u32) -> u8 {
    match (numerator, denominator) {
        (24_000, 1_001) => 1,
        (24, 1) => 2,
        (25, 1) => 3,
        (30_000, 1_001) => CDP_FRAME_RATE_29_97,
        (30, 1) => 5,
        (50, 1) => 6,
        (60_000, 1_001) => 7,
        (60, 1) => 8,
        _ => CDP_FRAME_RATE_29_97,
    }
}

/// Serialize the line-21 triples of `triples` as SMPTE ST 334-1 Annex A
/// triplets: a field / line-offset byte then the two data bytes. DTVCC triples
/// (`cc_type` 2/3) have no line-21 field, so they are dropped.
pub fn write_s334_1a(triples: &[CcTriple]) -> Vec<u8> {
    let mut out = Vec::with_capacity(triples.len() * 3);
    for t in triples.iter().filter(|t| t.cc_type <= CEA608_FIELD_2) {
        out.push(if t.cc_type == CEA608_FIELD_1 {
            S334_FIELD_1_FLAG
        } else {
            0
        });
        out.push(t.b0);
        out.push(t.b1);
    }
    out
}

/// Parse ST 334-1 Annex A triplets back into line-21 triples, the inverse of
/// [`write_s334_1a`]. The line offset is not represented downstream, so only the
/// field flag is read; a trailing partial triplet is ignored.
pub fn parse_s334_1a(data: &[u8]) -> Vec<CcTriple> {
    data.as_chunks::<3>()
        .0
        .iter()
        .map(|t| CcTriple {
            cc_type: if t[0] & S334_FIELD_1_FLAG != 0 {
                CEA608_FIELD_1
            } else {
                CEA608_FIELD_2
            },
            b0: t[1],
            b1: t[2],
        })
        .collect()
}

/// Serialize the `field` line-21 triples of `triples` as bare CEA-608 byte pairs,
/// the layout with no type byte at all. Triples of the other field, and the DTVCC
/// ones, are dropped: the stream carries one field.
pub fn write_cea608_raw(triples: &[CcTriple], field: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(triples.len() * 2);
    for t in triples.iter().filter(|t| t.cc_type == field) {
        out.push(t.b0);
        out.push(t.b1);
    }
    out
}

/// Parse bare CEA-608 byte pairs back into triples of `field`, the inverse of
/// [`write_cea608_raw`]. A trailing odd byte is ignored.
pub fn parse_cea608_raw(data: &[u8], field: u8) -> Vec<CcTriple> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|p| CcTriple {
            cc_type: field,
            b0: p[0],
            b1: p[1],
        })
        .collect()
}

/// How a caption transport that carries no type byte is read and written: which
/// line-21 field bare CEA-608 pairs belong to, and the frame rate a CDP header
/// declares. The knobs [`parse_caption_transport`] and
/// [`write_caption_transport`] need beyond the layout itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportParams {
    /// The line-21 field of a [`ClosedCaptionFormat::Cea608Raw`] stream.
    pub field: u8,
    /// The [`cdp_frame_rate_code`] a written CDP header declares.
    pub frame_rate_code: u8,
    /// The CDP sequence counter, which rises once per written packet.
    pub sequence: u16,
}

impl Default for TransportParams {
    fn default() -> Self {
        Self {
            field: CEA608_FIELD_1,
            frame_rate_code: CDP_FRAME_RATE_29_97,
            sequence: 0,
        }
    }
}

/// Read one caption payload in the `format` layout into its triples. Every layout
/// is bounds-checked (a caption payload is attacker-controlled), so a malformed
/// packet yields the triples it did hold, or none.
pub fn parse_caption_transport(
    data: &[u8],
    format: ClosedCaptionFormat,
    params: TransportParams,
) -> Vec<CcTriple> {
    match format {
        ClosedCaptionFormat::Cea608Raw => parse_cea608_raw(data, params.field),
        ClosedCaptionFormat::Cea608S334 => parse_s334_1a(data),
        ClosedCaptionFormat::Cea708Cdp => parse_cdp(data).unwrap_or_default(),
        // Cea608 and Cea708 are both the packed `cc_data` layout, and a carriage
        // this build does not know yields nothing rather than a guessed framing.
        ClosedCaptionFormat::Cea608 | ClosedCaptionFormat::Cea708 => parse_cc_data(data),
        _ => Vec::new(),
    }
}

/// Write `triples` as one caption payload in the `format` layout, the inverse of
/// [`parse_caption_transport`]. A layout that cannot carry a triple drops it (bare
/// CEA-608 pairs hold one field; ST 334-1 holds no DTVCC), so a conversion is
/// lossy exactly where the standards are.
pub fn write_caption_transport(
    triples: &[CcTriple],
    format: ClosedCaptionFormat,
    params: TransportParams,
) -> Vec<u8> {
    match format {
        ClosedCaptionFormat::Cea608Raw => write_cea608_raw(triples, params.field),
        ClosedCaptionFormat::Cea608S334 => write_s334_1a(triples),
        ClosedCaptionFormat::Cea708Cdp => {
            build_cdp(triples, params.frame_rate_code, params.sequence)
        }
        ClosedCaptionFormat::Cea608 | ClosedCaptionFormat::Cea708 => write_cc_data(triples),
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Odd-parity-encode a CEA-608 byte (bit 7 makes the total bit count odd).
    fn parity(mut b: u8) -> u8 {
        let ones = b.count_ones();
        if ones.is_multiple_of(2) {
            b |= 0x80;
        }
        b
    }

    /// Build an H.264 Annex-B SEI NAL carrying a GA94 `cc_data` block from the
    /// given `(cc_type, b0, b1)` triples.
    fn h264_cc_sei(triples: &[(u8, u8, u8)]) -> Vec<u8> {
        // user_data_registered_itu_t_t35 payload.
        let mut payload = vec![0xB5u8]; // country: USA
        payload.extend_from_slice(&[0x00, 0x31]); // provider_code (ATSC)
        payload.extend_from_slice(&[0x47, 0x41, 0x39, 0x34]); // user_identifier GA94
        payload.push(0x03); // user_data_type_code: cc_data
                            // flags: process_cc_data_flag (0x40) | reserved (0x80) | cc_count.
        payload.push(0xC0 | (triples.len() as u8 & 0x1F));
        payload.push(0xFF); // em_data
        for &(t, b0, b1) in triples {
            payload.push(0xF8 | (t & 0x03) | 0x04); // marker | cc_valid | cc_type
            payload.push(b0);
            payload.push(b1);
        }
        payload.push(0xFF); // marker_bits trailer

        // SEI message: payloadType=4, payloadSize, payload.
        let mut sei = vec![0x04u8];
        sei.push(payload.len() as u8);
        sei.extend_from_slice(&payload);
        sei.push(0x80); // rbsp_trailing_bits

        // NAL: start code + header (type 6) + SEI RBSP.
        let mut nal = vec![0x00, 0x00, 0x00, 0x01, 0x06];
        nal.extend_from_slice(&sei);
        nal
    }

    #[test]
    fn extracts_valid_triples_from_h264_sei() {
        let au = h264_cc_sei(&[(0, 0x12, 0x34), (0, 0x56, 0x78)]);
        let triples = extract_cc_data(&au, VideoCodec::H264);
        assert_eq!(
            triples,
            vec![
                CcTriple {
                    cc_type: 0,
                    b0: 0x12,
                    b1: 0x34
                },
                CcTriple {
                    cc_type: 0,
                    b0: 0x56,
                    b1: 0x78
                },
            ]
        );
    }

    #[test]
    fn build_cc_sei_round_trips_through_extract() {
        // The SEI builder is the inverse of the extractor, for both codecs.
        let triples = [
            CcTriple {
                cc_type: 0,
                b0: 0x94,
                b1: 0x20,
            },
            CcTriple {
                cc_type: 0,
                b0: 0xC8,
                b1: 0xC9,
            },
        ];
        for codec in [VideoCodec::H264, VideoCodec::H265] {
            let nal = build_cc_sei(&triples, codec);
            assert_eq!(
                extract_cc_data(&nal, codec),
                triples,
                "{codec:?} SEI round trips"
            );
        }
    }

    #[test]
    fn ignores_non_ga94_user_data() {
        // A user-data SEI with a different identifier yields nothing.
        let mut au = vec![0x00, 0x00, 0x00, 0x01, 0x06, 0x04, 0x08];
        au.extend_from_slice(&[0xB5, 0x00, 0x31, b'D', b'T', b'G', b'1', 0x80]);
        assert!(extract_cc_data(&au, VideoCodec::H264).is_empty());
    }

    #[test]
    fn truncated_cc_block_does_not_panic() {
        // cc_count claims 4 triples but the payload ends early.
        let mut au = h264_cc_sei(&[(0, 0x41, 0x42)]);
        au.truncate(au.len() - 2);
        let _ = extract_cc_data(&au, VideoCodec::H264);
    }

    #[test]
    fn decodes_a_pop_on_caption() {
        let mut dec = Cea608::new();
        // RCL (load), PAC row 15, "HI", EOC (display at t=1000), then EDM at 5000.
        dec.push_pair(parity(0x14), parity(0x20), 1000); // RCL
        dec.push_pair(parity(0x14), parity(0x70), 1000); // PAC -> row 15
        dec.push_pair(parity(b'H'), parity(b'I'), 1000); // "HI"
        dec.push_pair(parity(0x14), parity(0x2F), 1000); // EOC: show now
        dec.push_pair(parity(0x14), parity(0x2C), 5000); // EDM: erase now
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "HI");
        assert_eq!(cues[0].start_ns, 1000);
        assert_eq!(cues[0].end_ns, 5000);
    }

    #[test]
    fn cc608enc_round_trips_through_the_decoder() {
        // The encoder is the inverse of the decoder: encode a cue, drain the byte
        // pairs one per frame into a `Cea608`, and recover the same text. This
        // exercises RCL / PAC / character / EOC encoding plus control doubling and
        // parity end to end.
        let mut enc = Cc608Enc::new();
        let cue = Cue {
            start_ns: 0,
            end_ns: 0,
            text: "HELLO".into(),
            settings: CueSettings::default(),
        };
        enc.push_cue(&cue);
        let mut dec = Cea608::new();
        let mut t = 1000u64;
        // Caption load + display.
        while enc.pending() {
            let (b0, b1) = enc.next_pair();
            dec.push_pair(b0, b1, t);
            t += 33_000;
        }
        // A few idle frames, then erase to terminate the caption.
        for _ in 0..3 {
            let (b0, b1) = enc.next_pair(); // null padding while idle
            dec.push_pair(b0, b1, t);
            t += 33_000;
        }
        enc.erase();
        let erase_t = t;
        while enc.pending() {
            let (b0, b1) = enc.next_pair();
            dec.push_pair(b0, b1, t);
            t += 33_000;
        }
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1, "one finished caption");
        assert_eq!(cues[0].text, "HELLO");
        assert_eq!(cues[0].end_ns, erase_t, "caption ends at the erase frame");
    }

    #[test]
    fn cc608enc_doubles_controls_and_pads_when_idle() {
        let mut enc = Cc608Enc::new();
        assert!(!enc.pending());
        assert_eq!(enc.next_pair(), (CC_NULL, CC_NULL), "null pair when idle");

        enc.erase(); // EDM, doubled
        let first = enc.next_pair();
        let second = enc.next_pair();
        assert_eq!(first, second, "a control code is transmitted twice");
        assert_eq!(first, (odd_parity(0x14), odd_parity(0x2C)));
        assert_eq!(first.0.count_ones() % 2, 1, "odd parity on byte 0");
        assert_eq!(first.1.count_ones() % 2, 1, "odd parity on byte 1");
    }

    #[test]
    fn doubled_control_code_acts_once() {
        let mut dec = Cea608::new();
        // EOC sent twice (doubled transmission) must flip only once.
        dec.push_pair(parity(b'A'), parity(b'B'), 100);
        // Without RCL we are in default pop-on; load into back buffer first.
        dec.push_pair(parity(0x14), parity(0x2F), 200); // EOC
        dec.push_pair(parity(0x14), parity(0x2F), 200); // doubled EOC -> ignored
        dec.push_pair(parity(0x14), parity(0x2C), 400); // EDM
        let cues = dec.take_cues();
        // One caption ("AB"), shown at 200, erased at 400.
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "AB");
        assert_eq!((cues[0].start_ns, cues[0].end_ns), (200, 400));
    }

    #[test]
    fn basic_charset_substitutions() {
        assert_eq!(basic_char(0x2A), 'á');
        assert_eq!(basic_char(0x7E), 'ñ');
        assert_eq!(basic_char(b'A'), 'A');
    }

    #[test]
    fn pac_row_mapping() {
        assert_eq!(pac_row(0x11, 0x40), Some(1));
        assert_eq!(pac_row(0x11, 0x60), Some(2));
        assert_eq!(pac_row(0x14, 0x40), Some(14));
        assert_eq!(pac_row(0x14, 0x60), Some(15));
        assert_eq!(pac_row(0x10, 0x40), Some(11));
        assert_eq!(pac_row(0x13, 0x60), Some(13));
    }

    #[test]
    fn decodes_roll_up_scroll() {
        let mut dec = Cea608::new();
        dec.push_pair(parity(0x14), parity(0x25), 0); // RU2: roll-up, 2 rows
        dec.push_pair(parity(b'A'), parity(b'B'), 100); // type "AB" on the base row
        dec.push_pair(parity(0x14), parity(0x2D), 200); // CR: emit + scroll
        dec.push_pair(parity(b'C'), parity(b'D'), 300); // type "CD" on the new base row
        dec.flush(500);
        let cues = dec.take_cues();
        // First the lone base row, then the scrolled two-row window.
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "AB");
        assert_eq!((cues[0].start_ns, cues[0].end_ns), (100, 200));
        assert_eq!(cues[1].text, "AB\nCD");
        assert_eq!((cues[1].start_ns, cues[1].end_ns), (200, 500));
    }

    #[test]
    fn roll_up_encoding_types_words_and_scrolls_at_the_row_end() {
        let speech = "and so my fellow americans ask not what your country can do for you";
        let mut enc = Cc608Enc::new();
        for word in speech.split(' ') {
            enc.push_roll_up(word, Cea608RollUpRows::Two);
        }
        let mut dec = Cea608::new();
        let mut frame = 0;
        while enc.pending() {
            let (b0, b1) = enc.next_pair();
            dec.push_pair(b0, b1, frame);
            frame += 1;
        }
        dec.flush(frame);
        let texts: Vec<String> = dec.take_cues().into_iter().map(|cue| cue.text).collect();
        assert_eq!(
            texts,
            [
                "and so my fellow americans ask",
                "and so my fellow americans ask\nnot what your country can do for",
                "not what your country can do for\nyou",
            ]
        );
    }

    #[test]
    fn roll_up_after_an_erase_starts_a_new_window() {
        let mut enc = Cc608Enc::new();
        enc.push_roll_up("hello", Cea608RollUpRows::Three);
        enc.erase();
        enc.push_roll_up("again", Cea608RollUpRows::Three);
        let mut pairs = Vec::new();
        while enc.pending() {
            pairs.push(enc.next_pair());
        }
        let roll_up_three = (parity(0x14), parity(0x26));
        assert_eq!(
            pairs.iter().filter(|pair| **pair == roll_up_three).count(),
            4,
            "each window opens with a doubled RU3"
        );
    }

    #[test]
    fn roll_up_drops_a_row_that_scrolls_out_of_its_window() {
        let mut dec = Cea608::new();
        dec.push_pair(parity(0x14), parity(0x25), 0); // RU2
        dec.push_pair(parity(b'A'), parity(b'B'), 100);
        dec.push_pair(parity(0x14), parity(0x2D), 200); // CR
        dec.push_pair(parity(b'C'), parity(b'D'), 300);
        dec.push_pair(parity(0x14), parity(0x2D), 400); // CR: "AB" leaves the two rows
        dec.push_pair(parity(b'E'), parity(b'F'), 500);
        dec.flush(600);
        let texts: Vec<String> = dec.take_cues().into_iter().map(|cue| cue.text).collect();
        assert_eq!(texts, ["AB", "AB\nCD", "CD\nEF"]);
    }

    #[test]
    fn selects_only_the_requested_channel() {
        let mut dec = Cea608::for_channel(Cea608Channel::Cc2);
        // Channel-1 control + text (base byte 0x14) must be ignored by a CC2 decoder.
        dec.push_pair(parity(0x14), parity(0x20), 0); // RCL on channel 1
        dec.push_pair(parity(b'Z'), parity(b'Z'), 0); // channel-1 text
                                                      // Channel-2 control + text (base byte 0x1C = 0x14 | 0x08) is rendered.
        dec.push_pair(parity(0x1C), parity(0x20), 0); // RCL on channel 2
        dec.push_pair(parity(b'X'), parity(b'Y'), 0); // channel-2 text
        dec.push_pair(parity(0x1C), parity(0x2F), 100); // EOC channel 2
        dec.push_pair(parity(0x1C), parity(0x2C), 300); // EDM channel 2
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "XY");
    }

    #[test]
    fn decodes_special_and_extended_characters() {
        let mut dec = Cea608::new();
        dec.push_pair(parity(0x14), parity(0x20), 0); // RCL
        dec.push_pair(parity(0x11), parity(0x37), 0); // special char: music note
        dec.push_pair(parity(b'E'), 0, 0); // fallback glyph for the extended char
        dec.push_pair(parity(0x12), parity(0x33), 0); // extended set 1 0x33 -> 'È' (overwrites)
        dec.push_pair(parity(0x14), parity(0x2F), 100); // EOC
        dec.push_pair(parity(0x14), parity(0x2C), 300); // EDM
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "♪È");
    }

    #[test]
    fn pac_indent_drives_position() {
        let mut dec = Cea608::new();
        dec.push_pair(parity(0x14), parity(0x20), 0); // RCL
                                                      // PAC row 3, indent form, column group 2 (= 8 columns): 0x40|0x10|0x04.
        dec.push_pair(parity(0x12), parity(0x54), 0);
        dec.push_pair(parity(b'H'), parity(b'I'), 0);
        dec.push_pair(parity(0x14), parity(0x2F), 100); // EOC
        dec.flush(500);
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "HI");
        // Row 3 of 15 -> ~14% down; 8 of 32 columns -> 25% across; left-set.
        assert_eq!(cues[0].settings.line, Some(14));
        assert_eq!(cues[0].settings.position, Some(25));
        assert_eq!(cues[0].settings.align, TextAlign::Start);
    }

    #[test]
    fn extracts_field_two_triples_for_h265() {
        // An H.265 prefix-SEI (NAL type 39, 2-byte header) carrying CC3/CC4 data.
        let au = {
            let base = h264_cc_sei(&[(1, 0x20, 0x21)]);
            // Replace the H.264 NAL header (1 byte, type 6) with an H.265 prefix-SEI
            // header (2 bytes: type 39 in bits 1..=6 of the first byte).
            let mut v = vec![0x00, 0x00, 0x00, 0x01, 39 << 1, 0x01];
            v.extend_from_slice(&base[5..]);
            v
        };
        let triples = extract_cc_data(&au, VideoCodec::H265);
        assert_eq!(
            triples,
            vec![CcTriple {
                cc_type: 1,
                b0: 0x20,
                b1: 0x21
            }]
        );
    }

    /// Wrap service-block command bytes for `service` in a DTVCC service-block
    /// header.
    fn service_block(service: u8, data: &[u8]) -> Vec<u8> {
        let mut v = vec![((service & 0x07) << 5) | (data.len() as u8 & 0x1F)];
        v.extend_from_slice(data);
        v
    }

    /// Wrap concatenated service blocks in a DTVCC packet (header byte +
    /// odd-length-padded data) ready to split into caption triples.
    fn dtvcc_packet(blocks: &[u8]) -> Vec<u8> {
        let mut data = blocks.to_vec();
        if data.len().is_multiple_of(2) {
            data.push(0x00); // pad so data_size is odd (= size_code * 2 - 1)
        }
        let size_code = data.len().div_ceil(2) as u8;
        let mut pkt = vec![size_code & 0x3F]; // sequence 0
        pkt.extend_from_slice(&data);
        pkt
    }

    /// Feed a DTVCC packet to the decoder as caption triples (first pair `cc_type`
    /// 3, the rest `cc_type` 2), all stamped `pts`.
    fn feed(dec: &mut Cea708, pkt: &[u8], pts: u64) {
        let mut i = 0;
        let mut first = true;
        while i < pkt.len() {
            let b0 = pkt[i];
            let b1 = if i + 1 < pkt.len() { pkt[i + 1] } else { 0 };
            dec.push_triple(if first { 3 } else { 2 }, b0, b1, pts);
            first = false;
            i += 2;
        }
    }

    /// DefineWindow params: hidden, absolute anchor `(v, h)`, `rows` x `cols`.
    fn define_params(visible: bool, v: u8, h: u8, rows: u8, cols: u8) -> [u8; 6] {
        [
            if visible { 0x20 } else { 0x00 },
            v & 0x7F,
            h,
            (rows - 1) & 0x0F,
            (cols - 1) & 0x3F,
            0x00,
        ]
    }

    #[test]
    fn decodes_a_708_window_caption() {
        let mut dec = Cea708::new();
        // Packet 1: DefineWindow 0 (hidden, anchor v=72), write "HI", DisplayWindows.
        let p = define_params(false, 72, 0, 3, 32);
        let mut cmds = vec![0x98]; // DF0
        cmds.extend_from_slice(&p);
        cmds.extend_from_slice(b"HI");
        cmds.extend_from_slice(&[0x89, 0x01]); // DSW window 0
        feed(&mut dec, &dtvcc_packet(&service_block(1, &cmds)), 1000);
        // Packet 2: HideWindows 0 -> ends the caption.
        feed(
            &mut dec,
            &dtvcc_packet(&service_block(1, &[0x8A, 0x01])),
            5000,
        );
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "HI");
        assert_eq!((cues[0].start_ns, cues[0].end_ns), (1000, 5000));
        // Anchor v=72 of 74 -> ~97% down the safe area.
        assert_eq!(cues[0].settings.line, Some(97));
    }

    #[test]
    fn a_carriage_return_on_the_last_row_scrolls_the_window() {
        let mut dec = Cea708::new();
        let mut commands = vec![0x98];
        commands.extend_from_slice(&define_params(true, 60, 0, 2, 32));
        commands.extend_from_slice(b"ONE\rTWO\rTHREE");
        let packet = dtvcc_packet(&service_block(1, &commands));
        feed(&mut dec, &packet, 0);
        dec.flush(1);
        assert_eq!(dec.take_cues()[0].text, "TWO\nTHREE");
    }

    #[cfg(feature = "metadata")]
    #[test]
    fn on_screen_rows_are_placed_from_the_window_anchor() {
        const BOTTOM_CENTER: u8 = 7;
        let mut dec = Cea708::new();
        // three rows of 21 columns, half the screen, whose bottom center is at 90 and 50 percent
        let window = [0x20, 0x80 | 90, 50, BOTTOM_CENTER << 4 | 2, 20, 0];
        let mut commands = vec![0x98];
        commands.extend_from_slice(&window);
        commands.extend_from_slice(b"A\r\r  B");
        let packet = dtvcc_packet(&service_block(1, &commands));
        feed(&mut dec, &packet, 0);
        let row = |text: &str, line_percent, position_percent| ShownRow {
            text: text.into(),
            line_percent,
            position_percent,
            align: TextAlign::Start,
            color: None,
            pens: Vec::from([(0..text.len(), WindowLook::default().pen)]),
        };
        assert_eq!(
            dec.on_screen(),
            [
                row("A", 70.0, 25.0),
                row("B", 70.0 + 200.0 / 15.0, 25.0 + 200.0 / 42.0)
            ]
        );
    }

    #[test]
    fn set_pen_location_lays_out_rows() {
        let mut dec = Cea708::new();
        let p = define_params(true, 60, 0, 2, 32);
        let mut cmds = vec![0x98]; // DF0 (visible)
        cmds.extend_from_slice(&p);
        cmds.extend_from_slice(b"AB");
        cmds.extend_from_slice(&[0x92, 0x01, 0x00]); // SPL row 1, col 0
        cmds.extend_from_slice(b"CD");
        feed(&mut dec, &dtvcc_packet(&service_block(1, &cmds)), 100);
        dec.flush(900);
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "AB\nCD");
    }

    #[test]
    fn ignores_other_services() {
        // A service-1 decoder must not render a service-2 block.
        let mut dec = Cea708::new();
        let p = define_params(true, 70, 0, 1, 32);
        let mut cmds = vec![0x98];
        cmds.extend_from_slice(&p);
        cmds.extend_from_slice(b"NO");
        feed(&mut dec, &dtvcc_packet(&service_block(2, &cmds)), 100);
        dec.flush(900);
        assert!(dec.take_cues().is_empty());
    }

    #[test]
    fn reassembles_packet_across_triples() {
        // A packet split over several cc_type-2 continuation triples decodes whole.
        let mut dec = Cea708::new();
        let p = define_params(true, 70, 0, 1, 32);
        let mut cmds = vec![0x98];
        cmds.extend_from_slice(&p);
        cmds.extend_from_slice(b"LONGER CAPTION TEXT");
        let pkt = dtvcc_packet(&service_block(1, &cmds));
        assert!(pkt.len() > 6, "packet should span multiple triples");
        feed(&mut dec, &pkt, 100);
        dec.flush(900);
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "LONGER CAPTION TEXT");
    }

    /// Drain a `Cc708Enc` into a `Cea708` one triple per frame, the encode/decode
    /// round trip; returns the recovered cues.
    fn roundtrip_708(enc: &mut Cc708Enc, dec: &mut Cea708, start: u64) -> u64 {
        let mut t = start;
        while enc.pending() {
            let (ct, b0, b1) = enc.next_triple();
            dec.push_triple(ct, b0, b1, t);
            t += 33_000;
        }
        t
    }

    #[test]
    fn cc708enc_round_trips_through_the_decoder() {
        // Encode a placed cue, drain the DTVCC triples into the decoder one per
        // frame, and recover the same text + placement: Cc708Enc is the inverse of
        // Cea708 (DefineWindow / SetPenLocation / G0 text / DisplayWindows, packet
        // framing, cc_type 3/2 split).
        let mut enc = Cc708Enc::new();
        let cue = Cue {
            start_ns: 0,
            end_ns: 0,
            text: "HELLO".into(),
            settings: CueSettings {
                line: Some(50),
                position: Some(20),
                ..CueSettings::default()
            },
        };
        enc.push_cue(&cue);
        let mut dec = Cea708::new();
        let t = roundtrip_708(&mut enc, &mut dec, 1000);
        // A few idle frames (padding triples are ignored), then erase.
        let mut t2 = t;
        for _ in 0..3 {
            let (ct, b0, b1) = enc.next_triple();
            dec.push_triple(ct, b0, b1, t2);
            t2 += 33_000;
        }
        enc.erase();
        let end = roundtrip_708(&mut enc, &mut dec, t2);
        dec.flush(end + 33_000);

        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1, "one finished caption");
        assert_eq!(cues[0].text, "HELLO");
        assert_eq!(
            cues[0].settings.line,
            Some(50),
            "relative anchor round-trips"
        );
        assert_eq!(cues[0].settings.position, Some(20));
    }

    #[test]
    fn cc708enc_round_trips_multiline_text_across_blocks() {
        // Text long enough to span more than one 31-byte service block / packet
        // still reassembles into the right multi-row caption.
        let mut enc = Cc708Enc::new();
        let cue = Cue {
            start_ns: 0,
            end_ns: 0,
            text: "FIRST ROW OF CAPTION\nSECOND ROW OF CAPTION".into(),
            settings: CueSettings::default(),
        };
        enc.push_cue(&cue);
        let mut dec = Cea708::new();
        let end = roundtrip_708(&mut enc, &mut dec, 1000);
        dec.flush(end + 33_000);
        // The caption shows from the DisplayWindows packet; flush ends it.
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "FIRST ROW OF CAPTION\nSECOND ROW OF CAPTION");
    }

    #[test]
    fn cc708enc_pads_when_idle() {
        let mut enc = Cc708Enc::new();
        assert!(!enc.pending());
        // Idle padding is a cc_type-2 continuation with no open packet (ignored).
        assert_eq!(enc.next_triple(), (2, 0, 0));
    }

    #[test]
    fn cdp_round_trips_mixed_608_708_triples() {
        // A CDP carrying both a 608 field-1 pair and a 708 DTVCC start/continuation.
        let triples = vec![
            CcTriple {
                cc_type: 0,
                b0: 0x14,
                b1: 0x20,
            },
            CcTriple {
                cc_type: 3,
                b0: 0x01,
                b1: 0x02,
            },
            CcTriple {
                cc_type: 2,
                b0: 0x03,
                b1: 0x04,
            },
        ];
        let cdp = build_cdp(&triples, 4, 0x1234);
        // Well-formed: CDP identifier, declared length matches, checksum zeroes it.
        assert_eq!(&cdp[..2], &[0x96, 0x69]);
        assert_eq!(usize::from(cdp[2]), cdp.len());
        assert_eq!(
            cdp.iter().fold(0u8, |a, &b| a.wrapping_add(b)),
            0,
            "checksum sums to 0"
        );
        assert_eq!(parse_cdp(&cdp), Some(triples));
    }

    #[test]
    fn cdp_skips_invalid_triples_and_a_time_code_section() {
        // Hand-build a CDP with a time-code section before the ccdata section, and
        // one cc_valid-clear triple that must be dropped.
        let mut cdp = vec![
            0x96,
            0x69,
            0x00,
            (4 << 4) | 0x0F,
            0x40 | 0x02 | 0x01,
            0x00,
            0x01,
        ];
        cdp.extend_from_slice(&[CDP_TIMECODE_ID, 0x00, 0x00, 0x00, 0x00]); // time-code section
        cdp.extend_from_slice(&[CDP_CCDATA_ID, 0xE0 | 2]); // ccdata, cc_count = 2
        cdp.extend_from_slice(&[0xF8 | 0x04, b'H', b'I']); // valid 608 pair (cc_type 0)
        cdp.extend_from_slice(&[0xF8 | 0x01, 0x00, 0x00]); // cc_valid clear (cc_type 1) -> dropped
        cdp.extend_from_slice(&[CDP_FOOTER_ID, 0x00, 0x01]);
        cdp[2] = (cdp.len() + 1) as u8;
        let sum = cdp.iter().fold(0u8, |a, &b| a.wrapping_add(b));
        cdp.push(0u8.wrapping_sub(sum));

        assert_eq!(
            parse_cdp(&cdp),
            Some(vec![CcTriple {
                cc_type: 0,
                b0: b'H',
                b1: b'I'
            }])
        );
    }

    #[test]
    fn cdp_rejects_bad_identifier_length_and_checksum() {
        let good = build_cdp(
            &[CcTriple {
                cc_type: 0,
                b0: 0x11,
                b1: 0x22,
            }],
            5,
            1,
        );
        assert!(parse_cdp(&good).is_some());

        let mut bad_id = good.clone();
        bad_id[0] = 0x00;
        assert!(parse_cdp(&bad_id).is_none(), "wrong identifier rejected");

        let mut over_len = good.clone();
        over_len[2] = 0xFF; // declared length past the buffer
        assert!(parse_cdp(&over_len).is_none(), "over-long length rejected");

        let mut bad_sum = good.clone();
        let last = bad_sum.len() - 1;
        bad_sum[last] ^= 0x01; // corrupt the checksum
        assert!(parse_cdp(&bad_sum).is_none(), "bad checksum rejected");

        assert!(parse_cdp(&[0x96, 0x69]).is_none(), "too short rejected");
    }

    #[test]
    fn caption_decoder_renders_a_608_pop_on_from_triples() {
        // The shared driver: feed the RCL/text/EOC then EDM 608 pairs directly.
        let mut dec = CaptionDecoder::new(CcSource::default());
        dec.push_triples(
            &[
                CcTriple {
                    cc_type: 0,
                    b0: 0x14,
                    b1: 0x20,
                }, // RCL
                CcTriple {
                    cc_type: 0,
                    b0: b'H',
                    b1: b'I',
                },
                CcTriple {
                    cc_type: 0,
                    b0: 0x14,
                    b1: 0x2F,
                }, // EOC (display)
            ],
            1_000,
        );
        dec.push_triples(
            &[CcTriple {
                cc_type: 0,
                b0: 0x14,
                b1: 0x2C,
            }],
            5_000,
        ); // EDM
        let cues = dec.take_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].text, "HI");
        assert_eq!((cues[0].start_ns, cues[0].end_ns), (1_000, 5_000));
    }
}
