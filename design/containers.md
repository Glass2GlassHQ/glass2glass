# Containers and byte streams

This file covers the container demuxers and muxers, the byte-stream caps that
feed them, adaptive streaming over HTTP, and the still-image formats that take
the same shape. Part of the design in [README.md](README.md).

## Byte stream caps

A container demuxer splits one stored or transported byte stream into the typed
elementary streams it carries. The link feeding a demuxer is
`Caps::ByteStream { encoding }`, the first byte-stream caps variant: an opaque
container stream not yet demuxed, tagged with a `ByteStreamEncoding` such as
`MpegTs` so a demuxer accepts only the format it parses. It is the
byte-stream-level analog of the codec/raw video split. A byte source declares
it, `FileSrc::new(path, Caps::ByteStream{MpegTs})`, and the demuxer's transform
constraint maps it to the elementary stream type.

A launch `filesrc` types its file from the extension, and sniffs the header when
the extension is unknown or `bytestream-format=auto`. An extension that names a
container is checked against the header too: a different container the sniff
recognizes wins, so a transport stream saved as `.mpg` reaches `tsdemux`. A file
that cannot be read for either check fails negotiation, logging the open error
once, and a missing one fails with `G2gError::FileNotFound`. When the sniff recognizes
nothing, `probe_output_caps` returns an error and `decodebin` fails the parse
with `ParseError::UnrecognizedContent` instead of guessing a container. At
negotiation the same file is plain bytes (`application/octet-stream`), as gst's
filesrc emits it, so `filesrc location=x.nv12 ! rawvideoparse` runs. An explicit
`bytestream-format=auto` still fails negotiation on it. `.m4v`
has no extension mapping, since it names both an MP4 and a raw MPEG-4 Part 2
stream. The sniff types a raw H.264 or H.265 stream once it has seen two kinds
of parameter set behind well-formed NAL units, so a start-code run inside an ID3
tag or an MXF partition does not read as video.

## Encoding profiles

`encodebin` is the encode direction of `decodebin`, and it is a parse-time
macro for the same reason: bins are flattened here.
`profile="<container-caps>:<stream-caps>[:<stream-caps>...]"` expands into one
encoder per stream plus the muxer for the container, chosen through two registry
hooks the plugins crate fills in, `set_encoder_provider` and
`set_muxer_provider`. The choice is a table of launch names rather than a
search, because the auto-plug candidate set is decode-only and an encoder is
picked by codec, not found by walking caps.

Anything the profile does not name negotiates, and what it does name is applied
by an element:

- a stream part that pins a `width` or `height` splices `videoscale`
- one that pins a `framerate` splices `videorate`
- a `rate` or `channels` sets the `audioresample` and `audioconvert` the audio
  side already carries
- a pinned `bitrate` is a property on the encoder, refused when that encoder
  declares no such property

Any other field is refused rather than dropped, so a profile never claims a
setting the pipeline does not apply. The bin's `name=` moves to the muxer,
which lets a second branch reach it as `e.` through the ordinary fan-in path,
and that branch gets the encoder for its own kind of input. `transcodebin` is
rewritten to `decodebin ! encodebin` before either expands. The expansion also
splices the converter an encoder needs, asked of the encoder itself: a profile
is written against codecs, so the pixel format or sample rate a source happens
to produce is the macro's problem, not the caller's.

`uritranscodebin source-uri=X dest-uri=Y profile=P` is a whole launch line, as
gst's is a pipeline. It expands into the fan-out `uridecodebin name=d` builds for
X, one encoder per stream that both X and the profile have, the profile's muxer,
and the sink registered for Y's scheme (`file://`, `udp://`, `srt://`, `rtmp://`).
`video-filter` and `audio-filter` take elements in launch syntax, which go ahead of
that stream's encoder. A stream with no part in the profile is dropped.

## splitfilesrc and dataurisrc

Two sources have no single file behind them and so derive their own type.
`splitfilesrc` joins the parts a pattern matches into one byte stream, typing it
from the first part's extension or header, since a name like `clip.ts.part003`
has no usable extension. `dataurisrc` decodes a `data:` URI's payload and types
it by sniffing the bytes, never by the URI's declared MIME type. Both expose the
resolved type through `probe_output_caps`, so `decodebin` plans from what the
source will actually produce.

## splitmuxsrc

`splitmuxsrc` plays the parts a `splitmuxsink` wrote, matched by a wildcard
`location` and played in name order. Each part is its own container and is
demuxed on its own: an MP4 part through `Mp4Src`, a Matroska or MPEG-TS part
through that container's single-stream demuxer, set by the primary-stream hook to
the part's video track (its audio track when it has none). Every part has to
carry the first part's codec.

The first part keeps its own timestamps. Each later part is shifted so its first
frame lands where the previous part ended, which holds whether its muxer
restarted at zero (MP4) or kept counting (Matroska, MPEG-TS). A part ends at its
highest PTS plus that frame's duration, and a frame with no duration (MPEG-TS)
counts as the smallest PTS gap seen between neighbouring frames. The shift is the
`shift_packet` rule `gaplesssrc` and `fallbacksrc` use. A later part's
stream-start `Segment` is dropped, a repeated `CapsChanged` is suppressed, and
sequence numbers run on across parts.

## Raw byte streams

`ByteStreamEncoding::Raw` is the one encoding with no container and no framing:
a headerless dump such as `.yuv` or `.pcm` whose shape is declared out of band.
Its readers are `rawvideoparse` and `rawaudioparse`, which cut the stream into
frames from their own `format`, geometry and rate properties. Content sniffing
never answers `Raw`, since every byte sequence matches it, so `filesrc` reaches
it only by extension or an explicit `bytestream-format=raw`, and no auto-plug
candidate claims it.

## Audio frame parsers

`aacparse`, `mpegaudioparse`, `ac3parse`, `dcaparse` and `amrparse` share
`FrameLocator`. While it searches, a candidate frame is confirmed by the sync header
at its end, or by an ID3v2 tag there, since HLS segments of a bare ADTS or MP3 stream
each open on one. A buffered tag found while scanning is skipped. In sync, a frame of
the same coding as the one before it is taken whatever follows it, another stream or
an APE tag, unless a confirmed frame starts inside it, which is how a cut shows. `aacparse` holds input until the held bytes show LOAS, ADTS or a
raw AudioSpecificConfig, up to 64 KiB or EOS, before it falls back to forwarding
them as LATM. On LATM it drops frames until one carries a StreamMuxConfig it can
read, so no frame goes out before its caps, and fails with `CapsMismatch` at EOS
when none did, as gst's `aacparse` fails with "No valid frames found".

`ac3parse` takes E-AC-3 (`AudioFormat::Eac3`, `audio/x-eac3`) too, and sends one
access unit per buffer: the syncframes that code the same six blocks, with their
dependent substreams. That is the sample MP4 stores, and libavcodec joins a
dependent substream only within one packet. The caps count the channels of the
first independent substream and the speakers its dependent substreams' `chanmap`
adds, so a 7.1 Blu-ray stream, whose core is an AC-3 syncframe, is 8 channels.

`ac4parse`, `dcaparse` and `wavpackparse` share `SyncFrameParser`, which is that search
plus the sample count clock, caps and byte seek. A DTS frame is the core in any of its four
word formats (16 or 14 bits, either byte order) and each DTS-HD extension substream
behind it, at the core's rate and channel count, as gst's `dcaparse` cuts it. A
WavPack frame is every block up to the one flagged last, so a 5.1 frame is four
blocks. A block without samples, such as the MD5 block `wavpack -m` adds, is dropped.
A WavPack header is trusted alone, since an APE tag often follows the last frame.
`matroskamux` stores DTS frames as they are, and WavPack under `A_WAVPACK4` without
the block header fields the track implies, which `matroskademux` rebuilds with a
zero position and total length, as ffmpeg does.

These parsers and `flacparse` time frames with `FrameClock`: samples counted from the
last timestamp the source gave. A new sample rate continues from the time reached at
the old one. A `Segment` that starts a new timeline restarts the count at the next
chunk, and one that only lowers the start does not. A FLAC frame number or WavPack
block index that jumps forward adds the lost samples to the count. A timestamp of the
demuxer replaces it.

`ac4parse` cuts an AC-4 stream at the sync frames of ETSI TS 103 190-1 annex G, with a
16 or 24-bit frame size and with or without the checksum, whose value is not checked.
The rate, the frame duration and `b_iframe_global`, which marks a keyframe, come from
the leading fields of the frame's table of contents, as gst's `ac4parse` reads them.
Frames are timed in the media timescale of TS 103 190-2 table E.1, since a 29.97 fps
frame is 1601.6 samples at 48 kHz. The channel count is the speakers of the first
presentation in table A.27, less the ones `ac4_substream_info_chan` flags as silent,
so 7.1.4 coding of a 5.1.4 mix is 10 channels. It is 0, unknown, for a stream of
objects and for `bitstream_version` 0 and 1 (`m3095_ac4parse`).

`amrparse` splits an AMR-NB or AMR-WB storage file (`#!AMR\n` or `#!AMR-WB\n`)
into frames sized by each frame's TOC byte, carried as the `samr` / `sawb`
`AudioFormat::Tagged` caps an MP4 track has. It sends an MP4 sample entry ahead
of the first frame, since `ffmpegaudiodec` opens a tagged stream on one. Input
that does not open on the magic, an MP4 track's samples, passes through.

`vorbisparse` takes whole Vorbis packets, which only a container has. It reads the
channels and rate from the identification header, and stamps each packet with the
running sample count of the lapped block sizes in the setup header. That replaces the
millisecond timestamps of Matroska. A packet's own timestamp restarts the count when
the two are more than 20 ms apart, so a gap in the stream stays a gap.

## Audio encoders and gaps

`lamemp3enc`, `opusenc`, `avenc_aac` and `mfaacenc` count their output times from the
first input sample. When an input timestamp is more than 40 ms from that count, they
finish the stream and start another at the timestamp, as gst's `GstAudioEncoder` does.
They and `adpcmenc` do so ahead of a `Gap` too. `flacenc` does not: only the last block of a
FLAC stream can be short, so it needs a second stream, and gst stops after the first.
The samples it holds come out after the `Gap`.
A `Segment` finishes the stream too, unless it only lowers the start of the current
one. `AudioInputSpan` is the shared check. `avenc_aac` refuses a new sample rate or
channel count until a `Segment` or a `Flush`.

## flacenc

`flacenc` writes a native FLAC stream (RFC 9639) from `PcmS16Le` or `PcmS24Le`,
one to eight channels. `flacframe.rs` codes one block: it tries the constant,
verbatim, fixed and linear predictor subframes and the four stereo assignments,
and keeps the smallest. `quality` sets the same values gst's `flacenc` does. The
libFLAC search switches (`exhaustive-model-search`, `qlp-coeff-prec-search`,
`escape-coding`, `loose-mid-side-stereo`, `rice-parameter-search-dist`) and
`seekpoints` are not properties here.

The first frame out is the `fLaC` header, which `matroskamux`, `oggmux`,
`eflvmux` and `mp4mux` take as codec config. The sample count, the
frame sizes and the MD5 of the samples are known only at the end, so STREAMINFO
opens with zeros and a `PipelinePacket::Overwrite` fills them in at EOS, which
`filesink` applies. The runner drops that packet at a decoder or a muxer, because
its offset counts bytes of the FLAC stream. New caps or a new `Segment` finish the stream and start
another one, with its own header.

A channel layout other than the FLAC default for its channel count goes into the
`WAVEFORMATEXTENSIBLE_CHANNEL_MASK` comment, as ffmpeg and libFLAC write it.

## lamemp3enc

`lamemp3enc` codes S16LE PCM with the system's libmp3lame, which `lame_ffi.rs`
loads at run time. `configure_pipeline` fails with `LibraryNotFound` on a host
without it, and `encodebin` skips the element there, as it does the NVIDIA ones.
LAME keeps the input's sample rate. Left alone it resamples low bitrates to a
lower rate, which gst allows when the caps downstream do not fix the rate. A
bitrate MP3 does not have at that rate is refused, where gst rounds it.

LAME's output can end inside a frame, so `Mp3Timeline` cuts it at the frame
headers and times each frame by the samples coded before it. A `Segment` ahead
of the first frame starts past the encoder delay and the decoder's own 529
samples, based at the running time of the first input sample, and
`end_discard_ns` on the last frame covers LAME's padding. A last frame that is
padding only is dropped. `matroskamux` stores both exactly, `mp4mux`
in an edit list that ends up to a millisecond late, and `xingmux` in a LAME tag
behind its seek table. No Xing frame comes from the encoder. MPEG-TS, FLV and AVI have no place for the delay.

## Uncompressed video in containers

`avidemux`, `matroskademux` and `qtdemux` emit an uncompressed video stream as
`Caps::RawVideo`, so `decodebin` plays it with no decoder in the chain. The
layout is named by the AVI `biCompression`, the `ColourSpace` of a Matroska
`V_UNCOMPRESSED` track or the fourcc of a `V_MS/VFW/FOURCC` one, and the
QuickTime sample entry: `I420` / `IYUV` is I420, `YUY2` / `YUYV` / `YUNV` /
`yuvs` is YUY2, `UYVY` / `2vuy` / `HDYC` / `UYNV` is UYVY, `v210` is v210. A
demuxer selects such a stream as `stream=raw-i420`, `raw-yuy2`, `raw-uyvy` or
`raw-v210`. The frame size comes from the `BITMAPINFOHEADER`, the track's
`PixelWidth` / `PixelHeight`, or the sample entry, never the `tkhd` display
size. A stored frame longer than its rows, v210's padded ones included, is cut
to them, which is how libavcodec reads it, and a shorter one is dropped.

The fragmented and progressive layouts of `mp4mux` write raw video, Bayer and
raw video a lossless compressor wrapped as ISO/IEC 23001-17 sample entries
(`uncv.rs`): `uncv` with `cmpd` and a version 0
`uncC`, plus `cpat` for Bayer, and for compressed caps a `resv` entry whose
`rinf` holds `frma` `uncv`, `schm` `gcmp` and a `cmpC` naming `zlib`, `defl` or
`brot`, with `gcmm` and `iso6` added to the `ftyp`. One table holds the layouts
GStreamer's `isomp4mux` writes for RGB, BGR, RGBA, ARGB, BGRA, BGRx, GRAY8,
I420, Y42B, Y444, NV12, YUY2, UYVY, RGBP, BGRP and r210, and both sides read it.
Subsampled formats need even sizes. Samples are the graph's frames as they are,
so `row_align_size` is 0 except for Bayer rows padded to four pixels and
pixel-interleaved rows, which state their byte stride: GStreamer's qtdemux reads
a zero there as rows of the components alone, missing BGRx's fourth byte.
`qtdemux` reads `row_align_size` as libheif does, each plane's rows padded to a
multiple of it, which matches GStreamer's files wherever only one plane is
padded, and repacks padded rows to tight frames. For 8-bit three-plane YUV and
RGB, it also reads planes in the order listed by `uncC` and writes them in the
graph's format order. Other RGB permutations are normalized to `RGBP`.
A compressed track passes its samples through as `Caps::LosslesslyCompressed`
for `decodebin` to plug the decompressor, so one that needs repacking is declined.
Tracks are selected as
`stream=raw-<format>` by GStreamer format name, or `zlib-raw-<format>`,
`deflate-raw-<format>` and `brotli-raw-<format>` when compressed.
`qtdemux` resolves Bayer `cpat` indices through `cmpd` and also accepts the
direct colour values GStreamer writes with a filter-only `cmpd`. It reads
16-bit Bayer samples stored without an explicit block and byte-aligned packed
pixels whose size is implied by their components.
For bit-packed input it expands 10-, 12-, and 14-bit Bayer, 10- and 12-bit
planar YUV, and 10-bit planar RGB to little-endian words. Each stored row
starts on a byte boundary. For padded, subsampled bit-packed YUV, the sample
size selects between the ISO half alignment for chroma and libheif's full
alignment. The RGB output takes `GBR_10LE` plane order.
For row-interleaved RGB and 4:4:4 YUV with a single tile and no tile padding,
`qtdemux` reads a row from each component in file order and puts it in the
corresponding output plane. The same path reads byte-aligned and bit-packed
rows and removes row padding.
For 8-bit mixed interleave in a single tile without tile padding, `qtdemux`
reads UV or VU pairs before or after the luma plane. It strips row padding
and emits NV12 for 4:2:0 and I422 for 4:2:2.
For 10- and 12-bit mixed interleave it reads bit-packed rows or rows of
16-bit words in either byte order. It emits planar 4:2:0 or 4:2:2 with
little-endian samples.
For 8-bit multi-Y 4:2:2 in a single tile without tile padding, a pixel
group holds two Y samples and a U/V pair. `qtdemux` preserves native YUY2
and UYVY layouts, and repacks other component orders and padded groups as YUY2.
`tools/uncv-fixtures.sh` writes GStreamer reference files and
`tools/uncv-gst-check.sh` reads `mp4mux` output back through GStreamer's qtdemux.

## File source caps

In a launch line, a caps filter on the only link out of `filesrc` supplies its
output caps. For a compressed dump, give the filter the compression and the
original media caps, for example
`filesrc location=frames.zlib ! application/x-zlib-compressed,original-caps=(caps)[video/x-raw,format=NV12,width=64,height=48,framerate=30/1] ! zlibdecompress ! ...`.
The source still emits file chunks and the decompressor rebuilds each stream
across chunk boundaries. An explicit `caps` or `bytestream-format` property on
`filesrc` takes precedence over the filter.

`filesrc` types a `.txt` or `.text` file as `Caps::Text { Utf8 }`.
For a file with another name, declare `bytestream-format=text` or follow
`filesrc` with `text/x-raw,format=utf8`. The type sniffer does not infer plain
text from its bytes.

## AIFF and AU

Uncompressed audio files sit next to WAVE. `ByteStreamEncoding::Aiff` is EA IFF
85, a `FORM`/`AIFF` or `AIFC` file with a `COMM` descriptor and an `SSND` sample
chunk, and `ByteStreamEncoding::Au` is the Sun / NeXT `.snd` header. Both carry
multi-byte PCM big-endian. `aiffparse` and `auparse` swap to the little-endian
`AudioFormat` the rest of the graph uses, and `aiffmux` and `avmux_au` swap
back. Both parsers are a `PcmParse` over their header reader. It times each buffer by the
samples ahead of it in the file, and a seek lands on the sample frame of its target. `aiffmux`,
`avmux_au` and `wavenc` refuse a new format, channel count or rate once they have samples,
since the file has one header, and `avimux` with one input does the same. `typefind` and `filesrc` type them by magic or extension: `aiff`, `aif`,
`aifc`, `au`, `snd`.

## MPEG-TS

`g2g-plugins::mpegts::TsDemuxer` is a pure `no_std + alloc` parser: it takes
188-byte packets, reads the PAT and then the PMT it names, and reassembles PES
per PID into access units with PTS. The parser reassembles every elementary
stream the PMT names. `TsDemuxN` wraps it, and each of its output ports emits
one `TsStream` selection, `H264` or `H265` video as `CompressedVideo` and `Aac`
audio as `Audio`, optionally pinned to one PID among the streams of that codec.

`TsDemux` (`tsdemux`) is `OnePortElement<TsDemuxN>`: a one-port `TsDemuxN` run
as an `AsyncElement`, its port 0 the single output, defaulting to H.264.
`OnePortElement` (`oneport.rs`) negotiates as a transform from the input caps
the demuxer accepts to its port's caps, and forwards the demuxer's properties,
latency and seek. A one-port `TsDemuxN` exposes `stream` and `pid` for its port,
and a second `tsdemux` selecting another stream demuxes the rest of the
multiplex.

Selection is by codec, not by a runtime-discovered "first video", because the
output pad's media type is fixed at negotiation before any packet is parsed.
H.264 and H.265 are distinct downstream decoders, not a refinement. Video
geometry is unknown until the bitstream parser reads the SPS, so the demuxer
advertises a fixatable placeholder `Range` refined downstream via `CapsChanged`,
the `RtspSrc` pattern in [caps.md](caps.md). Every video placeholder, coded or
raw (y4m, still images, raw container tracks), starts at 16x16, because an
encoder downstream first opens at the fixated size and x264, libvpx and rav1e
refuse 1x1. A real frame smaller than that still flows through the refinement. AAC advertises the
sentinel
channels and rate that `aacparse` refines from the ADTS header.

### Packet framing and damaged streams

`TsPacketSplitter` cuts the elements' byte input into packets. It reads
188-byte packets, 192-byte M2TS packets with a 4-byte arrival timestamp in
front, and 204-byte DVB-ASI packets with 16 parity bytes behind. It locks a
stride once the sync byte repeats at it for 4 packets, tries 188 first, and
searches again when a packet does not start with the sync byte. At end of
stream it hands over a last packet that is shorter than its stride.

The demuxer checks each PID's continuity counter on packets that carry payload.
A packet that repeats the counter and the payload once is a duplicate and is
skipped. Any other gap is a lost packet: the PID's partial table section is
dropped, and so is its partial PES unless the packet after the gap starts the
next PES. Two segments from different muxers joined at an HLS variant switch
leave such a gap with a whole PES on each side. Nothing more is collected on a
PID until the next unit start. A packet whose adaptation field sets
`discontinuity_indicator` starts a new counter run and drops nothing.

PAT, PMT, SDT and EIT sections reassemble across packets, capped at 1024 bytes
for the first three and 4096 for the EIT.

A PMT that lists one PID twice keeps the PID at its first position with the
last entry's stream type and descriptors, as ffmpeg does. One broadcast mux
lists each AC-3 PID as MPEG audio and then again as a private PES with an AC-3
descriptor. A PMT version change that passes its CRC adds the PIDs it lists to
the program's streams and keeps the ones it drops, so the stream list matches
ffprobe's after a mid-file PMT change. A `pid` pin waits for a later PMT version
and fails at EOS if its PID never appears, and fails the run as soon as the PMT
lists its PID with another codec.

A `Segment` on an open stream is a discontinuity, such as an
`#EXT-X-DISCONTINUITY` or a new DASH Period, and the media after it can come from
another muxer. The next PMT then replaces the stream list. A port whose PID is
gone moves to the stream of its codec at the same position in the new list, so a
second audio port carries the second audio track of that codec, and it sends its
caps and tags again. A `pid` pin that has carried its stream moves the same way.
A port with no such stream sends nothing until a later PMT lists one, and a
warning names its PID. The new `StreamCollection` is posted.

Packets on PIDs no table names yet are held until the active program's PMT
parses, then replayed in order, so a capture that starts between two PMT
repeats keeps its first access units. At most 8192 packets are held, 0.5 s of
a 24 Mbit/s multiplex, which is the longest PAT/PMT gap ETSI TR 101 290
allows. The oldest is dropped when the limit is reached, and null packets are
never held.

PTS and DTS are 33-bit counters that wrap about every 26.5 hours. The demuxer
places each one against the last timestamp on its PID: the same cycle, one wrap
ahead, or one wrap behind once the PID has wrapped, whichever lands within an
hour of it. A PID's first timestamp is placed against the latest one on any PID,
or against the PCR before any PID has one. A larger jump keeps the raw value. The elements see timestamps that
keep rising across the wrap. A flush or seek resets this with the rest of the
parser, and a `Segment` resets it because the source reads the media behind it
from its raw timestamps.

A `Flush` with no seek behind it is a source restart, such as an HLS origin that
came back with a new clock. The first unit after it is offset to land one frame
interval after the last unit before it, the same offset applies to every PID,
and every port sends the segment already in force again, so stream and running
time both continue as gst's tsdemux keeps them. The ports do not pass that
`Flush` on, so the decoders keep the frames they hold. A seek's own flush, or
an upstream `Segment` after the `Flush`, takes the new timestamps as they are,
and the ports send the `Flush` ahead of the `Segment`.
Any flush also re-arms each port's `CapsChanged`, its in-band config and the
MPEG-2 tune-in, so the restarted stream carries them again.

### tsparse

`tsparse` sends a transport stream on in buffers of whole packets, `alignment`
packets each, with the bytes between packets dropped. M2TS and DVB-ASI packets
keep their timestamp or parity. At `alignment=0` each input buffer gives one
output buffer. At EOS the last buffer is filled up with null packets.
`split-on-rai` starts a new buffer at each random access point. A `Segment` sends
the packets held so far ahead of it, in a buffer that can be shorter than
`alignment`, and the PCR PID and the program's tables are read again.

`TsPacketSplitter` hands each packet to a `TsPacketReader`, which `TsDemuxer` and
`tsparse` implement. The PCR arithmetic is in `pcrtimeline.rs`, shared with
`mpegtslivesrc`.

`set-timestamps` holds the packets until the next PCR on `pcr-pid`, then spreads
the time between the two PCRs evenly over the bytes between them. A buffer gets
the time of its last packet, as in gst. With `smoothing-latency` a PCR closer than
that to the last one used is skipped, so the spread covers a longer stretch. The
first PCR gets the input's timestamp, and on a live path the running time at which
it arrives. A PCR that goes back, is flagged as a discontinuity or lands more than
15 s ahead continues from where the byte rate of the last interval puts it. So do
the packets behind the last PCR, which gst's `tsparse` all gives that PCR's time.
At most 16 MiB is held, so a stream without a PCR still passes.

`tsparse name=p` has one output per linked pad: `p.src` for the whole stream and
`p.program_%u` for one program. A program pad sends the packets of the program's
PMT, PCR and elementary PIDs, and its PAT lists that program alone, where gst's
passes the PAT on unchanged. It sends no SDT or EIT, since those describe every
program. `set-timestamps` times each program pad from its program's PCR PID.

The times run at the sender's clock rate with no correction towards the local
clock, gst's `skew-corrections`. A live pipeline that runs for hours puts
`mpegtslivesrc` in front, which makes the sender's clock the pipeline's.

### Timestamping unstamped access units

A conforming mux need only carry a PES timestamp every 700 ms, so most access
units arrive unstamped and forwarding them that way lands them all at 0. The
demuxer times each one itself:

- a stream whose SPS proves coded order is display order advances one frame
  period per unit
- an MPEG-2 stream takes its display slot from the picture header's
  `temporal_reference`
- one that may reorder takes it from the picture order count, anchored on the
  real stamps

A single stamp carries a reordering stream when the SPS declares the frame
period, since the count step per frame follows from the codec, H.265 counting
pictures and H.264 counting fields, and the second real stamp then measures the
slope exactly. An H.264 encoder may step the count once per frame instead,
which the first odd count of a frame-coded stream proves, so that provisional
step switches to one. A field-coded stream is left alone, its bottom fields
counting odd legitimately.

### TsMuxer

`g2g-plugins::mpegts::TsMuxer` is the inverse path, wrapping access units back
into PES and 188-byte packets with a real PSI CRC. It is multi-stream:
`with_streams` builds one program carrying N elementary streams, each on its own
PID and named in one PMT. It is also multi-program: `with_programs` takes a
`(program_number, stream_type)` per stream, so the PAT names each program, each
program gets its own PMT naming only its own streams, and each gets its own PCR
on its first stream's PID.

The fan-in element exposes that layout as `prog-map`, one program number per
input pad in pad order, `prog-map=1,1,2`. GStreamer's `mpegtsmux` takes a
pad-name structure there and g2g takes a comma list because its properties are
scalar. The `tsmuxn::TsMux` element is a `MultiInputElement` that muxes one
stream or several, interleaving access units across inputs by decode time (the
DTS when a frame carries one, else the PTS) via the `take_earliest_by` merge, so
the multiplex is in decode order and no PES trails a PCR taken from another
stream. The `mpegtsmux` name is registered only as a fan-in muxer, so the text
parser builds `tsmuxn::TsMux` for `! mpegtsmux !` and for
`v.! m.  a.! m.  mpegtsmux name=m` alike. An output frame carries the sync flag
of the access unit it packetizes, from the video pads only when there is one, so
an audio-only multiplex keeps every sync sample for a segmenter to cut on.

Each input's caps pick its stream type, matching what ffmpeg and gst write:
H.264, H.265, MPEG-2 video (0x02), MPEG-4 Part 2 (0x10), AAC, MP2 and MP3 both
as MPEG-1 audio (0x03), and AC-3 and E-AC-3 as ATSC 0x81 and 0x87 on `private_stream_1` with an
`AC-3` or `EAC3` registration descriptor. The parser lists a DVB E-AC-3 stream, a
private PES, under 0x87. AC-4 (`AudioFormat::Ac4`, `audio/x-ac4`) is a private PES with
the DVB `AC-4_descriptor`, which gst reads and Dolby's own streams have, and an
`AC-4` registration, which ffmpeg and GPAC read. The demuxer takes either and sends
each PES as it is, sync frames included (`m2951_ac4_ts`). DTS (`AudioFormat::Dts`,
`audio/x-dts`) is written as 0x8A on `private_stream_1`, the type gst writes and ffmpeg
reads. The parser lists each DTS form it reads under 0x8A: 0x82, 0x85 and 0x86 in a
program registered as `HDMV` (Blu-ray), a private PES with the DVB `DTS_descriptor` or a
`DTS1`, `DTS2` or `DTS3` registration, and 0x82 in a program with no registration, which
is what ffmpeg writes. 0x82 under any other registration (`GA94`, `SCTE`, `CUEI`) is an
SCTE 27 subtitle stream and is not listed. A Blu-ray
DTS-HD extension comes in PES packets of its own behind the core's, and `dcaparse` joins
the two (`m3063_dts_ts`). AV1, Opus, KLV, DVB subtitles and ST 2038 ride
the private PES their own sections below describe. The demuxer declares 0x03
and 0x04 as MP2, and `mpegaudioparse` refines that to MP3 from the layer bits.

Tables repeat. The PAT and every PMT go out together every `pat-interval`
(`pmt-interval` is the same cadence), and the SDT every `si-interval`, both in
90 kHz ticks with GStreamer's default of 9000 (100 ms). 0 writes a table once.
`tsmux` also writes them ahead of every video keyframe, as ffmpeg does, so an
`hlssink` segment and each I-frame byte range open with the PAT and PMT.

The PCR cadence (`pcr-interval`, default 3600 ticks) is per program. On an
access unit of any stream of a program whose PCR is due, the PCR rides the PES's
first packet when the unit is on the PCR_PID, and otherwise goes out first in a
PCR-only packet on the PCR_PID: adaptation field only, continuity counter
repeated. So the first packet of a program after its tables is a PCR. A keyframe
sets the random_access_indicator in its PES's first packet, and on the PCR_PID
also carries a PCR, as ffmpeg does, so a receiver tuning in at a keyframe gets a
clock. Teletext gets no indicator, since EN 300 472 forbids an adaptation field
beside its payload.

Every written PTS and DTS is the input value plus a decoder delay,
`TsMuxer::decoder_delay_90khz`. In variable-bitrate mode (`bitrate=0`, the
default) the delay is 100 ms and a PCR is the access unit's input clock (DTS,
else PTS), so data reaches the decoder 100 ms before its decode time. A demuxer
sees the shifted timestamps.

With `bitrate` set the multiplex is constant-bitrate. One byte clock runs for
the whole multiplex: a packet's time is the start plus the bytes before it times
8 over the bitrate, in 27 MHz, and a PCR carries the byte clock at its own byte,
extension included. The delay becomes 700 ms, ffmpeg's default mux delay, and
the byte clock starts at the first input decode time. Before each access unit
the muxer pads until the byte clock reaches the unit's input decode time, with
a PCR-only packet when a PCR is due and a null packet otherwise, and tables and
PCRs come due by the byte clock. Input that outruns the bitrate logs one warning
per stream and keeps muxing. Nothing pads at EOS.

The identity knobs are fixed once the muxer is built, like `prog-map`:
`transport-stream-id` (PAT and SDT), `original-network-id` (SDT), `start-pid`
and `pmt-start-pid` (the first elementary stream and PMT PID, the rest
following in order, 0x0010 to 0x1FFE) and `tables-version` (the PSI
version_number, 0 to 31). Building fails when the stream and PMT PIDs collide
with each other or the SDT PID. `bitrate` is fixed at build too.

### Tags over TS

Tags ride TS through its standard carriers. The muxers' `with_tags` and
`with_track_tags` write the SDT `service_descriptor`, taking the service name
from `Tag::Title` and the provider from the ffprobe-spelled `service_provider`
key, plus a per-stream ISO-639 language descriptor in the PMT. The demuxers
CRC-check and parse both, post `BusMessage::Tag` and `StreamTag` on the
`mpegts-pid-{pid}` ids, and send each port its service's name and its language as
`PipelinePacket::Tags`. `mpegtsmux` names a program that has no `with_tags` or
`with_program_tags` service from the `Global` tags of the program's inputs. Both directions are validated against ffmpeg. Nothing
else rides TS: it has no free-form tag element.

Service text is per program. `with_program_tags(program, tags)` on the fan-in
muxer gives a `prog-map` program its own SDT entry, `with_tags` names whichever
programs do not, and a program's `Tag::Language` is the default for its streams.
The resolution order is global, then program, then track. The SDT describes the
whole multiplex, so a demuxer posts one `BusMessage::Tag` per service it names,
each carrying that service's `program_number`, whichever program the element
routes.

### ATSC

`atscmux` is `TsMux::atsc`: `mpegtsmux` limited to the MPEG-2, H.264, AC-3
and E-AC-3 streams of ATSC. The A/65 tables go out on PID 0x1FFB on the `si-interval`
cadence, and no SDT is written. `atscpsip.rs` builds them. The TVCT has one
virtual channel per program, numbered `major-channel` and `minor-channel` plus
the program's index. The channel name is the program's service name from its
tags, else `short-name`, cut at seven UTF-16 units. A service location descriptor
lists the program's PIDs. The MGT lists the TVCT and its size. The STT is the
wall clock at the first access unit plus the stream time since then, as GPS
seconds with the leap second offset that `dashsink`'s ATSC 3.0 table also uses.
Its daylight saving fields come from `time-zone`, a POSIX TZ string with its rule
(`EST5EDT,M3.2.0,M11.1.0`), so no time zone database is needed. `atsctime.rs`
works out the status, the offset and the next change for this table and for
`dashsink atsc-time-zone`. A change is announced 28 days ahead: ANSI/SCTE 65
annex E says less than one month, and the shortest month keeps the day unique.
An AC-3 stream's PMT entry has the A/52 audio stream descriptor, read from the
stream's first frame, behind the `AC-3` registration. An E-AC-3 stream has the
ATSC E-AC-3 descriptor (tag 0xCC) behind the `EAC3` one, always as a complete
main service. An E-AC-3 stream with a second independent substream is refused,
because the descriptor has to name that substream's service.

gst's `atscmux` writes an MGT with no entries, an STT with time 0 and no channel
table.

### AV1 over TS

AV1 rides TS on the same private PES, stream_type 0x06, that the KLV carriage
uses, told apart by its `registration_descriptor`. AV1 has no `stream_type` of
its own, so a 0x06 stream is AV1 only when its PMT entry names one. The mux
writes the 'AV1G' format_identifier and the demux accepts that and the AOM
spec's 'AV01', because only 'AV1G' has a reader: GStreamer's `mpegtsmux` and
`tsdemux` predate the spec and call the mapping custom,
`enable-custom-mappings=true`, while ffmpeg's muxer writes AV1 with no
descriptor at all, a bare 0x06 its own demuxer reports as `bin_data`.

Each PES payload is one temporal unit in the low-overhead OBU format, which
`av1parse` and the AV1 decoders read unchanged, and `TsStream::Av1`,
`tsdemux stream=av1`, selects it. The seek resume point reads the AV1 frame
header rather than Annex-B start codes. Both directions are validated against
GStreamer: a `svtav1enc ! mpegtsmux` stream demuxes to units ffmpeg's `obu`
demuxer decodes at full size, and `tsdemux ! av1parse ! dav1ddec` decodes the
g2g mux's output.

### JPEG XS over TS

JPEG XS has stream_type 0x32 (H.222.0 Annex S). Its PMT entry carries a
`JXS_video_descriptor`, an `extension_descriptor` (tag 0x3F) with extension tag
0x14. That descriptor gives the size, the rate in `frat`, the depth and sampling
in `schar`, profile and level, and the colour codes, and the demux builds the
caps from it alone. Each PES opens with a 30-byte `jxes` box holding the same
fields plus a timecode, and the demux strips it. `jpegxs.rs` holds the
descriptor, the box and a reader for the codestream header (the PIH and CDT
markers). The mux fills the descriptor from the first codestream, as gst's
`mpegtsmux` fills it from caps, and only 4:2:2 and 4:4:4 have an `schar` code,
so other samplings are refused. `frat` takes whole rates and their 1000/1001
forms. An unknown rate goes out as 0/1, as in gst. An interlaced
stream (`BitstreamAlignment::FieldPair`) is written top field first, since
compressed caps carry no field order, and its `vertical_size` is the field height
gst's `tsdemux` doubles. Both directions are validated against gst 1.28 with an
SVT-JPEG-XS fixture: gst's `tsdemux` reads the g2g mux byte for byte under the
caps it expects, and the g2g demux reads gst's `mpegtsmux` output. Interlaced
carriage has no fixture yet.

### SMPTE ST 2038 over TS

ST 2038 ancillary data (captions, timecode, AFD, SCTE-104) rides a private PES
as well, `private_stream_1` (0xBD) with the PES `data_alignment_indicator` set,
told apart by a 'VANC' `registration_descriptor`, the carriage GStreamer's
`mpegtsmux` and `tsdemux` use. `Caps::St2038` (`meta/x-st-2038`) is the stream
type, `tsdemux stream=st2038` selects it, and `mpegtsmux` writes an input of
those caps. Each PES payload is forwarded unchanged, one or more ST 2038 ANC
packets.

`st2038::parse_st2038` and `write_st2038` read and write that payload as
`st291::AncPacket`s, stopping at `0xFF` stuffing. DID, SDID and Data_Count must
carry ST 291 parity and the checksum word must match, but user data words are
kept as 10-bit values without a parity check, since some packet types (ST 299
audio) carry data in b8. gst-plugins-rs's parser strips the parity bits instead
and never checks the checksum. A packet `cctost2038anc` wrote parses and is
written back byte for byte.

`cctost2038anc` wraps each CEA-708 CDP or CEA-608 S334-1A buffer in one ST 2038
packet (DID 0x61, SDID 0x01 or 0x02) at its `line-number`, `horizontal-offset`
and `c-not-y-channel`, line 9 by default as in gst. `st2038anctocc` takes the
caption packets back out as one buffer each and skips other DIDs. With one
output link it is a transform whose output is whichever caption caps
negotiation picks, CDP first. Linked from gst's named `src_cea708` and
`src_cea608` pads, one or both, it is a demux that sends each pad its own
caption type. Run through
both elements, gst's `cctost2038anc` packet comes out byte for byte.

`Caps::St2038` carries gst's `alignment` (`packet`, `line` or `frame`, how many
packets one frame holds) and an optional `framerate`. `tsdemux` writes `line`, as
gst's does, and a caps string without `alignment` stands for all three.

`st2038ancdemux` sends every packet as its own frame, `alignment=packet` at the
input's framerate. With one unnamed link it is a transform. Named pads build the
demux: `src` carries every packet, and gst's per-stream pad names
`anc_<did>_<sdid>_at_<line>_<offset>` (DID and SDID in two hex digits) carry one
stream each. gst creates those pads as streams appear, so g2g takes the stream
from the pad name written on the launch line, and a stream no pad names is
dropped. A stream that falls 500 ms behind the input gets a `Gap` for the time
since its last packet, as in gst.

`st2038ancmux` merges its inputs per frame and writes the alignment and framerate
downstream asks for, `packet` by default. With a framerate a frame is one frame
period of PTS, without one it is the packets that share a PTS. A frame goes out
once every input has data past it, a `Gap` covering it or an end of stream. On a
live pipeline it also goes out when its end plus `latency` passes on the
monotonic clock, timed from the first packet's arrival, and an empty frame
becomes a `Gap`. The inputs are compared by running time, so in a loop each pass is
merged with itself. The output has the first input's segments, and each goes out once
every input has passed the one before. A `Flush` waits for that of the other inputs
(`JointFlush`), as one seek flushes them all, and restarts the output. Two packets
covering the same part of a line keep the one from
the later input, the later payload within an input. Demuxing a TS stream into
two named pads and muxing them back at `alignment=frame` rebuilds every payload
byte for byte. Both directions are checked against GStreamer 1.28 in
`m2129_st2038_ts`: its `tsdemux` reads the g2g mux's stream byte for byte, and
g2g's `tsdemux` reads what its `mpegtsmux` writes.

`st291::AncillaryMeta` holds the ANC packets one video frame carries, the
`GstAncillaryMeta` analog, behind the `metadata` feature. `st2038combiner` takes
video on `sink` (or `video`) and ST 2038 on `st2038`, and the output follows the
video caps. A video frame covers its PTS up to its duration, the frame rate's
period, the next frame's PTS, or 50 ms for a last frame with none of those, as
in gst. It goes out with the packets timed before its end, sorted by line and
offset, once the ST 2038 input has data past that end, a `Gap` covering it, an
end of stream or, at `alignment=frame`, a payload inside it. Live, it also goes
out when its end plus `latency` passes, timed as in `st2038ancmux`. Packets
timed before the frame are attached unless `drop-late-st2038` is set. Loops and seeks
work as in `st2038ancmux`.
`st2038extractor` passes the video on through `src` and writes each frame's
packets as one `alignment=frame` payload on `st2038`, sorted by line, or a `Gap`
the length of the frame when it has none. gst adds the `st2038` pad on the first
packet, unless `always-add-st2038-pad` is set, so g2g has no such property: the
named pad exists whenever it is linked. `remove-ancillary-meta` strips the meta
from the video. The `st2038` input pad name parses as a text pad, which is how
the combiner tells it from `sink` whatever the link order.

### Timed ID3 over TS

Apple's HLS timed metadata is ID3v2 tags on metadata-in-PES, stream_type 0x15,
the stream type synchronous KLV also uses. The PMT entry tells them apart: a
`metadata_descriptor` (tag 0x26) or a `registration_descriptor` naming 'ID3 '
marks ID3, and anything else on 0x15 stays KLV. `Caps::Id3` (`meta/x-id3`) is the
stream type and `tsdemux stream=id3` selects it. `mpegtsmux` writes an input of
those caps as gst's `mpegtsmux` does: `private_stream_1` (0xBD), the PES
`data_alignment_indicator` set, each tag bare with no metadata AU cell, the
metadata descriptor and the 'ID3 ' registration in the ES info, and a
`metadata_pointer_descriptor` (tag 0x25) per ID3 stream in the program info.
Both directions are validated against gst 1.28 byte for byte, and ffprobe
reads either file's stream as `timed_id3`.

### DVB EIT

The DVB EIT on PID 0x12 adds what a service is showing. The demuxers parse the
present/following table, `table_id` 0x4E sections 0 and 1, and post each
service's `short_event_descriptor` name and text as a `BusMessage::Tag` scoped
to its `program_number`, under the `event_name` / `event_text` and
`next_event_name` / `next_event_text` keys. `Tag::Title` on that program is
already the SDT service name.

This table changes during the stream, unlike the PAT, PMT and SDT, so a section
is read when its `version_number` differs from the one last accepted for the
same `(service_id, table_id, section_number)`, and a table repeating itself
costs nothing. A section also routinely outgrows one packet, so sections
reassemble across packets behind a `table_id` filter that keeps the
other-transport-stream tables sharing the PID out of the buffer. Event text
goes through the same annex A decoder as the SDT names, which also decodes the
UTF-8 character table.

Each event's timing rides the same tags. The 5-byte `start_time`, a Modified
Julian Date and BCD hh:mm:ss per EN 300 468 Annex C, posts as `event_start` and
`next_event_start` in seconds since the Unix epoch, UTC, and the BCD `duration`
as `event_duration` and `next_event_duration` in seconds. Each is omitted when
the stream declared the field undefined or encoded it invalidly, rather than
posting a zero.

The schedule tables, `table_id` 0x50..=0x5F, parse into a separate bounded queue
the demuxers drain through `TsDemuxer::take_eit_schedule`. A schedule section
names days of events rather than the two present/following holds, so each event
posts as its own `BusMessage::Tag` under the `schedule_event_id` /
`schedule_event_name` / `schedule_event_text` / `schedule_event_start` /
`schedule_event_duration` keys, which lets a consumer building an EPG tell whose
start time is whose.

## KLV and STANAG 4609

`Caps::Klv` is the metadata elementary-stream caps, GStreamer's `meta/x-klv`,
each frame one SMPTE ST 336 key-length-value packet. STANAG 4609 is the
airborne-ISR profile of MPEG-TS that carries it.

### KLV carriage over TS

On the mux side a `Caps::Klv` input becomes a private PES, stream_type 0x06 on
PES `private_stream_1`, whose PMT entry carries the `KLVA` registration
descriptor, the MISB ST 1402 asynchronous carriage ffmpeg keys on. The demux
side accepts both that and metadata-in-PES, stream_type 0x15, the synchronous
carriage, unless its descriptors name ID3 (see "Timed ID3 over TS"), via
`TsStream::Klv`, `tsdemux stream=klv`, filtering generic 0x06 PIDs by the
registration the way Opus and DVB AC-3 selection does.

`klv-sync` on the mux elements selects the strict synchronous form instead:
stream_type 0x15 on PES `stream_id` 0xFC, each local set wrapped in one ISO
13818-1 metadata AU cell whose 5-byte header ffmpeg's demuxer skips per ST 1402,
and a `metadata_descriptor`, tag 0x26 'KLVA', in the PMT entry. Measurement
showed ffmpeg requires that descriptor to identify a 0x15 stream at all. The AU
cell layout is cross-checked against mediacommon's table 2-97 implementation.
The demux unwraps AU cells behind a validation gate, where cells must tile the
payload exactly and each must open with the ST 336 prefix, and forwards anything
else raw, so both the strict and the bare-payload sync forms decode.

Interop is validated against ffmpeg both ways: ffprobe identifies the g2g mux's
stream as `klv` and extracts its bytes bit-exact, and a TS re-authored by
ffmpeg's muxer demuxes back bit-exact.

### SCTE-35 over TS

SCTE-35 cues travel as `PipelinePacket::SpliceInfo`, one section per packet,
beside the video rather than as a stream of their own, the way gst's
`tsdemux send-scte35-events` and `mpegtsmux` pass them as events. A cue stream
is sparse, minutes between sections, and a pad of its own would hold back the
muxer's merge until the next one. The packet passes through parsers, decoders
and encoders unchanged, so a transcode keeps its cues.

A video encoder that answers keyframe requests also starts a keyframe at the first
frame at or after each splice time, and at the end of an auto-return break
(`scte35::SpliceKeyframes`). It sets the same flag as a request from downstream, so
`dashsink splice-periods=true` after a transcode starts the Period on the splice frame.
A cancelled splice, and a cue repeated after its splice, start none
(`m2906_splice_keyframes`). `SpliceKeyframes` also asks for one at the first frame
after a `Flush` and after a `Segment` that does more than lower the start.

`tsdemux` reassembles sections on any PMT stream of type 0x86, keeps those
whose CRC checks out, and sends each on its video port just before the next
access unit. A section's splice time plus its `pts_adjustment` lands on the
stream's own PTS clock, which is the pipeline's, so the demuxer only moves
`pts_adjustment` by the offset a restarted source's timeline adds. `uriplaylistbin` and a
restarted `fallbacksrc` source move a cue as far as the frames around it, its packet
time and its `pts_adjustment` both (`scte35::shift_splice_info`,
`m3145_moved_splice_cues`).

`mpegtsmux scte-35-pid=N` writes the sections on PID N in the first program,
declares stream type 0x86 and the `CUEI` registration descriptor in its PMT,
and adds the decoder delay every written PTS gets to `pts_adjustment`. With
`scte-35-pid=0`, the default, no PID carries them. `scte-35-null-interval` sends a
`splice_null` heartbeat, five minutes apart by default as in gst. TSDuck and
ffprobe read the output: a remux and a transcode keep the splice point at the
same distance from the first video PTS (`m2038_scte35`).

### UAS Datalink local sets

`g2g-plugins::klv` is a pure `no_std` MISB ST 0601 UAS Datalink Local Set codec.
`UasDatalink` decodes and encodes the core telemetry tags, precision timestamp,
platform attitude, sensor position, FOV and relative angles, and frame center,
with the standard's fixed-point scalings. BER lengths and BER-OID tags are
bounds-checked and the 16-bit sum checksum, tag 1, is required on parse, so a
corrupted set is rejected whole.

The tag table covers the practical ST 0601 core: telemetry angles and positions,
the identity strings for mission id, platform designation, image source sensor
and coordinate system, slant range and target width, the four offset corner
points, target location and its CE90 / LE90 error estimates (tags 45, 46), the sensor and frame-center heights above the
ellipsoid (tags 75, 78 and the IMAPB tag 104), and the nested MISB ST 0102 security local set, tag 48,
as a typed `SecurityLocalSet` holding the classification enum preserved even for
unknown codes, the country coding methods and the classifying and object
countries. Every scale factor is cross-checked against the independent klvdata
implementation and the whole parser is validated against the published MISMMS
reference packet. That packet's declared checksum is provably wrong, 0xAA43
declared against 0x3E1E actual, and klvdata's own sum agrees, which is why
`parse`, strict and the `klvdecode` default, is paired with `parse_lenient` and
a `verify-checksum` property: real encoders get checksums wrong, and the caller
chooses whether that drops the set.

The `klvdecode` element turns each set into a timed `Text{Utf8}` `key=value`
line, so `tsdemux stream=klv ! klvdecode ! textoverlay` overlays live telemetry.
The encode direction is the `UasDatalink::encode` API through an app source.

### KLV over RTP

KLV also rides RTP directly, RFC 6597, as `rtpklv`: a sans-IO
`RtpKlvPacketizer` and `RtpKlvDepayloader` pair mirroring the H.264 `rtppay` and
`rtpdepay` shape, with 90 kHz timestamps, MTU fragmentation, the marker bit
closing each KLVunit, and whole-unit discard on any lost fragment. A fragment
carries no unit header, so resync waits for the next marker.

### VMTI

`vmti` is the MISB ST 0903 moving-target set, ST 0601 tag 74, nested with no UL
or checksum and carrying both when standalone. It decodes the VTarget series
with ST 1201 IMAPB scaling along with each target's nested VMask as a pixel
polygon or run-length mask, VObject ontology class, VTracker track id, life
cycle, velocity and acceleration packs, and VChip image chip. A set whose
version tag is below 4 is read with the ST 0903.3 plain integer forms instead of
IMAPB, chosen once per set as `VmtiFloatEncoding`. The encoder always writes
version 5.
`vmti_from_analytics` turns a frame's `AnalyticsMeta` detections into VTargets,
a tracked detection carrying its `object_id` as the target id, so an
in-pipeline detector emits standards-compliant VMTI.

### MIIS, misptime and cotsink

The ST 1204 MIIS core identifier, tag 94, round-trips exactly, refusing rather
than half-reading an identifier it cannot reproduce, and renders the standard
text form of grouped hex UUIDs with the Appendix B permutation check value.

`misptime` puts MISB ST 0604 microsecond timestamps in an H.264 or H.265 SEI so
video frames and KLV correlate after a remux. Extraction emits text cues rather
than restamping PTS, since an absolute epoch time on a frame would read as
decades of lateness to every sink.

`cotsink` maps decoded telemetry to Cursor-on-Target XML for TAK and ATAK, one
event per local set with the platform as the point and the frame center as a
`<sensor>` cone. With `spi=true` it also emits the ST 0805.1 Sensor Point of
Interest event, `b-m-p-s-p-i` at the target location or frame center, linked to
the platform track by `<link relation="p-p">`, following jmisb's `KlvToCot`
conventions. CoT `hae` is the ellipsoid height (tag 104, then 75). When the set
carries neither, the MSL altitude (tag 15) plus the EGM96 geoid height is used,
and the frame center takes tag 78 before tag 25 the same way. The target location
(tag 42) has no ellipsoid tag, so it always takes the geoid correction. The SPI
`ce` / `le` at a target location are tags 45 / 46 scaled from 90% bounds to one
standard deviation (divided by 2.146 and 1.645, as jmisb does). The cone carries
no `elevation` or `roll`, since tags 19 and 20 are measured from the platform and
CoT expects them from level. Its `model` is tag 11. `<track>` carries the course
(tag 112, else the heading, tag 5) and the ground speed (tag 56), and the
callsign prefers the call sign (tag 59) over the designation and mission id.
Event times are tag 2 plus the leap seconds of tag 136 when the set carries it,
since ST 0601 defines tag 2 on the MISP time scale rather than UTC. Without tag
136 the time is passed through unchanged. Both events use the `uid`
property as the platform uid, where jmisb derives it from tags 10 and 3.

The geoid heights are `g2g-plugins/src/egm96_1deg.bin`, NGA's EGM96 grid sampled
every whole degree (130 KB) and interpolated bilinearly. That is within 0.86 m of
the full 15 minute grid at 95% of points and 1.85 m at 99%, with a 13.7 m worst
case over steep trenches. To rebuild it, take `egm96.dat` from jmisb's
`elevation/geoid` resources and run
`python3 tools/gen-egm96-grid.py egm96.dat g2g-plugins/src/egm96_1deg.bin`.

### st2022fec

`st2022fec` is SMPTE 2022-1, Pro-MPEG COP3, FEC for TS over RTP. It is the wire
format only: the 2D row and column XOR algebra and the receiver bookkeeping are
implemented once in `ulpfec` and serve `flexfec` and this alike. It derives each
repair's protected set from that repair's own SNBase, offset and NA rather than
learning global L and D, so a mid-stream geometry change still decodes, and it
refuses a repair whose type field is not XOR instead of applying the wrong
algorithm to it.

### Reference implementations

Every wire format here was verified against a primary implementation rather than
prose: jmisb for ST 0903, ST 1204 and ST 0805, GStreamer's `video-sei` parser
plus a real capture vector for ST 0604, FFmpeg's `prompeg` and GStreamer's
`rtpst2022-1-fecenc`, which agree field for field, for ST 2022-1, and MITRE's
CoT schema with pytak's constants for CoT. Where a field could not be confirmed,
the codec preserves the raw bytes or declines to emit rather than guessing: the
VTarget location pack's accuracy tail is kept verbatim, and the unconfirmed CoT
detail elements are not written.

## Matroska and WebM

The same parser plus element split keyed on `Caps::ByteStream{Matroska}`.
`g2g-plugins::matroska::MatroskaDemuxer` is a pure EBML parser: variable-length
element IDs and sizes, descend into the Segment, read Tracks for the elementary
streams and `Info` TimestampScale, then parse each Cluster's SimpleBlock and
Block frames with scaled timestamps. A Block has no keyframe flag, so a BlockGroup's
frames are keyframes when the group holds no ReferenceBlock, which the seek keyframe
search reads. `MkvDemux` wraps it with a per-codec
`MkvStream` selection, H.264 / H.265 / VP8 / VP9 / AV1 / MJPEG video and AAC /
Opus / AC-3 / E-AC-3 / FLAC / Vorbis / PCM audio, defaulting to VP9. An `A_PCM/*` track
takes the PCM format its byte order and `BitDepth` name, the `WAVEFORMATEX`
table WAV and AVI use, and big-endian samples are swapped at demux. With
`ffmpeg-long-tail`, native DTS and True Audio tracks use tagged audio caps and
carry one coded packet per block frame. True Audio takes its TTA1 header from
`CodecPrivate` when present. For files without it, the demuxer builds the header
from the track's audio parameters and the Segment duration.

A track's `ContentEncodings` chain is undone at demux, highest
`ContentEncodingOrder` first, on the blocks and on the `CodecPrivate` as each
step's scope names: zlib (`zlib-rs`), header stripping, and with
`matroska-compression` bzip2 (`libbz2-rs-sys`) and LZO1X (`lzo`). A block that does not decode or
decodes past 16 MiB is dropped, and so is a `CodecPrivate` past 1 MiB. An
encryption with no supplied key, an unknown algorithm, a scope naming the next encoding, a repeated
order or a chain over eight steps flags the track `unsupported_encoding`. The
parser still returns its blocks as stored, but selecting a flagged track in
`MkvDemux` or `MkvDemuxN` fails the stream before any of its frames go out, and
`forwardable_streams` and `subtitle_streams` leave it out, so playbin never plugs
it. With `matroska-decrypt`, `with_content_keys` on
`MatroskaDemuxer`, `MkvDemux` and `MkvDemuxN` maps each 16-byte
`ContentEncKeyID` to its AES-128 key, resolved when `Tracks` parses. A WebM
Encryption step (ContentEncAlgo 5, AES-CTR, block scope only) is undone in its
chain position: the signal byte, the 8-byte IV and, on a partitioned frame, the
partition table are removed, and the encrypted sections, alternating with clear
ones from a clear first section, are deciphered with one counter run across them.
A frame with the extension bit, a partition bit without the encryption bit, a
short IV or table, or descending or out-of-frame offsets is dropped and logged
once per track. A frame with the encryption bit clear passes through. `aes_ctr`
is the AES-CTR shared with Common Encryption. MJPEG is `V_MJPEG` or a
`V_MS/VFW/FOURCC` track whose BITMAPINFOHEADER names `MJPG`. A Vorbis or
`V_THEORA` track's `CodecPrivate` Xiph-laces the three headers, which go in
band as three packets ahead of the first block. A Vorbis track's blocks go
untimed, because millisecond block timestamps cannot carry the sample-exact packet lengths `vorbisdec` trims to.
WebM, the VP8/VP9/AV1 plus Opus subset, is the browser-delivery motivator.
Block lacing, Xiph / EBML / fixed, is split, so multi-frame audio blocks demux.
A Cluster child that names a track `Tracks` did not declare, or whose size is
unknown or overflows, marks damaged data: the parser drops bytes up to the next
Cluster ID and carries on there, as ffmpeg does.

Matroska's Tracks element carries concrete geometry and audio parameters, so the
demuxer refines the output caps itself via `CapsChanged` once Tracks is parsed,
without a downstream bitstream parser. The frame rate is `1 s / DefaultDuration`,
and `Rate::Any` when the track has no `DefaultDuration` or the rate falls outside
the 1 to 240 fps placeholder the demuxer negotiated. An H.264 or H.265 track's blocks are
converted from the container-native AVCC / HVCC length-prefixed framing,
declared by the `avcC` / `hvcC` `CodecPrivate` whose `lengthSizeMinusOne` sets
the prefix width, to the Annex-B framing the pipeline assumes, with the config
record's parameter sets prepended on keyframes, ffmpeg's `h264_mp4toannexb`
discipline. The whole-block length walk is validated exactly, so a nonstandard
Annex-B block passes through unchanged instead of being mis-framed.

Matroska blocks carry presentation times only, so for an H.264, H.265, H.266 or MPEG-4 Part 2
track with a `DefaultDuration` the parser derives each frame's decode time. It holds frames
to the track's reorder depth, the SPS's declared `max_num_reorder_frames` or
`sps_max_num_reorder_pics`, else the H.264 level's DPB bound, and one frame for MPEG-4 unless
the VOL header rules out B-VOPs. Every track's timestamps move later by that depth times
`DefaultDuration`, so the first decode time is not below zero. A frame decodes when the one that
many places ahead in presentation order is shown, as ffmpeg has it, which holds at a variable
frame rate too (`m3314_mkv_decode_times`).
Stream time and seek targets count from the stream start, so neither moves, and
the Cues lookup subtracts the shift. The reported duration counts from the stream start
too: the Segment `Duration` plus the shift, less the first frame's time, so a
file whose first frame is not at zero reports the span its seeks cover. `finish` releases the held frames at the
end of the stream. A remux into `mp4mux`, `flvmux` or `mpegtsmux` then writes
real decode times, where gst's `matroskademux` leaves them unset.

### Subtitle tracks

A `S_TEXT/UTF8` subtitle track maps to `MkvCodec::Subtitle(Utf8)` and fans out
of `MkvDemuxN` as a `Caps::Text { Utf8 }` port, `MkvStream::Subtitle`, with the
cue's display window carried on the frame and the `BlockGroup`'s
`BlockDuration` scaled onto `MkvFrame.duration_ns`. A `SimpleBlock` leaves that
`0`. The tags and character references of `S_TEXT/UTF8` and `S_TEXT/WEBVTT` are
resolved as in an SRT or WebVTT file, with the style of `<b>`, `<i>` and `<u>` on the
frame as `TextCueMeta`. `S_TEXT/ASS` is de-framed to the plain text of its last field.
`mkv_playbin`
auto-plugs the subtitle overlay of [text.md](text.md).
`S_VOBSUB` is the bitmap case: `MkvCodec::VobSub` maps to
`Caps::SubPicture { VobSub }`, `MkvStream::VobSub`, whose blocks are forwarded
verbatim as subpicture units after the track's `.idx` `CodecPrivate` goes out in
band ahead of them.

### Seeking through Cues

The `Cues` index is parsed into a time to Cluster-byte-position map,
`cue_seek_offset`, and `MkvDemux` seeks through it in three tiers in
`poll_seek`:

- with `Cues` parsed it byte-seeks straight to the target Cluster,
  `DemuxSeek::poll_request_indexed`, keeping Tracks and TimestampScale across
  the mid-segment landing through `reset_keeping_tracks`
- with only a `SeekHead` locating an end-of-file `Cues` it prefetches them
  first, a byte-seek to `Cues`, a parse, then `begin_indexed_seek` to the target
  Cluster, with the internal prefetch flush consumed so downstream sees one only
  on the real seek
- with neither it re-scans from offset 0

`CueClusterPosition` and `SeekPosition` are relative to the Segment data start,
which the parser tracks.

### WebM alpha

A VP8 or VP9 track with `AlphaMode` set stores each frame's alpha picture in a
`BlockAdditional` with `BlockAddID` 1, coded as a frame of the same codec whose
luma is the alpha plane. With the `metadata` feature the demuxers attach it to
the frame as `CodecAlphaMeta`. As in gst, `codecalphademux` splits the two onto
`src` and `alpha`, each goes through its own decoder, and `alphacombine` joins the
I420 pictures at the same timestamp into A420. A frame without an alpha picture
sends a `Gap` on `alpha` and is drawn with the alpha of the frame before it, or
opaque ahead of the first. A colour picture waits for the alpha of the segment it is in.
Without `codecalphademux` the video plays opaque.

### matroskamux

`matroskamux` is `MatroskaMuxer` plus the `MkvMuxN` element, the inverse path,
writing the EBML header, an unknown-size Segment, Tracks, and time-windowed
Clusters, with the `webm` DocType for the WebM codec subset. It takes one track
per input pad. `matroskamux` and `mp4mux` are registered only as fan-in muxers,
so the parser builds `MkvMuxN` and `Mp4MuxN` for a single input link too.

Audio tracks take AAC, Opus, Vorbis, FLAC, MP2, MP3, AC-3, E-AC-3 and PCM under their
native codec IDs, PCM with a `BitDepth`. A-law, mu-law and IMA ADPCM have no
native ID and go out as `A_MS/ACM` with a WAVEFORMATEX `CodecPrivate`. IMA
ADPCM caps carry no block size, so the header declares `adpcmdec`'s default.
Vorbis is remux only: its `CodecPrivate` is the in-band identification, comment
and setup headers Xiph-laced, with an empty comment header synthesized when
none arrives. FLAC's is the in-band `fLaC` header. The demuxer reads an
`A_MS/ACM` track carrying PCM, MP3 or AC-3 as the native codec, and a PCM
track's pad declares the track's rate, since PCM caps leave the rate open and
an open rate does not fixate into a muxer or `wavenc`.

Video tracks take H.264, H.265, VP8, VP9, AV1, AV2, MJPEG, MPEG-2, MPEG-4 Part 2,
Theora, ProRes and raw video. MPEG-2 and MPEG-4 Part 2 take their
`CodecPrivate` from the start-code headers ahead of the first keyframe's GOP or
picture, and the headers stay in band in the blocks, as ffmpeg and gst write
them. Theora is remux only, like Vorbis: the identification, comment and setup
headers are Xiph-laced into `CodecPrivate` and dropped from the blocks. ProRes
writes the profile fourcc as `CodecPrivate` and strips the 8-byte size and
`icpf` header from each frame, which the demuxer restores. Raw video is
`V_UNCOMPRESSED` with a `ColourSpace` fourcc for I420, YUY2 and UYVY, rows
tight. ffmpeg reads tight rows, but gst writes and reads I420 rows padded to
four bytes per plane, so an odd-width I420 track decodes differently in gst.
v210 is refused, since ffmpeg reads it only from `V_MS/VFW/FOURCC`.

A video track's frame rate goes out as its `DefaultDuration`, unless the caps still have the
lowest rate of the negotiation placeholder. A picture whose known duration is more than a
millisecond off that goes out as a `BlockGroup` with a `BlockDuration`, and with a
`ReferenceBlock` when it is no keyframe, as gst writes it (`m3320_mkv_picture_durations`).
With `metadata`, the clean aperture in the first frame's `CropMeta` becomes the
`PixelCrop` elements, and the display size counts from the cropped picture, as in ffmpeg
(`m3321_mkv_clean_aperture`). `matroskademux` does not read `PixelCrop`.

Tagged long-tail codecs, DV among them, are remux only. Their in-band
container header becomes the `CodecPrivate` and is dropped from the blocks.
A RIFF-tagged video stream goes out as `V_MS/VFW/FOURCC` behind its
BITMAPINFOHEADER and a RIFF-tagged audio stream as `A_MS/ACM` behind its
WAVEFORMATEX, both byte-identical to ffmpeg's. MOV-tagged DV also goes out as
`V_MS/VFW/FOURCC`: with `ffmpeg-long-tail`, the muxer builds a BITMAPINFOHEADER
using the movie's fourcc when it is valid in AVI and AVI's default DV fourcc
otherwise. Other MOV-tagged video uses `V_QUICKTIME` with its sample entry.
MOV-tagged audio is refused.

The muxer also has a `seekable` two-pass mode: the element buffers the file
and finalizes it at EOS with a front `SeekHead`, fixed-layout entries indexing
Info / Tracks / Chapters / Tags / Cues with the Cues position patched in place
once known, so the file seeks from byte 0 without reading past the Clusters. It
is mutually exclusive with `streamable`, and the default streaming output is
unchanged. The same finalize fills an `Info` `Duration` reserved beside them.
The value is the highest block end across tracks, each block's timestamp plus
its own duration rounded to a `TimestampScale` tick, which is how ffmpeg arrives
at the number it writes, so a remux reports the length ffmpeg's own file does.
Only this mode can carry a duration at all, since a streaming caller has emitted
its header long before the total is known, and a live stream has no length to
declare.

### Colour in Matroska and MP4

`matroskamux` writes the caps colorimetry of every video track as a `Colour` element,
and `mp4mux` as an `nclx` `colr` box. A Matroska field that is unknown is left out, and
so is the whole element or box when nothing is known. `colr` has no code for an unknown
range, so it says limited there. A VP8 or VP9 track has the same values in its `vpcC`
too. MP4 starts a new sample entry when the colorimetry changes. A Matroska track keeps
the one its header has.

`matroskademux`, `qtdemux`, `fmp4demux` and `mp4src` put what the file states on the caps.
The QuickTime `nclc` form of `colr` has no range, which stays unknown, and so does any code
point g2g has no name for. The container counts over the bitstream, as in gst and in
ISO/IEC 14496-12, and a parser fills the fields the container leaves unknown. ffmpeg
does the opposite for codecs whose bitstream states the colour. Where a `colr` and a
`vpcC` differ, the `colr` counts, as in ffmpeg. gst takes the `vpcC`. `mjpegdec` gives
the JFIF colours whatever the container states. `flvdemux` takes the colours of the
`vpcC` of a VP9 track. The test is `m3419_container_colorimetry`.

### Matroska tags

The Segment `Tags` element carries metadata in both directions, per file and per
track. A `Tag` whose `Targets` names a `TagTrackUID` scopes to that track, and a
nested `SimpleTag` flattens to a `parent/child` key. The muxers take per-track
metadata from `with_track_tags` and from the `PipelinePacket::Tags` of each input,
as `mp4mux` and `flvmux` do, and write each track's `TrackUID` in its
`TrackEntry`. The demuxers map a parsed UID back to its track and post the tags
as `BusMessage::StreamTag` on that stream's collection id, leaving untargeted
tags on `BusMessage::Tag`.

A track's title and language are the exception. They live in the `TrackEntry`
itself as `Name` and `Language`, with `LanguageBCP47` preferred when both are
present, which is where ffmpeg writes them and where a player reads them, so the
muxers route `Tag::Title` and `Tag::Language` there instead of writing a
`SimpleTag`, and the demuxers merge both sources into one `StreamTag` per
stream. A missing `Language` stays absent rather than becoming the spec's
implicit `eng`.

### MP4 track language and orientation

`mp4mux` writes a track's `Tag::Language` into its `mdhd` and a video track's
`Tag::ImageOrientation` into its `tkhd` matrix, from the track's tags or, when
it has none, the file's. The language must be three ASCII letters, as in the TS
mux, and anything else leaves `und`. The matrices are the eight gst's `qtmux`
writes for its `image-orientation` names, which `Orientation` maps one to one.
The MP4 demuxers read both back into the track's `StreamTag`, leaving out `und`,
the identity matrix, a QuickTime Macintosh language code and any matrix that
scales or shears, as gst's `qtdemux` does except for the Macintosh codes, which it
maps. Both directions are validated against gst 1.28, and ffprobe reports the
same language and rotation for a g2g file as for gst's.

### MP4 clean aperture

With `metadata` enabled, `mp4mux` takes each video track's clean aperture from
`CropMeta` on its first frame. It writes a `clap` box in the visual sample
entry in both fragmented and progressive files. The box stores the aperture
size in coded pixels and its signed centre offsets as half-pixel fractions.
Apertures outside the coded picture and crops covering the whole picture are
omitted. Every sample entry of the track carries the first frame's aperture.
Fragmented output waits for each raw video input's first frame or end of stream
before writing the `moov`.

### AC-4

The `dac4` is the `ac4_dsi_v1` of ETSI TS 103 190-2 annex E, filled from the table of
contents of the first independent frame. Its bit rate is written as unknown, and the
rate mode comes from that frame's `wait_frames`. `immersive_audio_indicator` is read from
the presentation substream. Two rules come from Dolby's "AC-4 in MPEG-DASH for Broadcast
Services" specification: `de_indicator` is always 1, and a presentation of version 2,
immersive stereo, is listed as pre-virtualized stereo and again as a plain stereo
presentation of version 1 when the stream has none. Independent frames are the
`stss` samples, the media timescale is table E.1's, and the sample entry has the channel count of
the first presentation. A stream of objects, a `bitstream_version` below 2 and an
alternative presentation, whose name is in its substream, are refused. A reader skips a
track whose `ac4_dsi_version` is not 1. The codecs string is E.13's, `ac-4.02.01.00`. `m3096_ac4_mp4` compares the `dac4` with GPAC's.

### Dolby Vision

`mp4mux` derives a single-layer Dolby Vision configuration from each H.264, H.265
and AV1 track's first keyframe, as GPAC's NAL reframer does. An RPU is NAL type 28
in H.264, a number only GPAC's source gives, and NAL type 62 in H.265. An AV1 RPU is
an ITU-T T.35 metadata OBU with Dolby's country, provider and provider oriented
codes. The base layer's colour description sets the cross-compatibility id:
limited-range BT.2020 PQ is 1 (HDR10), BT.2020 HLG is 4, BT.709 is 2, and anything else is 0. H.265 with id 0 is profile 5, any
other id profile 8, and AV1 is profile 10. H.264 with a BT.709 or no colour
description is profile 9, whose only id is 2. The level comes from the caps size
and whole frames per second against Dolby's pixel-rate table. Chroma siting does
not change the id: Dolby's Profiles and Levels 1.5 lets every profile but 7 be sited
top left and lists id 6 for profile 7 alone, so a stream GPAC calls 8.6 is 8.1.

A keyframe that also has an enhancement layer (NAL type 63, dovi_tool's interleaving)
is dual-layer: profile 7 with id 6 over an HDR10 base layer, profile 4 with id 2 over a
BT.709 one. The two layers can also come on two H.265 inputs of `mp4mux` or
`mpegtsmux`, which only `dolby-vision-profile=7.6` or `4.2` turns on, since an
enhancement layer looks like a profile 8.1 stream. The input with RPUs is then the
enhancement layer of the one other H.265 input. Its MP4 track is a `dvh1` entry with
`bl_present_flag` 0 and a `vdep` reference to the base layer's plain `hvc1` track. Its
MPEG-TS PID is a private PES with the `DOVI` registration and the base layer's PID as
`dependency_pid`. The level is the base layer's. Dolby's ISOBMFF 2.7.1 and "Dolby Vision
Streams Within the MPEG-2 Transport Stream Format" 1.2 define both. The demuxers leave
an enhancement layer, in MP4 a track with both that flag and that reference, out of their stream lists, so a player shows the base layer, and
`qtdemux track-id=` or `tsdemux stream=h265 pid=` reads it. `matroskamux` refuses one
(`m3099_dolby_vision_dual_layer`).

The record goes in a `dvcC` box for profiles up to 7, `dvvC` up to 10 and
`dvwC` above, after the `hvcC` or `av1C`. A stream with id 0 has no compatible
base layer, so its entry is `dvh1` / `dvhe` / `dav1` in place of `hvc1` /
`hev1` / `av01`. An H.264 entry stays `avc1`, since Dolby's ISOBMFF 2.7.1 does not
allow `dva1` / `dvav` for profile 9. The `ftyp` adds `dby1` and the brand for what the
base layer is compatible with, `db1p`, `db2g`, `db4h` (HLG as transfer 18) or `db4g`
(transfer 14), which the same specification recommends. With `cmaf=true` it also adds
the CMAF media profiles MP4RA registers: `dv58` for profiles 5 and 8, `dv09`, `dv10`,
and `chd1` or `clg1` for the HDR10 or HLG base layer of profile 8 up to 2160p60, since
`chd2` and `clg2` are the high frame rate ones. GPAC's source pairs them the same way,
though no release writes them (`m3098_dolby_vision_brands`). `dolby-vision-profile`
takes MP4Box's `dvp=` values: `auto` (the default), `none`, or a profile with its id (`5`,
`8.1`, `8.4`, `9.2`, `10.0`, ...). A profile defined for another codec refuses the pad.
The MP4 readers take `dvh1` and `dvhe` as H.265, `dva1` and `dvav` as H.264 and
`dav1` as AV1. The RPUs stay in the samples, so a remux derives the same record
again, which `m2814_dolby_vision_mp4` and `m3097_dolby_vision_h264` check against GPAC's files
byte for byte.

`matroskamux` and `mpegtsmux` take `dolby-vision-profile` too and derive the same
record. Matroska has it in a `BlockAdditionMapping` typed `dvcC`, `dvvC` or `dvwC`,
as ffmpeg writes it. MPEG-TS has the first five bytes in Dolby's
`DOVI_video_stream_descriptor` (tag 0xB0), as GPAC writes it. H.265 with no
compatible base layer goes out as a private PES (0x06) with a `DOVI`
registration, so a decoder without Dolby Vision skips it, and `TsDemuxer` lists
such a stream as H.265. The demuxers read no profile, because the muxers derive it
from the RPUs (`m2952_dolby_vision_mkv_ts`).

### Spherical video tags

`Tag::SphericalMapping` and `Tag::StereoMode` carry a 360 video track's
projection and stereo layout, the fields of ffmpeg's spherical mapping and
stereo 3D side data. GStreamer has no tag for either. `mp4mux` writes them as
the spherical video v2 `st3d` and `sv3d` boxes (`svhd`, then `proj` with `prhd`
and `equi` or `cbmp`) after the codec configuration box of the visual sample
entry, from the track's tags or the file's. The `prhd` pose is 16.16 degrees and
the `equi` bounds are 0.32 fractions, stored as the tag carries them. The `tags`
property takes `spherical-mapping=equirectangular` or `cubemap` with no pose or
bounds, and `stereo-mode=mono`, `top-bottom`, `left-right`, `right-left` or
`custom`. The MP4 demuxers read both boxes back into the video track's
`StreamTag`, skipping a box that is not version 0 and an `equi` whose opposite
bounds leave no picture. `m2840_spherical_video` checks that a remux of GPAC's
files writes GPAC's boxes byte for byte. ffmpeg reads `st3d` modes 0 to 2 only,
so it reports nothing for `right-left` and `custom`.

`h264parse`, `h265parse` and `h266parse` post a `Tag::SphericalMapping` on the
bus, and send it down the stream, for an equirectangular projection SEI (payload type 150): the whole
equirectangular picture with no pose. The tag is posted again only after an
`erp_cancel_flag` or when the mapping changes. The SEI's guard band widths have
no spherical video v2 field and are not read. A cubemap projection SEI (payload
type 151) posts `SphericalProjection::OmafCubemap`, whose fixed face layout no
`cbmp` layout describes, so `mp4mux` logs a warning and writes no `sv3d` for it.
The `tags` property names it `omaf-cubemap`.

`matroskamux` writes both tags in the track's `Video` element, and leaves them out
of the `Tags` element: `StereoMode` for mono, left-right, top-bottom and
right-left, and `Projection` with a `ProjectionPrivate` that holds the `equi` or
`cbmp` box's payload and the pose in degrees. Its `tags` property takes the same
text as `mp4mux`'s. `matroskademux` reads them back into the video track's
`StreamTag`, skipping an interlaced or anaglyph `StereoMode` and a mesh or
rectangular projection. `m2889_matroska_spherical_video` checks that the
`Projection` element is ffmpeg's byte for byte.

A sphere rotation SEI (payload type 154) behind a projection SEI sets the
mapping's pose. H.265 turns the picture about fixed axes, yaw first, with pitch
positive downwards. `prhd` turns it about the turned axes with pitch positive
upwards, so `sphererotation.rs` converts one set of angles to the other through the
rotation matrix. The rotation reaches over access units until it is cancelled or a
new coded video sequence repeats the projection without it. `std` only.

`h265parse` writes the same messages. `spherical-projection=equirectangular` or
`omaf-cubemap` puts a persistent projection SEI ahead of the first slice of every
IRAP picture that has none, and `pose-yaw`, `pose-pitch` and `pose-roll` add the
sphere rotation SEI, in `prhd`'s degrees.

### Mid-stream caps changes in muxers

When a video input's caps change size mid-stream, `mp4mux` starts a new sample
entry at the first frame that carries the new codec config: the next keyframe's
parameter sets for H.264 and H.265, its sequence header for AV1, and the next
frame for raw video. A progressive file lists every entry in the track's `stsd`
and switches the `stsc` sample description index at that frame, as gst's
`qtmux` does. A fragmented stream flushes its open fragments and writes a new
`ftyp` and `moov` before that frame, as gst's `fmp4mux` does, and an audio
sample rate or channel count change takes the same path, with the track's decode
time carried into the new timescale. A progressive file refuses an audio layout
change, as `qtmux` does. The `tkhd` keeps the first entry's size. ffmpeg 8.1 and
gst 1.28 decode both layouts across a 320x240 to 640x480 change. A file reader
(ffmpeg, `qtdemux` pulling from `filesrc`) takes only the first `moov`, so it
plays a fragmented audio layout change with the first config, while `qtdemux`
fed as a stream switches at the new `moov`.

`flvmux` writes a new video or audio sequence header tag ahead of the frame that
carries the new config, as gst's `flvmux` does when its `codec_data` changes.
`matroskamux` writes every track header once, so after it a caps change is
refused unless the header still describes the track: an H.264 or H.265 size
change passes, because those samples carry their parameter sets in band, and a
demuxer filling in a channel count or rate it left open passes. This is gst's
`matroskamux` rule.

The bookkeeping lives in `mux::ConfigChanges`: a muxer counts each input's
frames as they enter and leave the aggregator, so a config captured from a frame
takes effect when that frame is written, after the frames queued under the old
config.

## Chapters

Chapters, the table of contents that GStreamer calls `GstToc`, travel an
out-of-band route in both Matroska and MP4. `g2g_core::Chapter` is the shared
shape: a stream-time start in nanoseconds, an optional end, a title, an optional
language, and nested sub-chapters. A demuxer posts what it parsed as
`BusMessage::Chapters`, once, like the tags, so an application builds a chapter
menu and seeks to a start without touching the data path. A muxer takes the same
list through `with_chapters`.

Matroska holds the whole shape: the `Chapters` element's `EditionEntry` and
`ChapterAtom` tree, whose times are unscaled nanoseconds rather than
`TimestampScale` ticks, with nesting and a per-chapter `ChapLanguage`. The
muxers write one default edition. The demuxer skips a hidden edition or atom,
since it is not meant to reach a menu, and bounds both the nesting depth and the
chapter count because the file supplies them.

MP4 carries less. The reader prefers the QuickTime chapter text track, a media
`trak` pointed at by `tref/chap` whose samples are the titles timed by its own
sample table, so each chapter gets an end, and falls back to the Nero
`udta/chpl` list, a flat array of starts in 100 ns ticks with no ends and no
nesting. The writers emit `chpl` only, in the version-1 shape ffmpeg's `mov`
muxer produces, so a g2g-written MP4 round-trips titles and starts but reports
the chapters open-ended.

## Ogg

The same parser plus element split on `Caps::ByteStream{Ogg}`.
`g2g-plugins::ogg::OggDemuxer` parses RFC 3533 pages: sync to "OggS", frame
packets via the segment-table lacing with cross-page reassembly, sniff the codec
from the first packet's `OpusHead`, skip the setup headers. `OggDemux` emits the
Opus audio packets as `Caps::Audio{Opus}` with the channel count refined from
`OpusHead`. The container is auto-detectable through `typefind` "OggS" and
`filesrc bytestream-format=auto`.

A page's granule position names the end of the last packet on it. `StreamEmitter`
counts packet durations up to it, and a position past the count is a gap: on a
stream's first page the whole page starts later, as RFC 7845 4.5 allows, and on
a later page the gap goes ahead of its last packet, as in gst's `oggdemux`. ffmpeg
starts the next page at the position instead. A difference of up to a millisecond
is a muxer's rounding and is passed over. The streams of a chained file after the
first play on from the one before, wherever their positions start
(`m3299_ogg_late_streams`).

The VP8 mapping's `OVP80` stream-info header gives the coded size and frame
rate, the header packets stay in the container, and each frame is timed by the
count of shown frames, so an invisible frame takes no time. A Theora
stream's identification header gives the picture size and frame rate, and its
three header packets go in band ahead of the frames, as Vorbis's do. Each
packet is one frame period, and an empty packet, which repeats the previous
frame, takes its period without being forwarded.

### Grouped multi-stream Ogg

Grouped multi-stream Ogg is handled per serial. A file opens with one
beginning-of-stream page per logical bitstream before any other page, RFC 3533
§4, and the parser keeps an `OggLogicalStream` for each with its own codec
mapping, headers, packets and granule anchors. A serial joins only from a page
in that opening block, or as the first stream seen when the file was joined
mid-stream, which a byte-seek does. A beginning-of-stream page after the
group's end opens a chained physical stream, which continues on the same pad
behind a `Segment` and its own in-band codec headers. `flacparse` ends the
previous link's last frame at that `Segment` and forwards the new `fLaC`
header. The concurrent stream count is capped, since the serials come from the
file.

`OggDemux` forwards the first bitstream whose codec matches its `stream`
selection and drains the rest. With `stream=auto`, the default, it offers every
mapping it reads at negotiation, audio first, takes its output kind from
`configure_output`, and emits the first chain's first readable stream of that kind.
An explicit `stream=` names one codec and fails loud on a file without it. `OggDemuxN` is the multi-output form, one port
per `OggPort` naming the bitstream it carries. Routing is positional rather than
codec-keyed because two streams of one codec in a file is ordinary. The
per-stream caps, in-band codec config and packet timing are one shared
`StreamEmitter` both elements drive, and `OggDemuxN` announces the file's
`StreamCollection` and posts each stream's VorbisComment as a `StreamTag` under
the same ids.

An embedded picture such as cover art travels as `Tag::Image`, the encoded
image with its still-image codec, the way GStreamer carries it in its `image`
tag rather than as a stream. MP4 `covr` items, FLAC `PICTURE` blocks, the
VorbisComment `METADATA_BLOCK_PICTURE` field and ID3 `APIC` frames read into it,
and a picture whose media type names no still-image codec is dropped. `flacparse`
posts a native FLAC header's comments and pictures. `mp4mux` writes JPEG and PNG
to `covr`, `flactag` writes native `PICTURE` blocks, `vorbistag` writes
`METADATA_BLOCK_PICTURE` fields, and `id3v2mux` writes `APIC` frames. The
`tags` property takes cover art as a quoted base64 data URI, for example
`image="data:image/jpeg;base64,..."`. Supplying images to `flactag` replaces
the file's existing picture blocks, while changing text tags alone preserves them.
`flactag`, `vorbistag`, `id3v2mux` and `apev2mux` write the tags of the stream too,
under the ones their `tags` property sets. `flactag` and `vorbistag` set
those fields in the stream's comment block and keep its other fields and its vendor
string.

`mp4mux` writes a ReplayGain tag as a `----` item under `com.apple.iTunes` with the
key in lowercase, `replaygain_track_gain`, the spelling gst's `qtdemux` reads.
`id3v2mux` writes it as a `TXXX` frame with the key in uppercase, as ffmpeg does. A
gain without a unit gets ` dB`, and a value that is no number is not written. The MP4
demuxers read the item back as `Tag::Other` under the uppercase key, so a remux into
any container keeps the tag.

### oggmux

`oggmux` is `g2g-plugins::ogg::OggPageWriter` plus the `OggMuxN` element, the
inverse path on the same three mappings. The writer laces packets into pages,
255-byte segments with continuation pages past the 255-segment limit and the RFC
3533 CRC-32 with polynomial `0x04c11db7` and no reflection, holding the last
packet back so the end-of-stream flag always has a page to ride.

Codec config arrives in-band, the same convention the demuxers emit: an
`OpusHead`, the three Vorbis headers or the native `fLaC` block is held until
the first audio packet, then written as the beginning-of-stream page plus one
following page at granule 0, so audio starts on a fresh page as the mappings
require. Vorbis is remux-only, there being no encoder, and the Ogg-FLAC first
packet is rebuilt around the source STREAMINFO with the mandatory VorbisComment
appended.

Granule positions come from each mapping's own sample count, Opus TOC durations,
FLAC block sizes, and the lapped `(prev + cur) / 4` from the `VorbisTiming` mode
tables, the inverse of the demux-side durations. They are held to the total
`duration_ns` the input declared when every packet is timed. That last bound
carries a source's end-of-stream trim through a remux, so ffmpeg decodes a
remuxed Opus, Vorbis or FLAC stream to the source's samples bit for bit.
A packet whose timestamp is more than 40 ms ahead of the position moves the position to
its time on a new page, so a stream that starts after the others and a gap keep their
places, as gst and ffmpeg write them (`m3299_ogg_late_streams`). The first packet of the
file is at position 0.

`OggMuxN` holds one `OggStreamMux` per input pad, each its own logical
bitstream with its own serial, packets interleaved by PTS through the same
`InputAggregator` merge the other multi-track muxers use. Grouping forces the
page order, which is why the per-stream header writing is split in two. Every
stream's beginning-of-stream page is written first, in pad order, then each
stream's remaining header pages, then the data pages. Packets are held until
every pad that has not ended has its in-band codec config, as in `FlvMuxN`,
`Mp4MuxN` and `MkvMuxN`, and the block goes out with the first released packet.
A Vorbis or FLAC pad that sent packets and reaches EOS without its full headers
fails with `CapsMismatch`, logging the input and the headers it lacked, and a
pad that ends with no packets gets no logical stream. `oggmux` is registered
only as a fan-in muxer, so the parser builds `OggMuxN` for one input link too.

With one input pad, a changed `Segment` after audio has flowed closes the
logical bitstream on an end-of-stream page and opens the next link of a chained
file on a fresh serial, the write side of the chains `oggdemux` announces with
that `Segment`. A grouped file does not chain: a link closes as a whole, and the
other pads' packets still queued in the merge belong to it.

## Opus pre-skip and end trim

Opus decode applies two container trims so the PCM sample count matches ffmpeg
and gstreamer, RFC 7845. Each container spells them differently and all three
convert to the in-band convention, where the demuxer forwards the `OpusHead`
ahead of the audio as a parameter set.

`OpusDec` presents its output on the timeline without the pre-skip, as ffmpeg and
gst report Opus. It clips to the segment on the container's timeline, which counts
the pre-skip, then stamps each output frame at the container time of its first kept
sample minus the `OpusHead` pre-skip, with the kept sample count as its duration.

### Ogg

Pre-skip is codec config the decoder owns. `OggDemux` forwards the `OpusHead`
in-band and `OpusDec` reads its pre-skip at offset 10 and drops that many
leading output samples. End-of-stream padding is container knowledge only the
demuxer has: `OggDemux` tracks the running decoded sample count against the
final page's granule position and marks the closing packets short via
`duration_ns`, which `OpusDec` honors as a per-frame keep count. Fully padded
packets are dropped. Both trims are attacker-controlled inputs, folded with
saturating math, so an oversized pre-skip trims a frame to nothing and an
underflowing granule drops it. A stream with no `OpusHead` and no per-frame
duration, which is the RTP path, decodes untrimmed, matching gstreamer's
SDP-less default.

MPEG-TS Opus has no `OpusHead`. Both TS demuxers send one in band from the PMT
descriptor ahead of the first packet, with pre-skip 0 and a 48 kHz input rate as
ffmpeg's extradata has, and split the 0x7FE0 control headers. A synthesized
`OpusHead` uses mapping family 1 with the Vorbis order for 3 to 8 channels. The TS
muxers keep in-band `OpusHead`/`OpusTags` out of the multiplex and take the channel
count from them for the descriptor.

### Vorbis in Ogg

Vorbis carries the same two facts without a header field. Its playable length is
the final page's granule position, and its head trim is the first audio packet,
which primes the overlap window and decodes to nothing. `OggDemux` clips that
priming block off the front and clamps the tail to the end granule, so a decode
yields exactly the granule's worth of samples. The size of the clip comes from
the first audio page's granule, its shortfall against the natural packet
durations, which also covers a stream joined mid-file. When that page is also
the last its granule is the end of the stream and says nothing about the head,
so the clip is the priming packet's own `blocksize / 2`.

### MP4

The `dOps` OpusSpecificBox holds an `OpusHead`'s fields big-endian, so the
demuxers rebuild one from it and forward it ahead of the audio through
`opusparse::opus_head_from_dops`, validated field by field: an unknown version,
a zero channel count or a truncated channel-mapping table leaves the track
configless rather than failing the file. The end trim is the final sample's
short `stts` or `trun` duration, which arrives as `duration_ns` like the Ogg
granule trim does.

`Mp4MuxN` is the inverse. An in-band `OpusHead` is consumed as config and
becomes the `dOps` through `dops_from_opus_head`, so a remux keeps the source's
pre-skip, output gain and channel mapping byte for byte, while a freshly encoded
stream falls back to libopus' 312-sample lookahead. `OpusEnc` emits raw packets
with no header, so its RTP consumers are unaffected. The Opus `trak` also
carries the `edts`/`elst` the Opus-in-ISOBMFF binding requires, with
`media_time` = pre-skip. The fragmented layout writes its `moov` before the
length is known, so its `segment_duration` is 0 and the end trim is only in the
last sample's duration, which gst's `qtdemux` ignores. At EOS the muxer sends
the same `moov` with the edit, `tkhd` and `mvhd` durations filled in, as a
`PipelinePacket::Overwrite` at the first `moov`'s offset, which `filesink`
applies. The `mvhd` duration there includes the media the edit skips. When it
is missing or shorter than a track's media, `qtdemux` ends the edit at each
fragment, and drops nearly all of an audio track or the last B frames of a
video one. ffmpeg skips the priming of a fragmented AAC track only, so an MP3
one plays its encoder delay there, also from ffmpeg's own muxer. A `moov`
written again after a sample entry change is not rewritten.

AAC leaves the MP4, FLV, AVI and Matroska demuxers ADTS-framed from the track's
AudioSpecificConfig.
ADTS has no profile for ER AAC, ELD or USAC and no field for 960-sample
frames, and it signals SBR only implicitly, so a decoder doubles the core rate.
Those access units, and those of a config whose SBR output rate is anything but
double the core rate (AOT 5 or 29, or a syncExtensionType 0x2B7 after the
GASpecificConfig), go out raw with the AudioSpecificConfig ahead of them as a
frame of its own: `adts_from_asc` refuses every config `is_raw_aac_config`
sends raw, so no demuxer ADTS-frames the units after that config frame. `aacparse`
forwards that stream unchanged. `ffmpegaudiodec` reopens the AAC decoder with the
config as extradata and presets the channel count and rate it declares, which
libavcodec needs to output an ER AAC frame. USAC decodes only on libavcodec 62
(ffmpeg 8) or later. `flvdemux`, `avidemux` and `matroskademux` send the
same stream from the FLV sequence header, the AVI `strf` config and the
Matroska `CodecPrivate`.

An H.264 stream in AVI often sends its SPS and PPS only in its first chunk.
`avidemux` keeps the latest of each (`annexb::LatestParameterSets`, seeded from an
`strf` `avcC`) and prepends them to any keyframe that does not carry its own, as
`matroskademux` does from `CodecPrivate`, so a decoder starting at a later
keyframe after a seek can decode it.

QuickTime PCM entries resolve to a layout (bits, float, signed, endian, packed),
from the fourcc (`in24`, `in32`, `fl32` and `fl64`, with `enda` inside `wave`
selecting little-endian) or from version 2 `lpcm` flags. A layout with no
`AudioFormat` skips its track and is named by `unsupported_sample_entries`.
Vorbis in `msVo` forwards its three Xiph-laced `glbl` headers in-band, as Ogg and
Matroska do.

Uncompressed tracks whose stored layout differs from the graph's tight top-down
frame carry a `RawVideoStorage`, and the demuxer fixes the layout in the copy it
already makes. For AVI, `BI_RGB` rows are 4-byte aligned when the chunk holds
them, else tight, and run bottom-up for a positive `biHeight`; 24-bit is `BGR`,
32-bit `BGRx`. `YV12` is delivered as I420 with its chroma planes swapped. An `I420` / `IYUV`
chunk whose size equals each plane's rows padded to four bytes (GStreamer's
`avimux`) is packed tight, any other size reads tight, and
`Y800` / `GREY` as `GRAY8`. QuickTime `raw ` rows (depth 24 as `RGB`, 32 as
`ARGB`) take their stride from the sample size, since writers pad them
differently.

QuickTime PCM sample entries (`twos`, `sowt`, `raw `, `alaw`, `ulaw`, version
0 or 1 sound descriptions) map through the AIFC compression table, with `twos`
read as AIFC's big-endian `NONE` and 8-bit `raw ` as unsigned. Their `stsz`
counts single frames, often at size 1, so the demuxers size a frame from the
format and channel count and emit one buffer per chunk, converted to the
graph's little-endian, unsigned 8-bit layout. A file cut short ends the track
at the last whole frame before the cut, so a `stsz` count past the file size is
clamped to it rather than refused. The rate comes from the sound
description. MP3 rides `.mp3` or an `mp4a` whose esds names MPEG-1 or MPEG-2
audio, and its frames pass unchanged. `qtdemux stream=` names the audio track
by format (`aac`, `mp3`, `pcm-s16le`, `alaw`, ...).

`Mp4MuxN`, `MkvMuxN` and both FLV muxers take an AAC stream's
AudioSpecificConfig from its first frame: synthesised from an ADTS header, or
the leading config frame of a raw stream, which becomes the `esds`,
`CodecPrivate` or FLV sequence header as is (at most 256 bytes) and is never
written as a sample. The raw units that follow are stored unchanged. ADTS frames
are stored without their header. A channel-configuration-0 stream carries its
program config element in each ADTS frame: the muxer moves the first one into
the config and strips the in-band copies, as ffmpeg's `aac_adtstoasc` does.
`FlvMuxN`, `Mp4MuxN` and `MkvMuxN` hold an input's frames until its config
arrives (the H.264 or H.265 parameter sets, the AV1 sequence header, or the AAC
config). An input that reaches EOS with frames held and no config fails with
`CapsMismatch`, logging the input and the config it lacked, and an input that
ends with no frames writes no track.

An audio track header takes its channel count and sample rate from the pad caps,
which a `CapsChanged` refines until the header is written. A field the caps leave
at the `0` wildcard comes from the AAC AudioSpecificConfig or the Opus `OpusHead`,
and an Opus rate is 48 kHz. A stream that states neither fails with
`CapsMismatch` before the header goes out, in Matroska, MP4, Ogg Opus, the
MPEG-TS Opus descriptor, FLV MP3 tags and AVI.

MPEG-TS carries AAC as ADTS (0x0F) unless the stream opens on a raw
AudioSpecificConfig (ER AAC, ELD, 960-sample frames). That pad goes out as
LOAS/LATM (0x11) with audioMuxVersion 1. A pad whose first frame is already a LOAS
frame goes out unchanged under 0x11, and every other muxer refuses LOAS, as gst's do. The LOAS writer clears a leading data
stream element's byte-align flag in a GA payload, as ffmpeg's latmenc does, since a LATM
payload is not byte aligned. The StreamMuxConfig repeats in every
frame, and the config sits verbatim behind its bit length, so the muxer never
parses ELDSpecificConfig. USAC is refused, since neither ADTS nor ffmpeg's LATM
decoder carries it (gst's mpegtsmux writes it as ADTS that nothing decodes). The carriage is fixed by each pad's first
frame, and the PMT entry switches to 0x11 before the tables first go out. On the
read side, `TsStream::Aac` takes 0x0F and 0x11, LOAS under either, and forwards LOAS frames as the
PES carries them, and `aacparse` reads both LATM versions. `ffmpegaudiodec` opens
libavcodec's LATM decoder when the first buffer is a LOAS frame, seeds it with
the config's rate and channel count, and decodes each LOAS frame whole. LOAS
frames ahead of the first StreamMuxConfig decode too: a throwaway LATM decoder
reads the first buffer's config, and the real one opens with it as extradata. ffmpeg
8.1 does not decode ER AAC in LATM from its CLI.

### Matroska

The pre-skip is the `CodecPrivate` `OpusHead` itself, which the demuxers forward
ahead of the audio after validating it as a real header, plus a `CodecDelay` on
the TrackEntry, the ns form of the same count, which `MkvMuxN` derives from the
header it is about to write and pairs with the mapping's fixed 80 ms
`SeekPreRoll`. Block timestamps are not shifted: the first Opus block sits at 0
and `CodecDelay` tells the decoder what to discard, so a Matroska file starts at
zero where the MP4 edit list makes `start_time` negative.
A track whose `CodecDelay` differs from its pre-skip, or has none, has its blocks
moved by the difference so the decoder's pre-skip shift lands on the block
timestamps. Laced frames take the track's `DefaultDuration`. Without one, Opus
frames are spaced by their TOC duration and Vorbis frames by the lapped
(previous + current) / 4 block size read from the `CodecPrivate` setup header,
the previous size carried across blocks. `VorbisDec` stamps a packet that has a
pts but no duration with that pts, as ffmpeg does.

The end trim, with no granule to carry it, is the final block's
`DiscardPadding`, which is nanoseconds and so survives the millisecond
`TimestampScale` grid that `BlockDuration` alone would round away, where a
6.5 ms tail becomes 7. The muxer writes both for any trim, even one under a
millisecond, as ffmpeg does, and the demuxer
lets the ns element win. Because the packet's own length is needed to turn a
tail discard into a kept duration, the conversion applies to codecs whose
packet length the muxer can read: Opus from its TOC byte, MP2 and MP3 from the
frame header, and Vorbis from the lapped block size.

Other audio codecs have no in-band delay. Their `CodecDelay` moves the start of
the track's segment that far past its first block, so the decoder clips the
priming as it clips an MP4 edit list. A seek's segment moves by the same delay, so
the sound stays with the pictures (`m3059_mkv_seek_codec_delay`). The muxer writes any audio track's `CodecDelay`
from how far its input's segment starts past its first frame, as `mp4mux` writes
its edit list. The end trim comes from the segment stop or the frame's own
`end_discard_ns`, whichever cuts more. Their `DiscardPadding` reaches the decoder
as `FrameTiming::end_discard_ns`, which `aacparse` and `mpegaudioparse` move onto
the frame that ends the block, and the decoder, `vorbisdec` included, drops that
much from the end of its output. Both trims match ffmpeg's sample for sample only because the parsers
count samples through the millisecond block stamps instead of re-basing on each.

## MP4 and fMP4

An `mp4v` entry's objectTypeIndication picks the codec in one parse shared by
every MP4 reader: 0x20 is MPEG-4 Part 2, 0x60-0x65 and 0x6A are MPEG-2 / MPEG-1.
An `ac-3` entry is AC-3, an `ec-3` entry E-AC-3 and an `ac-4` entry AC-4, the channel
count read from the `dac3`, `dec3` or `dac4`. An encrypted `enca` entry is read as the format its `frma` names
(`m2953_encrypted_mp4_audio`). A `dtsc`, `dtsh`, `dtsl`, `dtse` or `DTS ` entry is DTS, and so is
an `mp4a` entry with objectTypeIndication 0xA9, which is how ffmpeg writes DTS in MP4
(`m3064_dts_containers`). An `alac`
entry is `AudioFormat::Alac`, with channels and rate from the `alac` atom's
ALACSpecificConfig, and the whole atom leads the stream in-band, which is the
extradata libavcodec's decoder takes. A `fLaC` entry is FLAC, with channels and
rate from the STREAMINFO of its `dfLa` box, whose metadata blocks lead the
stream in-band as a native header.

`mp4mux` writes MPEG-4 Part 2 as `mp4v` with objectTypeIndication 0x20 and the
VOS, VO and VOL headers of the first keyframe as the decoder config, MP2 and
MP3 as `mp4a` with 0x6B and no decoder config, and AC-3 as `ac-3` with a `dac3`
filled from the first syncframe header, as ffmpeg and gst write them. E-AC-3 is
`ec-3` with a `dec3` filled from the headers of the first access unit, `bsmod` 0. AC-4 is
`ac-4`, whose samples are raw frames, so the muxer takes the sync headers off and the
readers put them back. ALAC
goes out as `alac` with the in-band atom as its child box and the bit depth as
the entry's sample size, as ffmpeg writes it. FLAC goes out as `fLaC` with the
STREAMINFO alone in the `dfLa`. An entry's 16-bit rate field cannot state a rate
above 65535 Hz, so it gets the largest half that fits, 48 kHz for 96 kHz. ffmpeg
reads 0x6B as MP3, so it decodes an MP2 track through its float decoder, where
the source decodes through the fixed-point one.

`mp4mux` writes a `Caps::Text{Utf8}` pad as `tx3g` under an `sbtl` handler, as
ffmpeg's `mov_text` does. With `cmaf=true` it writes `wvtt` (ISO/IEC 14496-30)
under a `text` handler, because CMAF allows only WebVTT and IMSC1 text. Each cue
is a `vttc` holding a `payl`, the time between cues is an empty `vtte`, and the
`ftyp` lists the `cwvt` brand. ffmpeg 9 reads a `wvtt` track as an unknown data
stream, so only g2g's demuxer reads it back (`m2785_mp4mux_wvtt`).
A text track shows one sample at a time, so a cue that starts before the last one ends
cuts the last one short, as in ffmpeg. With a fragment per cue the last one has left
already, and the new cue follows on behind it. The first pause brings the cues back on time.

A `Caps::Text{Ttml}` pad, one TTML document per frame as `ttmlenc` writes and
`mp4demux` reads, becomes an `stpp` track under a `subt` handler with an `sthd`
media header (ISO/IEC 14496-30). The `stpp` entry names the TTML namespace and
holds a `mime` box with `application/ttml+xml;codecs=im1t`, the IMSC1 text
profile, and with `cmaf=true` the `ftyp` lists the `im1t` brand. Each frame is
stored as is, and a document with an empty body fills the lead-in and the gaps
between cues, as GPAC's TTML import does. The `begin` and `end` times in each
document are on the track timeline, the same times the sample table gives.
GPAC extracts the samples as well-formed documents at the written times and
ffprobe reads the track as `ttml` (`m2812_mp4mux_stpp`).

`ttmlenc single-document=true ! filesink` writes a `.ttml` file: every cue is a
paragraph of one document, sent at the end of the stream. ffmpeg does this in its
`ttml` muxer and GPAC in its file writer. GPAC reads the file back to the same
cues (`m2884_ttml_file`).

The intra-only editing codecs come from the QuickTime sample entry: `apco`,
`apcs`, `apcn`, `apch`, `ap4h` and `ap4x` are `VideoCodec::ProRes` with the
matching `ProResVariant`, `AVdn` and `AVdh` are `VideoCodec::DnxHd`. The variant
travels in the caps, GStreamer's `variant` field, because libavcodec's ProRes
decoder takes its sample depth from the profile fourcc: 10 bits for the 4:2:2
profiles, 12 for 4444. A Matroska `V_PRORES` track names its profile with the
fourcc in its `CodecPrivate`, standard when it has none, and its blocks lack
the frame size and `icpf` tag a QuickTime ProRes frame opens with, so
`matroskademux` puts them back, as ffmpeg's demuxer does.

`Mp4Demux` (`qtdemux` with one output) is `OnePortElement<Mp4DemuxN>`. Its one
port takes the first track `stream` matches, the first video track by default,
or the one `track-id` names among them, once the `moov` arrives. It reads only
the whole-file `ByteStream{Mp4}`, where an `Mp4DemuxN` with probed ports also
reads the streaming `IsoBmff`. Either emits a fragmented file fragment by
fragment. A progressive file streams from its `stbl` index once the `moov` is
parsed (`fmp4::ProgressiveTrackIndex`), each sample going out in decode order
when its bytes arrive, if a seekable byte source published the stream length,
which bounds the sample count, and the file has no `mvex` and no edit list that
replays media. Any other file is read whole at EOS. When the run parks the
source at the end of the stream, a `moov` after the `mdat` is read by
byte-seeking the source past the `mdat`, and then back to the first sample, or
to byte 0 for a file that is read whole. `Mp4DemuxN` seeks by
byte-seeking its source (`ElementSeekRoute::UpstreamBytes`). The ports share one presentation start, the earliest among
the forwarded tracks of a track's first pts past its edit-list start, learned
from the first samples out and kept across a flush. A port's segment starts no
earlier than its edit-list start plus that presentation start and counts stream
time from there, so the tracks keep one origin and a position read back seeks to
its frame. A seek target and stop count from that origin too: the seek runs on the
timeline the tracks share, and each port's segment adds its own track's edit-list
start, as gst's `qtdemux` does (`m3056_mp4_seek_edit_lists`). A fragmented file that also keeps samples in its `moov` (ffmpeg's
`frag_keyframe` without `empty_moov`) is read whole at EOS: the sample-table run
and the fragments after it, in decode order. An H.264 or H.265 track whose `stss`
lists no sample takes its keyframes from the NAL types of each sample, as
libavformat does.

`AviDemuxN` (`avidemux`, whose single-output form is `OnePortElement<AviDemuxN>` with the
stream picked by `stream` once the head is read) reads the `hdrl` and the header of the
first `movi` list as they arrive. In a run that parks the source at the end of
the stream, it seeks the source to the end of `movi` to read the `idx1` there,
and back to the first chunk, then sends each chunk as its bytes arrive
(`avi::next_chunk_step`), walking into `rec ` lists and `AVIX` continuations. The
`idx1` offsets count from the `movi` form type or from the file start, whichever
puts an entry on the first chunk read. Without an `idx1` only MJPEG and
uncompressed chunks are keyframes, as in the whole-file parse. In any other run
the file is held whole and parsed at EOS.

AVI has no presentation times, only a time slot per chunk in decode order. For H.264
and MPEG-4 Part 2 `DisplaySlots` holds the pictures until their display order is known, from the
picture order count or from the B-VOPs, and the picture shown n-th gets the n-th
slot, as gst's decoders do. The first picture stays at its slot, where ffmpeg moves the video
later by the reorder depth. The decode time is the slot of the picture that many places
earlier, and unset for the first ones. A stream that packs a P-VOP and a B-VOP in one chunk, as
DivX and Xvid do, keeps the slot as each chunk's time, which `mpeg4videoparse` splits
(`m3297_avi_reordered_video`). An MPEG-4 stream whose layer header is only in the `strf` gets it
ahead of each keyframe.

An AVI file's duration is the end of the longest
stream by its `strh` `dwLength`. With `ffmpeg-long-tail`, an audio stream with
the `Axan` handler uses the Xan DPCM codec even when its format header says PCM.

A `moof` can hold one `traf` per track, as ffmpeg and mediamtx write by
default. A `trun` with a `data_offset` reads its samples at that offset from its
`traf`'s base: the `tfhd` base-data-offset, else the `moof` for the first `traf`
or one flagged default-base-is-moof, else the end of the previous `traf`'s data.
A `trun` without one continues where the previous `trun` ended, the first at the
start of the `mdat` payload. Every sample has to lie inside the `mdat` that
follows. The single-track readers `fmp4demux` and `mp4audiosrc` take the first
`traf`'s track as theirs. `mp4src` plays the first track of the `moov`. It reads
the file with `fmp4::parse_whole_file`, as `Mp4DemuxN` does for a file held whole,
so a `traf` with a `track_ID` the `moov` does not have is skipped. A file whose
fragments have no sample of that first track is an error. It applies the track's edit
list as `Mp4DemuxN` does, below (`m3224_mp4src_edit_list`): it plays, seeks, loops and
plays in reverse inside the edit, sends nothing once the decode time is past the edit's
end, and reports the edit's length as the duration.

`Mp4DemuxN` reports a track's frame rate as `timescale / delta` when every `stts`
entry codes the same sample delta, and `Rate::Any` when the deltas vary, the
table is empty (a fragmented init) or the rate falls outside the 1 to 240 fps
placeholder it negotiated. `mp4src` applies the same rule and announces it in a
`CapsChanged` before its first sample. A fragmented file has an empty `stts`, so
`mp4src`, `fmp4demux` and `Mp4DemuxN` read the first fragment's `tfhd`
`default_sample_duration` instead, and fall back to the `trex`
default when the `tfhd` has none. `fmp4demux` therefore announces its caps at
the first `moof` rather than at the `moov`. A fragment with no `tfdt` starts where
the previous fragment of its track ended: `fmp4demux` and `Mp4DemuxN` keep that
end across fragments and reset it on a flush.

`Mp4DemuxN` turns a video track's edit list into the `Segment` it sends ahead
of its samples. It starts at the `media_time` of the first
media edit, past any leading empty edits, whose delay is not applied. When
every edit after them is a media edit with a duration, each starting at or
after the end of the one before, the segment stops where the last one ends and
the demuxers cut the media between edits out of the timeline, as ffmpeg's mov
demuxer does: a sample after a gap moves back by the length of the gaps before
it, a decode time inside a gap moves to its start, and a sample whose pts is
inside a gap moves past the segment's stop. A video edit list whose edits go
back in the media (a QuickTime edit list used as a playlist) is laid out edit
after edit: each edit decodes from the keyframe at or before its first
presented sample and presents its media span at the edit's place on the movie
timeline, samples decoded only as references take pts past the segment stop,
and the tracks are interleaved by decode time. An audio track with such a list
is laid out the same way to the sample: each edit sends the frames its media
span touches plus the frame before them, whose decode only primes the overlap,
and `FrameTiming::start_discard_ns` / `end_discard_ns` tell the decoder how much
of the first and last frame falls outside the span (all of the priming frame).
An audio track with a list of any other shape keeps only the first media edit's
start. Every sample still goes downstream, because
the cut pictures can be references, and every video decoder drops each decoded
picture whose pts `Segment::presents` rejects:
before the start, or at or past the stop, the frames ffmpeg drops for the same
edit. The intra-only decoders (`mjpegdec`, `jpegxsdec`) skip the cut units
before decoding them. An audio track's segment takes the same start and stop,
trimming the encoder's priming and end padding, and Opus gets none, its
pre-skip being trimmed by `OpusDec`. When the edit of a file with sample
tables ends within one movie tick of the last sample's duration, the audio ends
on that duration, since a movie tick is often a whole millisecond. The stop is exact where ffmpeg keeps every
packet that starts before the edit's end. Raw PCM reaches no decoder, so the
demuxers cut its chunks to the segment themselves.
Every audio decoder cuts its decoded PCM to the segment by sample: a frame
that straddles the start loses the samples before it and takes the start as
its pts, a frame that straddles the stop ends there, and a frame wholly
outside is dropped. `Segment::kept_samples` does that arithmetic for all of
them.
An audio track with no edit list takes its segment from the file's iTunSMPB
tag instead, read in media timescale ticks (the core rate for implicit-SBR
HE-AAC, where ffmpeg and gst read it at twice that and start 53 ms late on the
Nero tone vector). `MpegAudioParse` derives the same kind of segment from the
LAME tag in an MP3's Xing or Info frame, with ffmpeg's rules: the start is the
first pts plus the encoder delay and libmp3lame's 529-sample decoder delay, and
the stop trims the padding only when the Xing frame count is present.

Which duration a reader reports depends on the layout, so `Mp4MuxN` writes both,
selected by the `fragmented` property, default `true`.

Fragmented is the streamable layout: `ftyp` and `moov` up front, a `moof` plus
`mdat` per fragment, empty sample tables and zero header durations. ffmpeg
derives such a file's duration by summing the `trun` sample durations and
applies an edit list only as a timestamp shift, so an Opus track reports the
media span with a negative `start_time` and `segment_duration` is written `0`,
the total being unknown when the `moov` goes out.

Progressive is the two-pass layout, the shape `matroskamux`'s `seekable` mode
has. Every sample is buffered, then `ftyp` plus a single `mdat` plus a `moov`
are emitted together at EOS, with real `stts` / `ctts` / `stss` / `stsc` /
`stsz` / `stco` tables, one sample per chunk ordered by decode timestamp, and
real `mvhd` / `tkhd` / `mdhd` durations. That is enough for ffmpeg to apply the
edit, so the reported duration is the trimmed presentation length exactly. The
cost is holding the movie in memory, so a live or long capture wants the
fragmented default. GStreamer spells this choice `fragment-duration = 0`, which
g2g already spends on "one fragment per access unit", so the layout gets its own
boolean rather than a silently redefined property.

The decode timestamp is the frame's own. `Mp4DemuxN` reads the source's `ctts`
and carries `dts_ns` beside `pts_ns`, so a reordered B-frame stream's
composition offsets survive a remux. A frame with no decode timestamp of its
own, or one past its PTS, which `ctts` version 0 cannot express, decodes when it
presents. A sample with no duration of its own lasts from the previous sample's
decode time, since a reordered stream's PTS deltas skip around.

A sample's own duration holds until the next sample's decode time disagrees with the
end of the track by over 1 ms, the precision of Matroska and FLV timestamps. The
duration then becomes the time to that next sample, as in ffmpeg and gst, so lost
frames leave a gap where the stream has it and sound stays beside its video. A sample
that already left in a fragment keeps its duration, and the next fragment's `tfdt`
has the right time. An Opus or FLAC packet without a duration has the length it states itself,
not the step from the packet before it (`m3316_mp4_opus_durations`).

A raw H.26x stream with B frames has no decode times. The parsers place each
picture's pts by its order count, with the first picture shown at 0, so the frames
coded ahead of it decode before 0. `h264parse`, `h265parse` and `h266parse` count
one frame period per access unit, less the reorder depth the SPS declares, and
leave the dts unset on the frames that fall before 0. No frame is held, and a
stream that does not reorder, or arrives with a pts or dts, is left as it is.
An H.264 field is an access unit of its own, so it counts half a frame period and
gets that as its duration. An H.264 SPS that declares no reorder depth only bounds
it by the picture buffer size at its level. When the second frame's pts is ahead of
its place in decode order, `h264parse` leaves the dts unset for one frame more than
that bound and measures the depth over those frames. A stream that opens in order
gets a dts from the second frame on, which never goes back when B frames start later.
gst's `h264timestamper` moves the whole stream later instead. Fragmented `mp4mux`
holds a reordering track until its first dts arrives (the reorder depth at most), or for an
undeclared depth until its second and third frames show that it does not reorder,
counts the opening frames back from it, and moves the track later by the time that
falls before 0. The track's edit list skips that delay, so the first frame
presents at 0. `composition_delay` in `compositiondelay.rs` is that arithmetic.
CMAF gets the same edit list, the form GPAC and Shaka Packager write under the
`cmfc` brand. Negative composition offsets, which `cmf2` and DASH-IF IOP 4.3's
bitstream switching sets need, start the video late in ffmpeg by the delay.
`dashsink` and `hlssink` count presentation time from the edit list's media time
(`TrackTimeline::presentation_time`), as those two packagers do, in the
`SegmentTimeline`, the `presentationTimeOffset`, the `sidx`, the Period starts and
the `emsg` times. An audio track's priming comes off the first segment the same way.
`mpegtsmux`, `mpegpsmux`, `flvmux` and `matroskamux` count each input from its
`Segment` start, so inputs on different timelines line up, as with the running time in
gst's muxers. `InputPriming` moves the frames, and the SCTE-35 splice times and `hlssink`'s
WebVTT cues move by the same time (`m3194_mux_input_timelines`). An input whose frames decode or present
ahead of its segment start moves every input later by that much, so none moves against
the others. The frames of an input that first arrives after a live file opened cannot
move the ones already written: its frames presented ahead of the output's time 0 are
dropped, as gst's `mpegtsmux` and `matroskamux` drop every frame ahead of its segment, and
`flvmux` writes them at the segment start, as gst's does (`m2930_ts_flv_opening_decode_times`).
The opening frames of reordered video that joins late wait until their decode times are
known or the live deadline passes, as those of the first tracks do
(`m3240_late_reordered_video`). One that decodes ahead of time 0 is written at 0.
Opus packets ahead of a stream's first timestamp wait for it and count back from it by their
own lengths, as in ffmpeg's demuxers. A packet that would start below 0 is dropped, and a
stream without any timestamp counts from its segment start (`m3319_untimed_opus`).

A later `Segment` counts too, such as the one at an `#EXT-X-DISCONTINUITY` or at a
loop. `FirstSegmentTimeline` in `mux.rs` moves the frames behind it onto the timeline
of the input's first `Segment`, by the difference of their running times, so every
input continues at the same time and the priming, edit list and codec delay come from the
first `Segment` alone. All muxers go through it, `mp4mux`, `avimux`, `oggmux`,
`mxfmux` and `splitmuxsink` included. A frame presented ahead of a later segment's
start is dropped, except in `flvmux`, and `oggmux` numbers it by its samples as every
other. A decode time never goes back behind the last one of the segment before, and in FLV and
MP4 a presentation time does not either, so audio that overlaps the end of the segment before is written
there. Audio in the other formats goes back by the overlap, as gst writes it
(`m3239_later_segments_in_muxers`). `dashsink` and `hlssink` take their segments' times from the
muxer ahead of them. A `Segment` that only lowers the start of the one in force changes
no frame of the first segment.

AVI has no timestamps, only one time slot per video chunk, so `avimux` gives a picture the
slot nearest its time. The slot length is the mean step between pictures without the gaps.
A few late pictures do not change it, and each takes the slot it was late for.
An empty chunk fills each slot without a picture, ahead of the first one too, as ffmpeg
writes them inside a stream. The times are sorted first, since AVI stores B-frames in decode order.
Late audio gets its start in `dwStart`, which ffmpeg reads and gst's `avidemux` ignores. A gap
inside the audio is not written (`m3312_avimux_timing`).

An audio track's priming in
Matroska becomes its `CodecDelay` instead.
`mpegtsmux` and `flvmux` count the opening frames back the same way
(`SharedCompositionDelay`). Neither format has an edit list, so every stream of the
file moves later by the longest of those delays, as ffmpeg does, and SCTE-35 splice
times with them. `mpegtsmux` output buffers have the pts without that delay, so
`hlssink` and `dashsink` cut and time their segments as before.
A track whose first dts is ahead of its `Segment` start gets the edit list too, so a
remux of B-frame video keeps its place against the audio.
The progressive layout sorts the track's pts instead, which also covers a stream
that has no dts at all.

A track whose first frame comes after its `Segment` start keeps that distance: its
first `tfdt` is later, or it has a leading empty edit in the progressive layout,
which the MP4 demuxers add to the track's timestamps.
When the media edit then starts inside an audio frame, that frame's
`start_discard_ns` is the audio ahead of the edit, and the decoder drops it, as
ffmpeg does (`m2928_mp4_delayed_audio_edit`).
The media edit of a progressive track starts at its first presented frame, and a
reorder delay ahead of that frame is part of the empty edit. ffmpeg drops the delay
when the media edit starts earlier.
Several tracks in one muxer count from the earliest one, as in gst's `qtmux`. With
`cmaf` each track counts from its `Segment` start, because the other tracks of the
presentation come from other muxers (`m2900_mp4_late_tracks`). `dashsink` starts its
first Period at the earliest audio or video, through `presentationTimeOffset`, so a
stream that joins a running pipeline late has no gap ahead of it.

Negative composition offsets move a track's presentation times up until the
most negative one lands on its decode time, as gst's `qtdemux` does with its
`cslg_shift`, and `Mp4DemuxN` moves the track's edit-list segment by the same
amount, so A/V sync holds. A progressive file takes the shift from its `ctts`.
A fragmented one takes it from the track's first `trun` and keeps it, so a
later fragment without reordering keeps its place where gst recomputes it per
`trun`.

Compressed audio negotiates with the `0/0` "unknown until parsed" caps, so
`Mp4MuxN` adopts the concrete channel count and rate from the runtime
`CapsChanged` a demuxer emits, while the `moov` is still unwritten. Without it a
remuxed audio track would declare a zero `mdhd` timescale.

### ONVIF metadata and start times in MP4

A `metx` track whose namespace is ONVIF's gives one XML document per sample as
`Caps::OnvifMetadata`, on `qtdemux`'s `d.meta_0` or with
`stream=onvif-metadata`. `decodebin` and `playbin` leave the track out. An entry
with a content encoding other than `xml` is skipped, as in gst.

The ONVIF export format's `cstb` box, in a `meta` behind the moov, gives the UTC
time of timestamp zero. With the `metadata` feature `Mp4DemuxN` attaches that
time plus the pts to every frame as `WallClockMeta`, so
`onvifmetadatacombiner` can match the documents to the video. A track takes the
entry with its own ID, or else the first one, which gst-plugins-rs writes for
track 0. A progressive file read from a seekable source waits for the box behind
the moov before the first sample goes out.

### AVC-Intra in MOV

The `ai12` to `ai5q` sample entries hold H.264 with start codes and in-band
parameter sets, and no `avcC`. The samples go on unchanged. The picture size is
the sample entry's, since class 50 stores 1440 or 960 columns.
### 3gppmux

`3gppmux` is `Mp4MuxN::three_gpp`: `mp4mux` with the `3gp6` brand of 3GPP
TS 26.244 release 6, compatible with `3gp6`, `isom` and `iso2`, the brands gst's
`3gppmux` writes. It writes a progressive file by default, as gst does, and
`fragmented=true` adds the `iso5` brand. It takes H.264, MPEG-4 Part 2, AAC,
MP3, AC-3, AMR and plain text (`tx3g`) and refuses the other codecs `mp4mux` takes.
An AMR-NB or AMR-WB track is a `samr` or `sawb` entry with a `damr` box. The box
is the one of the demuxed track's entry, or for `amrparse`'s frames a box that
allows every mode, with one 20 ms frame per sample. `mp4mux` refuses AMR, as gst's
does.
CMAF, encryption, image sequence and Dolby Vision properties are not on it.

### AV2 in MP4

The mapping is the AOM draft `av2-isobmff` at commit c695318, which can still
change. A sample is one temporal unit in an `av02` entry. The sequence header and
the other config OBUs go in `av2C` only, and the temporal delimiter, colour and
padding OBUs are left out, so a keyframe with a new sequence header starts a new
sample entry. The entry also has the `pixi` and `colr` boxes the draft requires:
`colr` is from the stream's colour OBU, else from the caps. Only a closed loop
keyframe is a sync sample. The demuxer puts the temporal delimiter back, the config
OBUs in front of the first unit, and the colour in the caps, which `dav2ddec` uses
when the stream has none.

Ten `svtav2enc` encodes decode byte-identical to `avmdec` after both the fragmented
and the progressive layout. No other AV2 demuxer has read the files.

### H.266 in MP4

`mp4mux` writes a `vvc1` entry whose `vvcC` (ISO/IEC 14496-15 11.2.4.2) carries
the VPS when the stream has one, the SPS and the PPS as complete arrays. The
record's profile, tier and level, and its constraint bytes, are copied from the
SPS profile_tier_level as coded. `constant_frame_rate` and `avg_frame_rate`
are written 0, unspecified. Samples are 4-byte length-prefixed and keep their
parameter sets, as ffmpeg's `vvc1` does. `qtdemux` and the fragmented MP4
readers take `vvc1` and `vvi1` entries and put the record's parameter sets in
front of a first unit that carries none.

### H.266 in MPEG-TS and Matroska

`mpegtsmux` writes VVC as stream_type 0x33 with each access unit in one PES,
and `tsdemux stream=h266` reads it back. The muxer writes no access unit
delimiter of its own, so a stream without them stays without them.
`matroskamux` writes `V_MPEGI/ISO/VVC`, the codec ID ffmpeg reads and writes,
with the `vvcC` record as `CodecPrivate` and length-prefixed blocks, and
`matroskademux` turns the blocks back into Annex-B and, for a track with a
default duration, derives decode times from the SPS reorder depth as it does
for H.264 and H.265.

### AV2 in Matroska

No Matroska mapping for AV2 is published. `matroskamux` writes `V_AV2`, the codec ID
libavm writes, with the body of the `av2C` box as `CodecPrivate` and the `matroska`
DocType. A block is one temporal unit without its temporal delimiter. The config and
colour OBUs stay in the block, since a track has one `CodecPrivate`.

libavm writes a record of another format, which the demuxer ignores, and puts the
units up to the next picture that is shown at once in one block, with that picture's
timestamp. `PacketDemuxer` splits such blocks for `matroskademux` and `ivfdemux` and
computes the other display times from the mean picture interval since the sequence
started. Millisecond timestamps make the times in the first such block wrong by up to
a millisecond per picture. It holds one-unit blocks until the same picture, so
both layouts get the same rising decode times and no timestamp moves.

### HEIF and AVIF image items

A HEIF or AVIF file (ISO/IEC 23008-12) has a top-level `meta` and no `moov`.
`qtdemux` emits its primary item as one keyframe at time zero, with `track-id`
set to the item ID, as GPAC's `mp4dmx` and ffmpeg's mov demuxer read items. Only
`hvc1`, `av01` and `grid` items are read. Their `iloc` entry can be version 0, 1
or 2, with construction method 0 (file offsets) or 1 (`idat`). The `hvcC`
parameter sets lead the Annex-B picture. The caps take their size from `ispe`,
colour from an `nclx` `colr`, and pixel aspect from `pasp`. `irot` and `imir`
become an `image-orientation` stream tag, and `clap` becomes the crop rectangle.
The parse fails for any other item type, for a protected item, for construction
method 2, and for an essential property outside that list and `pixi`, as the
standard requires.

A `grid` item (ISO/IEC 23008-12 6.6.2.3) comes out as its tiles, the items its
`dimg` reference names, as consecutive frames of one coded stream at time zero.
The caps describe one tile. The grid item's own `ispe`, `pasp`, `irot`, `imir`
and `clap` apply to the output picture, and its `colr` wins over the tiles'.
Each frame carries a `GridTile` meta with its raster index and the layout: rows,
columns, tile size and output size. The parse fails when the tiles differ in
type, size or decoder configuration, when there are more than 4096 of them, when
the `ImageGrid` rows times columns differ from the `dimg` count, when its output
size differs from the grid's `ispe`, and when the output leaves a whole column or
row of tiles outside it or reaches past the tiles. Tiles that share their bytes
cannot add up to more than the file. Decoders hand each input's meta to the
picture it decodes to in input order when inputs share a pts, so the tiles keep
their index through a decoder that delays its output.

`tilegridassembler` follows the decoder and joins the tiles into the output
picture, cutting the last column and row to the output size, the way ffmpeg's
command line stacks the tiles of its tile grid stream group. GPAC's `mp4dmx`
gives each tile its own stream and joins nothing. The element keeps a
picture's tiles until the last one arrives, then emits the picture with the
first tile's timing and meta, so a `clap` crop rectangle reaches the `videocrop`
after it. A frame without a `GridTile`, a tile out of order, a tile whose caps
size differs from the layout, a layout that does not cover its output, a tile
size that splits chroma samples, and an end of stream mid-picture fail the
stream. It needs the `metadata` feature.

`tilegridsplitter` is the reverse, ahead of the encoder: it cuts each raw picture
into tiles of `tile-width` by `tile-height` (512 by default, 64 at least as MIAF
asks), one frame per tile in raster order, each with its `GridTile`. A tile that
reaches past the picture repeats the last column and row there. Both elements take
the tile geometry from `TilePlane`. Every tile has the picture's timestamp. A tile
size that splits chroma samples, or needs more than 256 rows or columns, is
refused. The encoder has to code each tile as a keyframe, with `gop-size=1` on
`nvenc` or `max-key-frame-interval=1` on `av1enc`.

The `decodebin` hook reads the same `meta`, so a bare `filesrc ! decodebin`
plugs `qtdemux stream=h265` or `stream=av1` for the item, then
`tilegridassembler` for a grid and `videocrop` for a clean aperture. The hook
reads only the `meta` box, so the `ImageGrid` itself is read in `qtdemux`.
An image sequence (`avis`, `msf1`) is a `pict` track in a `moov`, which
`qtdemux` reads as a video track, so the primary item next to it is not read.

`heifmux` writes one HEVC or AV1 keyframe as item 1, the way `MP4Box -add-image`
and ffmpeg's avif muxer lay it out: `ftyp`, then a `meta` with `hdlr`, `pitm`,
`iloc`, `iinf` and `iprp`, then the `mdat`. The item has the essential `hvcC` or
`av1C`, then `ispe` from the caps size, `pixi` from the sequence parameters, an
`nclx` `colr` from the caps colour, and `pasp` when the caps give a pixel aspect.
The VPS, SPS, PPS and access unit delimiters stay out of an HEVC item. The brands
are `heic` for the Main and Main Still Picture profiles, `heix` for the others,
and `avif`, `mif1` and `miaf` for AV1. The file goes out at Eos, and a second
frame fails the run.

When the first frame has a `GridTile`, `heifmux` writes a `grid` item instead. Item
1 is the grid and the primary item, with the output size in its `ispe` and an
`ImageGrid` payload in the `mdat`. Its `dimg` reference names the hidden `hvc1` or
`av01` items after it, one per tile, which share one decoder configuration, `ispe`,
`pixi` and `colr`. `pasp` is on the grid only. Tiles go by arrival, because an
encoder with lookahead gives a frame the meta of a later input. An incomplete grid,
a frame past the last tile, tiles of another size than the grid's, more than 4096
tiles, and tiles whose decoder configurations differ fail the run.

`mp4mux image-sequence=true` writes an image sequence: the progressive file
with its one H.265 or AV1 track under the `pict` handler, with a `ccst` in the
sample entry holding ffmpeg's values. The first access unit also becomes the
primary item, as ffmpeg's avif muxer writes it, because the `mif1`, `heic`,
`avif` and `miaf` brands require one. The item is written by `heifmux`'s item
writer, in its own `mdat` after the `meta`, so the file is `ftyp`, `meta`,
`mdat`, then the track's `mdat` and `moov` as `faststart` orders them. The
brands are `avis` major with `avis`, `avif`, `msf1`, `iso8`, `mif1` and `miaf`
for AV1 (ffmpeg's set without its profile brand), and
`hevc` major with `hevc`, `heic`, `msf1`, `iso8` and `mif1` for HEVC Main, or
`hevx` and `heix` for the other profiles. A fragmented layout, a second input,
another codec and a mid-stream sample entry change are refused.

## H.265 tiles

`h265tilesplit` is GPAC's `tilesplit`: one H.265 stream in, the tile base on
port 0 and one stream per tile on the later ports, in raster order. GStreamer
has no equivalent. `tile-drop` lists tiles to leave out, `tilesplit`'s
`tiledrop`, and the tiles kept then take the ports in raster order. A list set
while running applies at the next keyframe and must keep the same number of
tiles. The port count comes from the linked branches, and a stream whose PPS has
another number of kept tiles fails with `PortCountMismatch`. Each slice
segment goes to the tile holding its `slice_segment_address`, and every other
NAL unit, parameter sets and SEI included, goes to the base, as GPAC splits
them. A picture where some tile has no slice starting at its first coding tree
block fails the push, because one of its slices crosses a tile edge. Tile ports
carry `VideoCodec::H265Tile` at the tile's size, which no decoder accepts. Every
output takes the access unit's timing and keyframe flag. As in GPAC, nothing
checks that the tiles are motion-constrained, so a tile decodes alone only from
an encoder that keeps motion vectors inside the tile (kvazaar's
`mv-constraint=frametilemargin`, which `tools/h265-tiles-fixture.sh` uses).

The tile grid follows H.265 6.5.1 (`h265parse::H265TileGrid`), with uniform or
explicit column widths and row heights, and refuses a layout that leaves a tile
without a coding tree block.

`mp4mux` writes the tiles as ISO/IEC 14496-15 clause 10 lays them out. The tile
base is `hvc2` with a `tref/sabt` naming the tile tracks in pad order, and each
tile is `hvt1` with a `tref/tbas` to the base and a `trif` entry, in an `sgpd`
version 2 whose default group covers every sample, giving the tile's region.
A file with tile inputs takes exactly one H.265 input as the base. The region
is read from the tile's first slice against the base's parameter sets, so a
tile track waits for the base's first access unit. The base's sync samples come
from the frame's keyframe flag, because its samples hold no slice. The `trif`
states `independent_idc` 1, no dependency on other tiles of any picture, for a
tile that the base's first keyframe lists alone in a motion-constrained tile sets
SEI, or for every tile when that SEI makes each tile a set.
Otherwise it states 2, no dependency on the picture's other tiles, where GPAC
always writes 1. kvazaar writes no such SEI. GPAC 26.07's
`MP4Box -info` reads both layouts, and `gpac -i x.mp4 tileagg @ ffdec @ -o
x.yuv` decodes them to the frames ffmpeg decodes from the source. ffmpeg reads
neither, as with GPAC's own tiled files.

`Mp4DemuxN` reads a tile set back as one H.265 stream, as GPAC's `tileagg` does,
and lists no stream for an `hvt1` track. A tile track is tied to its base by its
`tref/tbas`. An `hvc2` track no tile refers to is skipped. A base sample waits in
`mp4tileset::TileSets` until every tile track has delivered its samples past the
same decode time, for ten seconds of media at most, which is `tileagg`'s
`ttimeout`. A fragment whose `tfhd` has the duration-is-empty flag counts as
delivered, so a sender can state that a tile is missing. `h265tilejoin` then
orders the slices by tile and address, whatever track they came from, and keeps
the base's suffix SEI after them. Extractors (NAL type 49) and aggregators are
refused. An encrypted tile set, whose `encv` entries have `hvc2`, `hev2` or `hvt1` in
their `frma`, is decrypted track by track before the tiles are joined. GPAC encrypts
the tile samples whole and the base's by subsample (`m2932_encrypted_hevc_tiles`).

A tile of the grid with no slice, because `tile-drop` lists it or its track is
missing, gets a grey intra slice from `h265greytile`. `tileagg` leaves the
slice out, and ffmpeg then decodes no picture at all when tile 0 is missing and
damages the tile before the gap otherwise. The grey slice repeats the
header fields that must match across a picture, order count and reference sets
included, from a slice that is present, and codes every block without a residual,
so each sample is half the range. The picture hash SEI is removed with it, since
it covers the source's samples. `tile-drop` changes apply at a keyframe, because
a tile added back earlier would predict from grey. A picture with no slice left
is not emitted. Wavefronts, separate colour planes and a tile that starts with a
dependent slice segment are refused when a tile is missing. On ten and twelve
frame kvazaar streams (sizes off the block grid, B pictures, lossless, transform
depth 2) ffmpeg reports no error with one to three tiles dropped, the kept tiles
match the source, and GPAC's own tiled file gives the same result
(`m2867_mp4demux_hevc_tiles`). NVDEC on an RTX 3090 decodes the fixture without
tiles 0 and 3 to the same samples as ffmpeg.

## Channel count negotiation and audioconvert

An audio decoder fixates its output caps even when a demuxer only knows the
channel count once it parses the stream. It advertises `PcmS16Le` at a concrete
rate with the `ANY_CHANNELS` placeholder, fixated to stereo for the negotiated
edge, and the real count arrives via a `CapsChanged`. `OpusDec` rebuilds libopus
for it, since the decoder is per-channel-count. A decode-to-PCM line therefore
negotiates before the count is known.

`vorbisdec` labels its PCM with the Vorbis I layout for the channel count
(`vorbis_layout`, shared with `opusdec` mapping family 1). symphonia already
permutes Vorbis order into that layout's interleave order, so no reorder happens
in g2g.

`AudioConvert` is caps-driven like `AudioResample`: a bare `audioconvert` takes
its output format and channel count from a downstream capsfilter, such as a mono
`channels=1` pin, and otherwise passes the input through. Its channel mixing is
position-aware for multichannel, meaning either side above 2. Speaker positions
come from `g2g_core::ChannelLayout::default_for`, the per-count layout
convention taken from the ffmpeg default-layout table, which is the order the
decode path interleaves. The mix matrix applies the ITU BS.775-style
coefficients: center and surrounds fold at 1/sqrt(2), back center at 0.5 into
each front, LFE is dropped, and the result is normalized against clipping. It is
verified coefficient for coefficient against ffmpeg's default rematrix. Upmix
places each input at its own speaker and leaves the rest silent. Counts past the
layout table, above 8, fall back to the layout-agnostic round-robin fold so no
channel is silently dropped.

`interleave` and `audiointerleave` make input pad `i` channel `i` of the output, with the
PCM shape set by `format` and `rate`, since a fan-in declares its output before its pads
negotiate. `interleave` joins the pads by sample count, so it takes no notice of a `Gap`. `audiomixer` and `audiointerleave`
play only the samples inside an input's segment. `audiointerleave` puts each
buffer at its running time, from 0: a pad that starts late is silent until then, and a
timestamp more than `alignment-threshold` (40 ms) off the sample count moves the pad once
it has been off for `discont-wait` (1 s), as in gst. It sends `output-buffer-duration`
(10 ms) at a time, once every open pad has delivered it (`m3066_audiointerleave`).

## ReplayGain analysis

`rganalysis` measures as the ReplayGain 1.0 specification does: two filters, the
mean power of 50 ms windows with the channels averaged, and the level 95% of the
way up the sorted windows. The levels are counted in 0.01 dB steps, so memory
does not grow with the track. The gain is measured from the original proposal's
`ref_pink.wav`, whose level the proposal defines as 83 dB.

The coefficients in `loudnessfilter.rs` are computed from the proposal's 80 dB
equal loudness curve. The curve is inverted around 70 dB, interpolated linearly
in amplitude on 513 points from 0 Hz to half the sample rate with each curve
point rounded down to a grid index, and fitted with a 10th order IIR filter by
the modified Yule-Walker method (Friedlander and Porat, 1984). A 2nd order
Butterworth high pass at 150 Hz follows. At 48 and 44.1 kHz this gives the
specification's coefficient tables to 1e-10. The curve ends at 140 dB at half the
sample rate, 115 dB for 32 kHz.

The specification says that filters for other rates must keep the same response,
so from 24 kHz down the fit is to the response of the 44.1 kHz filter, which it
follows within 0.15 dB. The gains there differ from GStreamer's, by up to 0.25 dB on
speech and noise, 0.8 dB on music and 1.8 dB on single tones.

An end of stream ends a track. The element keeps the album's levels from one run
of a pipeline to the next, and `num-tracks` ends of stream finish the album.

## MPEG-H 3D Audio

MPEG-H has two caps formats, `AudioFormat::MpeghMhas`
(`audio/x-mpeg-h,stream-format=mhas`) and `AudioFormat::MpeghRaw`
(`stream-format=raw`). `Caps::Audio` has no field for a codec config, and
`mpeghuimanager` takes only MHAS, so the carriage is part of the format and a raw
stream fails at negotiation.

MP4 `mhm1` sample entries carry MHAS and `mha1` entries carry raw access units,
with the `mhaC` box holding the decoder config. `fmp4` reads both, and
`Mp4DemuxN` sends the whole `mhaC` box as a frame ahead of the first `mha1`
sample. `mpeghdec` hands that box to the library as the config and decodes the
raw access units after it. `mp4demux` names the pads `mpegh` and `mpegh-raw`.

MPEG-TS carries MHAS under stream_type 0x2D (`TsStream::Mpegh`). A PES packet
does not line up with access units, so `MhasFramer` (`mhas.rs`) splits the
stream into access units. An access unit ends at the next packet with a label of
16 or lower after a FRAME packet, or at a FRAME packet that ends the buffer.
mpeghdec needs a distinct timestamp on each access unit. A PES pts stamps the
first access unit that starts in it, and each later one is 1024 samples after
the previous, the only frame length mpeghdec decodes. In a stream without
timestamps, `mpeghdec` times the access units the same way from 0.

`mpeghdec` renders to the CICP speaker layout `target-layout` names, 6 (5.1) by
default, as interleaved `PcmS32Le`. The CICP layouts with only the
`ChannelPosition` speakers (1 to 6 and 9 to 12) carry a named `ChannelLayout`,
and CICP 12 (7.1) moves the side pair behind the rear pair, since mpeghdec
outputs the side pair first. Layouts with wide or height speakers decode in
mpeghdec's order with `ChannelLayout::UNSPECIFIED`. Every property and default
matches gst's `mpeghdec`: `target-ref-level` -24 LKFS, `drc-effect-type`
general, both DRC factors 1.0, `album-mode` off. A new `target-layout` applies
when the next stream opens the decoder.

The library outputs samples behind its input, so `mpeghdec` keeps a new `Segment` until
the first access unit after it is decoded. A step of more than 200 ms in the timestamps,
where the library drops the samples it has, or a new `mhaC` drains the decoder first
(`m3052_mpeghdec_segment`).

`mpeghuimanager` sits between the demuxer and `mpeghdec`, takes MHAS, and
inserts the user's settings into each access unit as UI packets. Each
`action-event` property write queues an ActionEvent XML string. Events stay
queued until the stream has an audio scene, then each posts
`BusMessage::MpeghUiEventResult` with the library's error code when it fails.
Every new AudioSceneConfig posts `BusMessage::MpeghUiConfig`, and `config`
reads back the latest one. `input-persistence` and `output-persistence` are
the library's settings memory as base64, so an application restores the user's
choices across sessions. An invalid `input-persistence` raises instead of
starting empty. A frame the library cannot update, one over 64 KiB, one before
the first config, or one an upstream UI manager already updated, passes through
unchanged, as in gst.

The tests compare against Fraunhofer's `mpeghDecoder` CLI, run with
`-rl 96 -dse 6 -db 127 -dc 127 -dam 0` to match the element defaults, since the
CLI defaults to no DRC effect. Stereo, 5.1 and `mha1` decode match it in the top
24 bits of each sample. `mha1` is compared over the edit list range only,
because g2g applies the `elst` and the CLI does not. Fraunhofer's test streams
are CC BY-NC-ND, so `tools/mpegh-fixtures.sh` downloads them and the tests skip
without them.

## FLV

`g2g-plugins::flv::FlvDemuxer` parses the flat FLV tag stream on
`Caps::ByteStream{Flv}`: the "FLV" header, then `PreviousTagSize` and tag pairs,
each tag's 11-byte header framing its body. `FlvDemux` forwards the H.264 (AVC)
video and AAC audio media access units with their millisecond timestamps, PTS
from the video tag's signed composition-time offset and DTS from the tag header,
selected per `FlvStream`, `h264` or `aac`, defaulting to h264, like `TsDemux`.

The sequence-header tags are the codec-config side channel. The parser retains
the `AVCDecoderConfigurationRecord` and `AudioSpecificConfig`, and the element
uses them the way the MP4 demuxers do: re-framing the AVCC access units to
Annex-B honouring the `avcC` NAL length-prefix width, with the SPS and PPS
prepended in-band to the first access unit, and again where a later tag changes
them, ADTS-framing the raw AAC so the
audio is self-describing, and announcing the concrete channel layout and sample
rate via `CapsChanged`. Both extracted elementary streams therefore decode
standalone, validated against the ffmpeg oracle in both directions in the CI
conformance job. The `onMetaData` script tag posts as bus tags. The container is
auto-detectable through `typefind` "FLV" and `filesrc bytestream-format=auto`.

The FLV muxer is `flvmux`, `g2g-plugins::flv::FlvMuxer` plus the `FlvMuxN`
element, registered only as a fan-in muxer, so one input link builds it too. It
captures the decoder config in-band from the first access unit, parameter sets
from the IDR and the first ADTS header, and writes it as the track's
sequence-header tag, re-framing video Annex-B to AVCC with keyframes flagged from
the IDR NAL and audio de-ADTS'd. FLV tag timestamps are decode times, so frames
interleave by DTS: a B-frame stream's first frame decodes before the audio its
presentation time follows. FLV timestamps are 32-bit milliseconds, and they count
from the first frame written, as in gst's `flvmux`. The header flags name only the tracks the pads
carry, so a single-track `flvmux` output is a playable FLV, which is what
`RtmpSink` publishes. `PreviousTagSize0` follows the header and each tag is
followed by its own size, so the file ends with the last tag's size: gst's
`flvdemux` drops a last tag with no size after it. The `onMetaData` tag always
carries a `duration`, written as 0 and overwritten once every input has ended
with a `PipelinePacket::Overwrite` that `filesink` applies by seeking back, as
gst's `flvmux` does. The duration runs from the first frame's PTS to the latest
frame end, so a source that leaves frame durations at 0 comes out one frame short.

PCM goes out as sound format 3, U8 or S16LE by the sample-size flag, as gst
writes it. ffmpeg writes format 0, and the demuxer reads both. The 2-bit rate
field holds only 5512, 11025, 22050 or 44100 Hz, so `flvmux` refuses PCM at
any other rate, as gst does. ffmpeg instead writes the nearest lower rate, and
the file plays back at that wrong rate. A-law and mu-law run at 8 kHz, with the
5.5 kHz rate bits both ffmpeg and gst write. Readers ignore those bits for
G.711. The demuxer's PCM pads take the probed tag layout, since a PCM wildcard
rate does not fixate.

`RtmpPublisher` sends media only after `onStatus` `NetStream.Publish.Start`. An
`_error` reply to `connect` or `createStream`, or an `onStatus` at level `error`,
returns a `PublishRefusal` with the server's code and description, which
`rtmpsink` logs and reports as `NetworkFailure::Connect`. `rtmpsink`'s `extra-connect-args` takes gst rtmp2sink's
`conn=type:data` items, split on `conn=` so a string keeps its spaces, plus the
objects and named values librtmp has and gst refuses. They are encoded as AMF0
values after the connect object.

`rtmpsink` answers Adobe and Limelight (llnw) auth as gst rtmp2sink and ffmpeg
do, with one new connection per step. In `authmod=auto` the first refusal's
`code=403 need auth` names the mode. The next `connect` appends
`?authmod=..&user=..` to `app` and `tcUrl`, and the `reason=needauth` refusal
supplies the salt and opaque (Adobe) or the nonce (llnw) hashed into the answer.
A second challenge after the answer fails the publish. Credentials come from
`username` and `password`, or from the location's `user:pass@` when it has one.
`rtmpauth.rs` holds the exchange, and a test server in `rtmp.rs` checks the
answers gst rtmp2sink and ffmpeg send.

### Enhanced RTMP

Enhanced RTMP v2 audio tags have sound format 9: the low nibble is a packet type,
and a fourcc names the codec. Packet type 5 is multitrack. Its next byte gives the
multitrack mode (one track, many tracks of one codec, or many tracks each with its
own fourcc) and the inner packet type, and each track carries a one-byte track id,
with a 24-bit size when the tag holds several. `FlvDemuxer` reads all three modes
for AAC (`mp4a`), MP3 (`.mp3`), Opus (`Opus`), FLAC (`fLaC`), AC-3 (`ac-3`)
and E-AC-3 (`ec-3`), and skips other fourccs. It keeps each track's
sequence start by track id, and each `FlvUnit` has a `track_id`, 0 for legacy
tags. Opus's sequence start is its `OpusHead`, FLAC's the 34-byte STREAMINFO
body, and AC-3's and E-AC-3's are empty. `flvdemux` leads an Opus stream with the `OpusHead`
and a FLAC stream with a native `fLaC` header built around the STREAMINFO, the
in-band convention the other demuxers follow, and reads the AC-3 and E-AC-3 layout from the
first frame's header. Multichannel config packets (packet type 4) are skipped.

`eflvmux` is `FlvMuxN` in multitrack mode, after gst 1.28's element of that name.
Its `audio` pad writes legacy tags as track 0, and `audio_N` writes one-track
multitrack tags as track N. This is the layout gst's `eflvmux` and ffmpeg 8 both
write. Muxers do not see pad names, only the parsed `PadRequest`, so `eflvmux`
places `audio_N` at input N and video last, and track ids therefore run below the
input count. gst's `flv-track-mode` pad property on `audio` and `video` is
flattened into the element properties `audio-flv-track-mode` and
`video-flv-track-mode`: `multitrack` writes one-track multitrack tags with track
id 0, `non-multitrack` single-track ex-header tags, and `legacy`, the default,
legacy tags for every codec that has a legacy id. Sequence starts are written
video first, as gst does, since ffmpeg numbers streams in the order their first
tags arrive. `m2777_eflvmux_track_mode` checks each mode's sequence starts
against the bytes gst writes and ffmpeg's decode of both streams.

Opus, FLAC, AC-3 and E-AC-3 have no legacy sound format, so on `audio` they go as
single-track ex-header tags, as ffmpeg writes them, and `flvmux` refuses them.
Their sequence start carries the stream's `OpusHead` (for a fresh encode, one
with libopus' lookahead as pre-skip) or the STREAMINFO of its leading `fLaC`
header, and AC-3 and E-AC-3 write none. No multichannel config tag is written, because
ffmpeg takes the channel layout from the codec. `m2775_enhanced_flv_audio`
checks that ffmpeg decodes `eflvmux` remuxes of ffmpeg's files, one track and
three, and a `flvdemux ! matroskamux` remux, to the same samples as the source.
gst 1.28's `flvdemux` and `eflvmux` carry no Opus, FLAC, AC-3 or E-AC-3.

Enhanced RTMP video tags set the top bit of the first byte. The next three bits
are the frame type, the low nibble a packet type, and a fourcc names the codec.
`FlvDemuxer` reads `avc1`, `hvc1`, `av01` and `vp09`, in single-track tags and in
multitrack tags (packet type 6, the same layout as audio), and skips ModEx
prefixes (packet type 7, in audio tags too). It keeps each video track's decoder
config record by track id. `flvdemux` leaves H.265 in Annex-B with the `hvcC`
parameter sets in band, AV1 as OBUs with the `av1C` config OBUs leading the
first frame, and VP9 frames as stored. `m2773_enhanced_flv_video_demux` decodes
ffmpeg's single-track files and both tracks of a gst `eflvmux` file (legacy H.264
plus multitrack `hvc1`) to ffmpeg's framemd5.

`eflvmux` writes H.265, AV1 and VP9 on its `video` pad as single-track ex-header
tags, the layout ffmpeg writes (gst writes H.265 there as legacy codec id 12,
which is not Enhanced RTMP). A `video_N` pad writes one-track multitrack tags as
track N, H.264 as `avc1`, the layout gst writes. `video` is the last input and
`video_N` sits N inputs before it, so a video input's track id is the number of
video inputs after it. The sequence start carries the `avcC`, `hvcC` or `av1C`
record, or for VP9 the whole `vpcC` box payload, and samples are stored as MP4
stores them (`fmp4mux::video_sample`). These codecs need std, because the record
and sample helpers live in the std-gated MP4 muxer modules. `flvmux` refuses them,
as gst's `flvmux` does. `m2774_eflvmux_enhanced_video` remuxes the fixtures
through `eflvmux` and checks ffmpeg's decode against their framemd5, and gst's
decode of a multitrack `hvc1` track. gst's `flvdemux` reads no AV1 or VP9 FLV,
ffmpeg's own included.

`FlvDemuxN` is the multi-output FLV demuxer. Each port is an `FlvStream` and a
track id, and it shares the per-stream conversion (`StreamEmitter`) with
`FlvDemux`, which reads track 0. `flvdemux name=d` with several refs builds it:
behind `filesrc` the file is probed, video first and then audio by track id, so
`d.audio_1` is the second audio track. Behind `rtmpsrc` each port takes the
stream its consumer accepts, and an `audio_N` or `video_N` ref reads track N. The
`DemuxCapsSelectHook` receives the pad requests for this.

This is validated against ffmpeg 8.1 and gst 1.28 in both directions. A checked-in
ffmpeg two-track file demuxes per track (`m2137_eflv_multitrack`), and an
`eflvmux` file round-trips byte-exact. By hand, ffprobe and gst `flvdemux` each
read both tracks of an `eflvmux` file, and g2g reads gst's `eflvmux` output. Over
RTMP, ffmpeg publishes two tracks into `rtmpsrc ! flvdemux` and `eflvmux !
rtmpsink` publishes two into an ffmpeg listener (`rtmp_ffmpeg_interop`, ignored).

With MP4 through `Mp4Src` and `Mp4Sink`, MPEG-TS, Matroska/WebM, Ogg and FLV,
the demux and mux coverage spans the major containers.

## MPEG program stream

`mpegpsdemux` on `Caps::ByteStream{MpegPs}` is the `.mpg` and `.vob` read path,
covering VCD-era MPEG-1 program streams and DVD MPEG-2 ones through one element.
`g2g-plugins::psdemux::PsDemuxer` syncs to pack headers, `00 00 01 BA`, in both
the MPEG-2 `01`-marker layout with its stuffing and the flat 8-byte MPEG-1 one,
and reads the PES packets between them. A stream that ends without a single pack
header was not a program stream, so `PsDemuxer::flush` fails it with
`CapsMismatch`. `PsDemux` and `PsDemuxN` wrap it with a
`PsStream` selection of `Mpeg2` and `H264` video, `Mp2`, `Aac`, `Ac3`, `Dts` and `Lpcm`
audio, and `SubPicture`. Two things make it unlike `TsDemux`.

### Stream discovery

There is no PAT or PMT. A stream is identified by its PES `stream_id`,
0xE0..=0xEF video and 0xC0..=0xDF audio, and, for the `private_stream_1` 0xBD
that DVD carries AC-3, DTS, LPCM and subpictures on, by the substream id byte opening
its payload. AC-3 uses 0x80..=0x87, DTS 0x88..=0x8F, LPCM uses 0xA0..=0xA7 and subpictures use
0x20..=0x3F. Streams are discovered by observing packets, so the
`playbin` and `decodebin` probe hooks report what the probe window has actually
shown rather than reading a table, and MPEG-2 geometry comes from the video's own
sequence header, `00 00 01 B3`, which the demuxer parses to fix the video caps
via `CapsChanged`.

The codec behind a video or audio `stream_id` comes from the program stream map,
start code 0xBC, where the file has one: H.264, MPEG-1/2 video, MPEG audio and
ADTS AAC. A stream the map gives any other type is not forwarded, and `decodebin`
names it. Without a map every video id is MPEG-2 and every audio id is MPEG audio,
as in gst. ffmpeg writes no map, so gst and g2g both take H.264 in its program
streams for MPEG-2. A map with a length past the end of its packet is ignored, its
CRC is not checked, and it stays in force across a seek, since gst's `mpegpsmux`
writes it once at the start. Units framed before a map changes their stream's codec
are dropped.

DVD LPCM takes its rate, channels and bit depth from the private substream
header. The demuxer uses the first access unit pointer to place the PES
timestamp, carries incomplete packing blocks across PES packets, and emits
interleaved S16LE or S24LE. It pads 20-bit samples at the low end to preserve
their amplitude and sends new caps before samples whenever the layout changes.

A selection forwards only the first stream of its codec the parser has seen, so
a second audio language never interleaves with the first. That is the stream
ffmpeg's `-map 0:a:0` picks. A `PsDemuxN` stream selection names any one stream
by its collection id. `TsDemux` follows the same rule in PMT order. A selection
made before its streams are known, right after a seek for example, waits for the
PMT in `TsDemuxN` and for the first packet of each stream it names in `PsDemuxN`.

PTS and DTS go through the `TimestampExtender` `tsdemux` uses, so they keep rising
over the 33-bit wrap.

### Access unit reframing

A PES payload is not an access unit. A program stream cuts its packets on sector
boundaries with no regard for picture boundaries, so one packet can hold the
tail of a picture and the head of the next, and feeding those to a decoder
verbatim desynchronizes it. The demuxer reframes the video on its own start
codes, a unit running from one picture header, with any sequence or GOP header
opening it, to the next. H.264 goes through the `AccessUnitFramer` that `h264parse`
uses. A PES timestamp names the first access unit commencing
in its packet and stamps exactly that unit. That is the job an elementary-stream
parser does for the other codecs, kept here because it is program-stream
specific and MPEG-TS needs none of it. MPEG audio, AAC and AC-3 are self-syncing and are
grouped per timestamped packet instead, matching what `TsDemux` emits.

### Timestamp synthesis

A DVD stamps about one PES packet per GOP, so most pictures arrive with no
timestamp of their own. Carrying the last stamp forward would give a dozen
frames one shared PTS, which a pacing sink plays as a burst then a freeze, so
the demuxer synthesizes each unstamped picture's PTS as
`gop_base + temporal_reference * frame_period`. The picture header's
`temporal_reference` is its display index within the GOP, so the arithmetic
stays exact across B-frame reordering, a real PES PTS re-anchors the base so
drift never outlives a GOP, and an unstamped GOP header advances it by the span
of the GOP just closed. Unstamped DTS advances one frame period per picture in
coded order.

### Subpictures

Subpicture units span several PES packets and declare their own total size in
their first two bytes, so they are reassembled by size, bounded by the 16-bit
maximum that size field can state, and stamped with the opening packet's PTS and
the unit's own hide time as duration. A program stream carries no palette, so
the pad opens on a synthesized `.idx` holding only the video's `size:` line and
`VobSubDec`'s default palette renders the cues, see
[text.md](text.md).

Out of scope: DTS substreams.

### mpegpsmux

`mpegpsmux` (`g2g-plugins::psmux::PsMux`) writes an MPEG-2 program stream from
MPEG-2 and H.264 video with MP2, MP3, AC-3 and ADTS AAC audio. Access units are
interleaved by decode time as in `mpegtsmux`, with the same shared composition
delay. Every PTS and DTS is written 100 ms later than its input, and the SCR
runs on the input clock.

A pack is at most 2048 bytes and has one PES packet. The system header and the
program stream map go into the first pack, into the first pack of each video
keyframe, and at least every 100 ms. Video uses stream ids from 0xE0, MPEG audio
and AAC from 0xC0. AC-3 uses DVD's `private_stream_1` substreams from 0x80 with
the frame count and the pointer to the first frame. The stream map has no entry
for it, since a map entry names a `stream_id` and all AC-3 streams share one.
The last input's end writes the program end code.

## IV8

`iv8demux` on `Caps::ByteStream{Iv8}` reads IndigoVision 8000 files, which
often carry a `.mpg` name. The `filesrc` extension check corrects that to `Iv8`
when the header starts with the six bytes ffmpeg's probe matches. Each packet
is a 16-byte big-endian header (type, size, flags, packet number, 90 kHz PTS,
four unknown bytes) and a payload of `size - 12` bytes. Type 257 payloads join
into one MPEG-4 Part 2 frame until a packet sets flag `0x80`, and the frame
takes the PTS of its first packet. Other types are skipped. A size with no
payload fails with `CapsMismatch`, and so does a frame past 16 MiB. At end of
stream a cut video payload is emitted with the bytes that arrived, and a cut
header drops the unfinished frame, both as ffmpeg does.

## MXF

`MxfDemuxN` (`mxfdemux`) on `Caps::ByteStream{Mxf}` has one port per essence
track. `playbin`, `decodebin name=d` and a named `mxfdemux` reach it through the
uridecodebin hooks, which read the tracks from the header partition in the
file's first 4 MiB. The tracks are those of the source packages the essence
container data links to, or of every source package with a descriptor when
there is none: timeline tracks with a non-zero track number, each matched to the
sub-descriptor whose `LinkedTrackID` names it. Byte 13 of the descriptor's
essence container label gives the codec: MPEG ES (H.264 when the picture coding
label is one of the AVC profiles, MPEG-4 Visual for its coding label, MPEG-2
otherwise), D-10, AVC, JPEG 2000, VC-3 (`DnxHd`), ProRes (the variant from the
picture coding label), A-law, and PCM (16, 24 or 32-bit from `QuantizationBits`). A
WAVE descriptor under Avid's private container label is PCM too. The hook names
every other essence to `decodebin`, which
fails with no decoder for it. A run-in of under 64 KiB before the header
partition is skipped. Partition offsets in the random index pack count from the
header partition, so the demuxer adds the run-in to them. A KLV key is either a
SMPTE UL, starting with `0x06`, or a UUID with swapped halves, starting with
`0x80` to `0xbf`, as Avid keys its private header sets. The picture size is the
display size, falling back to the stored size, which is padded to whole
macroblocks, and doubled for separate or mixed fields. The source clips of the material package are not
applied, so a file plays its whole essence.

`MxfDemux` is `MxfDemuxN` with one port, the element a bare `decodebin`,
`uridecodebin` and `edlsrc` build by name. `g2g-discover` plugs `MxfDemuxN`
with a port per track instead, so it lists every track. `MxfDemux`'s `stream`
property names the essence (`h264`, `jpeg2000`, a ProRes profile, `S24LE`, ...)
and `track-number` picks one track among several of that essence. The port
negotiates placeholder caps for the stream and takes its track from the header
metadata once it has read it, failing the run when no track matches. The
`mxf_primary_stream` hook pins both properties for each track it reads from the
file's first 4 MiB, video first. Since a one-port element is never queried for
its duration, `MxfDemux` posts `DurationChanged` on the bus itself.

When the run parks its source, the demuxer reads the last 250 kB through a byte
seek (`TailRead`) to find the random index pack. It collects the index segments
and first essence positions from the listed partitions in the tail, then probes
the earlier partitions by byte offset. Each probe stops at the first essence
key or the end of the partition. An index pack larger than the initial tail
gets a second read from its start, up to 64 MiB. Once the index is loaded,
the demuxer rewinds and emits each essence KLV as it arrives. Without a parked
source it holds the file for an index pass at `Eos`, then emits it in 64 KiB
pieces as if it were streamed. An index stream offset maps to the partition
with the matching `BodySID` and the largest `BodyOffset` at or below the offset.
The byte count begins at the first essence key, or after that key and length
for clip-wrapped and OP-Atom essence. A segment of constant-size edit units with an `IndexDuration` of
0, as ffmpeg's OP-Atom muxer writes, covers the whole essence.

Uncompressed pictures are `Caps::RawVideo` at the stored size: 8-bit 4:2:2 in
UYVY or YUY2 order from a CDCI descriptor, and the 8-bit RGB orders an RGBA
descriptor's `PixelLayout` names. The descriptor gives 4:2:2 as a horizontal
subsampling of 2, and gst's `mxfmux` writes 1. The bytes that `ImageStartOffset`
and `ImageEndOffset` count are cut, and a picture of any other size fails the
read. A layout with no `RawVideoFormat` is named to `decodebin` as an uncompressed
picture.

DV-DIF pictures go out under the RIFF tag `dvsd`, as DV from an AVI file does,
with a `BITMAPINFOHEADER` as a frame of its own ahead of the first one. The tag is
the same for DV25, DV50 and DV100, since a decoder reads the profile from the DIF
blocks. `ffmpegdec` decodes them with the `ffmpeg-long-tail` feature, and
`matroskamux` stores them without it.

Pictures go out in stored order, with the stored position as the dts. The pts
comes from the index: the temporal offset of display position `n` names the
stored position that shows there. Every timestamp, sound included, is shifted by
the largest stored-minus-display distance, so pts never falls below dts. ffmpeg's
MXF muxer writes no temporal offsets for H.264, so its B-frames play out of
order in ffmpeg as well. A picture is a keyframe when its index entry has the
random access flag or its bitstream starts a GOP, which covers MPEG-2 open-GOP
I-frames. For Sony MPEG-4 Visual proxy files, the Primer Pack maps its private
decoder-configuration UL to a tag on the picture descriptor. `mxfdemux` splits
picture groups into VOPs at the track edit rate and prepends the descriptor's
VOL to keyframes that lack it. A group-rate index uses the rewind seek path.
A clip-wrapped picture track, as Avid OP-Atom writes, is cut at the
index offset of each next edit unit. Packed PCM goes out in pieces of at most
1/25 s. D-10 sound carries an SMPTE ST 331 eight-channel AES3 element per edit
unit. `mxfdemux` checks its sample count and unpacks the descriptor's channel
slots to 16- or 24-bit little-endian PCM, silencing invalid samples and slots.
Audio timestamps count the actual samples in each element, including the
alternating sample counts at 30000/1001 fps.

A seek lands on the keyframe of the target's display position, through its
temporal and key frame offsets, when the index and the partition holding it are
known, and otherwise reads again from byte 0. Clip-wrapped sound alone lands on
the target's sample. Encrypted essence fails the read.

### mxfmux

`mxfmux` (`g2g-plugins::mxfmux::MxfMux`) writes an OP1a file: one H.264, MPEG-2,
JPEG 2000, ProRes or VC-3 (DNxHD and DNxHR) picture track and any number of A-law or 16, 24 or 32-bit little-endian
PCM sound tracks. PCM is stored as Broadcast Wave sound, and `sound-mapping=aes3` stores it
as the AES3 sound of SMPTE ST 382 with an AES3 descriptor, for players that take only that,
without channel status data. `mxfwrite.rs` builds the partitions, header sets and index with the keys
and tags `mxf.rs` reads.

Essence is frame-wrapped. An edit unit is one picture and each track's samples
for its duration, so a picture track needs a frame rate. A size or rate that the caps
leave open, as those of `tsdemux` do, comes from the first H.264 or MPEG-2 sequence
header, and a rate in neither from the first picture's duration. A rate of 1/1, which a
demuxer leaves when its file states none, is replaced by that duration. The header has every track's format and a decoder can send its real one
late, so the file opens once each sound input has sent a frame or ended, or a live
picture is due. A format change after an input's first frame is refused. At
30000/1001 the sample counts alternate as 1602, 1601, 1602, 1601, 1602. A file
of sound has 25 edit units a second. The first picture's pts starts the file.
Inputs on different timelines, an MPEG-TS and a WAV file, line up by running time.
Sound that starts later gets silence ahead of it, and samples from before it are
dropped. A gap or overlap of over 40 ms is filled or cut. A timestamp that jumps
further than an hour, or a day beside a picture track, is taken as a bad one: the
track is resynchronized there, so its sound follows on with no silence, and a
warning is logged. Sound that ends before
the picture is padded, and sound past the last picture is dropped with a warning.
A leading B-picture shown before the first stored picture moves sound early by
its distance.

The file is a header partition, one body partition with all the essence, and a
footer partition with the header sets again, the index and the random index pack.
The header goes out open with unknown durations. At the end a seekable sink
overwrites it with a closed one of the same size. The index has one entry per
edit unit: the temporal offset from the order of the timestamps, the distance to
the keyframe, and one slice per sound track. A segment has up to 5957 entries,
since a local set item is limited to 65535 bytes.

`d-10=true` writes the D-10 (IMX) mapping of SMPTE ST 386 instead, for 720x608 or
720x512 MPEG-2 I-pictures at 50, 40 or 30 Mb/s and at most one PCM track
(`mxfd10.rs`). The operating point comes from the first sequence header. Each edit
unit is a system item, the picture filled up with zero bytes to the size its bit rate gives and
the eight-channel AES3 element of SMPTE ST 331, each starting on a 512-byte grid.
All units have one size, so the index is one segment with that size, in the header and in
the footer. The descriptor states 4 or 8 sound channels, as the annex of ST 386 has it, and the
valid flags of the element name the ones with sound. The system item has no time stamp.

An MPEG-2 picture's size, and its pixel aspect when the caps have none, come from the
first sequence header, since `mxfdemux` states the 576 or 486 lines a D-10 file shows.

The fields of a VC-3 descriptor come from the first frame's header. Frames
with alpha are refused, and so is 4:4:4: SMPTE ST 2019-1 sets a header bit for RGB, and
ffmpeg sets the same bit for YCbCr. High definition rasters are always
described as 16:9, which is how SMPTE ST 2019-1 defines them.

The picture descriptor has the SMPTE labels of the caps' transfer, matrix and
primaries, each left out when it is unknown. With no colorimetry in the caps they come from the
first JP2, MPEG-2, ProRes or VC-3 header. BT.601 and BT.709 have one transfer label, because
they have one curve.

An interlaced stream (`progressive_sequence` or `frame_mbs_only_flag` at 0) is
described as separate fields with field heights.

A JPEG 2000 edit unit is a bare codestream, as SMPTE ST 422 has it, so a JP2 file
is cut down to its codestream and one with a palette is refused. The JPEG 2000
sub-descriptor repeats the first codestream's size marker segment. The 2K and 4K
cinema profiles (Rsiz 3 and 4) have their picture coding labels, and any other
Rsiz has the general one, which is also what ffmpeg writes. RGB, RGBA and the
XYZ of digital cinema get an RGBA descriptor with a pixel layout, luma and chroma
a CDCI one. A codestream says nothing about fields, so the picture is always
described as progressive. Every edit unit is a random access point.

A ProRes edit unit is the whole frame with its size and `icpf` tag, as SMPTE
RDD 44 has it, and a frame that lost them, as in Matroska, gets them back. The
picture coding label comes from the caps' profile. The first frame's header gives
4:2:2 (described as 10 bits) or 4:4:4 (12 bits), and the field order: an interlaced
stream is described as separate fields with its field dominance.

`VideoCodec::Jpeg2000` is a JPEG 2000 codestream per frame, GStreamer's
`image/x-jpc`, decoded by `jpeg2000dec` or `ffmpegdec` (see [decode.md](decode.md)).

## MPEG-1 and MPEG-2 video

`VideoCodec::Mpeg2` covers MPEG-1 and MPEG-2 video as one codec, libavcodec's
`MPEG2VIDEO` decoder playing both. MPEG-TS stream types 0x01 and 0x02 map to it
through `TsStream::Mpeg2`, and `au_is_keyframe` reads its sync points, an
I-picture or a sequence or GOP header.

## Start-code elementary stream parsers

`mpegvideoparse`, `mpeg4videoparse` and `vc1parse` are the standalone parsers
for the start-code elementary streams that are not NAL streams, for a launch
line that feeds a decoder from a raw `.m2v`, `.m4v` or `.vc1` file rather than
through a demuxer that already frames the video.

They share `StartCodeParse<C>` in `startcodeparse.rs`, the `NalParse`
counterpart for a `00 00 01 xx` byte stream. It accumulates input, splits at
access-unit boundaries of one coded picture plus the headers that lead it,
refines caps from the sequence header, stamps the keyframe flag, and re-inserts
cached configuration headers on a `config-interval`, counted from zero again after a
`Flush` or a jump back in time, as `NalParse` does. A `StartCodeCodec` marker
supplies the per-codec start-code classification, geometry parse and keyframe
rule. Unlike Annex-B the prefix is exactly three bytes, so the scanner never
matches `00 00 00 01`: a header ending in a zero byte would otherwise lose it.

`mpegvideoparse` reads the same `mpeg2video::parse_sequence_header` the program-
and transport-stream demuxers do, applying the sequence extension's size and
frame-rate extensions and deriving the sample aspect ratio. `mpeg4videoparse`
reads the VOL header and carries gst's `config-interval`, the VOS / VO / VOL
prefix, re-sent before a keyframe that lacks it.

`VideoCodec::Vc1` is SMPTE 421M, gst's `video/x-wmv` with `format=WVC1`.
`vc1parse` covers advanced profile, the start-code byte stream: the sequence
header gives `MAX_CODED_WIDTH` and `MAX_CODED_HEIGHT` and, in its display
extension, the frame rate and sample aspect, read after Annex-E de-escaping.
Simple and main profile carry no start codes, so there is nothing in the byte
stream to frame or measure and the parser leaves such a stream alone. There is
no VC-1 decoder.

The sample aspect these three headers signal goes into the caps
`pixel_aspect`, unless upstream caps already declared one.

`NalParse` and `StartCodeParse` in re-framing mode stamp the units their source
left unstamped (0 from a byte source, or none) with the synthesis `TsDemux` uses:
decode order plus the declared frame period, the picture order count for a
reordering H.264 or H.265 stream, `temporal_reference` for MPEG-2. The first such
unit opens the timeline at 0 and an IDR restarts it one period after the latest
picture. A `Flush` starts the synthesis over, so after a seek to the start the
keyframe stamped 0 opens the timeline at 0 again. A 0 is a time, not a missing
stamp, on access unit input, and in `StartCodeParse` once the source has stamped a
unit above 0, so a segment loop starts at 0 again. A stream with no declared rate leaves later units unset (`PTS_NONE`),
as gst's `h264parse` and `h265parse` do, and decoders pass that through.
A PES or container stamp names the first access unit whose picture start code
lies in its packet, so leading headers or a delimiter carried over from the
previous buffer do not take the stamp. The shared access-unit framer and the
program-stream audio aligner give it to that unit only, and later units in the
same packet go out unstamped for the parser's synthesis to time. A DivX packed
MPEG-4 Part 2 input (a reference VOP then the B-VOP shown before it) is split
before framing: the input stamp names the B-VOP, and the reference VOP is
stamped ahead of it by the VOP-time difference at the VOL's
`vop_time_increment_resolution`. A TS or PS video stream whose first PES carries
no pts holds its units, up to 64, until the first stamp: a fresh synthesis
anchored on the first held unit also places the stamped one, and the gap to its
real stamp shifts the held units onto the stream's timeline, as ffmpeg does. A
stream that never shows a stamp keeps its units unstamped at end of stream.

## AV1 OBU streams

A raw `.obu` file is AV1's low-overhead bitstream format: size-delimited OBUs,
each temporal unit opening on a temporal delimiter. `typefind` types it as
`CompressedVideo{Av1}` when it opens on an empty temporal delimiter followed by
a sequence-header OBU that parses whole, since the two delimiter bytes alone
would match unrelated data.

The launch `av1parse` (`Av1Parse::reframing`), which the auto-plug chain splices
ahead of every AV1 decoder, splits that byte stream into one temporal unit per
buffer, holding the last unit until the next delimiter or EOS. Input whose
buffers open on a delimiter twice in a row (IVF, MPEG-TS) counts as already
unit-aligned and is no longer held back. Input with no delimiters at all (the
MP4 and Matroska mappings strip them) passes through untouched. An OBU without
a size field, or one coding a size past 16 MiB, fails the stream once the units
before it are out, and is dropped when no more buffers follow. A held unit growing
past 16 MiB fails the stream too. Each split unit gets a keyframe flag. A unit its source
left unstamped is timed one frame period after the one before it, from the upstream
rate or the sequence header's `timing_info`. The first one is at 0, and without a rate
the later ones stay unset.

The Annex B format (AV1 spec annex B, gst's `stream-format=annexb`) instead
prefixes each temporal unit, frame unit and OBU with a leb128 length, and its OBUs
may leave out their size field. `av1parse` takes a stream as Annex B when its
first buffer opens on a temporal unit whose first OBU is an empty temporal
delimiter under those lengths, whether or not it re-frames, and then emits each
whole temporal unit as low-overhead OBUs, adding the size field where one is
missing. A length that runs past the unit holding it, a unit past 16 MiB, or a
stream ending inside a unit fails it. `typefind` types an Annex B file as AV1 when
the first frame unit converts to a delimiter and a sequence header that parses
whole. The conversion is checked against gst 1.28's `av1parse`, which writes the
Annex B fixture from the `.obu` one: g2g turns it back into the same bytes, and
the two files decode to the same frames.

A raw AV2 `.obu` file has a leb128 size ahead of each OBU header, and each temporal
unit opens on the two-byte temporal delimiter `01 08`. `typefind` types it as
`CompressedVideo{Av2}` when a sequence header that parses follows that delimiter.
The launch `av2parse` (`Av2Parse::reframing`), spliced ahead of `dav2ddec` in the
auto-plug chains, cuts the stream at each delimiter, holding the last unit until the
next delimiter or EOS. It reads the size inside the sequence header's crop window,
and the colour from a colour OBU, else from the upstream caps. A unit left
unstamped (0 from a byte source) takes its pts from the declared frame rate and its
place in display order, counted in order hints from the last closed loop keyframe,
and `PacketDemuxer` gives it a rising dts. AV2 codes no frame rate, so without an
upstream one the first unit opens at 0 and the rest stay unset, as in `h264parse`.
A new `Segment` sends out the held units first and starts the clock at 0 again.

Twelve `svtav2enc` streams decode through `filesrc ! av2parse ! dav2ddec` to the
pictures `avmdec` gives.

## H.266 elementary streams

`h266parse` (`H266Parse`, `NalParse<H266Codec>`) is the H.265 parser's sibling
over VVC's two-byte NAL header. A slice whose first bit, the
`sh_picture_header_in_slice_header_flag`, is set opens a picture, a slice
without it continues the one a picture header NAL opened, and the
parameter sets, prefix APS and SEI, picture header and AUD open the next access
unit once a slice has been seen (H.266 7.4.2.4.3). IDR, CRA and GDR pictures are
keyframes. Caps come from the SPS: the size inside the conformance window, the
picture rate from `general_timing_hrd_parameters` divided by the highest
sub-layer's `elemental_duration_in_tc_minus1 + 1`, and the colour and sample
aspect from the VUI. `config-interval` re-sends the VPS, SPS and PPS.
`typefind` names a byte stream VVC once a base-layer SPS and PPS appear, and
`.266`, `.h266` and `.vvc` files type by extension.

Unstamped access units are timed by picture order count, read from the
picture header in its own NAL or in the slice. An H.266 IDR codes its order
count, and libvvenc opens on an IDR at count 23 with 23 leading pictures, so
the first unit opens the timeline at its count times the frame period and the
leading pictures fill the slots before it. Multi-layer streams are not
handled: each layer's picture opens an access unit of its own.

## deinterlace

Disc content is usually interlaced, and presenting its woven frames as-is combs
on motion. `deinterlace` is the CPU filter that undoes it: a single-rate yadif
port, an edge-directed spatial interpolation clamped to a temporal window built
from the previous and next frames, plus the cheaper `linear` and `blend`
methods, over I420 / NV12 / RGBA / BGRA at unchanged format and geometry, one
frame out per frame in. It is bit-exact against ffmpeg's `yadif=0` on the same
raw frames, including the 3-column border where ffmpeg drops the directional
search. `tff=auto` takes the field order from the caps, and a stream that
declares none is treated as top-field-first, ffmpeg's default.

### Interlace caps

Interlacing is signalled in the caps. `Caps::RawVideo` carries an `Interlace`
field of `Any`, `Progressive`, `Interleaved` (top field first or undeclared) or
`InterleavedBottomFieldFirst`, where the `Any` wildcard intersects with anything,
survives `fixate`, and reads as "progressive unless declared", so the field
never blocks a solve and nearly every caps site states `Any`. The two interleaved
values print as gst's `interlace-mode=interleaved`, the bottom-first one with
`field-order=bottom-field-first`. `FfmpegVideoDec` reads libavcodec's
per-picture interlaced and top-field-first flags. The first interlaced picture
latches interleaved output caps for the rest of the stream, so telecine content
cannot flap `CapsChanged`, and the field order follows the latest interlaced
picture, as gst's avviddec renegotiates. `vulkanvideodec`, `d3d12h264dec`,
`nvdec` and `mfh264dec` latch the same way. The first two take the field order of a
field pair or an MBAFF frame from its two picture order counts, NVDEC and Media
Foundation report it with each picture. This covers interlaced MPEG-2 over any
container and interlaced H.264 alike. y4m reads and writes `Ib`. The plugin ABI
has no code for bottom-first yet, so those caps do not cross into a loaded
plugin.

The element's `mode` property acts on that declaration:

| `mode` | behaviour |
| :--- | :--- |
| `interlaced` | the default, always weaves, the contract for hand-written lines whose upstreams declare nothing |
| `auto` | weaves only a caps-declared interleaved stream in a format the kernels handle, and otherwise forwards packets untouched |
| `disabled` | pure passthrough |

In `auto` mode negotiation is kept transparent, any raw video passes, so
inserting the element never narrows a branch. Every `playbin` video branch, mkv
/ mp4 / TS / PS / HLS, plain fan-out and the subtitle, closed-caption and DVD
subpicture overlay variants, inserts `deinterlace mode=auto` after the decoder,
matching GStreamer's playbin `deinterlace` flag. A progressive stream pays only
a forwarding hop, and the interlacing verdict comes from the decoder's own
per-picture report rather than a container probe of `progressive_sequence` in
the MPEG-2 sequence extension.

`interlaced` mode asks for system memory, so a producer that can emit either
copies there. `auto` mode accepts any memory domain, because whether it weaves
is known only once caps arrive. When it weaves a dma-buf frame on Linux, it
maps the buffer and copies its planes tight, reading plane offsets and strides
from the frame's `PlaneLayout`. Interlaced frames in GPU memory pass through with a
warning, still declared interleaved.

Frame metadata goes with the picture. With `fields=all` the captions, SEI messages and
ancillary packets are on the first of the two outputs only, as in gst, since a caption
decoder types a second copy again. `videorate` does the same for a repeated picture,
where gst repeats the captions too. The captions of a picture `videorate` drops are lost.

## interlace

`interlace` weaves progressive frames into interlaced ones, one field per row
parity, in the eleven field patterns of gst's element, from `1:1` (60p to 60i)
over `2:3` telecine to the Euro pulldowns. The output matches gst's byte for byte
in each pattern and field order. The output caps carry the rate the pattern gives
and `Interleaved` or `InterleavedBottomFieldFirst`, where gst writes
`interlace-mode=mixed` for the telecine patterns. Timestamps are even within one
pattern and restart from the input frame that opens the next one. Both fields of
an output that come from one input frame leave in that frame's own buffer. A last
field without a partner is dropped. A new segment starts the pattern again. An output
carries the captions of each input frame whose first field it has, so the two frames of
a `1:1` output leave with both sets. Interlaced input fails negotiation.

## ivtc and combdetect

`ivtc` rebuilds film frames from the fields of a telecined video. It holds four
fields, and matches the second one with the field before or after it by the number
of combed pixels the pair gives when woven, under 100 for a match, as gst's does.
A pair from one input frame leaves in that frame's own buffer. A field that
matches neither neighbour has its other rows averaged from the rows above and
below, where gst's follows edges in the luma. The output is 24 fps, or 24000/1001
for a 30000/1001 input. Its timestamps count from the first input frame, and
restart when the input jumps by more than a frame. At the end of the stream, at new
caps, a new `Segment` and a `Gap` the held fields give one more frame, which gst's drops. The field order comes from
the caps, top first when they declare none.

`combdetect` paints moving stripes over the areas `ivtc` would count as combed.
Its output is equal to gst's byte for byte. Both take I420, Y42B, Y444 and NV12.

## fieldanalysis

`fieldanalysis` declares from the pixels whether a video is progressive or
interlaced, for a stream whose caps do not say, so `fieldanalysis ! deinterlace
mode=auto` works. The output caps are progressive until the first combed frame and
interlaced from there to the next flush or input caps, because each change of
caps reconfigures everything downstream. Once a frame was combed the later ones
are not measured. A stream declared bottom field first keeps that order.

`frame-metric=windowed-comb` counts combed samples per block and is the default.
gst's default, `5-tap`, averages a vertical filter over the picture. At its
threshold of 0.002 it calls sharp progressive pictures interlaced: 158 of the 160
frames measured from `testsrc2` and three progressive clips. gst's `windowed-comb`
corrupts its heap, because it frees the block scores after each row of blocks. A
block is combed above `block-threshold`, where gst's calls a frame interlaced from
half of that.
gst's marks on each frame, one field, repeated field and top field first, and the
same-parity `field-metric` behind them, have no place on a g2g frame.

## SMPTE wipes

`smpte` wipes from `sink1` to `sink2` over `duration`, frame by frame in I420, and
`smptealpha` writes one wipe `position` into the alpha of RGBA, BGRA, ARGB or AYUV
for a compositor to blend, and turns I420 into AYUV to have one.
Both share `wipe.rs`: a table of the 70 transitions, each a
function from a pixel to the time it changes, rendered once per frame size to a
mask of `depth` bits. `border` is the width of the blended edge in mask levels.
At 512x384 the masks are within 8 of 255 of gst's on a 48-point grid, for every
transition. gst leaves the last row of its triangle-drawn masks unwritten, g2g
fills it. An input that ends before the other is replaced with black. An output has the
timestamp of its `sink1` picture, and the timestamps go on by the frame duration after
`sink1` ends. A segment that starts again plays the wipe again.

`shapewipe` takes the shape from a picture instead: the GRAY8 frame on `mask_sink`
decides which pixels of the video on `video_sink` turn transparent at `position`,
the darkest first, blended over `border`. The alpha is within 1 of gst's. Video
waits for the first mask, and each later mask replaces the one before it. The two
must have one size. gst's 16-bit masks are left out, g2g has no GRAY16.

## alphacolor

`alphacolor` is `videoconvert` limited to the packed formats with an alpha channel,
AYUV, ARGB, BGRA and RGBA. AYUV is within 1 of what gst's writes, in the matrix of
the caps.

## videocompare

`videocompare` passes its first input through and compares each frame with the
frame every other input shows at that time, by perceptual hash. The hashes come
from the `image_hasher` crate that gst's element uses, so `hash-algo` and
`max-dist-threshold` mean the same and the distances are equal. When one distance
is at or below the threshold it posts `BusMessage::VideoCompare` with the distance
of every input. A reference frame waits until each other input has reached its
timestamp or ended, and an input that ended keeps its last frame, so one still
image can be looked for in a whole stream without `imagefreeze`. A `Gap` on another
input counts as time in which its frame stays the same. All inputs must
have one size. gst's `dssim` algorithm is left out: `dssim-core` is AGPL.

## colordetect

`colordetect` posts `BusMessage::ColorDetect` when the CSS name nearest to the
dominant color changes, with a palette of up to `max-colors`. It uses the
`color-thief` and `color-name` crates of gst's element, and the palettes are
equal. `quality` starts at 1, because `color-thief` panics on gst's minimum of 0.
One pixel is read in every `quality` times the bytes of a pixel. `color-thief` adds
the pixels up in an `i32`, which overflows past 8.5 million bright ones, so a
picture that large is read at the lowest `quality` that stays under it: 2 for 8K
RGB. RGB over 255 megapixels fails negotiation.

## GIF

`gifenc` and `gifdec` read and write `image/gif` through the `gif` crate, behind
the `gif` feature.

`gifenc` writes one buffer per picture and the trailer at the end of the stream,
and starts another animation when the picture size changes. A picture of up to 256
colors is stored exactly, others get a palette of their own, searched at `speed`.
Its delay is the running time until the next picture, as in ffmpeg, or its own duration
at the end of the stream, so each picture leaves when the next one arrives. Delays are
rounded so that their sum stays within half a centisecond of the stream. gst's `gifenc`
writes each delay one picture late. A transparent RGBA pixel uncovers the background.

`gifdec` decodes while the file arrives, composites each picture on the canvas with
its offset, transparency, disposal and row interlacing, and outputs whole RGBA
pictures. Uncovered canvas is transparent. The pictures of ffmpeg's and
ImageMagick's files equal ffmpeg's. `loop` is gst's: `image` repeats as often as
the file asks, which is forever for most animations, and the repeated file is
decoded again from its bytes. A delay under 0.02 s is played as 0.1 s, as browsers
do. The first picture has the timestamp of its buffer, as has the first one after a `Gap`
or a new `Segment`, and each later one follows by the delays. A canvas or picture is limited to 16384 a side and 256 MiB of RGBA, a file that
is repeated to 64 MiB, and an animation to 100000 pictures.

## Adaptive streaming

Adaptive streaming sits one layer above the demuxers: an HTTP byte source feeds
a playlist or manifest-driven source that fetches media segments and hands them
to the matching byte-stream demuxer.

`g2g-plugins::httpsrc::HttpSrc` (the `http-src` feature, `reqwest`) GETs a URL
and streams the body as `Caps::ByteStream` chunks, the fetch layer the others
share. It owns the network-buffering story through `prebuffer-bytes` and
`with_bus`, the queue2 analog since g2g has no queue element. When set, `run`
fills a bounded byte window before pushing downstream, posting
`BusMessage::Buffering` percent on quartile transitions, streams through while
topping the window up without waiting, and re-enters buffering on a mid-stream
underrun, meaning the window is empty and the network is not ready. An
application can pause until `100` and show a buffering indicator on a stall. The
window never grows past the target, and `0`, the default, streams straight
through.

`HttpSrc` takes byte seeks as `FileSrc` does, as souphttpsrc does: before each
chunk it checks for a seek, drops the rest of the body, pushes `Flush` and
fetches from the target byte with `Range: bytes=N-`. It publishes the resource
length from `Content-Length`, or from the total in a 206 answer's
`Content-Range`, and a seek at or past that length ends the stream without a
request. A server that answers a ranged request with the whole resource fails
the run with `SeekRefused`, as souphttpsrc errors when the server does not
accept `Range`. Its `bytestream-format` names containers as `filesrc` does, so
`mp4` is the whole-file `ByteStream{Mp4}` the one-port `qtdemux` reads, and
`isobmff`, `fmp4` or `cmaf` the streaming `ByteStream{IsoBmff}`. `caps` declares
anything else, such as `audio/mpeg,mpegversion=1,layer=3` for an MP3 stream.
`timeout` is souphttpsrc's: the seconds the server can send nothing before the
run fails, 15 by default and 0 for no limit.

With neither property set, the caps come from the response's `Content-Type`
(`contenttype.rs`). Negotiation then sends the request, and `run` streams that
response's body, so the server sees one GET. `httpsrc ! decodebin` sends one more
when the line is parsed, to pick the demuxer. A type that names no media format,
such as `application/octet-stream`, is logged as a warning and taken as MPEG-TS.
gst reads only `audio/L16` from the header and typefinds the rest. `audio/L16` is
big-endian PCM, which `HttpSrc` cuts at whole sample frames and swaps to
`S16LE`.

SHOUTcast and Icecast metadata is handled inside `HttpSrc`, with no `icydemux`
element: the interval between metadata blocks is in a response header, which no caps
carry. With `iradio-mode` (default true, as in souphttpsrc) the request asks for
metadata, and `icy.rs` takes each block out of the body before a chunk goes
downstream. The station headers and each title are posted as `BusMessage::Tag` under
gst's keys: `organization`, `genre`, `location`, `title` and `homepage`.

A SHOUTcast 1 server answers with `ICY 200 OK` in place of an HTTP status line.
The client allows HTTP/0.9 answers, so hyper hands such a response on as body
from its first byte, and `httpresponse.rs` reads the status and the headers out
of it. An HTTP/0.9 answer that does not start with `ICY ` fails the request.

`HttpClientSink` (`httpclientsink.rs`, `http-client-sink` feature) is gst's
`souphttpclientsink`, whose name is an alias, and sends the stream with PUT
requests to one URL. A task sends one request for everything queued while the
last one was in flight. The first has no range, the later ones carry
`Content-Range: bytes FIRST-LAST/*`. The queue is 64 frames, and past it the
pipeline waits, where gst's grows. EOS waits for the last answer, where gst drops
what is still queued. A failed request is sent again `retries` times,
`retry-delay` seconds or the server's `Retry-After` apart. Redirects are followed
in the element, because reqwest repeats a PUT answered with 301 or 302 as a GET.
A request fails once the server has neither taken a piece of the body nor answered
for `timeout` seconds, 60 by default as in libsoup, so a long upload has no limit.
The last pieces wait in the kernel's send buffer, up to 4 MiB on Linux, and an
uplink that needs longer than that for them needs a higher `timeout`.
Credentials go out as HTTP Basic with every request to the location's origin.
Once the server answers 401 with an MD5 Digest challenge, the request is sent
again with a Digest answer, and the later requests carry one too. `httpauth.rs`
builds both answers, for `rtspclientsink` as well.

`httpsrc`, `hlssrc` and `dashsrc` take `cookies`, a Cookie header value. Its
pairs go into a reqwest cookie jar for the location's host with `Path=/`, and the
jar also keeps the servers' `Set-Cookie` answers, so a session cookie set on a
playlist response goes out with the segments, as in gst's adaptivedemux2.
`hlssrc` keeps one jar across its negotiation probe and its run. The fetch
functions read a `file://` playlist, manifest or segment from disk, byte ranges
included, and `uridecodebin` hands a `file://` URL naming a `.m3u8` to `hlssrc`.

The segment loops `hlssrc` and `dashsrc` carry the duration-keyed sibling,
`prebuffer-ms` plus `with_bus`: a `segprebuf::SegmentPrebuffer` window the loop
fetches into while below its duration target, summed `#EXTINF` or MPD segment
durations, and emits from otherwise. It posts the same quartile `Buffering`
levels during the startup and post-seek fill and stays silent in steady state.
Init segments ride the window with duration 0 so an ABR re-init stays ordered
behind queued media, and a flushing seek clears the window and re-arms the fill.
A live playlist (HLS without `#EXT-X-ENDLIST`, DASH `type="dynamic"`) makes the
source report itself live with the prebuffer target as latency, read at
negotiation, so `dashsrc` fetches its MPD there as `hlssrc` already did. VOD
reports non-live.

A manifest or segment URL is attacker-controlled, so the shared
`fetch::get_bytes` and `get_text` never buffer an unbounded body. Each
accumulates the response chunk by chunk against a cap, `MAX_MANIFEST_BYTES` of
16 MiB for playlists, MPDs and keys, and `MAX_SEGMENT_BYTES` of 256 MiB for one
media segment, failing loud when an honest `Content-Length` or the streamed
running total exceeds it, so one oversized reply cannot exhaust memory.

### HLS

`hlssrc::HlsSrc` (`hls`) parses an RFC 8216 `.m3u8` with the pure `no_std` `hls`
parser, covering master variants for bandwidth-capped ABR and media segments,
selects a variant, and streams its segments: MPEG-TS into `tsdemux`, or fMP4 and
CMAF, signalled by `#EXT-X-MAP` and probed at negotiation, as
`ByteStream{IsoBmff}` into `fmp4demux`.

A no-ENDLIST live playlist starts near the live edge (`live_edge_start`, about
three target durations from the end per RFC 8216 §6.3.3), so playback follows
what is being published rather than replaying the stale front of the sliding
window, clamped to the window start for a short window. `with_full_replay()`
opts back into starting from the window front for a DVR replay. The source then
reloads on an interval, playing each new segment once by media sequence. An
`#EXT-X-GAP` segment is stepped over rather than fetched (RFC 8216bis §4.4.4.7),
because a live packager pads a freshly started playlist with placeholders whose
URI it never wrote, and loading one is a 404 that would fail the run before the
first frame.

A media playlist reload that a multivariant playlist pointed to and that answers
4xx resolves the multivariant URL again. mediamtx puts a session in the media
playlist URL and answers it with 401 after a restart, so the source takes the new
session, waits through the restarted origin's 404s with the not-yet-published
retry, starts at the new playlist's live edge and sends a `Flush` ahead of the
new stream. gst's hlsdemux fails on the same restart.

A reloaded live playlist that ends before the next media sequence to play comes
from an origin that numbered its segments from the start again. The source sends
a `Flush` and starts at the new playlist's live edge, as gst's hlsdemux2 does
when a reloaded playlist no longer overlaps the one before it.

A live segment, part, byte range or `#EXT-X-MAP` init segment that still answers
4xx or 5xx, or drops the connection, after its retries is skipped and the run goes
to the playlist reload, which fetches a skipped init again ahead of its segments,
as gst's adaptivedemux2 does for 4xx and 5xx, so a lost session reaches the
re-resolve above. A reload that fails the same way still ends the run. Nothing is signalled downstream for the
skipped media, as for an `#EXT-X-GAP` segment. A skipped segment can be the one
with the `#EXT-X-DISCONTINUITY` tag, so the `Segment` goes out ahead of the next
media whose discontinuity sequence is higher than that of the last media sent. A playlist with `#EXT-X-ENDLIST`
still fails the run on the same answer.

`with_abr()` makes it throughput-adaptive. A shared `abr::BandwidthEstimator`
keeps an EWMA of the download time per bit, elapsed `monotonic_ns` over the
bits fetched, so one slow segment after loopback-speed ones brings the estimate
down to at most twice the slow rate. It yields an effective bandwidth cap, the
estimate scaled by a safety factor and bounded by `max-bandwidth`. The run loop
feeds that cap to the existing `MasterPlaylist` selection, re-picks the
best-fitting variant after each segment, and on a change swaps the active media
playlist and re-emits the init. It resumes at the next media sequence, since a
live playlist fetched at the switch can start later than the old one. It is off
by default, which is a fixed up-front variant.

Single-file CMAF is supported through `#EXT-X-BYTERANGE` and `#EXT-X-MAP`'s
`BYTERANGE`: a segment carrying one fetches only its sub-range with an HTTP
`Range` request, the offset continuing from the previous sub-range of the same
resource when the tag omits an explicit `@offset`. A server that ignores the
`Range` and replies `200` is handled by slicing the requested window from the
full body. `hlssrc::init_segment_bytes` fetches the init segment for the
`uridecodebin` fan-out probe, which requests only the map's range as `HlsSrc` does.

### Low-latency HLS

The parser reads `#EXT-X-PART` (partial segments, with `INDEPENDENT`, `GAP` and
`BYTERANGE`), `#EXT-X-PART-INF` (`PART-TARGET`) and `#EXT-X-SERVER-CONTROL`
(`CAN-BLOCK-RELOAD`, `PART-HOLD-BACK`), per RFC 8216bis. Parts precede the
`#EXTINF` of the segment they belong to, so a run of them left at the end of the
playlist becomes a `Segment` with no URI (`incomplete()`), the segment still
being produced, whose only fetchable pieces are its parts. A Part Index is
positional, since the `_HLS_part` directive names it, so a malformed
`#EXT-X-PART` fails the parse instead of silently shifting the ones after it.

`HlsSrc` follows the low-latency path whenever the playlist offers both parts and
blocking reload, and `low-latency=false` forces whole segments. The live reload
becomes a GET carrying `_HLS_msn` and `_HLS_part` for the media the run wants
next, which the server holds until that part is published, and each part is
fetched and emitted as its own `DataFrame`. A complete segment nothing was taken
from is still fetched whole, one request instead of several, so parts are used
for the segment being produced and to finish one joined part-way.

Playback starts `PART-HOLD-BACK` behind the live edge, three `PART-TARGET`s
absent the attribute, rather than three target durations, walking back to the
nearest `INDEPENDENT` part so the decoder joins on a frame it can decode, and the
startup prebuffer defaults to that same hold-back instead of
`DEFAULT_PREBUFFER_MS`. A blocking reload is bounded by a deadline of one target
duration plus a margin, and three held requests that come back with nothing new
drop the run to timed reloads for the rest of the run. Against mediamtx with 1 s
segments and 200 ms parts this puts the oldest sample in an emitted frame about
200 ms behind publication, where the whole-segment path is about 1.8 s.

### HLS encryption

`#EXT-X-KEY:METHOD=AES-128` segments are decrypted in place with AES-128-CBC via
`aes` and `cbc`, the key fetched from the key URI and cached, and the IV explicit
or derived from the media-sequence number.

`METHOD=SAMPLE-AES` encrypts only the media samples inside the container, so
`hlssrc` forwards the segments as they are and `tsdemux` decrypts each access unit
it routes to a port. Per the Apple TS sample-encryption
format it AES-128-CBC decrypts H.264 slice NALs (32-byte clear leader, a
16-encrypted and 144-clear pattern, emulation-prevention aware, IV reset per NAL),
AAC ADTS frames (ADTS header plus 16 clear bytes, then whole-block CBC) AC-3
and E-AC-3 syncframes (16 clear bytes, then whole-block CBC). The IV is reset per AC-3
syncframe and per E-AC-3 access unit, whose syncframes share one CBC chain. The parser reads the
encrypted stream types 0xDB, 0xCF, 0xC1 and 0xC2 as H.264, AAC, AC-3 and E-AC-3 and marks the
`ElementaryStream` `sample_aes`.

The PMT in force where a PES starts decides whether its unit is encrypted
(`EsUnit::sample_aes_at`), so the clear units of a clear lead pass unchanged. A PMT
is read again when its CRC changes, as ffmpeg does, since a packager can keep the
version number where the types change from clear to encrypted. An encrypted unit with
no key fails the run, also in a build without the `sample-aes` feature.

`decryption-key` and `decryption-iv` on `tsdemux` set the key for a file, and are used
instead of a playlist's key. Behind `hlssrc` the key comes from the store it publishes
each `#EXT-X-KEY` into, under the byte offset its segment starts at. `EsUnit::sample_aes_at`
is the byte offset at which the unit's PES starts in the same stream, so a unit
decrypts under the key of its own segment, however far ahead `hlssrc` has published.
Both count from zero again after a `Flush`, which `hlssrc` sends when it seeks.
`parse_launch` shares the store, and `with_sample_aes_key_handle` on both elements
does it in code (`m2894_tsdemux_sample_aes`). A clear lead, a key or IV change, an IV
taken from the media sequence and a return to clear segments all play from
`hlssrc ! tsdemux` (`m2895_hls_ts_key_changes`), and so does Shaka Packager's
SAMPLE-AES MPEG-TS output, with `--clear_lead` and with `--crypto_period_duration`.

`mpegtsmux encryption-key=<32 hex> encryption-iv=<32 hex>` (the `sample-aes`
feature) writes the same format, sharing the `sampleaes` sample walk with
`tsdemux`: the H.264, AAC, AC-3 and E-AC-3 samples are encrypted before PES packetisation,
and the PMT lists each stream under its encrypted type with the
`private_data_indicator_descriptor` (`zavc`, `aacd`, `ac3d`, `ec3d`) and, for audio, an
`apad` `registration_descriptor` holding the audio setup information (the
AudioSpecificConfig, the first 10 bytes of the AC-3 syncframe or the E-AC-3
`dec3` payload, priming 0),
built from the pad's first frame. Other audio and video codecs, and LOAS AAC,
fail configure. Metadata and subtitle streams stay clear. ffmpeg 8.1 decrypts
the output through the playlist, though it resets the IV per PES rather than per
audio frame and leaves the emulation-prevention bytes out after decrypting a NAL,
so a NAL whose clear bytes hold an escaped `00 00 01` or `00 00 02` decodes wrong
there. It also resets the IV at each E-AC-3 syncframe of fewer than six blocks,
and leaves the last E-AC-3 PES of a playlist encrypted. A spec decryptor gets the clear H.264, AAC, AC-3 and E-AC-3 streams back byte for byte.

For fMP4 and CMAF, SAMPLE-AES maps to the `cbcs` Common Encryption scheme
(ISO/IEC 23001-7), handled inside `fmp4demux`. The init segment's `encv`, `sinf`
and `tenc` give the crypt-to-skip pattern, 1:9 for video, and the constant IV,
each fragment's `senc` gives the per-sample clear and protected subsample ranges,
and the protected ranges are AES-128-CBC decrypted with the IV reset per
subsample and chaining over the encrypted blocks only, using the same shared key
handle `HlsSrc` fills.

An fMP4 init segment and an MPEG-TS PMT say which streams are encrypted, so a demuxer
without the key refuses them, and `HlsSrc` forwards what it has no key for: segments whose only keys
have a DRM `KEYFORMAT`, an identity key whose URI is a `data:` URI (Shaka Packager
puts the key id there), or a key URI that fails. The key store then has no key from
that segment's first byte on, so the key of an earlier segment never decrypts it.
The stream plays with `decryption-key` or `decryption-keys` on the fMP4 demuxer or bin,
and with `decryption-key` and `decryption-iv` on `tsdemux`. A
playlist that says `SAMPLE-AES` over an init segment with no encrypted track fails
(`m2859_hls_fmp4_content_keys`).

The sibling schemes decrypt through the same machinery: `cenc` (whole-range
AES-CTR), `cbc1`, and `cens` (pattern AES-CTR, one IV per sample with the counter
advancing only over encrypted blocks, the pattern restarting per protected
range). Sample groups can re-key mid-fragment: a `traf` `sbgp` and `sgpd`
(`seig`) overrides the `tenc` defaults per sample run, and the movie-level `seig`
table resolves alongside it, with indices below 0x10001 resolving against the
track's `stbl` table and fragment-local ones above it, per 14496-12, strictly
scoped. A subsample map that overruns its sample is an error, never a partial
decrypt. A clear track stays a normal demux, and an encrypted track with no key
fails loud. `mp4demuxn` decrypts a progressive file too, reading the `senc` in
each encrypted track's `stbl` through the same per-sample crypto resolution as a
`traf`. Without a `senc` there it reads the entries at the file offsets `saio`
holds, one for the whole track or one per chunk, which covers GPAC's files: its
`senc` sits in the `trak`, or in a PIFF `uuid` box under `saiSavedBox="uuid_psec"`
(`tools/gpac-cenc-progressive-fixtures.sh`, `m2863_cenc_saiz_saio`). When those
offsets are outside the bytes read with the `moov`, the track cannot stream by
sample offset, and the file is parsed whole at `Eos`.

### DASH encryption

`dashsrc` forwards encrypted segments unchanged. An MPD names the key id in
`cenc:default_KID` but never carries the key, so the demuxer behind `dashsrc`
takes the content keys (see Demuxer content keys), as ffmpeg's dash demuxer
takes `cenc_decryption_keys`. When the MPD has a ClearKey `ContentProtection`
(system id `e2719d58-a985-b3c9-781a-b030af78d30e`) with a `dashif:Laurl`, or the
older `ck:Laurl` that GPAC's `ckurl` writes, `dashsrc` POSTs the
`cenc:default_KID`s of the playing `AdaptationSet` to it as a W3C EME ClearKey
license request and puts the license's keys in the store the demuxer reads. A
request ends after 10 seconds or 64 KiB. A failed request is a warning, and the
demuxer then refuses the encrypted samples unless its properties hold the key.
A stream under in-band key rotation has no `cenc:default_KID`, so `dashsrc` also
requests the key ids in the `tenc` and `seig` boxes of the init segment and of each
segment, before the segment goes downstream. A key id is requested once, and again
after a new init segment if its license failed. The demuxer picks each
sample's key by the `tenc` or `seig` key id, so `cenc`, `cbcs` and in-band key
rotation all decrypt. `Fmp4Demux` decrypts under `hls` or `mp4-cenc`. Shaka
Packager's raw-key `cenc` and `cbcs` DASH output plays back to the source packets
(`tools/shaka-dash-cenc-fixtures.sh`, `m2799_dashsrc_cenc`), and GPAC's `cenc`
and `cbcs` output plays through a license server named by `ckurl`
(`m2856_dash_clearkey_license`). Shaka Packager's rotating raw-key output plays with
one license request per crypto period (`tools/shaka-dash-key-rotation-fixtures.sh`,
`m2923_dash_clearkey_key_rotation`).

### Demuxer content keys

`parse_launch` joins the keys a source fetches to the elements that decrypt
behind it. `SourceLoop::share_content_keys` returns the source's store as a
`ContentKeyStore`, and `content_key_slot` on a transform or a demuxer is where it
goes. A source with a branch that has no such element gets no store, so it
requests no keys. The demuxer looks a key up in its properties first, then in
the source's store.

`qtdemux` (`mp4-cenc`) and `fmp4demux` (`hls` or `mp4-cenc`) take clear keys as
properties, named after ffmpeg's mov demuxer options. `decryption-key` is one key
for every key id. `decryption-keys` is `kid:key` pairs, the form `mp4mux
encryption-keys` takes, read by the same `parse_key_list`. Both fill a
`CencKeyStore`, the store `Mp4DemuxN::with_cenc_key_handle` and
`Fmp4Demux::with_cbcs_key_handle` share from code. The keys come one way: a
property after a builder's store, or after the other property, fails
`set_property`, and a builder after a property panics. Malformed hex fails
`set_property` (`m2831_demux_decryption_keys`). The `qtdemux name=d` fan-out takes
them too, as every demuxer fan-out takes the properties its line sets
(`m2857_demux_fanout_properties`).

`decodebin`, `parsebin`, `uridecodebin` and `playbin` take both properties, and
`decryption-iv` for `tsdemux`, and set
them on the demuxer they plug, and a bin whose demuxer takes no key fails the
parse. A container hook marks each encrypted track of an MP4 or MPEG-TS file
(`PrimaryStream::encrypted`). `decodebin` picks such a track only when it was
given a key, and without one names it in the parse error. `Mp4Src` decrypts
nothing, so its probe refuses an encrypted file and `uridecodebin` plugs `qtdemux`
for it (`m2858_bin_content_keys`). Behind `hlssrc` a bin's `tsdemux` takes the
playlist's keys, so an encrypted MPEG-TS playlist needs no property
(`m2896_bin_ts_sample_aes`).

### mp4mux encryption

`mp4mux` (`mp4-cenc`) writes Common Encryption in both layouts, as ffmpeg's mov
muxer does, with clear keys set by `encryption-scheme`,
`encryption-key`, `encryption-kid` and `encryption-iv`. `sinkN-encryption-kid`
and `sinkN-encryption-key` give input pad N its own key, as a GPAC DRM file's
`CrypTrack` or a Shaka Packager `--keys` label does, for pads 0 to 7. A track
without its own key takes the element's, and a track with neither, a key id set
without its key, or one key id under two keys fails configure. `cenc` takes an 8-byte
IV per sample, one more than the last, so no counter block repeats under the key
across tracks. `cbcs` takes one 16-byte constant IV. An unset IV is drawn from
`getrandom`. The IV state is built at the first configure and survives a caps
change.

Samples split as Shaka Packager splits them. H.264 and H.265 get one subsample
per NAL, with the length prefix, the NAL header and every non-VCL NAL clear. `cenc`
moves the protected size down to a whole number of blocks. `cbcs` keeps the slice
header clear too, with a 1:9 pattern. The header length comes from
`h264_slice_header_len` and `h265_slice_header_len`, which read every slice
header field on the parameter sets the track has carried so far, and match the
lengths ffmpeg's `trace_headers` measures (`tools/slice-header-fixture.py`). H.265
with screen content coding is refused. AV1 protects each tile's `decode_tile()`
and keeps every OBU header, frame header and non-tile OBU clear, one subsample per
tile under `cbcs` (AV1-ISOBMFF 4). Finding the tiles takes the whole uncompressed
frame header, parsed by `av1frameheader` (shared with the Vulkan AV1 decoder) on
reference frame state the track carries from sample to sample. Presentation times,
buffer removal times and frame ids are read past, and the layer in the OBU
extension header decides which operating points code a removal time. The Vulkan
decoder passes no layer, so it refuses a layered stream with a decoder model.
VP8 keeps RFC 6386's uncompressed data chunk clear, 10 bytes on a key frame and 3
on any other. VP9 keeps each frame's uncompressed header
and the superframe index clear. Both move each frame's protected size down to
whole blocks under both schemes (the VP codec ISOBMFF binding). The header length
comes from `uncompressed_header_len`, which keeps the reference frame sizes an
inter frame copies. Audio is protected whole, with a 0:0 pattern under `cbcs`.
The subsample maps match Shaka Packager's for the AV1 and VP9 fixtures, and
Shaka Packager, MP4Box and ffmpeg decrypt the output to the clear packets. Shaka
Packager encrypts VP8 samples whole, so its VP8 map differs, and MP4Box labels a
decrypted VP8 track `vp09` (`m2864_cenc_vp8_av1_headers`,
`tools/cenc-codec-fixtures.sh`). A pad whose video codec changes before its first
sample takes the new codec's rule.

The sample entry becomes `encv` or `enca` with a `sinf` (`frma`, `schm`, `tenc`)
appended, and the `moov` carries a version 1 `pssh` under the W3C common system
id listing each track's key id. `encryption-pssh` takes base64 of whole `pssh` boxes from
DRM key servers (Widevine, PlayReady, ...) and writes them after it unchanged.
Each box must parse whole. A box under the common system id, or a version 1 box
whose KID list leaves out `encryption-kid`, fails configure. The Widevine and
PlayReady fixtures are Shaka Packager's boxes (`tools/drm-pssh-fixtures.sh`). Each `traf` carries `saiz`, `saio` and `senc` after its
`trun`, with `saio` relative to the `moof`. A track whose samples carry no IV and
no subsample map, `cbcs` audio, writes none of them, and readers protect the
whole sample under the constant IV. `saiz` sizes an entry in one byte, so a sample
whose entry passes 255 bytes, about 40 subsamples, fails. Other codecs (AV2,
MPEG-4 Part 2, MP3, ALAC) fail `configure`.

The progressive layout (`fragmented=false`) puts `saiz`, a version 1 `saio` and
`senc` in each encrypted track's `stbl`, after the chunk offsets, as ffmpeg's mov
muxer does (GPAC puts the `senc` in the `trak`). The `saio` holds the absolute
file offset of the first `senc` entry, written once the `moov` has its place in
the file, ahead of the `mdat` under `faststart` or after it otherwise. Key
rotation stays fragmented and fails configure here. MP4Box `-decrypt`, ffmpeg's
`-decryption_key` and `mp4demuxn` read the output back to the clear packets
(`m2798_cenc_progressive`). Shaka Packager reads no encrypted progressive file.

`ivfdemux stream` (`vp8`, `vp9`, `av1`, `av2`) fixes the codec the output
negotiates as, and a file holding another codec fails. Launch-line expansion reads
the IVF header of a `filesrc location` and sets it, as it sets `matroskademux
stream`, so an encrypting `mp4mux` straight after it configures for the file's
codec (`m2862_ivfdemux_codec`). At `auto`, the input of a pipe or a graph built in
code, the output negotiates as the first codec downstream takes, and
`CapsChanged` corrects it.

Key rotation takes `encryption-keys`, one `kid:key` pair per crypto period, and
`crypto-period-duration` in milliseconds, in place of `encryption-kid` and
`encryption-key`. A fragment takes the key of the period its first decode time
falls in, so the key changes at the first fragment of each period, and a stream
that outlasts the list fails. The layout is Shaka Packager's in-band rotation
(DASH-IF IOP part 6 9.3): the `tenc` KID is zero, and every `traf` carries an
`sbgp` and a version 1 `sgpd` with one fragment-local `seig` entry naming the
fragment's key, laid out as the `tenc` fields. Each `moof` ends with the common
system `pssh` for that key and the `encryption-pssh` boxes whose KID list names it,
and the `moov` carries the first key's boxes. Under rotation `encryption-pssh` takes
version 1 boxes only, since version 0 lists no key, and a box naming a key outside
`encryption-keys` fails configure, as do `sinkN` keys, since rotation takes one
key list for every track. Mp4DemuxN decrypts each period with its key and
fails without it (`m2793_cenc_key_rotation`). Chromium's ClearKey CDM takes each
sample's key from its `seig` entry and plays `cenc` and `cbcs` output through the
key switch (`tools/drm-rotation-chromium.sh`). Shaka Packager's and ffmpeg's
decryptors look up only the `tenc` KID, so they decrypt neither their own rotated
output nor this one, and GPAC's `MP4Box -decrypt` decrypts only the period whose
key its DRM file maps to the zero KID. Mp4DemuxN and ffmpeg's `-decryption_key`
both read the output back to the clear packets (`m2783_mp4mux_cenc`).

`key-server-url` (`speke`) fetches the keys from a SPEKE v2 key server instead
of `encryption-key` or `encryption-keys`, with `content-id` and
`drm-system-ids` naming the CPIX `contentId` and the DRM systems. Each request
is a CPIX 2.3 document sent by HTTP POST with `X-Speke-Version: 2.0`. It asks
for one content key, with the scheme as `commonEncryptionScheme`, a `PSSH` for
each system, and one usage rule with `intendedTrackType="ALL"`, so every track
takes the key. `key-usage-rules` asks for a key per rule instead, for example
`SD:video:maxPixels=589824,HD:video:minPixels=589825,AUDIO:audio`: each rule
is a free track type name, `video` or `audio`, and optional limits: a range of
pixels or channels, `minFps` and `maxFps`, where a track at `minFps` itself is
outside the range, and `hdr`. A rule can join filters with `+`, one per `+` in its
track type, as in `HDR+HFR:video:hdr=true+video:minFps=30`, and covers a track that
passes one of them. HDR is a PQ or HLG transfer from the Dolby Vision record, the
caps or the parameter sets, and a stream with none is SDR. A track takes the last
rule that covers what it has at the first sample written. A track no rule covers
fails the stream, as does a frame rate limit on a track whose caps have no frame rate
(`m2865_speke_track_keys`, `m2925_key_usage_filters`). `key-server-headers` adds HTTP headers, one
`Name: value` per line, for servers that authenticate by API key or bearer
token. It cannot be read back and stays out of `Debug`, and redirects are not
followed, since `reqwest` resends custom headers to the host a redirect names.

Under key rotation it adds a `ContentKeyPeriod`, indexed by the crypto
period's number, and a `KeyPeriodFilter` naming it. The KID is a version 5
UUID of the period index, track type and content id, since SPEKE has it stay
the same for a content id and key period. `crypto-period-origin` counts the
periods from the stream start (`stream`) or from 1970 (`unix-epoch`), and
under `unix-epoch` an encoder restarted within a period asks for that period's
key again, and the first period ends where the clock says. The response must
keep the content id, scheme, usage rules and filters and hold exactly one key
per rule in a `pskc:PlainValue`, and one `pssh` box per key and requested
system, which lists the key if it is version 1. The key server may override a
KID, so the response's usage rule names each track type's key. A box returned
unchanged for several keys is written once. The body is capped at 1 MiB and 10
000 XML nodes.

The first key is fetched when the first fragment opens, and under rotation
each later key is requested as the period before it starts. A fragment whose
key has not arrived waits until one crypto period after the request went out,
which in a live stream is the moment the fragment opens, and then fails with
`G2gError::Timeout`. A failed request or a malformed response fails the stream
too. The fetched boxes follow the common system `pssh` in the `moov` and each
`moof`, so `dashsink` and `hlssink` signal them as they do `encryption-pssh`
boxes (`m2829_speke_key_rotation`, `m2830_speke_single_key`, against a
loopback key server answering in the layout of SPEKE's examples).
`m2866_speke_wrapped_keys` replays a wrapped reply from AWS's
`speke-reference-server`. MP4Box and Shaka Packager decrypt `g2g-launch`
output with the video and audio keys that server returned, plain or wrapped.

`key-server-pem` names a PEM file with an X.509 certificate and its RSA PKCS#8
private key. The request then carries the certificate in a `DeliveryDataList`,
and `cpixkeys` unwraps the reply with CPIX 2.3's only algorithms:
RSA-OAEP-MGF1-SHA1 for the document key and the MAC key, HMAC-SHA512 over each
encrypted content key, checked first, then AES-256-CBC. A plain key is
refused. `key-server-aws-region` signs each request with SigV4 for API Gateway
(`execute-api`), through the `awssigv4` module the Kinesis signalling uses too.
`key-server-aws-credentials` says where the credentials come from, and only that
source is read:

- `environment`, the default: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
  `AWS_SESSION_TOKEN`.
- `profile:NAME`, or `profile` for `AWS_PROFILE` or else `default`: the access keys in
  `~/.aws/credentials`, else in `~/.aws/config`, or the files that
  `AWS_SHARED_CREDENTIALS_FILE` and `AWS_CONFIG_FILE` name. The files are read again for
  each key request. A profile with `role_arn`, `sso_session` or `credential_process`
  in place of access keys fails configure.
- `instance-role`: the EC2 instance's role, from its metadata service with IMDSv2
  only, at `AWS_EC2_METADATA_SERVICE_ENDPOINT` if set. They are fetched again within
  five minutes of their expiry, and kept until then if that fetch fails.

(`awscredentials.rs`, `m2926_speke_aws_credentials`, against temporary files and a
loopback metadata service.) A key server returns the same key for the same content id after a
restart, so `cenc` with `encryption-iv` set is refused: it would repeat the
counter blocks.

### hlssink

`hlssink::HlsSink` (`std`) is the publishing side. It cuts the byte stream a
muxer feeds it into media segment files and writes an `.m3u8` media playlist
beside them, rendered by the `hls` parser's `write_media` twin. The muxer stays a
separate element, `tsmux ! hlssink` or `mp4mux ! hlssink`, so one sink packages
either carrier.

A segment may only start at a keyframe and closes at the first one at or past
`target-duration`, where `0` cuts at every keyframe. For MPEG-TS one input frame
is one access unit, so `FrameTiming::keyframe` marks the candidates and the frame
PTSs give the durations: a segment cut at a keyframe lasts from its first PTS to
that keyframe's, since the PTS step of an interleaved audio frame says nothing
about the video. For fMP4 the stream is walked as boxes, a `moof` whose
first sample is a sync sample opens a fragment and is a candidate, and the `trun`
durations in the track timescale give the exact segment length, with `ftyp` and
`moov` split off once into the `#EXT-X-MAP` init segment. Nothing is added or
dropped, so the init segment plus the media segments concatenate back to the
muxer's own byte stream. `playlist-length` bounds the listed window, advancing
`#EXT-X-MEDIA-SEQUENCE` as segments roll off, and `max-files` deletes the files
that leave it, which is the live case. EOS appends `#EXT-X-ENDLIST` for VOD.
The playlist is written to a temporary file and renamed into place, so a reader
never sees a partial one.

An MPEG-TS segment whose first keyframe has no H.264 or H.265 SPS fails the run,
because a player can start at any segment, so the parser ahead of `mpegtsmux`
needs `config-interval=-1` (`m2893_hls_ts_leading_sps`).

`single-media-file` writes every segment into one file instead, as gst's
`hlssink3` and `hlscmafsink` do. Each playlist entry names that file with an
`#EXT-X-BYTERANGE`, the fMP4 init segment sits at offset 0 behind a
`#EXT-X-MAP` `BYTERANGE`, and the playlist is version 4 or, with a map, 6. The
file is the muxer's byte stream unchanged, and `max-files` deletes nothing.
ffmpeg plays both carriers from disk and over HTTP (`m896_hlssink`).

An fMP4 init segment whose sample entry carries a `sinf` gets one `#EXT-X-KEY` per
key format, `METHOD=SAMPLE-AES` for `cbcs` and `SAMPLE-AES-CTR` for `cenc`
(RFC 8216bis 4.4.4.4), written after the `#EXT-X-MAP` as Shaka Packager does,
since a key line before it also covers the init segment, which stays clear.
`key-uri` writes the `identity` key, `URI=<key-uri>,KEYID=0x<kid>`, so the app
serves the 16-byte key there, and `hlssink` never writes it. `$KID$` in
`key-uri` or `fairplay-key-uri` becomes the hex KID. A Widevine `pssh` in the `moov` becomes a
`urn:uuid:edef8ba9-...` key whose URI is the box as a base64 data URI, a PlayReady
one a `com.microsoft.playready` key carrying the PlayReady Object as a UTF-16
data URI, and `fairplay-key-uri` (an `skd://` URI, `cbcs` only) a
`com.apple.streamingkeydelivery` key, each with `KEYFORMATVERSIONS="1"`, in Shaka
Packager's form. A protected init segment with none of these fails. On MPEG-TS
input `key-uri` writes `#EXT-X-KEY:METHOD=SAMPLE-AES,URI=<key-uri>,IV=0x<iv>`
with the IV from `hlssink encryption-iv`, which must equal the `mpegtsmux`
`encryption-iv` the segments were encrypted with, since the TS carries no IV.
`fairplay-key-uri` there writes a `com.apple.streamingkeydelivery` key with no
`IV`, as Shaka Packager does, because the FairPlay license carries the IV, so the
key server needs the `mpegtsmux` key and IV (`m2826_hlssink_ts_sample_aes`,
`m2885_hls_ts_fairplay`). The playlist
model keeps one key per format for each segment, a key staying in effect until one
with its format replaces it, so the writer puts `METHOD=NONE` first when a format
drops out. `hlssrc` decrypts with the `identity` key, fails a segment that has only
DRM keys, and plays both schemes back to the clear access units
(`m2784_cenc_packaging`, `m2792_hls_drm_keys`). Under key rotation (a zero `tenc`
KID) each segment's keys come from its first `moof`, the KID from its `seig` entry
and the Widevine and PlayReady data from its `pssh` boxes, so the key lines change
with the crypto period. A `key-uri` or `fairplay-key-uri` without `$KID$` fails
under rotation, so each key gets its own URI, where Shaka Packager writes one URI
for every period. A key line covers whole segments, so a segment whose fragments
name two keys fails, and with `part-target` the key line of the segment being
written comes before its first part. `hlsmultivariantsink` writes no session key
for rotation (`m2795_hls_key_rotation`).

A `Caps::Text{Utf8}` input, such as `subparse` output, is segmented into WebVTT
files on fixed `target-duration` windows, so the playlist also covers the time
between cues. A cue goes into the window it starts in. Each segment opens with
`WEBVTT` and `X-TIMESTAMP-MAP=MPEGTS:0,LOCAL:00:00:00.000`, which maps cue time 0
to media time 0, as an fMP4 track starting at `tfdt` 0 has it. Cue times count from
the text input's `Segment` start, as the media tracks do.

With `part-target` (milliseconds) `hlssink` writes LL-HLS (RFC 8216bis). Each
CMAF chunk from `mp4mux chunk-duration` becomes one part file,
`seg00003.part0.m4s` beside `seg00003.m4s`, listed as `#EXT-X-PART` with
`INDEPENDENT=YES` on a sync start. A chunk longer than the part target, a
multi-track fMP4, MPEG-TS, WebVTT and `single-media-file` all fail. The playlist
adds `#EXT-X-PART-INF`, `#EXT-X-SERVER-CONTROL:CAN-BLOCK-RELOAD=YES` with a
`PART-HOLD-BACK` of three part targets, the parts of the segment being written
after the last `#EXTINF`, and `#EXT-X-PRELOAD-HINT` naming the next part. Parts
stay listed for the newest three segments, and older part files are deleted. The
`http-server` `FileServer` holds a playlist request carrying `_HLS_msn` and
`_HLS_part` until that part is published, answers 400 at once for a sequence
number more than two past the live edge, and 503 after three target durations.
It holds a request for the hinted part the same way, answering 404 at the
deadline. A playlist with `#EXT-X-ENDLIST` is answered at once. `hlssrc` plays
the parts as they are published (`m2789_ll_hls`).

`i-frame-playlist-location` writes an `#EXT-X-I-FRAMES-ONLY` playlist beside the
media playlist, one entry per keyframe as an `#EXT-X-BYTERANGE` of the segment
holding it (RFC 8216 4.3.3.6), with the segment's keys and map. Each entry lasts
until the next keyframe, and the window follows the media playlist's. For
MPEG-TS the range is the keyframe's input frame, which `tsmux` opens with the
PAT and PMT, so a cut decodes alone. Shaka Packager's ranges start one packet
pair later, past the tables, and are otherwise the same bytes. For fMP4 the
range runs from a keyframe fragment's `moof` to the end of its first sample,
as Shaka Packager writes it. A keyframe further into the fragment gets a range
from the same `moof` to the end of that keyframe, since RFC 8216bis lets an entry
leave out only the `mdat` past the I-frame. Such a cut decodes to the keyframe as
its last picture, so it is larger, and a `mp4mux fragment-duration` of one GOP
keeps every entry to one picture (`m2883_hls_i_frames_inside_fragments`). Shaka
Packager lists only the keyframe that opens each fragment. ffmpeg plays the MPEG-TS form and seeks in it as in Shaka's, and reads
neither packager's fMP4 form past the first entry, since it reads the whole
`trun` across the cut (`m2828_hls_i_frames`).

### hlsmultivariantsink

`hlsmultivariantsink::HlsMultivariantSink` (`std`) writes an HLS multivariant
playlist over one media playlist per input, as gst-plugins-rs's
`hlsmultivariantsink` does over `hlscmafsink`. Each input is an `HlsSink`, so
segmenting, the playlist window, `max-files`, `key-uri`, `fairplay-key-uri` and
HTTP publishing are the same code. Every distinct key the inputs use is listed
once as an `#EXT-X-SESSION-KEY`. Inputs take CMAF track files from `mp4mux cmaf=true`
or MPEG-TS from `tsmux`. A
subtitle rendition also takes timed text cues and writes WebVTT segments:
ffmpeg's HLS demuxer reads a SUBTITLES rendition only as WebVTT text and rejects
`wvtt` fMP4 segments. Fed an IMSC1 track (`ttmlenc ! mp4mux cmaf=true`), it
writes fMP4 segments under an `#EXT-X-MAP` and the variant `CODECS` lists
`stpp.ttml.im1t`, which RFC 8216bis and Apple's authoring spec allow. ffmpeg 9
fails to open such a multivariant playlist, and GPAC reads both renditions
(`m2813_dash_hls_stpp`). The per-input settings are `sinkN-*` properties for inputs
0 to 7, as `compositor` spells gst's request-pad properties: `uri`, `bandwidth`
(0 writes the measured peak segment bit rate), `rendition` (`audio` or
`subtitles`, empty for a variant), `group-id`, `name`, `language`, `default`,
`autoselect`, `audio-group`, `subtitles-group` and `i-frame-uri`. Configure
fails without a variant, on a rendition missing `group-id` or `name`, on a
duplicate name in a group, on a variant naming a group with no rendition, and on
a rendition with an `i-frame-uri`. The playlist is written
once every input has a segment and rewritten when a measured `BANDWIDTH` grows.
`CODECS` lists the variant's codecs and those of the renditions it names, read
from each init segment, and `RESOLUTION` comes from the video sample entry. An
MPEG-TS input is read through a `TsDemuxer` until every audio and video stream
of its PMT has named its codec, H.264 and H.265 (as `hvc1`, which gst's
`hlsmultivariantsink` also writes) from the SPS and AAC from the ADTS header.
AC-3 is `ac-3`, E-AC-3 `ec-3` and MP3
`mp4a.40.34`, the names ffmpeg's HLS muxer writes
(`m2882_hls_ts_audio_codecs`). Any other audio or video stream fails the input. A variant with an
`i-frame-uri` gets an `#EXT-X-I-FRAME-STREAM-INF` after the variants, with the
video codec alone in `CODECS` and the highest keyframe bit rate as `BANDWIDTH`,
as Shaka Packager writes it.
A Dolby Vision entry with a compatible base layer adds `SUPPLEMENTAL-CODECS`,
the Dolby Vision codec and the base layer's brand (`dvh1.08.01/db1p`), and a
`dvh1` / `dav1` entry names its Dolby Vision codec in `CODECS` (`dvh1.05.01`), as
GPAC's dasher writes them (`m2815_dolby_vision_codecs`).
Every video variant has a `VIDEO-RANGE`, and so does its I-frame entry. `PQ` or
`HLG` comes from the Dolby Vision compatibility id (a stream without a compatible
base layer is `PQ`), the `colr` or `vpcC` box, or the parameter sets, in that
order, and from the SPS in an MPEG-TS input. A stream without a colour
description is `SDR`, which RFC 8216bis defines as the meaning of an absent
attribute. `FRAME-RATE` is the average of the first segment, from the `trun`
durations of an fMP4 input or the decode times of an MPEG-TS one. Shaka Packager
writes the same two values for the same clips, except that it leaves
`VIDEO-RANGE` out for an untagged stream (`m2880_hls_video_range`).
`hlssrc` plays the variant its bandwidth cap allows, and ffprobe reads the
multivariant playlist with its audio and WebVTT renditions
(`m2788_hlsmultivariantsink`, `m2827_hls_ts_variants`).

### An MPD from an HLS playlist

`hlstompd::mpd_from_hls` (`hls` and `dash`) describes the segments of a finished
HLS presentation as an `Mpd`, and `g2g-discover <playlist> --mpd` prints it, the
analog of `MP4Box -mpd`. No media file is written. Segment and init URLs are the
playlist's, a variant in another directory gets a `BaseURL`, and an HTTP playlist
gets one on the MPD. The MPD of a local playlist belongs in the playlist's
directory.

Each variant and rendition playlist becomes a Representation with a
`SegmentList`. Variants with the same container and codecs share an
AdaptationSet, each named rendition has its own, and an audio-only variant is
left out when other variants have video. Codecs and picture size come from the
init segment, or from the first MPEG-TS segment, because a variant's `CODECS`
also names its renditions. `EXTINF` values become a `SegmentTimeline`. A rendition's bandwidth is
the highest rate among its byte ranges and first segment.

Every `EXT-X-DISCONTINUITY` and every change of `EXT-X-MAP` starts a Period. A
playlist gives no media start time, so the first segment of each Period is read,
and the first video presentation time of the first playlist with video, or its
first audio time, becomes every Representation's `@presentationTimeOffset`.
GPAC writes one Period and no offset. WebVTT cue times go through
`X-TIMESTAMP-MAP`, and a map that puts cue time 0 after the start of the media is
refused, since the offset cannot be negative.

A `SAMPLE-AES` or `SAMPLE-AES-CTR` fMP4 playlist gets the `ContentProtection`
descriptors `dashsink` writes for the same init segment, plus the Widevine and
PlayReady data that only its `EXT-X-KEY` lines have. An identity or FairPlay key URI
has no DASH form, so a player of that MPD takes the key another way. Variants under
different keys are separate AdaptationSets, each listing the others in an
`adaptation-set-switching:2016` property.

An `EXT-X-I-FRAME-STREAM-INF` playlist becomes an AdaptationSet with the DASH-IF
`trickmode` EssentialProperty, whose value is the id of the video set, and
`@codingDependency="false"`. A DASH segment is whole boxes, so this takes I-frame
ranges that each cover a whole fragment, as `mp4mux chunk-duration` of one picture
gives. The ranges `hlssink` and Shaka Packager write for longer fragments end inside
the `mdat`. A playlist of those is left out with a warning, as is any I-frame
playlist the MPD cannot describe (`m2924_hls_to_mpd_protection`). ffmpeg reads such a
set over HTTP and decodes the source's keyframes from it. It ignores
`@mediaRange` in a local file.

Refused with an error naming the playlist: a live playlist, whole-segment `AES-128`,
MPEG-TS `SAMPLE-AES`, a key that changes while the `tenc` names one key id,
`EXT-X-GAP`, and packed audio. GPAC writes an MPD for a live or encrypted
playlist, which its own player reads no packets from.

ffprobe decodes as many video frames from the MPD as from the playlist, except
that ffmpeg's DASH demuxer plays only the first Period, and GPAC's `inspect`
lists every video frame across Periods. The exception is MPEG-TS byte ranges,
where GPAC lists the wrong number of frames for the playlist itself too.

### dashsink

`dashsink::DashSink` (`dash`) writes a DASH MPD and its segments. Each input pad
takes one CMAF track file from `mp4mux cmaf=true`, or MPEG-TS from `mpegtsmux`
(below), and becomes one Representation, named `video_N`, `audio_N` or `text_N`
after the pad index. The muxers stay upstream, as with `hlssink`, so a GStreamer
`dashsink` line needs an `mp4mux cmaf=true` added per stream. The first `ftyp` on each pad must list the
`cmfc` brand and the `moov` must hold one `trak`, unless the pad carries an
H.265 tile set (below). Any other MP4 input fails the push, because plain
fragmented MP4 can mix tracks in one file and start fragments on non-sync
samples.

`fmp4segment::Fmp4Segmenter` cuts the segments for both packagers, with the same
keyframe and `target-duration` rule as `hlssink`. The init segment goes to
`<rep>_init.mp4` and the segments to `<rep>_NNNNN.m4s`, numbered from 1. The MPD
addresses them with a `SegmentTemplate` and a `SegmentTimeline` in the track
timescale. Each entry's `t` is the first sample's presentation time and `d` is its summed
`trun` durations, and equal back-to-back durations fold into `@r`. Segments cut
on keyframes vary in length, so a fixed `@duration` drifts from the real segment
times. `@codecs` comes from the init segment's sample entry
(`mp4box::sample_entry_info`), and `@bandwidth` is the peak per-segment bit
rate. A Dolby Vision entry with a compatible base layer adds SCTE 214's
`scte214:supplementalCodecs` and `scte214:supplementalProfiles`, as GPAC
writes them. The static MPD is written once every input has reached EOS, through
`mpd::write_mpd`, the parser's twin. `dashsrc` plays the output back byte for
byte, and ffprobe counts every frame through the MPD (`m2781_dashsink`).

With `dynamic=true` the MPD is rewritten after every closed segment once every
pad has its init segment, as `type="dynamic"` with `availabilityStartTime` (the
wall clock at the first frame), `publishTime`, and `minimumUpdatePeriod`,
`suggestedPresentationDelay` and an http-xsdate `UTCTiming` when their
properties are set. `max-files` deletes the oldest segment files per
Representation, and the SegmentTimeline lists exactly the files still on disk,
with `startNumber` and the first `t` advanced to match and
`timeShiftBufferDepth` set to the shortest listed span. When every input has
reached EOS the MPD turns static with a `mediaPresentationDuration`, as gst's
`dashsink2` does. The `http-server` feature serves the MPD, init segments and
segments through the same `FileServer` as `hlssink` (`m2782_dashsink_live`).
With `route-address` and `route-port` the init segments, segments and MPD also
go out as a ROUTE session, described in [transports.md](transports.md#route).

When every track is text, `mp4mux` sends the header of a fragmented file as soon as the
stream opens, so the live MPD does not wait for the first cue. Until a cue comes, and in every
Period without one, the text AdaptationSet has a `SegmentTimeline` without entries,
which the DASH schema allows. dash.js never shows a text track that a later MPD adds to
a Period it already plays. ffmpeg cannot open the MPD before the first cue, because it
requests a text segment that does not exist (`m2963_dash_live_text_before_first_cue`).

`low-latency=true` serves each segment while it is being written. It needs
`dynamic`, `http-port` and `chunk-duration` on an `mp4mux`, and refuses
`route-address` without `route-low-latency`, and
`splice-periods` or a text track without `minimum-update-period`. Each CMAF chunk is appended to
the open segment file and sent at once as an HTTP chunk to every client that has
requested the file (`growingfile`). The segment ends when the chunk opening the
next one arrives, and later requests get a `Content-Length`. A request for the
next segment is held until its first chunk arrives, up to three target
durations, and gets 404 when the stream ends first. A `Range` on a growing file
is ignored.

The live MPD then uses `SegmentTemplate@duration` with `$Number$`, as GPAC's
dasher does by default, so a client computes the next segment's name and time
without an MPD reload. The first MPD is written once every Representation has a
whole segment, and `@duration` is the measured length of that first segment.
`availabilityTimeOffset` is that length less the longest chunk, and
`availabilityTimeComplete` is `false`. `availabilityStartTime` is set so that a
segment's availability time is the arrival of its first chunk, on the input that
arrives last. `presentationTimeOffset` is the earliest first `tfdt`. After the
first segment each cut goes to the sync chunk nearest the segment's computed
start, so AAC frames, which do not fill a segment exactly, never add up to a
drift. A stream with one chunk per segment fails the push.

DASH lets a segment start at most half a duration from its computed time. With
`minimum-update-period` set, a video keyframe later than that, as after a forced
keyframe, starts a new Period, and so does a splice point with `splice-periods`.
The other inputs' media past that limit waits in `dashsink` until the keyframe is
known, so every track is cut at the same instant. `@duration` is measured again on
the new Period's first segment, and the live MPD lists the Period from then on.
The Periods before it get a SegmentTimeline, because their last segment can be
shorter or longer than `@duration`. Without `minimum-update-period` players never
reload the MPD, so the late keyframe fails the push. Segment numbers run on, so a
player that has not reloaded the MPD yet requests the new Period's segments by the
numbers of the old one, and `dashsrc` skips the ones it has played that way
(`m2907_dash_low_latency_periods`).

On a `.ts` pad each frame of `mpegtsmux` is a chunk, so `availabilityTimeOffset`
is the segment length less one frame. A text track has media only where a cue is, so its segments have no fixed
length. Each fragment of it becomes a whole segment as it arrives, listed in a
SegmentTimeline, which players find at the next MPD reload. `mp4mux` sends a cue at
once when the cue is at least `chunk-duration` long. `availabilityTimeOffset` on the
text is its longest listed segment, so a player shows a cue without waiting for the
cue's end (`m2908_dash_low_latency_text_and_ts`).

With `scte-35=inband` a cue goes ahead of the next chunk, in the middle of the open
segment, as ISO/IEC 23009-1 allows between an `mdat` and a `moof`. The same event is
written again ahead of the first `moof` of the segment after it, for players that join
there. A `.ts` segment carries it the same way in packets on PID 4, and the repeat is
left out when the splice is already past, because an `emsg` there counts its time from
the segment start (`m2962_dash_low_latency_inband_events`).

`timeShiftBufferDepth` is written without `max-files` too, because
ffmpeg takes a missing one as zero and requests segments twice. At EOS the
static MPD has a SegmentTimeline (`m2849_dash_low_latency`).

`target-latency` (ms) writes the DASH-IF low-latency live service offering, and needs
`utc-timing-url`. The live MPD gets a `ServiceDescription` with `Latency@target`,
and `@referenceId` naming the video's `ProducerReferenceTime`, or the audio's
without video. With `utc-timing-url` alone each audio and video AdaptationSet still
gets its `ProducerReferenceTime`: `@presentationTime` is the `presentationTimeOffset`,
`@wallClockTime` the wall clock at which the encoder had that media, and its
`UTCTiming` is the MPD's. Its `@id` is the set's own, the same in every Period,
because dash.js looks for `@referenceId` in each one. Each CMAF set has a
`Resync type="0"` whose `@dT` is the longest chunk. Representations of a set share
the smallest `availabilityTimeOffset`. `@profiles` lists
`http://www.dashif.org/guidelines/low-latency-live-v5` only when every set of the
MPD keeps to it, so not with a text or `.ts` input, nor with segments as long as the
target latency in a bitrate ladder (`m2909_dash_low_latency_profile`). The wall clock
is the host's, so it must be in step with the server at `utc-timing-url`. Without a
`ServiceDescription` dash.js takes `suggestedPresentationDelay` as its target.
`dashsrc` starts the target latency behind the live edge unless
`presentation-delay-ms` is set.

Inputs share an AdaptationSet, in pad order, when their content type, sample
entry fourcc (the `frma` format when encrypted), `mdhd` language and
ContentProtection all match, so a bitrate ladder of one codec forms one set and
each audio language its own. A player switching Representations skips or repeats
media unless segment N starts at the same instant in each, so every MPD write
compares the listed segment starts across a set, to one tick of the coarser
timescale, and at EOS the segment counts. A mismatch fails the push, naming both
inputs. Each set has an `id`, as in GPAC's and Shaka Packager's MPDs, counted from
1 over the whole presentation, so it stays the same across MPD updates and
Periods (`m2879_adaptation_set_id`). `segmentAlignment="true"` is written only on a set of more than one
Representation. A `wvtt` input (M2785) becomes a `text` set with
`mimeType="application/mp4"` and `codecs="wvtt"`. An `stpp` input becomes a
`text` set with `codecs="stpp.ttml."` and the profile named by the `codecs`
parameter of the entry's `mime` box, so `stpp.ttml.im1t` for `ttmlenc`. GPAC
reads the samples through the MPD, and dash.js adds each cue at its written time
(`m2813_dash_hls_stpp`). Every `text` set gets
`<Role schemeIdUri="urn:mpeg:dash:role:2011" value="subtitle"/>`, as Shaka
Packager writes it, because dash.js gives a text set without a Role the
`captions` kind (`m2836_dashsink_subtitle_role`). `Period::select`, which
`dashsrc` uses, picks from the video set. ffprobe lists every rendition of a
ladder (`m2786_dashsink_ladder`).

With `profile=on-demand` (ISO/IEC 23009-1 isoff-on-demand) each Representation
is one file, `<rep>.mp4`: the init segment, a `sidx` v1 with one SAP type 1
reference per segment, then the segments. Segments are appended to
`<rep>.mp4.part` while streaming, and the file is assembled at EOS once every
segment size is known, so the profile refuses `dynamic` and `max-files`. The MPD
names the file in a Representation `BaseURL` and addresses it with `SegmentBase`
`indexRange` and `Initialization range`. `dashsrc` resolves a Representation's
own `BaseURL` against the Period's, and ffprobe counts every frame through both
the file and the MPD (`m2787_dashsink_on_demand`).

A pad linked to `mpegtsmux` gets `.ts` segments instead, one Representation for
the whole program, as GPAC's dasher writes with `muxtype=ts`
(`m2851_dashsink_mpeg_ts`). `tssegment::TsSegmenter` cuts them, shared with
`hlssink`, and `hlsmultivariantsink`'s `TsCodecProbe` reads each stream's codec
from its SPS or audio frame header, with the names `hlsmultivariantsink` writes
(`m2882_hls_ts_audio_codecs`). Frames wait in memory until every stream has a
codec, and the push fails after 5 s of media without one. A segment whose first
keyframe has no SPS also fails, because a player can start at any segment, so
the parser ahead of the muxer needs `config-interval=-1`. The Representation has
no `initialization`, `mimeType="video/mp2t"` (`audio/mp2t` without video), one
`codecs` entry per stream in PMT order, with `hev1` for H.265 because the
parameter sets are in band, and a 90 kHz timescale. `mpegtsmux` adds a decoder
delay to every PES timestamp, so the timeline's `t` includes it and
`presentationTimeOffset` states it. GPAC writes neither. The AdaptationSet has
`segmentAlignment` and `bitstreamSwitching`, and a `ContentComponent` per stream
when the program has several. The MPD's profile is `mp2t-simple`, listed next to
`isoff-live` when other pads take CMAF. `profile=on-demand`, `route-address` and
SAMPLE-AES streams fail with an error. GPAC reads every frame of a muxed program
and of single-stream programs. ffmpeg decodes single-stream programs to the
source's frames, and fails on any Representation that muxes two streams, GPAC's
included, so a player built on it needs one `mpegtsmux` per stream.

With `splice-periods=true` each SCTE-35 splice point starts a new Period, so an ad
server can replace the Period of a break. The cue arrives as
`PipelinePacket::SpliceInfo` on the video branch, which `h264parse`, encoders and
`mp4mux` pass on (see SCTE-35 over TS), so `tsdemux name=d d. ! h264parse !
mp4mux cmaf=true ! dashsink name=s splice-periods=true d. ! aacparse ! mp4mux
cmaf=true ! s.` is enough. A `splice_insert` with an auto-return break duration
starts a Period at both ends of the break, any other `splice_insert` or
`time_signal` at its own time, an immediate one at the cue's position, and a
cancel removes the splices of its event. Repeats of a section are ignored.
Media time counts from each track's `Segment` start, so the splice time is moved by
the distance between a fragment's PTS and its media time. `mpegtsmux` passes the cue on
too, whatever its `scte-35-pid`, so a `.ts` pad starts its Periods the same way, and
its `presentationTimeOffset` includes the muxer's decoder delay.

The first input a cue arrives on leads: the Period starts at that input's first
keyframe at or after the splice time, as in GPAC's dasher, since nothing else is
decodable from its first frame. Fragments of the other inputs that end past the
splice time wait in `dashsink` until that keyframe is known, then are cut at their
first sync sample at or after it. A cut inside a fragment rewrites it as two
(`fmp4split`), with its sample encryption entries when encrypted. A cue that
arrives after another input has passed its splice time moves the splice to that
input's position. `presentationTimeOffset` is the same instant in every track's
timescale. Period ids count up from 0 and stay the same across MPD updates.
Segment numbers run on through all Periods. A live MPD lists a new Period once
every audio and video track has a segment in it, and drops one when `max-files`
has deleted its last segment. With `profile=on-demand` each Period has a file per
Representation, `<rep>.mp4`, `<rep>_p1.mp4` and so on, because a `sidx` indexes one
Period. GPAC reads every packet through both profiles. ffmpeg's DASH demuxer plays
only the longest Period (`m2844_dashsink_splice_periods`).

`scte-35` passes the cue sections to the player, with or without `splice-periods`,
under the values of GPAC's dasher `scte35` option. `xmlbin` writes an `EventStream`
of scheme `urn:scte:scte35:2014:xml+bin` with the section in base64 in
`Signal/Binary`, and `inband` writes `emsg` version 1 boxes of scheme
`urn:scte:scte35:2013:bin` ahead of the first `moof` of the video segment that is
open when the cue arrives, announced by an `InbandEventStream` on each video set.
`all` does both and `none`, the default, drops them. A `.ts` segment opens on its
`emsg` boxes in transport packets of PID 0x0004, which ISO/IEC 13818-1 reserves for
adaptive streaming. Each box starts a payload unit and adaptation field stuffing fills
its last packet. They are version 0, whose time counts from the segment's start, since
version 1 counts on a movie timeline (`m2905_ts_inband_events`). DASH-IF IOP 4.3
clause 5.5.3.3 lists both schemes, and names SCTE 214-1 and 214-3 as their source. An
event's `id`
counts distinct sections, since a cue-out and its cue-in share a splice event id,
and its duration is the `splice_insert` break duration, or for a `time_signal` the
longest `segmentation_duration` of its segmentation descriptors
(`m2904_time_signal_durations`). An MPD event is listed in
the Period that holds its splice time, at 0 in the Period it starts. A live MPD
drops an event once it ends before the oldest listed segment. MP4Box decodes the
`emsg` boxes, and dash.js plays all Periods and fires both forms of the event at
the splice (`m2845_dashsink_scte35_events`).

`dashsrc` sends both forms of the event on as `PipelinePacket::SpliceInfo`, ahead of
the segment, and `qtdemux`, `fmp4demux` and `tsdemux` pass it to their video port. An
MPD event goes out a segment before the one its time falls in, an `emsg` with the
segment or chunk it is in. The section's own splice time counts on the clock of the
stream that was packaged, so `dashsrc` changes its `pts_adjustment` until the splice
time is the event's media time: the Period-relative time plus
`presentationTimeOffset` and the media the track's edit list skips. A section goes out
once however often the MPD, its reloads and the segments repeat it, and again after a
seek. An event that ended before the first segment played is left out. With two
`dashsrc` on one MPD only the one playing the video sends events. GPAC 26.07 leaves
`presentationTimeOffset` off its `EventStream`, so the cues of its `xmlbin` MPDs are in
place when their media starts at 0 and late by the offset otherwise
(`m2903_dashsrc_scte35`).

A pad can also take the fragmented `mp4mux` output of an H.265 tile set, one
`hvc2` tile base and its `hvt1` tile tracks (see H.265 tiles), which `dashsink`
lays out as GPAC's dasher does. Each track becomes a Representation with its
own segment stream, and every Representation of the pad shares one init
segment holding all the tracks, `video_N_init.mp4`. A `moof` goes to the
Representation of its `tfhd` track, together with the `styp` and `prft` ahead
of it and the boxes after it, and a `moof` with more than one `traf` fails the
push. Each track's own `Fmp4Segmenter` cuts its segments, so the tracks cut at
the same IDRs. The tile base is `video_N` and tile track T is `video_N_T`.
`hvt1` has no `hvcC`, so a tile's `codecs` is the base's `hvc2` string with
`hvt1` in its place, as GPAC writes it. Each track gets its own AdaptationSet.
The base's carries an EssentialProperty SRD (`urn:mpeg:dash:srd:2014`)
`1,0,0,0,0,W,H`, which a player without SRD support must skip, since the base
decodes nothing alone. Each tile's carries a SupplementalProperty `1,x,y,w,h`
from its `trif` region, and its Representation names the base in
`dependencyId`. Tiles of one region from several pads join one set, as a ladder
does. With `profile=on-demand` each track's file starts with the shared init.
GPAC 26.07 reads the MPD in both profiles, and `gpac -i dash.mpd tileagg @ -o
x.hevc` rebuilds a stream ffmpeg decodes to the frames it decodes from the
source (`m2837_dashsink_hevc_tiles`). GPAC's own MPD for the fixture has the
same sets, descriptors, `dependencyId` and shared init, with its SegmentTemplate
on the AdaptationSet and a fixed `@duration`.

`dashsrc` plays such a tile set. A Representation is a tile base when `hvt1`
Representations name it in `dependencyId`, and each AdaptationSet of those is one
tile whose Representations are its qualities, which is also how GPAC lays out
several encodes around one base. `visible-region` (`x,y,width,height` in SRD
coordinates) is GPAC's visibility hint. The tiles it overlaps play at one step of
their qualities. A hidden tile plays at its lowest quality, as in GPAC's `dashin`,
so a viewer who turns sees a picture before the next segment.
`tile-mode` is `dashin`'s `tile_mode`, with its values: it ranks the tiles by row or
column, and the tiles of the first rank go up their qualities together as far as the
bandwidth allows, then the next rank's. Without `max-bandwidth` or `abr` a tile plays
one quality lower per rank (`m2931_dashsrc_tile_mode`).
`skip-hidden-tiles` leaves the hidden tiles out, like `dashin`'s `skip_lqt`, and a
tile with one quality is always left out when hidden, because fetching it saves
nothing. A step is taken when the base, the visible tiles and the fetched hidden
tiles fit `max-bandwidth` or the `abr` estimate. The region is read before each
segment, so a `VisibleRegionController` clone or
`GraphMutator::set_property` moves it during playback, and segments start at
an IDR, so a tile that comes into view decodes. The base and tile segments are
downloaded together and leave as one frame, whole, so `low-latency` does not
apply. For each tile track without samples the frame ends in a `moof` with a
duration-is-empty `tfhd`, so `qtdemux` finishes the pictures without waiting for
the next segment. A tile segment a live origin does not serve makes that tile
grey. `Mp4DemuxN` reads a further `moov` in a fragmented stream as new tracks,
since `dashsrc` sends the init segment again when the quality changes. `fmp4demux`
joins a tile set with the same `TileSets` when the file's first track is the tile
base, without `tile-drop`. Played from
GPAC's package, from `dashsink`'s and from a two-quality GPAC package, the visible
tiles decode to the source's samples in ffmpeg (`m2868_dashsrc_hevc_tiles`), and
the hidden ones to the samples of the low quality encode
(`m2898_dashsrc_hidden_tile_quality`).

An init segment with an `encv` or `enca` sample entry gets ContentProtection on
its AdaptationSet: `urn:mpeg:dash:mp4protection:2011` with the scheme as `value`
and `cenc:default_KID`, both read by `parse_sinf`, then one descriptor per `pssh`
in the `moov`, named by its SystemID, with the box in `cenc:pssh`. The PlayReady
descriptor also gets `value="MSPR 2.0"` and the PlayReady Object (the box's data)
in `mspr:pro`, as Shaka Packager writes it. `widevine-license-url` and
`playready-license-url` add a `dashif:Laurl` (DASH-IF IOP part 6,
`https://dashif.org/CPS`) to that system's descriptor, and fail the track when its
`moov` has no `pssh` for the system (`m2791_dash_license_urls`). A zero `tenc` KID
marks in-band key rotation, and the descriptors then carry no `cenc:default_KID`,
`cenc:pssh` or `mspr:pro`, as DASH-IF IOP part 6 9.3 has it, keeping only the
license URLs. `@codecs`
names the codec in the `sinf`'s `frma`. The key never goes into the MPD. ffmpeg's
DASH demuxer takes no `-decryption_key`, so the presentation is checked only
through the parsed MPD.

### HTTP serving

The `http-server` feature serves pipeline output over plain HTTP/1.1, one
request per connection.

`hlssink http-port` (`http-address` picks the interface, `0` turns it off)
answers GET and HEAD for the files the sink has written: the playlist, the init
segment and every segment `max-files` has not yet deleted. A request resolves by
its last path segment, so a `playlist-root` prefix still matches. Any other name,
including a deleted segment or a file the sink did not write, is a 404. The
listener binds at configure, so a taken port fails the run before any frame
flows. A request with one `Range` gets `206 Partial Content`, read from disk
without loading the whole file, and one past the end gets `416`. Several ranges
or a malformed header get the whole file, which RFC 9110 allows.

`httpserversink` streams one muxed byte stream to every client that GETs it,
with `Transfer-Encoding: chunked` and a zero-length chunk at EOS. A client that
connects mid-stream gets its response headers at once, then waits for a frame it
can start decoding at:

- MPEG-TS: a frame whose `FrameTiming::keyframe` is set.
- fMP4: a `moof` whose first sample is a sync sample of the lead track, after
  the stream's `ftyp` + `moov`.
- Matroska (`matroskamux streamable=true`): a frame whose first SimpleBlock or
  BlockGroup is a lead-track keyframe, after the EBML header, Info and Tracks. When the keyframe
  falls inside a Cluster, the client gets an unknown-size Cluster header with
  the current Cluster's Timestamp ahead of it.

The lead track is the first track in the `moov` or Tracks, the same one
`hlssink` takes its segment durations from. There is no per-client queue: a slow
client slows the pipeline, as `tcpserversink` does, and a client whose write
fails is dropped.

### DASH

`dashsrc::DashSrc` (`dash`) is the MPEG-DASH analog. It parses a static MPD with
the `mpd` parser over `roxmltree`, selects a Representation, and streams its fMP4
init and media segments into `fmp4demux`.

A Representation whose `mimeType` subtype is `mp2t` streams into `tsdemux`
instead, with `MpegTs` caps set from the first MPD fetch
(`m2852_dashsrc_mpeg_ts`). A Period that changes the container fails. It plays both `dashsink`'s and
GPAC's MPEG-TS packages.

A Representation addresses its segments by a `SegmentSource`, one of three:

- a `SegmentTemplate`, either the `@duration` profile or a `SegmentTimeline`
  whose `<S t d r>` entries expand into per-segment times, addressed by
  `$Number$` or `$Time$`
- a `SegmentList`, an explicit ordered list of `<SegmentURL>`, each a `@media`
  URL or a `mediaRange` byte range of the `BaseURL` resource, with an
  `<Initialization>`, timed by `@duration` or a `SegmentTimeline`
- a `SegmentBase`, one resource whose fragment byte ranges live in a `sidx`
  Segment Index box at `indexRange`, fetched and parsed at run time via
  `parse_sidx` and `Sidx::subsegments`, the index bytes never pushed downstream

All three resolve to one `ResolvedSegment { url, byte_range, time }` list, so a
range-carrying entry fetches just its sub-range with an HTTP `Range` request, the
DASH analog of HLS `#EXT-X-BYTERANGE`, letting a single-file CMAF DASH stream
play. The `@presentationTimeOffset` of a `SegmentTemplate` or `SegmentList` is the media instant that
lines up with the start of the Period, so `$Time$` URLs keep the media value
while every `ResolvedSegment.time`, and with it seek matching and the
Period-boundary `Segment`, is period-relative presentation time.

A dynamic live MPD is reloaded on its `minimumUpdatePeriod`, each new segment
played once tracked by start time, ending when the manifest turns static, the
same shape as the HLS live reload. Its wall-clock window comes from
`availabilityStartTime` plus `Period@start` bounded by `timeShiftBufferDepth`,
with `@availabilityTimeOffset` publishing each segment that many seconds before
its nominal completion, clamped to one segment duration so a chunked packager's
in-progress segment is reachable but nothing beyond it.

Every addressing mode but SegmentBase is held to the same availability rule. A
segment is fetched once `availabilityStartTime` plus `Period@start` plus its end,
less the clamped `@availabilityTimeOffset`, has passed on the server clock. The
`@duration` profile, each `SegmentTimeline` `<S>` entry and a `SegmentList` are
stretches of equal-length segments, so one window computation serves all three.
A negative `@r` repeats to the next entry's `@t`, else the Period end, else until
the clock stops it. The server clock comes from the first supported `UTCTiming`
element that answers. The `ntp` and `sntp` schemes send one NTP v4 client request
over UDP with a one second timeout.

A media segment or live reload that fails with a transport error, 5xx, 404 or 425
is retried three times with a 250 ms doubling backoff, gst adaptivedemux2's
`max-retries` default, in both `DashSrc` and `HlsSrc`. A buffered fetch that
hits an early EOF retries the whole request, including the requested byte range.
So does one whose server sends nothing for 15 s. For a live DASH segment the limit
is at least the segment's duration, because a low-latency origin holds the response
until the next part is written. A blocking HLS playlist reload has its own limit of
the target duration plus one second.
On a live DASH segment,
repeated 404 or 425 answers count against that budget at most once per segment
duration. Startup manifest and playlist fetches do not retry. A live DASH
segment that still answers 4xx or 5xx, or drops the connection, after its retries
is skipped and the run goes to the manifest reload, as `HlsSrc` does. A static
MPD still fails the run on the same answer.

A live MPD with `@duration`, or with entries listed ahead, addresses segments
that are not available yet. The source sleeps until the next one is and fetches it
from the MPD it has, reloading only once the reload interval has passed. A segment
counts as played when it starts before the middle of the last one played, because
`@duration` can put a segment up to half its length away from where a later
SegmentTimeline lists it (`m2850_dash_low_latency_playback`).

`keep-target-latency=true` holds a live presentation at its target latency, which is
`presentation-delay-ms`, else the `Latency@target` of the `ServiceDescription`, else
`suggestedPresentationDelay`. The latency is the time from the encoder to the
presentation deadline on the pipeline clock. The encoder's time comes from the
`ProducerReferenceTime` that `Latency@referenceId` names, or without one from
`availabilityStartTime`. Before each segment the source works out the rate that
removes the difference over that segment, within `PlaybackRate@min` and `@max`, or
0.96 to 1.04 when the MPD has none, and sends a `Segment` with that rate. Sinks pace video by it,
and audio needs a `scaletempo` behind its decoder, which stretches across the rate
change without losing samples. The new `Segment` starts where its media does. `tsdemux`, the
parsers, the decoders, `deinterlace`, `videorate`, `scaletempo`, `audiobuffersplit` and
the caption extractors send what they hold ahead of it (`m3051_held_frames_segment`,
`m3054_held_media_segment`). The rate goes above 1
only while segments arrive at least 100 ms before they are due, so a target the
download cannot meet does not stall playback. A seek ends it for the rest of the run
(`m2960_dash_target_latency`).

`playbin` sets it for a live MPD whose `ServiceDescription` has a `Latency`. `uridecodebin`
has a `keep-target-latency` property of its own, off by default, because its output can go
to a file. In both, and for `dashsrc ! decodebin`, the auto-plugger puts a `scaletempo`
behind the audio decoder (`m3090_playbin_target_latency`).

A reloaded live MPD whose newest segment starts before the last one played comes
from an origin that started its timeline over. The source sends a `Flush` and
starts again at the live edge of the Period now playing.

A multi-Period live MPD is played as gst's `dashdemux2` plays it. Playback joins
the Period holding now minus the presentation delay. A Period with an end, its
`@duration` or the next Period's `@start`, offers `ceil(span / d)` segments
(ISO/IEC 23009-1 segment count), so the window never reaches past it. The next
Period starts once the current one's last segment has been offered, since a
manifest may list a Period before the one playing has ended.

`with_abr()` makes it throughput-adaptive on the same shared
`abr::BandwidthEstimator` as `HlsSrc`. A `load_rep` helper resolves any
Representation, Template, List or `sidx`-fetched SegmentBase, into the run loop's
segment, timescale and init working set, and the estimate-derived cap drives both
the per-reload pick and a per-segment re-selection, so a static VOD adapts within
one pass, re-emitting the init on a switch. A switch is any change of the
Representation playing, the per-segment re-selection or the pick after a
manifest reload. After it the walk resumes after the last segment played, whose
start time is kept with its own timescale and rescaled to the new one, since a
live list resolved at the switch can start later than the old one.

`low-latency=true` changes how a segment is consumed, not when it is fetched. The
response body is read as a stream and each complete CMAF chunk, `styp` or `moof`
plus `mdat`, is pushed downstream as it arrives, so a segment the packager is
still writing flows at chunk latency instead of segment latency. The split is
`fmp4::CmafChunker`, an incremental box framer over the arriving bytes sharing
`mp4box::next_box_len` with `fmp4demux`, that cuts after every `mdat` and bounds
both a declared box size and its pending run by the segment cap, so a hostile
length fails the fetch instead of buffering on it. Every byte comes out exactly
once in order, so the demuxer sees the same byte stream a whole-response fetch
delivers. An MPEG-TS segment goes on in runs of whole packets as they arrive, the
first run once it includes a PES timestamp, which places the segment on the timeline
(`m2961_dash_low_latency_mpeg_ts_playback`). Byte-range segments and a set `prebuffer-ms`, which owns emission
order, stay on the whole-response path.

## Still images

A still image is the smallest case of a byte stream carrying coded frames, and it
takes the same shape as a container. A PNG or WebP file is
`CompressedVideo{Png}` or `CompressedVideo{WebP}`, one access unit per file, so
`pngdec` and `webpdec` are ordinary decoders that `decodebin` auto-plugs, and a
still is one frame of a video stream rather than a separate kind of media.
`typefind::sniff_caps` types both by magic, the PNG signature and `RIFF` plus
`WEBP`, which is what a `.png` or `.webp` extension resolves through, since
filesrc arms content sniffing on an extension it does not know. JPEG is
deliberately not typed by content: `mjpegdec` takes one whole access unit per
buffer, so a `.jpg` would plug a decoder that fails past the source's read size
until a `jpegparse` exists.

A still image is also a one-frame `CompressedVideo` stream whose decoders,
`MjpegDec`, `PngDec` and `WebPDec`, take one whole image per buffer, so a byte
source that hands over read-sized chunks needs a framer between them.
`jpegparse` and `pngparse` walk the format's own structure, JPEG markers and PNG
chunks, and emit one image per buffer with the geometry its header declares. The
auto-plug chain splices the framer ahead of the decoder, which is what lets a
`.jpg` be typed by content at all.

`mjpegdec` decodes with the pure-Rust zune-jpeg. zune-jpeg has no RGB to RGBA
mapping, so an RGB-coded JPEG decodes to RGB and `videoconvert` adds the alpha.
On Linux with `ffmpeg-long-tail`, a JPEG zune-jpeg rejects, such as one with
12-bit samples or a sampling factor of 3, is decoded by libavcodec's MJPEG
decoder and converted to RGBA, then follows the same output path.

Interlaced motion JPEG in AVI stores each frame as two JPEG images, one per
field, each half the height the AVI header declares. `jpegparse` treats an image
under three quarters of the upstream frame height as a field, the threshold
ffmpeg and GStreamer use, and sends both fields of a frame as one buffer declared
at twice the field height. `mjpegdec` decodes an access unit whose first image is
half the declared height as two fields and weaves their rows into one frame with
`Interlace::Interleaved` caps, the first field on the even rows, as GStreamer's
`jpegdec` does. ffmpeg puts the first field on the odd rows instead when the AVI
fourcc is `MJPG` and the `strf` extradata carries no AVID `PAL` token. The caps
have no field order to carry that from `avidemux`, so g2g does not follow it.

The decoders do not assume one file per buffer, because a byte source hands over
read-sized chunks (`filesrc`) or whole files (`multifilesrc`). Both cases go
through `stillimage::ImageAssembler`, which accumulates until the format's own
self-describing length says an image is complete: a PNG's chunk list walked to
the end of `IEND`, or a WebP's RIFF size field. Other bytes behind an image are
skipped up to the next signature. A stream that ends mid-image
reports it at EOS rather than decoding a partial file, and the bytes held while
waiting are bounded, so a plausible signature followed by silence cannot grow the
buffer for as long as the stream flows.

Geometry is the file's word, so it is checked against a per-side and a total-byte
budget (`stillimage::rgba_byte_size`) before any buffer is sized. Both decoder
crates size their output from the header, and a 100000x100000 `IHDR` or a
20000x20000 `VP8X` canvas would otherwise ask for tens of gigabytes from a file
of a few dozen bytes.

Output is always 8-bit RGBA, with palette and sub-byte grayscale expanded, 16-bit
narrowed to its high byte, and alpha added where the file has none, announced by
a `CapsChanged` before the first frame and on any change, since a sequence of
stills can change size mid-stream. `pngenc` is the inverse: RGBA or RGB in, one
lossless PNG per frame, `compression-level` as zlib's 0 to 9. There is no WebP
encoder, because the only pure-Rust one does VP8L lossless alone, with none of
`webpenc`'s quality, speed or preset knobs.

`jpeg2000parse` is the same element over a third format. It takes bare JPEG 2000
codestreams and JP2 files and emits one codestream per buffer. A codestream's
length comes from its tile-part headers, and a tile-part with no length runs to the
end-of-codestream marker. Boxes behind a JP2 file's codestream are skipped. The
picture size comes from the SIZ segment, and the caps colorimetry from the JP2 `colr`
box when it names sRGB, greyscale or sYCC. A bare codestream states no colour, so it
keeps the upstream colorimetry. The caps have no field for the component layout, so
the read-only properties `sampling`, `num-components`, `bit-depth` and `profile`
give it for the last picture. A picture with over four components or over 65535
tiles is dropped, and a JP2 file with a palette fails, since the palette is outside
the codestream.

PNM (`pnmenc` and `pnmdec`, `VideoCodec::Pnm`) is the same still-image shape with
no extra crate: a Netpbm PBM, PGM or PPM, `P1` to `P6`. `pnmenc ascii=` writes
ASCII P3 instead of binary P6. Decode always emits packed RGB8, with PGM and PBM
expanding to grey and black-white, because there is no GRAY8 raw format. The
`.pnm`, `.ppm`, `.pgm` and `.pbm` extensions type by name and `P1` to `P6` by
magic, so `filesrc location=x.ppm ! decodebin` plugs `pnmdec`. An ASCII raster that
spans buffers is read on from its last whole number.
