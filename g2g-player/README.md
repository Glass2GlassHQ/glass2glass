# g2g-player

An embeddable media player on glass2glass, modelled on libmpv. `Player` loads a URI or a `gst-launch` line, plays, pauses and seeks it, and reports state through one event queue and named properties. Video is drawn into the host's own OpenGL framebuffer, or into a wgpu texture with the `wgpu` feature.

```rust
use g2g_player::{GlRenderContext, GlTarget, LoadOptions, Media, Player, Property};

let player = Player::new();
player.observe(Property::Duration);
player.set_update_callback(|| { /* schedule a redraw */ });
player.load(Media::Uri("file:///path/clip.mp4"), LoadOptions::default())?;

// on the GL thread, with the context current
let mut render = GlRenderContext::new(&player, |name| get_proc_address(name));
unsafe {
    render.render(GlTarget { framebuffer: fbo, width, height, flip_y: true, bits_per_channel: 8 })?;
}
```

A launch line includes `playervideosink` for video, `playeraudiosink` for host
audio, or both. Call `player.set_audio_callback(callback)` before loading to
receive host audio. URI loads select that output automatically. The playback
thread calls the callback with borrowed interleaved PCM and its negotiated
format, rate, channel layout, and timing. URI playback uses playbin's audio
conversion chain. A launch line can pin its own format and rate.
`AudioOutputEvent::Flush` tells the host to discard previously queued samples
after seeking.

## Speed and volume

`set_speed(2.0)` plays twice as fast at the same pitch, by a seek to the current
position, so the media has to be seekable. `set_volume` is a linear gain with 1.0
as the unchanged sound. The speed, the volume and `set_mute` stay set across loads.

## Audio and subtitle delay

`set_audio_delay_ns` plays the sound later than the picture, or earlier for a
negative delay. A change while a file plays is a seek to the current position, so
the media has to be seekable. `set_subtitle_delay_ns` does the same for the
subtitles of one slot, without a seek. The `Subtitle` slot's delay also applies to
an embedded track, from the next decoded frame on, so a paused picture keeps its
subtitles. Both delays stay set across loads.

## Playlist

```rust
player.observe(Property::PlaylistPos);
let first = player.playlist_append(Media::Uri("file:///music/01.flac"));
player.playlist_append(Media::Uri("file:///music/02.flac"));
player.playlist_jump(0)?;
```

`playlist_append`, `playlist_insert`, `playlist_remove`, `playlist_move` and
`playlist_clear` edit the list, `playlist_jump`, `playlist_next` and
`playlist_previous` pick the entry that plays, and `set_loop_playlist` starts
over after the last one. `load` replaces the list with one entry, `stop` empties
it. `playlist_clear` keeps the entry that plays, and removing that entry goes on
with the one after it, as in mpv.

The next entry is opened up to five seconds ahead and starts at the time the
current one ends. In the host audio callback the first buffer of an entry
arrives within 1.4 ms of the end of the entry before it, as every other buffer
does. An entry that takes longer to open than the current one has left to play
starts late. Position, duration, tracks and seeks are those of the current entry.

`Event::EntryStarted` and `Event::EntryEnded` name the entry. One that does not
open posts its error and the next one is played. The last entry stays open at
its end.

## Chapters

`Property::ChapterList` is the title and start of each Matroska or MP4 chapter,
and `Property::Chapter` the index of the current one. `seek_to_chapter`,
`next_chapter` and `previous_chapter` seek to them. More than five seconds into a
chapter, `previous_chapter` goes back to its start.

## Loops

`set_loop_file(true)` repeats every entry until it is switched off, and
`set_ab_loop(Some((start, end)))` repeats a range of the current one. The range
is cleared when another entry starts. The jump back is a flushing seek, so it is
not gapless: `Event::Seek` and `AudioOutputEvent::Flush` arrive as for any other
seek. A list of one entry with `set_loop_playlist` repeats without a gap. Media
that cannot seek plays once with `set_loop_file`, and `set_ab_loop` refuses it.

## Subtitles

`set_subtitle_file` loads an SRT, WebVTT, SSA/ASS or TTML file. ASS keeps its
styling in the `Subtitle` slot, from a file and from an embedded Matroska track.
The `Caption` slot draws it as plain text.

Drawn from ASS: `PlayResX` and `PlayResY`, `WrapStyle`, `ScaledBorderAndShadow`,
`Kerning`, every style column but `SecondaryColour`, `AlphaLevel` and `Encoding`,
layers, margins, and the tags `\b \i \u \s \fn \fs \fsp \fscx \fscy \frz \c`
`\1c \3c \4c \alpha \1a \3a \4a \bord \shad \an \a \pos \move \fad \fade \q \r`
`\N \n \h`.

Not drawn, and left out of the text:

- vector drawings (`\p`) and clips (`\clip`, `\iclip`)
- animated tags (`\t`), karaoke (`\k`), its colour (`\2c`, `\2a`) and `Effect` scrolling
- `\blur`, `\be`, `\frx`, `\fry`, `\fax`, `\fay`, `\org`, and borders or shadows
  set per axis (`\xbord`, `\ybord`, `\xshad`, `\yshad`)
- `BorderStyle` 4, drawn as an outline
- fonts attached to a Matroska file. A font that is not installed is replaced by
  the system's sans-serif one.

## Screenshots

`screenshot` on any render context returns the shown picture as RGBA at its
display size, with the overlay and the subtitles, or `None` before the first
picture. `Screenshot::to_png` encodes it.

```rust
if let Some(screenshot) = render.screenshot()? {
    std::fs::write("shot.png", screenshot.to_png())?;
}
```

`GlRenderContext` and `SoftwareRenderContext` draw it on the CPU, so the OpenGL
context does not have to be current. `WgpuRenderContext` draws it on its device and
waits for the copy back to system memory.

## GPU decode

With the `vulkan-video` feature, `Player::with_gpu_decode()` opens a Vulkan
Video device and returns the player with a `GpuContext` for it. Render with
that context, since a decoded texture binds only to the device that made it.
H.264, H.265 and AV1 then reach `WgpuRenderContext` as textures with no copy
through system memory. Other codecs still decode on the CPU.

```rust
let (player, context) = Player::with_gpu_decode()?;
let mut render = WgpuRenderContext::new(&player, context.clone());
```

On Linux, `Player::with_gl_decode` does the same for `GlRenderContext`. It decodes
on the GPU the current OpenGL context draws with, so call it on the render thread.

```rust
// SAFETY: the OpenGL context is current on this thread.
let player = unsafe { Player::with_gl_decode(|name| get_proc_address(name)) };
let mut render = GlRenderContext::new(&player, |name| get_proc_address(name));
```

The OpenGL driver needs `GL_EXT_memory_object_fd` and `GL_EXT_semaphore_fd`. Without
them, or without a Vulkan Video decoder on that GPU, the player logs a warning and
decodes on the CPU.

While picture filters are set, the decoded textures are read back to system
memory in front of them. `GlRenderContext::screenshot` reads the picture back too.

## HDR video

PQ and HLG video is tone mapped to BT.709 in every render context, down to the
203 cd/m2 reference white. A PQ picture is mapped from the mastering peak in its
H.264, H.265 or AV1 metadata, then from its MaxCLL, then from 1000 cd/m2. The
player draws SDR into every wgpu texture format, `Rgba16Float` and
`Rgb10a2Unorm` included, since a format does not name a colour space.
`SoftwareRenderContext` converts at 8 bits, so 10-bit gradients can show bands.

## Scaling

The picture is resized to the target with three-lobe Lanczos, mpv's default for
`scale`. A smaller target widens the filter by the scale factor, so fine detail
does not alias. `set_scale_method(ScaleMethod::Bilinear)` costs less. It takes
effect at once, on a paused picture too, and stays set across loads. A picture
shown at its size is not filtered by either. A GLES 2 driver, or a GLES 3 one
without float render targets, scales every picture bilinear and logs a warning.

## C and C++

Build `g2g-player` as a shared library with the codecs the application needs.

```sh
cargo build -p g2g-player --release --features openh264
```

Include [`g2g_player.h`](include/g2g_player.h) from C or
[`g2g_player.hpp`](include/g2g_player.hpp) from C++17 and link `g2g_player`.
On Linux, add `-I g2g-player/include -L target/release -lg2g_player` and place
the shared library on the runtime search path. ABI version 1 supports URI
and launch-line loads, play/pause/stop, absolute seeks, scalar properties,
event polling, and drawing into the host's OpenGL framebuffer.

```cpp
#include "g2g_player.hpp"

g2g::Player player;
player.observe(g2g::PlayerProperty::Position);
player.load_launch("videotestsrc num-buffers=30 ! playervideosink");
```

Poll `wait_event()` to react to playback instead of blocking the host's event
loop. Draw with `g2g::PlayerGl` on the thread where the host's OpenGL context is
current. Keep that context current when calling `close()` or destroying the
renderer. The C header specifies string ownership and the units of each field.

## Tests

```sh
cargo test -p g2g-player --features wgpu,openh264
cargo test -p g2g-player --features vulkan-video,openh264
```

The tests skip without a GPU adapter, and the GPU decode test also skips
without a Vulkan Video decoder.
