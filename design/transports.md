# Transports

Network and cross-process carriers: the native WebRTC stack, the
distributed-graph elements that cut a graph edge across a process or machine
boundary, MoQ Transport, SMPTE ST 2110 media transport, in-process links
between graphs, zero-copy local IPC for GPU memory, RIST, and ROUTE.
Part of the design in [README.md](README.md).

## Network errors

A network element fails with `G2gError::Network(NetworkFailure::Connect)`
when connecting, a handshake, signalling or SDP negotiation fails. It fails with
`G2gError::Network(NetworkFailure::Stream)` when the peer closes or resets the
session, or breaks the protocol, after media starts. The transport mappers
(`wt_err`, `ws_err`, `map_wire`, `moqt::session_err`) assume the second case.
Each element's setup call site applies `G2gError::during_connect`, which turns
any network error raised inside setup into `Connect`. HTTP exchanges such as the
WHIP and WHEP SDP POST and ONVIF SOAP go through `httperror::http_err`, so a
refused request reports `HardwareError::Http(status)`. Socket calls keep
`HardwareError::Io(errno)`. The message only goes to the element's log.
`G2gError` cannot carry it.

`udpsink` with one destination connects its socket, so it can read the peer's
RTCP back off it. Linux then fails a send with `ECONNREFUSED`, without sending
it, after an earlier datagram drew an ICMP port unreachable. `udpsink` sends
that datagram again, so a receiver that stops or restarts never stops the
sender, as with gst's `udpsink`.

The WebRTC elements share the SDP steps in `webrtc_util`. These are
`accept_offer_sdp`, `accept_answer_sdp`, `negotiate_over_http` (POST the offer,
apply the answer) and `connect_failed` (log the reason, return `Connect`).

## WebRTC

The WebRTC elements are built on [str0m](https://github.com/algesten/str0m), a
sans-IO WebRTC stack implementing ICE, DTLS, SRTP and RTP as a pure state
machine. g2g owns the `UdpSocket` and the timer and drives str0m's `poll_output`
/ `handle_input` loop, the contract the `srt` and `rtspserver` modules follow.
str0m's pure-Rust `rust-crypto` backend is selected, so there is no OpenSSL or
libnice dependency. Everything is behind the opt-in `webrtc` feature, off by
default, so the no_std baseline is unaffected. This is the native, server-grade
counterpart of the browser-only data-channel `WebRtcSrc` (the browser sandbox in
[README.md](README.md)).

### Element family

One PeerConnection carries one track per element or N tracks in a session
element. The trait an element implements selects the shape, and each maps to a
terminal runner from the fan-in / fan-out family
([caps.md](caps.md), fan-out and fan-in).

| Element | Tracks | Direction | Trait | Runner |
| :--- | :--- | :--- | :--- | :--- |
| `WebRtcSink` | 1 | send (WHIP) | `AsyncElement` (sink) | linear |
| `WebRtcWhepSrc` | 1 | recv (WHEP) | `SourceLoop` | linear |
| `WebRtcSessionSink` | N | send (WHIP) | `MultiInputElement` | `run_fanin_session` |
| `WebRtcWhepSessionSrc` | N | recv (WHEP) | `MultiOutputSource` | `run_fanout_session` |
| `WebRtcDuplexSession` | N | sendrecv | `MultiDuplexSession` | `run_duplex_session`, `Graph::add_duplex` |

The one-track sink and source keep the `Rtc` on a spawned task and hand access
units over a bounded channel, so the element never touches the `Rtc` and stays
`Send`. The session sink is a terminal `MultiInputElement`, the network being
the destination, and `run_fanin_session` fans N sources into it over one tagged
`(input, packet)` channel. The session source is the mirror: a terminal
`MultiOutputSource`, 0 inputs and N outputs, driven by `run_fanout_session`.

### Simulcast

Send-side simulcast is in `webrtc_simulcast.rs`, shared by `LiveKitSink` and
`WebRtcSessionSink`: `SimulcastPads` (the video-layer plus audio pad model, pad
0 = highest resolution), rid assignment `f` / `h` / `q` high to low, the
one-m-line `a=rid` / `a=simulcast` offer, per-`(mid,rid)` `KeyframeRoutes`, and
the BWE `LayerAllocator`, which switches whole layers on and off with time
hysteresis and holds per-layer targets. The LiveKit path is browser-validated
end to end. The WHIP path is validated against Broadcast Box, the reference peer
for client-simulcast ingest, since mediamtx cannot ingest it and LiveKit's WHIP
ingress transcodes one layer. A three-layer publish appears server-side as three
rids with independently growing packet counts.

### Session sources as graph nodes

`NodeKind::FanoutSrc(n)`, added by `Graph::add_fanout_src`, runs a terminal
`MultiOutputSource` as a graph node with 0 inputs and N outputs it generates
itself. Its ports are solved from `output_caps`, the demux constraint shape with
the input half inert, after negotiation awaits the element's
`resolve_output_caps` for any I/O those caps depend on. Its arm posts
`StreamStart`, opens every port with a `Segment` as a single source's arm does,
and runs the element into per-edge senders. The element owes every port an `Eos`. `FanoutSrcFactory` plus named output pads make
the node reachable from `parse_launch`
(`livekitsrc name=s url=...  s. ! ...  s. ! ...`), and `MultiOutputSource`
carries a properties surface for the launch settings. Validated live with
`LiveKitSrc` as a graph node subscribing on a real server.

### Session sinks as graph nodes

A terminal fan-in is also a graph node, `NodeKind::FaninSink(n)` via
`Graph::add_fanin_sink`, so a transform chain can feed each session pad instead
of a bare source: the live encoder fan graph
`src -> tee -> videoscale -> ffmpegenc` per simulcast layer ends on
`LiveKitSink` inside one `run_graph`, cooperative or threaded. The node reuses
the muxer's `GraphNodeRef::Muxer` payload and negotiation shape with the output
half inert, no output edge existing. Its arm is the `run_fanin_session`
discipline over the DAG's per-edge channels: round-robin drain, per-input `Eos`
flush, end on all-`Eos`, and each pad's `reverse_channel` relayed onto its own
in-edge, so a per-`(mid,rid)` PLI reaches exactly the encoder feeding that layer
as a `PushOutcome::Reconfigure(ForceKeyframe)`.
`MultiInputElement::is_terminal` marks a session element as legal to end a
graph. In `parse_launch` a fan-in name with nothing downstream builds this node,
while a merging muxer without a downstream stays a `MuxerWithoutOutput` parse
error, its merged output otherwise being silently discarded.

### Duplex sessions

Bidirectional sendrecv needs an element that is at once a sink for the tracks it
publishes and a source for the tracks it receives over one connection, which
neither session runner can express. `MultiDuplexSession` is that union: N send
inputs and M recv outputs, driven by `run_duplex_session`. A single
`run(inbound, out)` owns the connection and `select`s over the inbound send
packets (`DuplexInbound`) and the network, pushing received frames to `out`. The
send and recv halves share `&mut self` directly with no detached task, unlike
the send-only session, which spawns the `Rtc` onto its own task to avoid
`process` and run-loop aliasing.

`NodeKind::Duplex { inputs, outputs }`, added by `Graph::add_duplex`, runs the
session as a graph node, so a transform chain feeds each input and drains each
output. `run_duplex_session` is that graph with one source per input and one
sink per output. Inputs negotiate like a fan-in session's pads, and outputs
like a fan-out source's ports, from `output_caps`. The arm opens every port
with a `Segment`, reads the input edges round-robin through `DuplexInbound`, and
relays each pad's reverse channel onto its in-edge. When `run` returns, the arm
asks every source to end its stream and drains the inputs to `Eos`, which ends
the run cleanly on a peer hang-up. The node has no `parse_launch` form, because
`WebRtcDuplexSession` needs an `SdpChannel` and a launch line cannot build one.

`WebRtcDuplexSession::open_data_channel(label)` adds one reliable, ordered data
channel on the same `Rtc` and returns an unbounded sender and a bounded receiver
of messages. The offerer puts the channel in its first offer, and the answerer
binds the channel whose label matches its own. Messages sent before the
channel opens wait in the sender, and a write the SCTP send buffer refuses is
retried every 5 ms. A message over `datachannel::MAX_MESSAGE_SIZE` fails the
session.

`start-bitrate` is the bandwidth estimate str0m starts from, and
`bandwidth-estimation=false` turns the estimate and str0m's pacer off. str0m
paces sends at 1.1 times its estimate and holds up to 2 s of media behind it.
On Wi-Fi the delay-based estimate falls from 4 Mbps to 0.5 Mbps within a second
and frames wait 1.4 s, so `g2g-desktop host` turns it off. A frame's
`WallClockMeta` goes out as `abs-capture-time` and the receiver attaches it
back as `WallClockMeta`.

`with_receive_only()`, or the `receive-only` property, offers every m-line
recvonly and reports zero inputs, so a peer that only watches runs with no send
sources. That session ends when the peer closes or ICE disconnects. When the
linger after the last send source expires, the session calls `Rtc::close`,
which sends DTLS close_notify, and the peer ends within a poll instead of on
str0m's ICE timeout of about 25 seconds.

### Growing the pad count live

`run_duplex_session_dynamic` is the renegotiating sibling: its arms run under a
`dynamic_join`, so pads are not fixed at build time. A local track enters
through `DynamicDuplexHandle::add_send_track`, which reserves the index and
enqueues it under one lock, so the session learns pads in order. The runner
fixates the source alone and announces its caps on the new index before any
frame, which is how a session that never declared the pad learns it exists, and
`DuplexInbound::reverse_channel` hands it the PLI / BWE route back.

A remote track with no free pad is taken by the session calling
`MultiOutputSink::add_port`, default `None` so fixed runners refuse growth. The
runner mints the port's link and asks an app-supplied sink factory for the
element that drains it, a factory of `None` leaving the port counted as drops.
Backpressure on the runner's internal add channels delays the attach rather than
failing the run.

### WHIP server

`WhipServerSrc` is the other end of WHIP: the element is the HTTP server and the
SDP answerer, so a browser, OBS or a `WebRtcSink` publishes into the graph with
no media server in between. It is a terminal `MultiOutputSource` with the WHEP
session source's two outputs, video then Opus, and the same `video-codec`
property. The HTTP side is hand-rolled on a tokio `TcpListener` like the
dashboard: a task per connection parses one request and hands it to the run
loop over a channel, since the loop owns the `Rtc`. A `POST` of an
`application/sdp` offer gets `201` with the answer and a `Location` resource,
`PATCH` adds trickle candidates, `DELETE` ends the session, and every response
carries CORS headers so a page on another origin can publish. A `PATCH` whose
`a=ice-ufrag` differs from the publisher's is an ICE restart (RFC 9725): the
element re-runs the publisher's original offer with the new credentials and
candidates swapped in, which makes str0m restart its agent and mint new local
credentials, and the `200` carries those plus the server's candidates as a
frag. `https://` in `host-addr` serves TLS from the `tls-cert-file` /
`tls-key-file` PEM pair over `tokio-rustls`. The host candidate is added before `accept_offer` so it rides in
the answer, and the mids come from `MediaAdded` per the answerer rule.
`max-publishers` reserves a pad pair per publisher slot up front, the
fixed-arity answer to gst's pad per producer: slot `i` emits on outputs `2i`
and `2i + 1`, a `POST` takes the first free slot and gets `409` when none is,
each slot's socket is read on its own task into the run loop's one datagram
channel, and the stats handle is per slot. A publisher leaving frees its slot
with no `Eos` on its pads, since the next publisher reuses them, and the run
ends with `Eos` on every pad when the last connected publisher leaves, which
with the default of one publisher is the one-shot behaviour. A publisher that
has not connected 20 s after its `POST` gives its slot back, and does not end
the run. Validated by a
default-run localhost loopback from `WebRtcSink` in every carried codec and in
Opus, by two concurrent publishers landing on their own pad pairs while a third
is refused, and by a Chromium publish of `examples/whip-publisher.html` decoded
through `avdec_h264` to a Wayland window.

### Janus VideoRoom

`JanusVrSink` (`janusvrsink`, feature `webrtc-janus`) is the WHIP sink's shape
with the Janus WebSocket API as the signaller: `create` a session, `attach`
`janus.plugin.videoroom`, `join` as a publisher (`room-id`, optional `feed-id`
and `display-name`, `secret-key` as `apisecret`, ids as numbers unless
`use-string-ids`), `publish` with the str0m offer, apply the answer from the
`configured` event, then run the same sans-IO media loop with `keepalive`
every ten seconds and server `trickle` events applied. Every local candidate
rides in the offer (`trickle: false`), so STUN gathering happens before it.
EOS closes the unit channel, the session task flushes the pacer, sends
`unpublish` then `leave`, waits briefly for `leaving: ok`, and the element's EOS
returns once it has.
A room whose codec list excludes the track's codec answers the m-line
disabled, which the sink reports on the first frame instead of dropping media.
Validated by a default-run test against a mock Janus (the message flow plus a
real str0m answerer receiving the media) and by `tests/janus_smoke.rs`
(ignored) against Janus 1.1.4 in docker, which lists the publisher through the
HTTP API while it is live and not after the EOS `leave`.

`JanusVrSrc` (`janusvrsrc`) is the subscriber, sharing the signalling helpers
through `janus_signal`: `join` as `ptype: subscriber` with `streams: [{feed}]`
(`feed-id`, or the first `publisher: true` entry of `listparticipants` when
empty), answer the `attached` offer with `start`, answer later `updated`
re-offers, and run the LiveKit source's media loop on two outputs, video in
`video-codec` and Opus. An attached stream in another codec fails the run at
once. The run ends on an `updated` with no active stream, `unpublished`,
`leaving`, `hangup` or a socket close. Janus tells subscribers nothing when a
publisher only `leave`s, which is why the sink's EOS sends `unpublish` first:
that makes Janus send the all-inactive `updated`. Validated by a default-run
mock test and by `tests/janus_smoke.rs` against Janus 1.1.4, where an unbounded
subscriber ended by itself on the sink's EOS.

### Kinesis Video Streams

`KvsWebRtcSink` (master) and `KvsWebRtcSrc` (viewer), feature `webrtc-kvs`,
use Amazon's rented signalling: `kvs_signal` signs with a hand-rolled SigV4
(header signing for `DescribeSignalingChannel`, `GetSignalingChannelEndpoint`
and `GetIceServerConfig`, query-string presigning for the WebSocket, verified
against botocore vectors), credentials from the `access-key` / `secret-key` /
`session-token` / `region` properties or the `AWS_*` environment, no AWS SDK
crate. Messages are the service's `{action, recipientClientId, messagePayload}`
envelopes with base64 JSON payloads. The viewer offers recvonly video in
`video-codec` plus Opus and runs the two-output media loop; the master answers
with every carried codec enabled (str0m rejects its own answer otherwise) but
sends only its input track, reading its mid from the answer SDP because
`MediaAdded` lands after the first frame. STUN defaults to the regional
`stun.kinesisvideo.<region>.amazonaws.com:443`; TURN comes from
`GetIceServerConfig` through `TurnSet::setup_each`, fetched per viewer because
the credentials carry a TTL; `ice-transport-policy=relay` (shared
`IceTransportPolicy` in `webrtc_util`) offers relays only. `with_endpoints`
skips the control plane for the mock. The master task outlives its viewers:
it answers them one at a time, drops media units while none is connected,
asks the encoder for a keyframe on each join, and reconnects the signalling
socket (fresh presigned URL, 2 s delay) after `GO_AWAY` or the service's idle
close. Both elements end a session with `Rtc::close`, so the peer sees
`Event::Closed` at once instead of the ICE timeout; `RECONNECT_ICE_SERVER` is
only logged, the next viewer gets a fresh ICE config. A message whose base64
payload exceeds the service's 10 KiB is refused before sending. Validated by
the default-run mock relay loopback (single viewer, and `GO_AWAY` plus a
second viewer) and by `tests/kvswebrtc_smoke.rs` (ignored) against a real
channel, all candidates and relay-only.

### Stats

Every str0m element (`WebRtcSink`, `WebRtcWhepSrc`, `WebRtcWhepSessionSrc`,
`WhipServerSrc`) enables str0m's periodic stats and folds `PeerStats` /
`MediaIngressStats` / `MediaEgressStats` into a `WebRtcStats` snapshot behind a
clonable `WebRtcStatsHandle` (`webrtc_stats.rs`). The application takes the
handle with `stats_handle()` before the run and reads `snapshot()` while the
session is live, since the element itself is borrowed by its run future. The
snapshot carries the peer's byte counts, RTT, loss fractions and bandwidth
estimate, plus per-m-line (and per-layer) bytes, packets, NACK / PLI / FIR
counts and jitter. `whipserversrc` also logs the peer counters at debug level.

### Signaling

WHIP for egress and WHEP for ingress are the same wire move: an
`application/sdp` POST of the local offer that returns the remote answer, over
reqwest in `webrtc_util::post_sdp`. The media server is the relay in the middle,
so there is no peer-to-peer mode for WHIP/WHEP.

`WebRtcSink` replaces a session it loses when `reconnect` is set. After ICE stays
disconnected, the task PATCHes an ICE restart to the resource. A server that
restarted answers 404, and then the task POSTs a fresh offer with the doubling
backoff the RTSP elements use (`reconnect.rs`), dropping access units until the
new session is up and asking the encoder for a keyframe. A server that shuts
down cleanly sends a DTLS close_notify, and the task replaces that session at
once. str0m takes about 22 s to call a silent peer disconnected, so that is the
floor on detecting a server that died without one.

`whepsrc` with `reconnect` set POSTs a new offer after it loses its session the
same way, and flushes downstream first. Its retry budget starts again once a
session carries media, like `rtspsrc`.

Every WebRTC receiver (`whepsrc`, the WHEP session, `janusvrsrc`,
`kvswebrtcsrc`, the LiveKit elements, `whipserversrc` and the duplex session)
stamps a frame with the local running time at its arrival (`ArrivalStamp`), not
the sender's RTP time, and reports itself live with zero latency. A sink
presents each frame as it arrives, and a reconnected session's frames continue
on the same local timeline.

After a close_notify str0m runs no more timers, so every str0m poll loop checks
`Rtc::is_alive` when it reaches a timeout and ends that session the way it ends
one on an ICE disconnect: `whipserversrc` frees the publisher's slot and the
sources push EOS.

`open_data_channel(label)` on `WebRtcSink`, `WebRtcSessionSink`,
`WebRtcWhepSrc` and `WebRtcWhepSessionSrc` adds a reliable ordered data channel
to the offer they POST, and returns the application's `DataChannelEnds`.
`WhipServerSrc::open_data_channel(slot, label)` takes the channel with that
label from each publisher that lands on the slot. gst's `whipclientsink` also
creates its channels before the offer, as the HTTP exchange has no later one.
`DataChannelLane` in `webrtcdata.rs` is the session loop's side, shared with the
duplex session. It outlives a reconnect: messages wait until the new session's
channel opens. A message over 64 KiB is dropped with a warning. SCTP does not slow
a peer down for an application that reads too slowly, so the channel is closed when
`datachannel::MAX_UNREAD_MESSAGES` received ones are unread and another arrives. Outgoing messages
are sent as binary, and gst's `control` and `input` channels read only text.
mediamtx refuses a WHIP offer that has a data channel. Validated against
Chromium publishing VP8 with a data channel to `WhipServerSrc`, messages passing
both ways.

WHIP and WHEP are unidirectional by spec, so sendrecv cannot use them. The
duplex session exchanges SDP directly between two peers over an `SdpChannel`, an
in-process offer/answer transport for a P2P loopback, and a real SFU signaller
such as LiveKit plugs into the same seam. For mid-session renegotiation a
cloneable `DuplexControl` toggles a track, batching direction changes between
SendRecv and Inactive into one re-offer over the `SdpChannel`, and the peer
answers it in its loop. Typed `offer\n` / `answer\n` prefixes distinguish the
exchange, and on glare the answerer role yields.

### Spare pads for mid-session tracks

The fixed-arity pad model has no pad to grow into, so a session reserves them up
front. `with_spare_tracks(video, audio)` appends declared-but-inactive pads
after the active ones, and they carry no m-line at the handshake. Each
negotiated m-line is a binding holding its `Mid`, its kind, and the input and
output pads it serves. Recv routing, PLI, BWE and the direction toggles all
resolve through the binding.

A spare binds two ways. Its send pad gets its first frame, and the session
offers the peer a new sendrecv m-line, one exchange at a time, the frame itself
dropped like any frame before its m-line exists. Or the peer's re-offer lands
and `MediaAdded` fires for an unknown mid, which claims the first free pad of
that kind on both sides. A pad bound mid-session emits its `CapsChanged` before
its first frame, and the active pads are announced at session start. A track
whose kind has no free pad left is rejected, staying unbound with its media
skipped, because the pad count is fixed at graph build time.

`DuplexControl::remove_track` is the inverse. It calls `stop_media` on the
m-line, setting port 0 and taking it out of the BUNDLE group, batched into the
same re-offer as the direction toggles. Both peers then drop that binding by
walking their media after each SDP application. A stopped m-line stays in the
session with `Media::stopped()` set, which also retracts an add that lost a
glare race. Dropping the binding frees its pads with no `Eos` on the output pad,
since a later track may claim it and the end of the run EOSes every pad anyway.
Reuse always negotiates a new m-line, a stopped one cannot be reactivated, and
the freed output pad re-announces its caps before the new track's first frame.

The two roles discover their m-line `Mid`s differently and the asymmetry
matters: the offerer captures its `Mid`s from the return of
`SdpApi::add_media`, while the answerer learns them from `Event::MediaAdded`
after `accept_offer`, because str0m does not emit `MediaAdded` for media the
local side added.

### LiveKit signaller

`livekit_signal` is the protocol seam: an HS256 JWT access-token mint and a
hand-rolled protobuf codec for the `livekit_rtc.proto` subset, over a
tokio-tungstenite WebSocket, `ws://` and, via rustls, `wss://`, the TLS
stack the WHIP reqwest client already links.

`LiveKitSink` publishes, the client offering as in WHIP. `LiveKitSrc`
subscribes, and there the offer direction reverses: the SFU offers the
subscriber PeerConnection over the signalling socket and re-offers on every
track-set change, and the element answers each with `accept_offer`, learning its
mids from `MediaAdded` per the answerer rule above. The source is a terminal
`MultiOutputSource` with video and audio ports run by `run_fanout_session`,
gates video until the first keyframe, repeats a PLI until one arrives, and takes
the first video and audio m-line offered, making it a one-subscription element.
Both are validated against a real LiveKit server, including an in-room
sink-to-src A/V loopback and the same loopback over a TLS-terminated `wss://`
proxy.

`livekitdatasink` and `livekitdatasrc` join a LiveKit room as data-only
participants: no tracks, a token with canPublish and canSubscribe false
(canPublishData true on the sink). A participant that cannot subscribe is
publisher-primary, and the server sends its downstream data on the primary peer
connection, so both elements offer one publisher PeerConnection with the two
channels the client SDKs create, `_reliable` (ordered) and `_lossy` (unordered,
no retransmits), and send and receive on them. Each frame is one
`DataPacket{user: UserPacket{payload, topic}}` with optional
`destination_identities`, hand-encoded in `livekit_signal.rs`. The server fills in
the sender identity and applies the destination filter. The src filters on topic
and sender identity and emits one `ByteStream` frame per packet. The sink connects
on the first frame and leaves on EOS once the server has acknowledged every queued
packet. Room settings, token minting and the JoinResponse wait are one
`RoomSettings::join` shared by every LiveKit element.

`LiveKitDuplex` is the full participant. LiveKit has no sendrecv m-lines, so it
runs both PeerConnections, a publisher it offers and a subscriber the server
offers, in one loop over one socket, routing trickle by `SignalTarget`, exposed
as a `MultiDuplexSession` for the duplex runner. Two participants exchanging A/V
are validated live.

All three gather ICE through one `IceSettings`: under `ice-transport-policy=all`
the host candidate plus a server-reflexive one from the JoinResponse's STUN
entry, and a TURN allocation on each relay the JoinResponse offers (LiveKit
Cloud hands out three per join, with per-join credentials kept verbatim since
the username carries a `:`), or on `turn-server` when set. `relay` offers the
relayed candidates alone and fails the run when no allocation succeeds, so a
connected session proves the relay path; the run loops refresh the allocations
on the TURN client's interval. Validated relay-only against LiveKit Cloud's
TURN, the RoomService listing the publisher's track.

### ICE and NAT traversal

`webrtc_util::add_ice_candidates` always adds the socket's host candidate and,
when a STUN server is configured, a server-reflexive candidate discovered by a
hand-rolled RFC 5389 Binding on the ICE socket. Candidates ride in the SDP, so a
same-host P2P pair connects over localhost with no STUN.

Where a reflexive candidate cannot punch through, a hand-rolled TURN client in
`turn.rs` provides a relay: RFC 5766/8656 Allocate with long-term auth, channel
binding, and periodic Refresh. str0m only offers `Candidate::relayed` and leaves
the data plane to the run loop. A relayed pair's transmits all carry
`source == relay_addr`, the routing signal to wrap the datagram for the relay,
and direct host and srflx paths are untouched. The first transmit to a new peer
sends a ChannelBind, which installs the peer permission and, once its success
lands, upgrades that peer from 36-byte Send / Data indications to 4-byte-header
ChannelData frames both ways. A `438 Stale Nonce` on any authenticated request
adopts the error response's nonce and un-caches the affected state so the lazy
paths retry with it.

The client-to-server leg also runs over TCP and TLS, the
`turn:...?transport=tcp` and `turns:` RFC 7065 forms. A local bridge task
tunnels the client's datagrams over one stream connection, re-delimiting
messages, STUN being self-describing by length and ChannelData padded to 4 bytes
on the stream, so `TurnClient` and every element run loop stay
transport-agnostic and the allocation still relays UDP toward peers. The codec
is address-family agnostic: XOR addresses encode and decode IPv6 with the cookie
plus transaction id, and a v6-bound client requests a v6 relayed address per RFC
6156. Validated against a real coturn on all three transports and over IPv6,
covering allocate, bind, and a ChannelData round trip both directions.

An element takes a comma-separated server list, each entry optionally carrying
GStreamer-style `turn://user:pass@host` credentials. A `TurnSet` allocates on
every server and contributes one relayed candidate each, and the data plane
routes by which relay a transmit's `source` names. The duplex session has the
same STUN/TURN surface, its relayed candidates riding in the offer/answer SDP
with no trickle channel.

### RTCP feedback

RTCP feedback rides the reverse channel of [caps.md](caps.md)
[caps.md](caps.md). A remote PLI (`Event::KeyframeRequest`) becomes a
`Reconfigure::ForceKeyframe` walked upstream via
`AsyncElement::take_reconfigure` to the encoder, where `Av1Enc` forces a rav1e
IDR and `mediacodecenc` sets MediaCodec's `request-sync`, which needs Android API
26, the level the `mediacodec` feature builds for. Ingress originates a PLI on a mid-GOP join. str0m's BWE
(`Event::EgressBitrateEstimate`, TWCC/REMB) becomes `PushOutcome::Bitrate` via
`take_bitrate`, and the encoder retargets, rav1e by a hysteresis-gated context
rebuild. `OpusEnc` retargets live through `OPUS_SET_BITRATE` with no rebuild,
and `FfmpegVideoEnc` by a hysteresis-gated reopen, zerolatency with nothing in
flight. `FfmpegVideoEnc` under `pass=quant` has no rate and ignores the target.

A keyframe request reaches an encoder that answers it after the frame it was
pushing has entered the link. The link's pre-send check holds a packet back
only for a request its producer resends the packet for, which a keyframe
request is not.

Both signals hop past intervening transforms. An element that does not consume
them has its output adapter relay the pending `ForceKeyframe` or bitrate onto
its input link, so `enc ! h264parse ! webrtc-sink` reaches the encoder.
Consumption is declared by `AsyncElement::handles_keyframe_requests` and
`handles_bitrate_requests`, false by default and overridden by encoders.
`Propose` and `Renegotiate` never relay, concerning the adjacent element's own
caps.

Simulcast splits the aggregate BWE estimate per layer. The allocator hands each
active layer its nominal share on that layer's reverse channel, and a shed layer
gets the `Bitrate(0)` idle hint, on which the encoder skips frames unencoded
except a sparse 1-in-32 keep-alive. The resume signal rides push outcomes, so
the cadence must not fully stop, and resume forces an IDR. The allocator is
re-ticked with the last estimate once a second, because BWE only emits deltas
and retargeted encoders settle exactly on the estimate, which would otherwise
freeze the drop and restore hysteresis windows.

### Codec plumbing

`webrtc_codec` is the one table of what the WebRTC elements carry.
`WebRtcVideoCodec` lists the video codecs with a str0m packetizer, H.264, VP8,
VP9, H.265 and AV1, and maps each to its `VideoCodec`, its str0m `Codec`, the
`RtcConfig` switch that turns it on, and its `video-codec` property name. A
`Track` is `Video(codec)` or `Audio` (Opus) and unifies the per-track facts
WebRTC must agree on: the codec, the m-line `MediaKind`, and the RTP clock,
90 kHz or 48 kHz. `media_time` maps a nanosecond PTS onto the track's RTP
timestamp, `is_keyframe` reads the codec's own header. A sending element accepts
every carried codec on a pad (`sink_caps_alternatives`), reads the track from
the pad's fixated caps, and enables only the codecs its pads carry
(`enable_tracks`). Simulcast layers share one m-line, so the session sinks
refuse layers of different codecs.

A receiving element cannot learn the codec from the handshake, because the graph
fixates its caps before the handshake runs. So every source takes a
`video-codec` property (H.264 by default) that fixes what it offers and emits,
and a remote track in another codec goes unanswered. The duplex session goes
further: a sendrecv m-line carries one codec both ways, so `with_video_codec`
sets the session's one video codec and a send pad in another codec is refused.
The LiveKit duplex runs two PeerConnections, so there the published codec
follows the send pad and `video-codec` only picks the subscribed one.

The pipeline framing is what str0m reads and writes, the convention of
[decode.md](decode.md): Annex-B for H.264 and H.265, one raw frame for VP8 and
VP9, one low-overhead temporal unit for AV1. The AV1 RTP payload carries no
temporal delimiter OBU, so `pipeline_unit` puts one back on every received
temporal unit and a received unit is byte-identical to the sent one. A receive-side video element advertises a `Dim::Range` /
`Rate::Range` placeholder rather than `Dim::Any`, because geometry is only known
from the in-band parameter sets and `fixate()` ([caps.md](caps.md)) rejects
`Any` at negotiation. A downstream parser recovers the real dimensions.

### Validation status

On-network validated against a local mediamtx, single-track WHIP/WHEP and
multi-track A/V, and by in-process P2P loopbacks on localhost, video and full
A/V sendrecv. Structurally the stack covers one connection with N tracks,
BUNDLE, sendrecv, PLI and BWE, which is `webrtcbin` parity. What remains is
maturity rather than architecture, and `TODO.md`'s "WebRTC" item carries
the tiered list.

## Remote desktop session

`g2g-desktop` holds the remote-desktop wire protocol and the host and client
sessions. The session runs over one raw QUIC connection from the `remotewt`
elements: video on its stream, and the token and input packets on its data
channel. See [remote.md](remote.md) for capture, playback, and platform
integration.

### Input packets

`PacketWriter` writes and `PacketReader` reads one packet per data-channel
message:

```
u8  type
u8  flags
u32le sequence
u16le payload_len
payload[payload_len]
```

`sequence` is per direction, starting at 0. The receiver drops a packet whose
sequence is older than the newest applied packet of that type, which is how a
stale absolute mouse position loses to a newer one. Reliable and ordered
delivery makes that rare. The rule still holds for a later unreliable mode.

| type | name | payload |
| :--- | :--- | :--- |
| 1 | key | `u8 device`, `u16le usage`, `u8 down` |
| 2 | button | `u8 button`, `u8 down` |
| 3 | move | `i32le dx`, `i32le dy` |
| 4 | position | `i32le x`, `i32le y`, `u8 display` |
| 5 | wheel | `i32le dx`, `i32le dy` |
| 6 | gamepad | `u8 device`, `u32le buttons`, six `i16le` axes (`lx ly rx ry lt rt`) |
| 7 | rumble | `u8 device`, `u16le low`, `u16le high`, `u16le duration_ms` |
| 8 | cursor | `u16le w`, `u16le h`, `i16le hot_x`, `i16le hot_y`, RGBA bytes `w*h*4` |
| 9 | clipboard | UTF-8 |

`usage` is the USB HID usage, not an OS keycode. Button 0 is left, 1 is right,
2 is middle. `flags` bit 0 marks a packet from the host, and the reader fails a
packet whose bit 0 names the reading side as its sender. `flags` bit 1 on a key
or gamepad packet means that device is gone, and the payload is then only `u8
device`. `sequence` counts per direction from 0, and the reader drops a packet
whose sequence is not newer than the last one it returned of the same type.

The writer fails a packet over `datachannel::MAX_MESSAGE_SIZE` (64 KiB), so a
cursor above about 127x127 is not sent. A 0x0 cursor hides the pointer. The reader fails a payload whose length
does not match its type, a `down` byte other than 0 or 1, a cursor whose RGBA
length is not `w*h*4`, and clipboard text that is not UTF-8.

### Input router

`InputRouter` delivers an event to every consumer subscribed to its type and
origin. Local producers push `Origin::Local`, which the network consumes.
Events from `PacketReader` are pushed as `Origin::Remote` and reach the local
consumers. `inputs=false` and `clipboard=false` leave those types unsubscribed.

Local key, button, move, position, wheel and gamepad events are dropped while
the window has no focus. A key-down whose usage is in the shortcut list returns
`ShortcutPressed` and is not forwarded, and neither is its key-up. Losing focus
sends a key-up for every forwarded key still down and a button-up for every
button still down, because the host holds a key until its key-up arrives.

### Host session

`host::HostListener::bind` binds a listening `remotewtsink` on a UDP address
with `congestion-control=low-latency` (BBR) and opens its data channel. The
host binds again for each connection through `HostListener::bind_when_free`,
which waits up to 3 s for the port, since quinn keeps a closed connection's UDP
socket open while the connection drains. A client interrupted with Ctrl-C keeps
its runtime going for 100 ms so quinn sends the connection close.
`host::run_session` accepts one client on it and reads the first data channel
message as the token, with a 10 second limit, and compares it in constant time
(`subtle`). A bad token returns `BadToken` and closes the connection, so the
capture never starts. It then runs one graph: the capture nodes, a pass-through
that publishes the capture size, the colour conversion and the encoder at the
configured bitrate (`videoconvert ! ffmpegenc backend=software` on Linux,
`d3d11convert ! nvenc` on Windows when the monitor is on an NVIDIA GPU and
`d3d11convert ! mfh264enc hardware=true` otherwise, both keeping the frame on
the GPU), and the sink. Later data channel messages are read as client packets
and sent to the caller's event channel, and a malformed packet is logged and
dropped.

With audio on, `HostListener::bind` opens a track on the sink, and the session
runs the audio graph into it on its own thread, until the video graph drops
the connection. A track frame that finds the
queue full is dropped, so the audio delay stays bounded after a stall.

`host::inject` builds the platform `Injector` through the caller's constructor
once the capture size is known, and a new one whenever the size changes. Events that arrive before the first size are
logged and dropped.

### Client session

`client::run_client` dials the host's `quic://` location with a caller-mode
`remotewtsrc` in keep-listening mode, pinned to the host certificate's
SHA-256, and opens its data channel with the token as the greeting, so each
connection carries the token first. When the host goes away the window keeps
the last frame while the source dials again, and closing the window ends the
client even with no frame arriving. Video passes through `h264parse` and
`ffmpegdec` into a `wgpusink` window that presents each frame as it arrives
(`sync=false`, mailbox). `remotewtsrc` reports a live source, so `ffmpegdec`'s
auto choice is slice threading, which holds no pictures. With `inputs` on, the window's input goes through an
`InputRouter` and out as packets on the data channel. Keys map from evdev codes
to HID usages on device 0, a pointer position goes out as an absolute position
on display 0, and losing keyboard focus releases the keys and buttons still
held. With audio on, the client opens a track on the source and plays it in a
second graph, so the audio graph waits for the host's audio caps without holding
up the video.

`g2g-desktop host` makes a self-signed certificate at start, prints its
SHA-256, and serves one client at a time on `--port`. `--send-window` and
`--video-mode` set the sink's properties of the same names, and on Windows `--quality-vs-speed` sets `mfh264enc
quality-vs-speed`, and the host refuses it when the monitor's GPU is NVIDIA. On Linux it captures a
monitor through the ScreenCast portal, which asks the user on every session.
On Windows it captures the monitor named by `--monitor-index` (-1 for the
primary) with `d3d11screencapturesrc`. `g2g-desktop client --cert-hash` takes
the printed hash, connects and opens the window, and closing the window ends
it. Both print the run's per-element report when the session ends, and the
client also prints it on Ctrl-C. Running `g2g-desktop` with no arguments
prints the flags.

### Key mapping and injection

`hid::usage_from_scancode` maps an evdev, Windows set 1 or macOS virtual
keycode to a keyboard-page usage, through the `keycode` crate's copy of
Chromium's key table. A consumer-page key such as play/pause has no keyboard
usage and maps to `None`. `hid::evdev_from_usage` fails with `UnknownUsage`
for a usage with no evdev key instead of returning code 0, and
`hid::windows_scancode_from_usage` does the same for Windows scancodes.

On Linux, `uinput::Injector` writes events to `/dev/uinput`. It creates one
virtual keyboard per key-packet `device`, created on that device's first key
and destroyed by its removal packet. The kernel then releases any key that
keyboard still held. Relative moves, buttons and wheel go to one relative
mouse. The wheel sends the high-resolution axes and a notch for every 120
units. Positions go to an absolute pointer sized to the captured screen, and
a position outside it or on a display other than 0 fails the call.

On Windows, `sendinput::Injector` sends keys as scancodes through `SendInput`,
with `KEYEVENTF_EXTENDEDKEY` for the keys whose code has an `0xe0` prefix. It
tracks the keys each `device` holds and releases them when that device is
removed. A position is offset by the captured monitor's place on the virtual
desktop and sent as an absolute move aimed at the pixel's centre. The injector
fails to build when the capture size differs from the monitor's size. A
failed `SendInput` call is sent again after the thread switches to the input
desktop, which reaches the secure desktop when the host runs as SYSTEM. A call
that still fails is logged and the session goes on.

## Distributed graphs

A graph is normally one process, but a pipeline stage is not bound to the
machine that produced its input. The distributed-graph primitive lets any edge
be cut so the downstream subgraph runs in another process or on another machine,
without rewriting the graph: replace the edge with
`... ! remotesink host=H port=P` on the near side and `remotesrc port=P ! ...`
on the far side. This is the general form of a browser-to-server offload, the
same "move a stage across a boundary by swapping one element" thesis as the
portability story, applied to the network axis rather than the target axis.

`remotesrc`, `remotewssrc` and `remotewtsrc` bind `127.0.0.1` unless `address`
is set.

A listening remote element starts with the first client that finishes its
handshake and, for a source, sends its caps (`remotesource::first_to_open`). A
client that fails before that is dropped. A silent one is kept, since
`remotesink` connects when it is configured and sends nothing until its first
frame. Up to 16 clients are kept this way, one for `remotewtsrc`. Once they are
as many, a new client replaces the oldest after that one's first 5 seconds. A
sender of another wire version still ends a source without `keep-listening`.

`remotesrc`, `remotesink`, the WebSocket elements and `serve_ws_stage` take a
`passphrase` of 10 to 79 characters, SRT's rule. With one set, the connection
runs TLS 1.3 on a certificate the listening side generates when it starts. Both ends derive a key from the passphrase
with PBKDF2-HMAC-SHA256 (100,000 rounds), and each sends an HMAC-SHA256 of its
role and 32 bytes of the session's TLS exporter. The client proves first, so a
client without the passphrase learns nothing. The sink accepts any server
certificate, because a man in the middle holds a different exporter on each side
and cannot produce either proof. A peer that fails the handshake is dropped and
the source goes on with the next connection. The WebSocket
handshake runs inside the TLS session, and a browser has no TLS exporter, so a
browser cannot run this exchange. A recorded proof can still be attacked
offline, so the passphrase needs to be strong.

The WebTransport elements take the same `passphrase` but check it differently.
Their client always verifies the server certificate, against the system roots or
`server-certificate-hashes`, so the dialing side sends the PBKDF2 key itself:
on the first bidirectional stream over QUIC, or as the first message over the
`wss` fallback. The listening side compares it in constant time and replies one
byte, and the dialing side opens nothing else until that reply arrives. g2g has
no browser WebTransport element, so only a browser page that derives the PBKDF2
key itself and speaks this exchange can reach a passphrase listener.

A WebSocket listener (`remotewssrc`, `remotewssink listen=true`,
`serve_ws_stage`) given `certificate` and `private-key` checks the passphrase
the WebTransport way instead. It serves `wss` from that certificate and takes the
PBKDF2 key as the first message. `remotewssink` and `remotewstransform` reach it
with a `wss://` location, and verify its certificate against
`server-certificate-hashes` or the system roots before they send the key.

A sender that sends no key is not refused until the listener reads its first
message, and by then its frames may already be buffered. So the WebSocket and
WebTransport senders end a run successfully only when the receiver confirms it
read the `Eos`. A WebSocket receiver sends a close frame. A WebTransport
receiver writes one byte, 2, on the keyframe request side of the main stream,
or a tagged message over the `wss` fallback. The sender waits up to 5 seconds
for that receipt, and its run fails when the connection ends without one. The
receiver's graph ends once the receipt is acknowledged over QUIC or written to
the socket, or after 500 ms, so a process that exits at the end of its graph
still sends it. A receiver that stops at its frame limit sends the same
receipt. Peers built before the receipt existed therefore end every run with a
sender error.

The browser elements `WsWireSrc`, `WsWireSink` and `WsWireTransform` take the
same `passphrase`. They share one connection type, `WsWireConnection`, which
derives the key with the native PBKDF2 code compiled to wasm, sends it once the
socket opens, and waits for the one-byte reply. The browser checks the
certificate itself, so a `wss://` location needs a certificate it trusts.
`tools/wasm-demo/headless/run-wireingest.mjs` with `G2G_WIRE_PASSPHRASE` set runs
`WsWireSrc` against `wire-serve-server` over `wss` in Chromium, after checking
that a wrong passphrase fails, and `run-wireoffload.mjs` does the same for
`WsWireSink` against `wire-serve-server receive`.

Every TCP, WebSocket and WebTransport listener refuses to listen beyond loopback
without a passphrase.

The carriers do not compress. Raw 1080p RGBA at 30 fps is about 2 Gbit/s, so a
graph cut between machines puts an encoder before the remote sink and a
decoder after the remote source, as in `openh264enc ! remotesink` and
`remotesrc ! openh264dec`. The remote elements accept compressed caps like any
other, and no encode step is inserted automatically.

### Wire codec

The foundation is a target-agnostic wire codec in `g2g-core` (`wire.rs`,
`no_std + alloc`, no dependency). `encode_packet` and `decode_packet` serialize
an entire `PipelinePacket` to a self-contained, versioned, little-endian byte
buffer and back, covering every variant, every `Caps` shape, the frame timing
and sequence, and, with the `metadata` feature, the `AnalyticsMeta` detection
graph and `BlobMeta` side-data in band. Because it is pure computation it
compiles on every target the core does, `wasm32` included, so a browser client
and a native peer speak the identical format.

Only CPU memory crosses the wire: `MemoryDomain::System` bytes verbatim,
`SystemView` materialized to dense bytes. A device-resident domain, CUDA, wgpu,
D3D11 or DMABUF, returns `WireError::UnsupportedDomain`. Every element that
encodes frames declares `wire::ENCODABLE_DOMAINS` as its input domains, so the
domain-converter splice puts a download in front of it when a GPU element feeds
it. The stage's reply sink in `meta-only` mode sends no pixels and accepts any
domain.

### TCP carrier

`RemoteSink` (the `remote` feature, a `std + tokio` element pair) is the TCP
client. It accepts any caps (`caps_constraint_as_sink` = `AcceptsAny`), connects
in `configure_pipeline`, and forwards each packet length-framed as a `u32`
length then the wire body, emitting the negotiated caps as the first packet so
the receiver learns the media type from the stream.

`RemoteSrc` is the TCP listener. It accepts one connection and discovers its
output caps from that first `CapsChanged`, the async caps-discovery pattern
`RtspSrc` uses, then re-emits the leading caps and every subsequent packet
downstream, ending on the sender's `Eos` or a clean close. It reports a live
source and shifts the sender's timestamps by one offset, fixed at the first
frame, that puts that frame's decode time at its local arrival on the pipeline
clock. Frame spacing and the sender's decode order survive, and network jitter
stays out of the timestamps. The frame age the wire carries is kept, so frame
ages still count from the sender's capture. A `metadata`-off
receiver ignores a `metadata`-on sender's meta payload, the last field of a
`DataFrame` body, rather than mis-parsing it, so a mixed-feature deployment
degrades to no metadata and never to corruption.

### WebSocket carrier

`RemoteWsSink` / `RemoteWsSrc` (the `remote-ws` feature) carry the identical
wire-codec stream over a WebSocket connection via `tokio-tungstenite`. WebSocket
is already message-framed, so one `encode_packet` body is one binary WebSocket
message with no `u32` length prefix. The protocol is otherwise identical, caps
as the first message, discovered by the server in `intercept_caps`.
`RemoteWsSink` is the client and `RemoteWsSrc` the listening server, matching
the TCP roles. The one behavioural difference is that the WebSocket handshake is
async, so the sink connects on its first `process` rather than in
`configure_pipeline`.

`listen=true` flips the sink's role: instead of dialing a `RemoteWsSrc` it binds
its `location` address, accepts one client, and pushes the same stream down the
accepted socket. That is the only direction that reaches a browser, which can
dial out but not listen.

This carrier exists for reach: a browser peer can speak only WebSocket, so it is
the transport that lets a `g2g-web` graph join the primitive. `WsWireSink`
(`g2g-plugins`, the `web` feature) is the wasm send half, wrapping the browser
`WebSocket` API around the same `encode_packet`, so a browser graph
`... -> WsWireSink` ships an edge to a native `RemoteWsSrc -> ...`. Because the
wire codec compiles unchanged on `wasm32`, the browser and the native server
share the serializer. `WsWireSrc` is the receive half of the same pair: it dials
a serving `RemoteWsSink`, discovers the caps from the leading wire message, and
emits the frames the peer pushes, so a native graph can cut an edge and run its
tail in a browser (`run_wire_ingest_to_canvas` in `g2g-web`). It reports a live
source and shifts the sender's timestamps the way `RemoteSrc` does.
`tools/wasm-demo/headless/run-wireingest.mjs` runs that in a real Chromium
against `wire-serve-server`, asserting the browser consumed every frame the
native side served and painted them.

### Remote transform

A one-way edge cut runs the whole downstream subgraph remotely, but some stages
must stay put around the offloaded one: a browser detection offload can move
only inference, decode and the overlay plus canvas present being browser-bound.
A remote transform ships each input packet to a peer over one WebSocket and
emits the processed packet the peer returns, keeping the graph shape. Caps are
identity. The remote stage may attach `metadata` such as `AnalyticsMeta`
detections, which crosses in band, but it does not change the format.

The protocol is strictly FIFO so each per-frame read pairs with its frame: the
leading `CapsChanged` is config and gets no reply, then one `DataFrame` per
frame with one processed reply each, then `Eos`. `Segment` and `Flush` pass
through locally. The native `RemoteWsTransform` is a tokio-tungstenite client
that offloads a middle stage to another machine, and the browser
`WsWireTransform` is its wasm twin. All three transforms are
`RemoteTransform<T>` over a `PacketDuplex` transport, so the browser one runs
the same protocol code. `PacketClient` is bound on `ElementBound`, which is
`Send` only under `multi-thread`, so the `!Send` browser socket fits it.

`meta-only` drops the return pixels for a stage that leaves them alone: the
client keeps the frame it sent, the peer replies with an empty payload carrying
the metadata, and the client emits its own frame with that meta attached. Both
ends have to agree, so a payload arriving in that mode fails the run rather than
being discarded. `metaonly.rs` holds the property and the merge, shared by the
native transforms and the wasm `WsWireTransform` (`with_meta_only`).

`in-flight` sets how many frames the transforms send before waiting for
the oldest reply. The default of 1 waits for each reply, which caps throughput
at one frame per round trip plus the peer's processing time. A larger window
keeps the link busy when that time exceeds the frame period. A transform only
emits while processing an input packet, so a reply that arrives between input
frames waits for the next one unless the window is full, up to one frame period
of extra latency. Each reply is polled once and dropped when not ready, so every
`PacketDuplex::recv` must be cancel-safe. A `CapsChanged`, `Segment`, `Flush` or
`Eos` first waits for every outstanding reply, keeping downstream order.

`serve_ws_stage` is the peer half. It takes a `Bin` with exactly one ghost
input and one ghost output, accepts one client and splits the connection. The
read half backs a source that discovers the caps from the leading message and
links to the ghost input. That source reports itself live with zero latency
and passes the client's timestamps through unchanged, so each reply carries the
timestamps of the frame that caused it. The write half backs a sink on the ghost output that
returns frames only, since a reply pairs with the frame that caused it. The
flattened graph runs on `run_graph`, so the offloaded stage can branch: tees,
side branches that end in local sinks, muxers that rejoin. A linear chain is
just a bin whose transforms are linked in a row. Its `meta_only` flag is the
serving end of the mode above.

The client keeps at most `in-flight` frames unanswered, one by default, so the bin
has to deliver exactly one frame to its ghost output per frame on its ghost
input, in order, keeping that frame's `sequence`, and without waiting on a
later frame. The source records the sequence of each frame it reads, and the
sink checks every reply against the oldest one still owed. A reply that is
extra, reordered or renumbered fails the host run and drops the connection, so
the client fails too rather than pairing a frame with another frame's reply.
End of stream with replies still owed fails the same way. A bin that drops or
holds back a frame is not detected: both ends wait on each other.

One generic, detection-agnostic element covers what a hand-rolled RGBA-up /
boxes-down protocol would. The browser graph
`WebSocketSrc -> WebCodecsDecode -> WsWireTransform -> AnalyticsOverlay ->
CanvasSink` moves inference to a native peer running the real
`OrtInference -> DetectionPostprocess` chain, attaching the boxes as
`AnalyticsMeta`. The tradeoff against a bespoke protocol is bandwidth: the
transform round-trips the whole frame both ways, the honest cost of a generic
packet-in / packet-out stage, which is fine on a LAN.

### WebTransport carrier

`RemoteWtSink` / `RemoteWtSrc` / `RemoteWtTransform` (the `webtransport`
feature) are the third carrier of the same wire codec, over one reliable
bidirectional WebTransport stream per connection, HTTP/3 CONNECT over QUIC via
`web-transport-quinn`. A WebTransport stream is a QUIC stream, a byte stream
with no message boundaries, so the framing is the TCP pair's `u32` length
prefix, shared verbatim, not the WebSocket pair's one message per packet. The
protocol above that is identical, including the transform's FIFO frame-out /
processed-frame-back round trip.

The QUIC connection adds per-stream head-of-line blocking, a 1-RTT handshake,
and a browser peer that reaches it with `new WebTransport(url)` and no
TLS-terminating proxy in front. QUIC is always TLS, so unlike the other two
servers this one cannot start without a `certificate` / `private-key` PEM pair,
and a client that will not trust a system root names the certificate by SHA-256
digest in `server-certificate-hashes`, the browser API's
`serverCertificateHashes`. `remotewtio::generate_certificate` makes a
self-signed ECDSA P-256 certificate valid for 13 days, the kind
`serverCertificateHashes` accepts, and `RemoteWtSink::with_self_signed_listener`
listens with it without writing the key to a file.

A `quic://` location dials raw QUIC instead, with the ALPN `g2g-remote` and no
HTTP/3 exchange. `web_transport_quinn::Session::raw` wraps that connection, so
the stream, datagram and framing code is the same for both. A listening side
offers both ALPNs (`h3` and `g2g-remote`) on one UDP port and branches per
connection on the one the handshake negotiated. The raw client checks a pinned
certificate by SHA-256, or the system roots when no digest is given, and gets
the same `congestion-control` choice as WebTransport. Both QUIC flavours send a
keep-alive every second and close a connection that has heard nothing from its
peer for 5 s, so a peer killed without a close, or cut off, ends the session
then instead of after quinn's 30 s default.

`mode` swaps which side listens. `RemoteWtSink mode=listener` binds its
`location` (an IP literal and port) with `certificate` / `private-key` and waits
for one client. `RemoteWtSrc mode=caller` dials its `location` with
`server-certificate-hashes`. The sender always opens the stream, whichever side
dialed, because it writes the leading caps.

`open_data_channel()` on `RemoteWtSink` and `RemoteWtSrc` adds a second
bidirectional stream for application messages, returned as the same
`DataChannelEnds` (an outgoing sender and an incoming receiver of byte
messages) that `WebRtcDuplexSession::open_data_channel` returns. The source
opens the stream as soon as the session is up, before it reads any video, and
the sink accepts it. QUIC shows a stream to the peer only once the opener writes
to it, so the sink sees the channel after the source's first message. Each
message is `u32` length-framed like the packets, and a message over 64 KiB
(`MAX_MESSAGE_SIZE`) closes the channel. A message never waits behind a video
frame, since each stream is ordered on its own. Each direction closes on its
own: a side that drops its outgoing sender finishes its half of the stream and
still receives the peer's messages.

`open_sensor_channel()` on `RemoteWtSink` returns a `SensorSender`, and on
`RemoteWtSrc` a `SensorReceiver`, for robot readings such as joint angles where
only the newest value matters. `send` takes a sensor number, the `Instant` the
reading was captured and up to 1024 bytes. A reading not yet sent is replaced by
the next one from the same sensor. Each reading is one QUIC datagram that is
never resent, and one that arrives after a newer reading of its sensor is
dropped. `SensorReading::pts_ns` is on the same timeline as the video pts in the
receiving pipeline, so a reading can be matched to the frame captured with it.
The first video frame sets the offset between the two timelines, so readings
that arrive before it are dropped. With a sensor channel open the sink provides
the system clock, because the runner gives a sink a clock only when some element
provides one. quinn cannot replace a datagram it has queued, so a reading waits
in the sender until quinn's datagram queue is empty. Every datagram starts with
one kind byte, 0 for a video shard and 1 for a reading. A separate task reads
them from the connection, so readings arrive while the receiving graph is
stalled. The receiver keeps the last 256 readings for a slow reader. With 20 ms
of delay each way, 20% packet loss and a reading every 5 ms, the p99 age of a
reading on arrival was 34 ms on the sensor channel and 243 ms on the data
channel, with `stream-per-frame` video.

`open_operator_command_channel()` is the other direction: an
`OperatorCommandSender` on `RemoteWtSrc` and an `OperatorCommandReceiver` on
`RemoteWtSink`, for commands sent at a fixed rate such as a velocity. A command
has an id and up to 1024 bytes and travels like a reading, one datagram of kind 2
that is never resent. The receiver returns only the newest unread command of
each id, so a robot loop that was busy does not work through old ones. Commands
not yet sent when a connection starts are dropped, since they can be seconds
old. The last command before a pause can be lost with no resend, so a one-time
command such as a stop goes on the data channel, or is repeated. With 20 ms of
delay each way, 20% loss, `stream-per-frame` video and a command every 20 ms,
the command to video round trip was 87 ms mean and 168 to 185 ms p99, against
96 ms and 201 to 235 ms on the data channel. At 3% loss the two were within a
few milliseconds.

`open_track()` on `RemoteWtSink` returns a `RemoteWtTrackSink`, and on
`RemoteWtSrc` a `RemoteWtTrackSrc`. They carry a second packet stream with its
own caps on the same connection, on its own bidirectional stream, so a track
packet never waits behind a video frame. Every bidirectional stream the sender
opens starts with a header, length-framed like a packet: the wire version, then
one kind byte, 0 for video and 1 for the track, since web-transport-quinn
accepts streams in the order their headers arrive. A receiver that reads
another version logs both versions and fails, and a receiver of an older
release rejects the header as a packet of another version. A track data frame
that finds the track's queue full is dropped, at the sender (4 packets) and at
the receiver (256 packets), and caps and `Eos` wait for room.
`RemoteWtTrackSrc` holds each frame in a jitter buffer until its pts plus the
smallest arrival-minus-pts of the last 2 s plus `latency` (milliseconds,
default 200 as in gst `rtpjitterbuffer`), so frames that a stall bunches up
play out at the sender's spacing. A frame that arrives after that time, or is
still waiting more than 20 ms past it because the reader stalled, is dropped,
so a stall longer than `latency` costs a gap instead of a delay that never
drains. Taking the smallest offset over a sliding window lets the release time
follow drift between the two clocks, and new caps restart it for a sender whose
pts start over. `RemoteWtTrackSrc` discovers its caps from the track's first
packet and ends on the track's `Eos` or when the connection closes.

`open_camera(number)` on `RemoteWtSink` returns a `RemoteWtCameraSink`, and on
`RemoteWtSrc` a `RemoteWtCameraSrc`, for the video of another camera on the
same connection, numbered 1 to 255. The sink and source themselves are camera
0. Each camera has its own bidirectional stream with its own caps,
`video-mode`, `frame-timeout` and keyframe requests, so a lost frame or a stall
of one camera does not hold back another. The camera number follows the kind
byte of the bidirectional stream and of a video datagram, and is the first byte
of a unidirectional stream. After number 0 the header lists the other cameras
of the sender, one byte each, and on the WebSocket the list is the first
message.

- Timestamps: the first frame of any camera sets one offset from the sender's
  timeline to the receiver's, so frames captured together keep the same pts.
- Bitrate: there is one target per connection, adapted between the sums of the
  cameras' `min-bitrate` and `max-bitrate`. It is split in proportion to
  `max-bitrate`, and a camera whose part is below its `min-bitrate` gets
  `min-bitrate`. A camera with no `max-bitrate` keeps its encoder's rate, and its
  bytes still count as delivered, so set it on every camera or on none.
- End: the connection closes after the last camera's `Eos`, and the other
  channels and the track end with it. `remotewtsink` and `remotewtsrc` open the
  next connection after a failure, and the other cameras move to it.
- A camera the receiver has no source for is refused, with a stream stop code on
  QUIC and a message on the WebSocket. Its sink logs a warning and drops its
  frames, and the rest of the bitrate goes to the other cameras.
- A source for a camera that is not in the sender's list logs an error and fails
  the graph at startup. When the camera is missing from the list of a later
  connection, its source ends and the other cameras go on.

The cameras share QUIC's limit of 100 open unidirectional streams, so in
`stream-per-frame` mode a receiver that stops reading one camera for that many
frames holds up the others. On the WebSocket a receiver that stops reading one
camera holds up everything, since there is one TCP stream.

In a launch line the cameras, the channels and the track are separate elements,
because commands flow opposite to the video and one element with pads for both
would have to be a source and a sink. Each one joins a connection by the
`connection-name` set on the `remotewtsink` or `remotewtsrc` of the same
process:

| Elements | Joins | Carries |
| :--- | :--- | :--- |
| `remotewtcamerasink` / `remotewtcamerasrc` | `remotewtsink` / `remotewtsrc` | the video of one `camera` number |
| `remotewttracksink` / `remotewttracksrc` | `remotewtsink` / `remotewtsrc` | the track |
| `remotewtsensorsink` / `remotewtsensorsrc` | `remotewtsink` / `remotewtsrc` | readings of one `sensor` number |
| `remotewtcommandsink` / `remotewtcommandsrc` | `remotewtsrc` / `remotewtsink` | commands of one `command-id` |
| `remotewtdatasink` / `remotewtdatasrc` | either | data channel messages |

A frame is one message. A reading keeps the pts of the frame it came in, and
`remotewtsensorsrc` emits it with the matching video pts. Commands and data
channel messages are stamped with their arrival time. Several sensor or command
elements can join one connection. A second track, camera of the same number,
data sink or data source on the same name is refused when the line is parsed. A
missing name, a name no video element has, or the wrong end of the connection
stops the graph at startup with a logged error. Every source ends when the last
camera does. The graph runner probes the caps of all sources at the same time,
since `remotewttracksrc` gets its caps over the connection `remotewtsrc` opens.

A network that blocks UDP gets a WebSocket fallback. `RemoteWtSink
mode=listener` also binds TCP on the same port number and accepts a WebSocket
over TLS 1.3 with the same certificate, taking whichever client arrives first.
`RemoteWtSrc mode=caller` dials its `fallback-location` (`wss://...`) when its
QUIC `location` has not connected after one second, and a `wss://` location
dials the WebSocket alone. The client pins the certificate by SHA-256 as on raw
QUIC. One socket carries everything: each binary message is a one-byte tag
(video, data channel message, keyframe request, track, end of stream received,
sensor reading, operator command, camera refused, camera list) followed by a
wire packet, a message, a reading, a command or the list. Tags about video have
the camera number after them. The socket's reader and writer are separate
tasks, so input from the client is read while video is being written. Both ends
set `TCP_NODELAY`. There is no datagram or stream-per-frame mode on the socket,
so `video-mode` does not apply. The sink keeps one video packet queued behind
the one being written. A delta frame that finds the queue full is dropped with
every delta after it until a keyframe, and the encoder is asked for that
keyframe. Keyframes and control packets wait for room, so a slow link drops
frames instead of building delay.

`send-window` on `RemoteWtSink` sets quinn's send window, the bytes written
and not yet acknowledged before a write blocks. quinn's default of 10 MB holds
about 20 s of 4 Mbps video. On the laptop's Wi-Fi, a 50 KB window raised the
`g2g-desktop` p99 frame age from 83 to 322 ms, so the host keeps the default
unless `--send-window` is set.

`video-mode` on `RemoteWtSink` picks how packets after the leading caps
travel. `stream`, the default, keeps them all in order on the one
bidirectional stream. `stream-per-frame` sends each packet on its own
unidirectional stream. `datagrams` splits each data frame into equal shards of
one QUIC datagram each, adds Reed-Solomon repair shards (`reed-solomon-simd`),
and sends everything else on its own unidirectional stream. The receiver
rebuilds a frame once as many of its shards as it has originals are in, from
any mix of original and repair shards. Every frame gets the fewest repair shards,
at least one, that keep the chance of losing it under 1% at the path's loss
rate. That rate is smoothed from quinn's lost and sent packet counts every
250 ms and starts at 5%. quinn packs datagrams that fit together into one
packet, so a frame under half a datagram can share a packet with its repair
shard and be lost with it. In the
two new modes every packet starts with two little-endian `u64`s, the data
frames and the control packets sent before it, and `RemoteWtSrc` restores send
order from them whatever mode the sender runs. A data frame never waits on one
that will not arrive: a sender resets every frame stream not yet acknowledged
when it sends a keyframe, so the source skips a missing frame once a later
keyframe is in, and in datagram mode it also skips one still missing after the
source's `frame-timeout` (default one frame period of the caps). Once the
first datagram arrives the source reports `frame-timeout` as its live latency
through `OutputSink::latency_changed`. After a skip
the source drops delta frames until the next keyframe. Control packets are
never skipped. On the sender, `frame-timeout` (default 100 ms) asks the encoder
for a keyframe when a frame stream has gone that long unacknowledged, so a
stalled link drops the frames it holds instead of delivering them late. quinn
cannot drop a datagram it has queued, and its queue holds 1 MiB, so on a link
slower than the video each frame waits behind older ones. In datagram mode, once datagrams have waited unsent for `frame-timeout`, the
sender drops every data frame until quinn's queue empties, then asks for a
keyframe and resumes with it. The
sender closes the connection only after the source closes it on reading `Eos`,
since quinn fails reads of acknowledged but unread stream data once the
connection closes.

A nonzero `max-bitrate` makes `RemoteWtSink` retarget the encoder upstream
through `take_bitrate`. Every 250 ms it reads quinn's stats. The path counts as
congested when quinn recorded a new congestion event, when the round trip sits
more than 20 ms over the path's minimum, or when datagrams waited unsent or a
frame stream stalled. The target starts at `min-bitrate` (default 500 kbit/s)
and doubles each clear interval until the first congestion. During slow start
a round trip over the limit counts only when it is rising, and not in the
first interval, because quinn's smoothed round trip still carries the
receiver's startup and falls from it. After that,
congestion sets the target to 85% of the bytes the peer acknowledged in that
interval, less the share that repair shards take in `datagrams` mode, and a clear
interval raises it 5%, always within `min-bitrate` and `max-bitrate`. quinn's stats have no acknowledged count, so every session's
congestion controller is wrapped in one that adds it up. The encoder still opens
at its own `bitrate`, so the first keyframe is sized for that rate. `nvenc` and
`mfencode` retarget the live session. `ffmpegenc` reopens its encoder, which
costs a keyframe, so it applies only changes of 20% or more.

Keyframe requests travel back on the source's half of the bidirectional
stream, one byte each. The source writes one when it skips a frame that is not
a keyframe, and when its downstream answers a pushed frame with
`Reconfigure::ForceKeyframe`. `RemoteWtSink` returns each one from
`take_reconfigure`, and the runner relays it to the encoder. The loss tests in
`m2326_quic_video_modes.rs` run the session through a seeded UDP relay in the
test process.

A sink otherwise connects on its first packet. `RemoteClient::connect` connects
before the graph runs, so a listening sink can read the client's first data
channel message, such as a bearer token, before any video is sent.

### Shared carrier machinery

The three carriers share their machinery rather than repeating it. `RemoteClient`
on the send side and `RemoteSource` on the receive side are generic over a
transport, and `RemoteTransform<T>` is generic over a `PacketDuplex` transport.
Each carrier file supplies only what is transport-specific, how a connection is
dialed or a listener bound and how one packet is written and read, plus its
element identity and properties. The TCP and WebTransport stream reads refuse a
packet longer than `remotewire::MAX_WIRE_BODY` (512 MiB) before buffering it,
so a peer cannot claim a length and fill memory.

### Reconnection

`RemoteSink` / `RemoteWsSink` / `RemoteWtSink` take `with_reconnect(attempts)`
and a `reconnect-attempts` property. The initial connect is deferred and retried
with a short backoff, and a mid-stream send failure drops the dead socket,
reconnects, and re-sends the current caps, the far side's required first packet,
and the current `Segment` before retrying, so a peer that starts late or restarts
is tolerated up to the attempt budget. A reconnect also requests a keyframe from
upstream.

`RemoteSrc` / `RemoteWsSrc` / `RemoteWtSrc` take `with_reconnect()` and a
`keep-listening` property. A client that drops without a clean `Eos` is not the
stream's end: the source keeps its listener open and accepts a replacement
client, which re-sends its leading caps to be forwarded downstream so it
re-negotiates if changed. A failed connection counts as a drop. In caller mode
the source redials every second, since a restarting sender is not listening yet. The TCP and WebSocket listeners send TCP keepalive
probes, so the connection of a sender whose host or link went away fails after
10 s and the sender can come back. Only an explicit `Eos` or a frame limit ends a
keep-listening source. `RemoteWtSrc::open_data_channel_with_greeting` sends its
greeting first on each connection and drops the messages queued while no
connection was up. Both directions are validated over loopback, the sink
retrying until a late-binding server appears and the source stitching a stream
across a sender that drops and is replaced.

## MoQ transport

The distributed-graph carriers move g2g's own packet stream between g2g peers.
MoQ Transport is the other use of the same WebTransport carrier: a published
IETF media protocol, so the far peer is a relay and a player that know nothing
about g2g. `moqt` implements it in-tree, both directions.

### Dialect and version

The dialect is the IETF draft, not moq-lite, which is a single-vendor dialect
with its own ALPN that cannot talk to IETF endpoints. The versions are draft-16,
`0xff000010`, which Cloudflare's `moq-relay-ietf` runs in production, and
draft-18, which moq-dev, imquic, moqxr and Meta's public moxygen relay speak.
Nothing on crates.io implements the IETF draft, so the wire layer is written
here the way the SRT and ST 2110 stacks were: read the draft, read the reference
implementation `cloudflare/moq-rs`, and validate against the reference peer.

From draft-16 the version is not negotiated in the SETUP payload. The QUIC ALPN
for WebTransport is always `h3`, so the version rides the HTTP/3 CONNECT request
as the WebTransport subprotocol `moqt-16`, and CLIENT_SETUP / SERVER_SETUP carry
parameters only.

The elements offer every version in their `versions` property, default `18,16`
in preference order, as WebTransport subprotocols on one CONNECT, and the
server's pick selects the codec for the session. `moq-relay-ietf` echoes
`moqt-16` when offered it. A server that echoes no subprotocol predates
multi-version offers and every such server is a draft-16 peer, so the fallback
is draft-16 when it was offered. The SETUP handshake that follows validates the
choice either way.

### Draft-18

Between draft-16 and draft-18 the wire was restructured, so `moqt::v18` is a
sibling module rather than a flag on the draft-16 one. Its differences:

- its own `vi64` integer, a leading-ones length prefix of 1 to 9 bytes holding a
  full `u64`, where non-minimal encodings are legal.
- a single SETUP message `0x2F00` on a pair of unidirectional control streams.
- one bidirectional stream per request, whose response carries no request id,
  the stream being the correlation.
- typed control-message parameters in place of KVP parameters, where an unknown
  type cannot be skipped and is a session error.
- bit-table SUBGROUP_HEADER and OBJECT_DATAGRAM types, plus PADDING streams and
  datagrams to discard.
- cancellation by stream reset. Draft-18 has no UNSUBSCRIBE, FETCH_CANCEL or
  MAX_REQUEST_ID.

What is version-agnostic is shared, not copied: track namespaces,
Key-Value-Pairs and the object-id delta rule are in the draft-16 coding module
with a varint flavour on the shared `Reader`, and the reorder policy, catalog
and WebTransport carrier are reused as they are. The publisher answers each
request on its own stream and sends PUBLISH_DONE there at EOS. The subscriber
drains PUBLISH_DONE's stream count before ending a subscription, because the
message races the data streams it is counting. FETCH is refused with
`NOT_SUPPORTED` on both drafts.

### Layering

`moqt::coding` holds varints, byte strings, track namespaces and names, and the
delta-coded Key-Value-Pair sequences. `moqt::message` holds the control message
set and its `type / 16-bit length / payload` framing. `moqt::data` holds the
subgroup stream header and per-object header, `moqt::datagram` the datagram
object, `moqt::reassembly` the decoding of a subgroup stream plus the ordering
policy below, and `moqt::catalog` the JSON track list, written and read in one
place so the two cannot drift. All are pure `alloc` with no I/O, so the wire
layer is unit-testable on byte vectors. The layouts are asserted against the
byte sequences the reference implementation asserts for itself, because a round
trip alone cannot catch two fields swapped with each other.

`moqt::session` adds the live session over the WebTransport carrier. It reuses
that carrier's dial, `remotewtio::dial`, which takes a subprotocol argument so
the certificate-hash handling exists in one place, opens the control stream as
the session's first bidirectional stream, and runs the control stream's read
half in its own task, so a SUBSCRIBE is decoded as it arrives instead of when
the element next has a frame to push. A subscriber also starts a data reader:
one task accepting unidirectional streams, one task per stream decoding it, all
funnelling whole objects into a single channel.

Everything a peer sends is bounded before use. Counts and lengths are checked
against the draft's limits, the KVP running key is a checked add, nothing is
preallocated from a peer-supplied count, a single object is capped by
`max-object-size` so one stream cannot allocate without limit, and a message
that does not consume exactly its declared length is a protocol violation.

### moqtsink

The publisher takes an ISO-BMFF byte stream
(`... ! mp4mux ! moqtsink location=https://relay:4443/ namespace=live/cam`), so
the muxer stays a separate element and the sink carries no second fragmenter. It
walks the boxes with the same helpers the HLS segmenter uses, and
`fmp4::trun_first_sample_is_sync` is shared between them. The object mapping:

- `ftyp`+`moov` is one object in group 0 on the init track (`0.mp4`), which is
  what a subscriber fetches first.
- each `moof`+`mdat` pair, with the `styp` / `prft` that open its segment, is one
  object on the media track `{track_id}.m4s`. CMAF requires an object to hold at
  least one whole chunk, and a `moof`+`mdat` pair is exactly that.
- a fragment whose first sample is a sync sample starts a new group, so a
  group is a GOP and each group is one subgroup on its own unidirectional
  stream. A subscriber that joins mid-group is served from the next keyframe,
  which is the only point it could start decoding anyway.
- a `.catalog` track carries the JSON track list a player reads to learn the
  track names and codec parameters.

Subgroup streams carry the header type `0x15`, an explicit subgroup id plus an
extension-header block, and objects whose id delta is measured per stream, the
first object of a stream taking the delta as its absolute id. That is
byte-identical to what the reference publisher emits when one stream carries the
whole group. `subgroups` spreads a group's objects across that many concurrent
subgroup streams round-robin, so one object's loss does not hold up the next
inside a GOP. The reference relay cannot carry that: it renumbers each subgroup's
objects from zero, discarding the delta, so the subgroups collide on one set of
ids and all but one are dropped as duplicates. A publisher aimed at that relay
leaves `subgroups` at 1.

`SUBSCRIBE_OK` reuses the request id as the track alias, §10.1 asking only for
uniqueness within the session, and a stream is opened only after that
acknowledgement, so the subscriber can resolve the alias in the stream header. A
subscriber-side request the publisher does not serve, FETCH, TRACK_STATUS or
REQUEST_UPDATE, gets an explicit `REQUEST_ERROR NOT_SUPPORTED` rather than
silence. Draft-16 SUBSCRIBE carries neither a group order nor a filter field, so
`priority`, the publisher-priority byte in every subgroup header, is the only
delivery setting and there is no group-order property to expose.

The control plane runs without frames. `configure_pipeline` dials the relay and
publishes the namespace in the background, a sync caller without a runtime
falling back to dialling on the first frame, and a failed dial is retried per
frame while the relay comes up. A pump task owns the control stream's inbound
half, answering each message as it lands, and the pump and frame publishing take
turns on one lock, so a subscription never changes hands inside a frame. A media
SUBSCRIBE that arrives before the `moov` names any track is held in a bounded
queue, request ids being peer-controlled, and resolved with `SUBSCRIBE_OK` or
`DOES_NOT_EXIST` once the `moov` arrives. Init and catalog subscriptions are
served the moment their single object exists.

### Datagram objects

`datagrams=true` carries each media object in a QUIC datagram instead of on a
subgroup stream: unreliable, bounded by the path MTU, and free of head-of-line
blocking, which is what a live path wants for droppable media. It is off by
default because it changes the delivery guarantee.

The layout is in `moqt::datagram`, from
`moq-transport/src/data/datagram.rs`, a type table like the stream header saying
which of the object id, the extension block and the object status are present,
whether a payload follows, and whether the object ends its group. The payload
has no length prefix, since the datagram boundary ends it. A datagram is a whole
message that will never be continued, so a short one is a protocol violation
rather than something to wait for, and a datagram that does not decode is
dropped rather than failing the session: an unreliable carriage already loses
objects, and killing the session over one bad datagram would lose the rest.

Three consequences shape the publisher. An object larger than the path MTU
cannot be a datagram, so it falls back to a subgroup stream rather than being
dropped, which the delta coding already handles, a stream opened mid-group
starting from an absolute object id. The init and catalog tracks always ride
streams, because losing either loses the whole broadcast. And a group carried
only by datagrams has no stream whose close says it is finished, so the
publisher sends an end-of-group status datagram at each group boundary, without
which the subscriber would hold the group until a buffering bound moved it on.
The subscriber feeds datagram objects into the same `Reassembler` as stream
objects, so ordering, the bounds and the never-stall policy are one
implementation and not two.

### moqtsrc

The subscriber is the inverse and emits a `ByteStream{IsoBmff}` a demuxer takes
unchanged (`moqtsrc location=... namespace=live/cam ! fmp4demux ! ...`). It
reads the `.catalog` track to learn the media tracks and their init track,
falling back to the reference defaults `0.mp4` and `{track_id}.m4s` when the
publisher publishes none, emits the init object as the first frame, then each
media object as it comes into order. `track-name` picks a track other than the
catalog's first. `moqtsrc` and `moqtsessionsrc` report a live source with zero
latency, and on the fMP4 path the demuxer sets the timestamps.

A namespace ending in `.hang` is read as hang (draft-lcurley-moq-hang), the
packaging moq.dev's relay carries, which is also how the reference `moq` CLI
picks its catalog format. Its `catalog.json` track names WebCodecs renditions,
so `moqtsrc` opens the session at negotiation, reads the catalog, and offers
H.264 or H.265 caps for the chosen video rendition: `track-name`, else the
highest `preference` among the enabled renditions, then the highest bitrate.
Each object of the legacy container is a QUIC varint timestamp in microseconds,
followed by the access unit. The timestamp becomes the frame's PTS after the
`RemoteSrc` shift onto the local running time, fixed at the first object. A rendition with a
`description` (an `avcC` or `hvcC`) carries length-prefixed NALs, converted to
Annex-B with the parameter sets put in front of each keyframe. An object with an
empty payload only marks the previous frame's end and is dropped. The `cmaf` and
`loc` containers, renditions in another broadcast, audio, and codecs other than
H.264 / H.265 are refused at negotiation. The fixture under
`g2g-plugins/tests/fixtures/hang/` is recorded off a `moq-relay` by
`tools/hang-fixture.sh`.

### Reassembly

A subgroup is its own unidirectional QUIC stream, so a track's streams arrive
concurrently and its objects are ordered by group id then object id across
streams, not by arrival. Object ids are delta-coded per stream: the first
object's delta is its absolute id, and each later one is `previous + delta + 1`.
`Reassembler` holds a cursor and a fixed memory budget.

- Playback starts at the first group whose object 0 arrives, so joining
  mid-group skips to the next group rather than emitting a partial one.
- Objects are emitted strictly in cursor order, and anything below the cursor, a
  late stream or a duplicate, is dropped and counted.
- A group is done when every stream that carried it has finished, or an
  `EndOfGroup` object closed it. Then the cursor moves to the next group id.
- A hole in a group that is already done can never be filled, so the cursor
  jumps to the lowest object still buffered in it.
- A group that never completes is bounded, not waited on. Past `max-groups` or
  `max-buffer-bytes` the oldest group is dropped whole and the cursor moves past
  it, so buffering never grows and the stream resumes at the next group boundary
  instead of stalling. Objects for a group already left behind are refused
  rather than reordered backwards.

A data stream can outrun the control stream that names its track alias, so
events for an alias no subscription claims yet are held, under the same byte
budget, and replayed when SUBSCRIBE_OK arrives.

### Reference-peer validation

Validation is against the reference peers rather than a loopback, in both
directions. `moqtsink` publishes through a locally spawned `moq-relay-ietf` and
the bytes `moq-sub` writes on the far side are compared to the bytes that went
in. `moq-pub` publishes through the same relay into `moqtsrc`. And the g2g round
trip `mp4mux ! moqtsink` to relay to `moqtsrc` is compared byte for byte, over a
run long enough to span a group boundary.

The datagram and multi-subgroup paths cannot be validated that way, because
`moq-relay-ietf` has no datagram code at all and drops all but one subgroup of a
group. They are validated `moqtsink` to `moqtsrc` directly over a real QUIC
connection, through a test peer that answers each side's CLIENT_SETUP and then
copies control messages, streams and datagrams byte for byte with no track state
of its own, so what the subscriber decodes is what the publisher encoded. The
datagram byte layouts are asserted against vectors the reference
implementation's own encoder produced. The relay is still exercised on those
settings for what it proves: that a subscriber keeps playing, in order and a
whole fragment at a time, when a peer delivers only part of every group.

### Browser leg

`tools/moqt-demo/` is the independent leg, since everything above validates
against Cloudflare's Rust or our own and a JS client is neither. The page
subscribes with [MOQtail](https://github.com/moqtail/moqtail), a third-party
draft-16 implementation, reads the `.catalog`, fetches the init track and
appends the `moof`+`mdat` objects to one MSE `SourceBuffer` unchanged, so the
browser's own demuxer and H.264 decoder consume the exact bytes `moqtsink`
wrote. `headless/run-moqt-play.mjs` drives it in headless Chromium against a
locally spawned relay and asserts on what the decoder produced: frame count,
decoded size, and the seven SMPTE bars sampled off a canvas. `watch-live.mjs` is
the same plumbing with `libcamerasrc` as the source and a real browser window.

Two constraints shape it. A browser accepts a self-signed relay only through
`serverCertificateHashes`, which requires an ECDSA P-256 certificate valid at
most 14 days, and a certificate that signs itself cannot be the leaf
(`CaUsedAsEndEntity`), so the harness mints a CA and a leaf under it. And the
catalog and init tracks each hold one object published before any subscriber
exists, so they must be subscribed with an absolute start at group 0. A
latest-object filter delivers nothing.

## Zenoh and ROS 2

`zenohsink` publishes each frame's bytes on a zenoh key expression, and
`zenohsrc` emits each sample it receives as a `ByteStream { encoding: Raw }`
frame stamped with its arrival time (`zenoh` feature). Both share their session
settings in `g2g-plugins::zenoh`: `mode` (`peer` or `client`), `connect` and
`listen` endpoints, and `key-expr`.

zenoh 1.10 panics when called on tokio's current-thread scheduler, which
`g2g-launch` runs, so each element keeps its session on a thread of its own and
uses zenoh's blocking calls there. The sink queues payloads to that thread, and
`Eos` waits until the queue is published. The source's thread forwards samples
over a channel and stops within 100 ms of the source ending.

Setting `ros2-type` (for example `geometry_msgs/msg/Twist`) and `ros2-type-hash`
(the `RIHS01_` hash) switches to rmw_zenoh's wire format, so ROS 2 nodes on
`RMW_IMPLEMENTATION=rmw_zenoh_cpp` exchange messages with the graph. `key-expr`
is then the ROS 2 topic name. The data key is
`<domain>/<topic>/<pkg>::msg::dds_::<Name>_/<hash>`. Every published sample
carries rmw_zenoh's 33-byte attachment: a little-endian `i64` sequence number,
the `i64` source time in Unix nanoseconds, the byte 16, and a 16-byte GID taken
from the session's zenoh id. rmw_zenoh drops a sample without it. Each element
also declares a node token and a publisher or subscriber token under
`@ros2_lv/`, so `ros2 topic list` shows it and `ros2 topic echo` can find the
type. Payloads stay CDR bytes the application encodes: g2g does not encode ROS
message types. The key, attachment and token layouts are checked against bytes
captured from Jazzy's rmw_zenoh_cpp 0.2.13.

## In-process graph links

`intersink` and `intersrc` (the `inter` module, `no_std + alloc`) connect
independent graphs in one process by `producer-name`. A process-global table
maps each name to its producer's caps and a list of consumer queues. One
`intersink` claims a name at `configure_pipeline`, and a second claim fails until
the first sends `Eos` or is dropped. Releasing the name drops every consumer
queue, so each `intersrc` drains what it holds, emits `Eos` and returns.

An `intersrc` subscribes during negotiation. Its first queued packet is always a
`CapsChanged` with the producer's caps, sent at subscription or when a producer
claims the name, so a consumer that starts first waits in `intercept_caps`
instead of failing. Each consumer gets its own bounded queue (`max-buffers`), and
the producer never waits on one: a full queue evicts its oldest `DataFrame` and
keeps control packets. Fan-out duplicates frames with `Frame::share`, outside the
table lock. A consumer that joins compressed video after frames have flowed
drops frames until the first keyframe. Both elements carry System memory only,
because a sink is not told the memory domain its input negotiated and a source
has to declare its domains at negotiation.

`intervideosink` / `intervideosrc`, `interaudiosink` / `interaudiosrc` and
`intersubsink` / `intersubsrc` (the `intermedia` module) are gst's elements of those
names, over the same table: one `InterMediaSink` and one `InterMediaSrc`, generic over
the media kind. A `channel` can carry one link of each kind. The sink presents each
frame on its clock (`sync=false` turns that off). The source is live and never waits
for a sink: a `LivePacer` ticks it on its own graph's clock, and each tick drains the
consumer queue and sends (`m3065_inter_media`):

- video: the newest picture, or the last one again until `timeout` (1 s) passes without
  a new one, then black. The source keeps the framerate it negotiated and takes
  everything else from the sink's caps with a `CapsChanged`. With no sink and no caps
  filter it starts as gst does, at I420 320x240 30 fps. The table keeps the last picture
  of a video link, so a source that starts later shows it at once.
- audio: `period-time` (25 ms) of samples, with silence ahead of them when fewer have
  arrived. Past `buffer-time` (1 s) the oldest periods are dropped. Each source has its
  own queue, where two `interaudiosrc` on a gst channel each get part of the samples.
- text: the cues that arrived since the last 20 ms tick, at the source's time and with
  their own duration, or a `Gap`.

A sink that ends leaves its sources running, and another sink can then take the channel.
A caps filter behind a source has to accept the sink's caps, or the source fails when
they arrive.

## Packet captures

`pcapparse` reads a libpcap file, in either byte order and with microsecond or
nanosecond times, and sends the payload of each IPv4 UDP or TCP packet as one frame, as
gst's does. It takes Ethernet (with one VLAN tag), raw IP and both Linux cooked link
types, and skips fragments, IPv6 and empty payloads. A frame's time is its capture time,
or with `ts-offset` the time since the first one sent plus that offset, and the segment
starts there. The output is `application/x-rtp` unless `caps` names something else
(`m3067_pcapparse`).

## Process isolation

`ipcpipelinesink` and `ipcpipelinesrc` (feature `ipcpipeline`, unix) run part of
a graph in another process, so a crash or an exploit in a demuxer or decoder
stays out of the main process. The application creates a unix socket pair,
passes one end to the child, and hands each element its descriptor through
`fdin` and `fdout`, which may be the same descriptor. Frames are copied through
the wire codec. No memory is shared with the child.

A run built with `StateController::externally_driven` is a follower, which is
what `g2g-launch --ipc-follower` builds. The runner passes the run's
`StateController` to every element through `set_state_controller`. In a
follower, the element applies each state message it receives and never sends
one. In any other run the element sends the run's state, or `Playing` when the
run has no `StateController`, and a state message from the peer fails the run.
Either half of the graph can be the follower.

Each message is a `u32` little-endian length, a one-byte tag and a body. Tag 0
carries a wire-codec `PipelinePacket`, tag 1 a `PipelineState` byte, tag 2 UTF-8
error text, tag 3 a `LatencyReport`, tag 4 a seek id and a wire-codec `Seek`
(`wire::encode_seek`), tag 5 a seek id and its `SeekOutcome`, tag 6 a
`BusMessage` (`wire::encode_bus_message`), tag 7 a position and tag 8 a
duration, both `u64` nanoseconds. A follower parks its sinks below `Playing`, and frames that reach it
before the state fill its links and block the read of the state message behind
them. So a controlling `ipcpipelinesink` sends the current state before any data
whenever the state changed since the last one sent, and a relay task sends
changes while no data flows. The sink opens the socket in `configure_pipeline`,
because a follower's sink arm parks before its first packet.

Frames cross with their timestamps unchanged, next to the `Segment` and `Flush`
packets that give them meaning, and both processes read the same machine clock.
Before its first caps, and before the next packet whenever it changed,
`ipcpipelinesink` sends the latency of the path into it. The runner hands every
element a `PathLatency` through `configure_path_latency`, and its `current` value
is folded again when a source reports a new latency mid-run.
`ipcpipelinesrc` reports that as its own `latency`, so a live source in one
process makes the path in the other live. The runner folds latency after
negotiation, and the source's negotiation waits for the first caps, so the
report arrives in time.

A seek made in the downstream process reaches the upstream one. `ipcpipelinesrc`
declares `SeekFormat::Time`, so `attach_seek` gives it a controller. It takes each
seek with `take_seek_deferred` and sends it, and it answers the app's ticket when
the peer's `SeekOutcome` arrives. Until then the seek counts as requested for the
seeks-after-end bookkeeping. In the upstream process, `attach_seek_controller`
hands the pipeline's controller to every element through `relay_seeks`, and
`ipcpipelinesink` passes each seek it receives to it. The resulting `Flush` and
`Segment` cross back as data. With nothing seekable attached, the sink answers
`SeekRefusal::NothingSeekable`. A seek can cross after the upstream source has
already sent `Eos`, so `g2g-launch --ipc-follower` runs with
`with_seek_controller`, which parks such a source at the end to take the seek. A
seek in the upstream process needs no relay, because its `Flush` and `Segment`
cross as data.

A follower sends its bus messages to the controller, which posts them on its own
bus. The first follower `ipcpipelinesink` or `ipcpipelinesrc` in a run takes the
run's only `BusHandle::subscribe` copy of every posted message. `wire::encode_bus_message`
covers info, warnings, element errors, tags, buffering, QoS, segment done, level,
checksums, receive timeouts, source restarts, metadata records and custom
messages. State changes, end of stream, errors and duration have their own ipc
messages, and the rest describe the follower's run alone, so they stay there. A
warning naming a missing library or codec does not cross, because its
`&'static str` name cannot be rebuilt on the other side.

The runner hands every source and element the run's `PipelineProgress` through
`set_progress`. A follower `ipcpipelinesrc` sends its run's position every 100 ms
when it changed, and the controlling `ipcpipelinesink` publishes it through the
`SinkPosition` it adopts. A follower `ipcpipelinesink` sends its run's duration
ahead of the next packet when it changed, and the controlling `ipcpipelinesrc`
publishes it with `runtime::publish_duration`.

One task per follower element forwards the bus copies and the position. A
follower `ipcpipelinesink` has it flush before sending `Eos`, because the
controlling `ipcpipelinesrc` stops reading there. A follower `ipcpipelinesrc`
drops after its run ends, and its task then sends what is queued and the final
position before closing the socket. A controlling `ipcpipelinesink` waits for
that close after sending `Eos`, so its run ends after the follower's and fails
if the follower failed. The task needs its runtime after the run returns, so a
follower on a current-thread runtime awaits `finish_ipc_follower_relays`, as
`g2g-launch --ipc-follower` does.

A controller may run several `ipcpipelinesink` or `ipcpipelinesrc`, each to its
own follower or several to one follower. Each socket carries its own state,
latency, seeks and data. Every element a pipeline seek reaches takes it with
the application's seek id, which `ipcpipelinesrc` sends with the seek. So when
one follower feeds several controlling `ipcpipelinesrc`, its `ipcpipelinesink`
elements pass each copy to `SeekController::seek_relayed`, which seeks once per
id and hands every copy the same ticket. A follower with several ipc elements forwards its bus
through whichever one subscribed first. Positions from several followers meet
in the controller's `PipelineProgress`, which reports the furthest, and
durations the longest.

The receiving side validates everything the peer sends: message length
(`max-packet-size`, 512 MiB), video dimensions in caps (`max-width` and
`max-height`, 16384, with `Dim::Any` refused), raw video frames shorter than
their caps, error text length (`max-message-size`, 4096 bytes), control
messages per second (`max-control-rate`, 200), data, latency, durations or seek
answers sent to a sink, state or seeks sent to a controller, bus messages,
positions or durations sent to a follower, seeks or positions sent to a source,
seek answers with no seek waiting, malformed bus messages, and unknown tags. Bus
messages, positions and durations count as control messages. A violation, an error message, or the peer
closing before `Eos` fails the run with `NetworkFailure::Stream` and posts a bus
`Error`. A follower `ipcpipelinesrc` whose downstream push fails sends the error
text to the controller.

On Linux (x86_64 and aarch64), `ipcsandbox::spawn_sandboxed_follower` spawns the
follower with less access. It takes the caller's `Command`, which has to name
the program by path, the socket end the command line refers to by number, and a
`FollowerSandbox`. The Landlock ruleset and the seccomp program are built in the
parent, and the forked child only applies them before exec. Landlock (ABI 3,
Linux 6.2, required) lets the child read and execute `/usr`, `/lib`, `/lib64`,
`/etc/ld.so.cache`, the program and the `readable` paths, and write only under
`writable`. The seccomp filter answers EPERM to ptrace, process memory access,
mounts, module loading, kexec, bpf, perf events, keyrings, userfaultfd,
namespace changes, clock setting and `AF_INET`, `AF_INET6` and `AF_PACKET`
sockets. Everything else, `execve` included, is allowed, so ffmpeg, GPU drivers
and tokio keep working. `isolate_network` puts the child in new user, network
and IPC namespaces, which kernels that restrict unprivileged user namespaces
refuse. A layer the kernel cannot apply fails the spawn rather than being
skipped. The socket keeps working across the namespace, because it was
connected before the fork.

## Local zero-copy IPC

Every carrier above ships CPU bytes, the wire codec refusing device memory, so a
GPU producer feeding a GPU consumer in another process pays a full
device-to-host-to-device round trip to cross. On the same machine that copy is
avoidable, because two processes can map the same VRAM.

### CUDA IPC handles

`localipc` (the `local-ipc` feature, NVIDIA-only via the `cuda` gate) is the
CUDA path. `ipc_export` turns a `CUdeviceptr` into a 64-byte `CudaIpcHandle` via
`cuIpcGetMemHandle`, which another process passes to `ipc_open`
(`cuIpcOpenMemHandle`) to obtain a pointer to the same allocation, reading the
producer's VRAM with no copy.

The design point that makes this cheap is that a CUDA IPC handle is plain bytes,
unlike a DMABUF file descriptor, which needs `SCM_RIGHTS` fd-passing over a Unix
socket to be meaningful in another process. So the handle rides any byte
transport already in the tree, even the wire codec itself. The constraints: the
two ends share a machine and a GPU, a handle from device 0 being meaningless on
device 1, the exporting allocation stays live until the importer opens it, which
the producer frame's keep-alive covers, and the importer closes before the
exporter frees. The `cuda_ipc_smoke` example validates the whole path
cross-process on an RTX 3060: a parent fills a device allocation, exports the
handle, and spawns a child that maps and reads it back byte-for-byte, with only
the 64 bytes crossing between processes.

### LocalCudaSink and LocalCudaSrc

`LocalCudaSink` / `LocalCudaSrc` are the GPU-resident analog of `RemoteSink` /
`RemoteSrc` and carry a `MemoryDomain::Cuda` NV12 frame across a Unix socket.
The sink exports the frame's allocation and sends a descriptor holding the
handle, plane offsets, pitches, dims and timing. The source maps it, and here
makes the one pragmatic concession to lifetime: the producer's allocation must
stay valid until the consumer is done, and coupling two processes' whole
pipelines is fragile, so the source takes a single on-GPU device-to-device copy
(`cuMemcpyDtoD`, still no PCIe) into its own buffer and then acks. The sink
holds the source frame only until that ack, one frame in flight, so the two
lifetimes decouple cleanly and the design is independent of the runner's
frame-drop timing. The `local_cuda_transport` example validates the full element
path cross-process on an RTX 3060, NV12 frames verified pixel-exact in the
receiving process.

`LocalCudaSrc::zero_copy()` removes even that receive-side copy: the source
emits the producer's mapped VRAM directly, so the consumer reads the producer's
memory in place, NVENC-from-mapped with no copy anywhere. The lifetime handshake
the copy mode trades away is explicit here instead. The emitted frame's
keep-alive closes the IPC mapping and signals the run loop on drop, and the
source acks the producer only once that fires, meaning the frame is fully
consumed downstream, so the producer holds the source allocation exactly until
the consumer is done. That is real backpressure, one frame in flight across the
boundary with the producer stalling for the consumer, which is why it is opt-in.
The default copy mode decouples the two pipelines and suits a slow or fan-out
consumer, and `zero_copy()` suits a prompt, single-in-flight consumer where
eliminating the copy matters. Both modes are validated cross-process on the
3060, the example running either via `G2G_ZEROCOPY=1`.

### Vendor-neutral DMABUF transport

The GPU-agnostic counterpart is `DmaBufSink` / `DmaBufSrc`, the `local-dmabuf`
feature on Linux. A dma-buf is not plain bytes but a file descriptor, so the
byte-handle model does not apply. The sink passes the frame's dma-buf fd to the
source as `SCM_RIGHTS` ancillary data of a `sendmsg` over a Unix socket, using
hand-rolled `sendmsg` / `recvmsg` FFI in `scmfd` with no crate dependency, Linux
LP64 only, and the kernel installs a dup of the fd in the receiver.

The underlying memory is kernel-refcounted across both processes' fds, so the
receiver's dup keeps it alive once `sendmsg` returns. A pooled producer such as
`v4l2slh264dec` still rewrites a buffer once every share in its own process
drops, so the sink keeps one share of each frame until the source sends a
RELEASE record, which it does when its downstream drops the frame. A task reads
those records, so a release lands while no frame is flowing. Backpressure still
comes from the graph's bounded channel upstream. Every message is a
fixed-size record sent and received with a single `sendmsg` / `recvmsg`, so a
frame record's fd is never separated from its bytes and a plain read never
crosses, and thus discards, a pending fd. A frame record carries the dma-buf's
`PlaneLayout` when it has one, so the source emits the same planes.

The transport is GPU-agnostic and carries any dma-buf: a GPU-exported texture, a
V4L2 or CSI capture buffer, a `dma_heap` or `udmabuf` allocation. Importing the
received fd into a wgpu buffer is the separate `DmaBufToWgpu` element
(`dmabuf-wgpu`) on the receive side. The `local_dmabuf_transport` example
validates the whole path cross-process with a genuine `udmabuf`, a CPU-mappable
dma-buf built from a sealed memfd, so it needs no GPU, and each frame's bytes
are mmap-verified in the receiving process.

### Shared memory on Linux and Windows

`ShmSink` / `ShmSrc` (the `shm` feature) speak gst's `shmpipe` protocol: a control
channel carries fixed-size commands, and each frame is copied into a block of a
shared area that is reused once every client has acknowledged it. The protocol has
no caps or timestamps, so `shmsrc` declares its caps and `is-live=true` stamps
frames at arrival. `shmpipe.rs` has the commands and the allocator, `shmposix.rs`
the unix socket and POSIX shared memory, `shmwindows.rs` the named pipe and the
file mapping. At EOS the sink waits up to 2 s for the last acknowledgements and then
closes the channel. It announces the end of the area only when every buffer came
back: gst's `filesink` keeps the last one, and gst's `shmsrc` crashes when it frees a
buffer of a closed area.

GStreamer has no `shm` plugin on Windows, so both ends there are g2g. Its
`win32ipcvideosink` uses a different protocol. `socket-path` is a pipe name, with
or without the `\\.\pipe\` prefix. A path to another machine is refused. The pipe and
the mapping are granted to the current user's SID alone, the pipe refuses remote
clients and a name that is already served, and both processes must be in one logon
session, since the area name is in the `Local\` namespace. The source maps the area
read-only and refuses a name outside that namespace, a size past the end of the
mapping, pages with no memory committed behind them, and a buffer outside the area.

### GStreamer's unixfd wire

`UnixFdSink` / `UnixFdSrc` (the `unixfd` feature) speak the protocol of gst's
`unixfdsink` / `unixfdsrc`, so either end can be a GStreamer process. Each
message is an 8-byte `{type, payload_size}` header with the buffer's fds
attached through `scmfd`, one per memory, then the payload: the caps string, a
buffer with its memories and serialized metas, a release, or EOS. The sink sends
a dma-buf frame as its own fd and copies a system frame into a memfd, and writes
a `GstVideoMeta` for raw video so a gst reader sees the real strides. A dma-buf
goes out as one memory from offset 0 with every plane's offset counted from the
start of the fd, taken from its `PlaneLayout` or derived from plane 0. It holds
every buffer per client until that client releases it or disconnects, and a task
per client applies releases as they arrive, so a decoder waiting on its pool
gets a buffer back while no frame is flowing.

The memfds come from a pool, following gst's flow. A memfd returns to the pool
once every client has released it. A frame takes the first free memfd that fits,
and when none fits the smallest free one is closed and a new one is made, so the
sink never waits on the pool. The pool keeps at most `MEMFD_POOL_CAPACITY` (64)
free memfds and is flushed on a caps or `min-memory-size` change. A client
holding more than `MAX_HELD_MEMFDS` (64) unreleased memfds makes the sink close
its own fd of the oldest and drop it from the pool. The client's fd keeps the
bytes, and a later release of that buffer is accepted. This bounds what the sink
holds for a receiver that never releases, without blocking a receiver like gst
`filesink` that releases only after buffering. A dma-buf frame that carries a
sync fd is refused, because gst's wire has exactly one fd per memory and no
fence field.

The source maps a memfd read-only into a foreign `SystemSlice` with no copy, and
the slice's free callback queues the release, so the sink keeps the buffer until
the frame is dropped downstream. Under `memory:DMABuf` caps it hands the dma-buf
on as `OwnedDmaBuf`, which has no drop hook, so it keeps one share and releases
once `share_count` falls to one. The dma-buf carries the meta's planes as a
`PlaneLayout` when its rows are padded. Padded rows from a `GstVideoMeta` travel as a
`PlaneLayout` when downstream asked for one and are packed tight otherwise.
Timestamps cross as absolute `CLOCK_MONOTONIC`: running time plus the sink's
base time and path latency, mapped off the pipeline clock, and the source
subtracts its own base time.

### Exporting a GPU frame to a dma-buf

`WgpuToDmaBuf` (the `dmabuf-wgpu` feature) is the GPU producer that pairs with
`DmaBufToWgpu` across the boundary. It consumes a GPU-resident
`MemoryDomain::WgpuBuffer` and emits a `MemoryDomain::DmaBuf` referencing the
same pixels, so a rendered or decoded GPU frame leaves the process with no CPU
copy. Feed the output to `DmaBufSink`.

`WgpuToDmaBuf` stamps one stride for every row. An input carrying a
`PlaneLayout` goes out in that layout. A tightly packed input goes out at
`RawVideoFormat::row_stride(width)`. When that differs from the tight rows, as
for odd-width NV12 or I420 where the chroma row is one byte wider than the luma
row, a compute pass pads the rows into the export slot, because buffer copies
need 4-byte-aligned offsets. The tight input is first copied into a STORAGE
scratch buffer, since producer buffers carry no STORAGE usage. P010 has no
`row_stride`, so odd-width P010 stays refused.

`wgpuupload` (the `wgpu-sink` feature) is how a system frame gets there. It copies
the tight bytes into a `wgpu::Buffer` with `COPY_SRC | COPY_DST` usage, created
mapped and sized up to wgpu's 4-byte copy alignment, and the frame keeps the exact
length. The buffer sits on the `GpuContext` given through `with_context`, else on a
headless device the element opens, and is owned by a `PlainWgpuBuffer`, the keep-alive
`wgputodmabuf` and `wgpudownload` already recover their device from. It is the
domain converter registered for System to `WgpuBuffer`, so `appsrc ! wgputodmabuf`
gets it spliced.

A wgpu-allocated buffer is not itself exportable, so the element allocates its
own Vulkan buffer backed by `VkExportMemoryAllocateInfo` with the dma-buf handle
type, copies the input into it on the GPU, and exports the memory as a dma-buf
fd with `vkGetMemoryFdKHR`. The exported fd is an independent reference to the
underlying buffer under dma-buf refcounting, so the element frees its own Vulkan
handles immediately and the fd keeps the memory alive, as does the receiver's
`SCM_RIGHTS` dup once `DmaBufSink` sends it. The input and the exportable buffer
must share one `wgpu::Device` for the copy, so the element runs it on the
producer's device, taken from the frame's keep-alive (`PlainWgpuBuffer` or
`DmaBufWgpuBuffer`), and fails a frame from a second device. wgpu-hal enables
`VK_KHR_external_memory_fd` and `VK_EXT_external_memory_dma_buf` on every Vulkan
device whose driver offers them, so a device opened with a plain
`request_device` exports too. The zero-stall mode below also needs
`VK_KHR_external_semaphore_fd`, which only the import and export devices
(`create_import_device`, `gpu()`) request, and the element checks the device's
enabled extensions before the first copy. By default the element waits
for the copy to finish with `device.poll(Wait)` before exporting, so a consumer
sees complete pixels, and `with_external_semaphore(true)` replaces that stall
with an exported timeline semaphore. Validated on the RTX 3060: a buffer
exported to a dma-buf and re-imported by `DmaBufToWgpu` on a separate wgpu
device reads back byte-exact (`m559_wgpu_dmabuf_export`), which also confirms
dma-buf export and import work on this NVIDIA driver.

Packed RGBA/BGRA/YUYV, NV12, P010 and I420 are supported, the same list on both
sides. A dma-buf carries one stride and one offset, so both elements derive every
plane from plane 0 with `single_stride_layout`: NV12's and P010's interleaved
chroma at the luma stride, I420's chroma planes at half of it, each plane at full
stride after the last. The import stamps that layout on the `OwnedWgpuBuffer` it
emits, and the export copies a buffer that carries one verbatim and puts its
plane-0 stride and offset on the dma-buf, so a padded frame round-trips with its
padding. A layout whose later planes do not follow plane 0 fails the export, since
one stride cannot describe it.

The whole GPU-egress stack composes end to end across a process boundary:
`WgpuToDmaBuf -> DmaBufSink -> [process] -> DmaBufSrc -> DmaBufToWgpu` moves a
GPU-resident frame from one process to another with only a dma-buf fd crossing
by `SCM_RIGHTS` and no CPU copy on either side. The lifetimes compose too, the
export freeing its Vulkan handles at once and the sink's fd send keeping the
buffer alive via the receiver's dup. The `gpu_dmabuf_ipc` example proves this
cross-process on the 3060, frames re-imported GPU-resident in the child and
every pixel verified.

### Cross-device synchronisation

Cross-device and cross-process synchronisation has two modes. The default is the
producer-side `device.poll(Wait)`, a small stall that is correct because the
copy is fully flushed before the fd is handed off.

The zero-stall mode, `WgpuToDmaBuf::with_external_semaphore(true)`, moves the
wait to the consumer via an exported `VK_KHR_external_semaphore_fd` timeline
semaphore. The producer creates one exportable timeline semaphore per stream and
signals the next value on each frame's copy submit
(`wgpu_hal::vulkan::Queue::add_signal_semaphore`, no `poll(Wait)`), attaching
the semaphore fd and value to the emitted dma-buf in `OwnedDmaBuf`'s optional
`SyncFd` plus value slot. `DmaBufSink` ships the semaphore fd once as a
`TAG_SYNC` record over `SCM_RIGHTS`, ahead of the first synced frame, and tags
each frame with its timeline value. `DmaBufSrc` re-shares the one semaphore
across the frames it reconstructs. `DmaBufToWgpu` imports it once and, before
reading, waits for each frame's value by polling the timeline counter with
`vkGetSemaphoreCounterValue` and yielding cooperatively between polls rather
than blocking the runtime on `vkWaitSemaphores`. The common case, where the copy
is already done at arrival, passes on the first poll.

A timeline semaphore rather than a per-frame binary one keeps the fd single and
the wait a plain host wait, so no multi-fd ancillary passing or per-frame
semaphore churn is needed. The producer reclaims its exportable copy buffers
lazily once the timeline counter passes their value, using a non-blocking
`vkGetSemaphoreCounterValue`, so it never stalls yet never frees a buffer whose
copy is still in flight. wgpu-hal 29 exposes signal-semaphore injection but not
wait injection, so the consumer wait is a CPU-side cooperative poll, a counter
poll plus `yield_now` off the runtime's hot path, rather than a GPU-queue wait.
That still removes the producer stall and decouples the two pipelines. Validated
cross-device and cross-process on the RTX 3060: `dmabuf_timeline_probe` for the
bare primitive, `m562_dmabuf_semaphore_sync` for the element handoff, and
`gpu_dmabuf_ipc` with `G2G_DMABUF_SEM=1` for the full cross-process chain.

Each zero-stall frame also carries a sync_file, a kernel fence that `poll()`
reports readable once the copy finishes, so a consumer needs no Vulkan device to
wait. `WgpuToDmaBuf` signals one binary `SYNC_FD`-exportable semaphore on every
copy submit beside the timeline value and exports it right after, which resets
the semaphore for the next frame. Vulkan may return -1 instead of an fd when the
copy has already finished, and that frame then carries no fence at all.
`hipupload` and `unixfdsink` wait on the sync_file with a blocking `poll()` on
tokio's blocking pool (`dmabuffence::wait_for_producer`), so the runner's other
arms keep running. RADV and the NVIDIA driver both export it.

## SMPTE ST 2110

ST 2110 media transport rides on the shared PTP clock
([timing.md](timing.md)).
`MediaClock` (`g2g-core`, ST 2110-10) maps a PTP/TAI time to a 32-bit wrapping RTP
timestamp and back, a media clock counting at 90 kHz for video or the sample rate
for audio from the PTP epoch, so two receivers on the same grandmaster compute the
same timestamp for the same sampling instant.

### Audio and ancillary data

`st2110audio` (`g2g-plugins`, ST 2110-30) is the sans-IO PCM payloader and
depayloader, L16 and L24 big-endian in the RTP payload with timestamps off the
media clock. `st2110anc` (ST 2110-40, RFC 8331) carries SMPTE ST 291 ancillary data,
closed captions and timecode, as bit-packed 10-bit words with parity and checksum
validation, so the caption stack can ride 2110. The words are `st291::AncPacket`,
shared with ST 2038. The S flag and StreamNum are written as zero and skipped on
receive.

The sans-IO cores get network element wrappers. `st2110audiortp`, giving
`St2110AudioSink` and `St2110AudioSrc` behind the `st2110` feature, puts -30 audio
on the wire over UDP, with the sink mapping each frame's PTS through the elected PTP
clock to the media-clock timestamp. The source rebuilds PTS from the RTP timestamps
and shifts them once so the first frame lands at its local arrival on the pipeline
clock (`RtpArrivalTimeline`). Every ST 2110 receiver does the same and reports a
live source with zero latency. `AudioFormat::PcmS16Le` rides as L16
and `PcmF32Le` as L24, the float scaled to the 24-bit wire, and
`AudioFormat::PcmS24Le`, integer 24-bit, rides the L24 wire directly.

`st2110ancrtp` does the same for -40 captions. `St2110AncSink` taps a compressed
H.264 or H.265 stream, a teed branch leaf like `CcExtract`, mines each access unit's
caption triples, wraps them in a Caption Distribution Packet (CDP, CEA-708 and SMPTE
ST 334-2) carried in a DID 0x61 ANC packet, and sends the RFC 8331 RTP timestamped
at the frame's PTP time. `St2110AncSrc` depacketizes -40 back into triples and,
through the shared `CaptionDecoder`, the decode core factored out of `CcExtract` that
drives the same CEA-608 and 708 state machines from triples mined from SEI or carried
in a CDP, emits timed `Caps::Text{Utf8}` cues. With `open-ended=true`, as on `ccextract`,
a cue goes out with the packet its caption appears in, and a `Gap` follows each packet
(`push_decoded`). So captions travel end to end over
2110 and stay frame-aligned on a common grandmaster.

### Uncompressed video

`g2g_core::st2110video` (ST 2110-20, RFC 4175) carries uncompressed active video.
The packetizer slices a packed frame into Sample Row Data line runs, an Extended
Sequence Number then per-run headers giving scan line, pixel offset and octet
length, sized to the MTU. It writes each packet into a caller's buffer, so the
heap-free `g2g-mcu` `RawVideoRtpSend` sends video from a microcontroller with
the same code. The depacketizer writes each run back into the frame, completing
it on the RTP marker bit. Each frame is written over the previous one, so a
line whose packet was lost shows the most recent row received for it, and
frames are dropped until one arrives complete. `st2110videortp`, giving
`St2110VideoSink` and `St2110VideoSrc`, puts it on UDP with the 90 kHz
media-clock timestamp shared by every packet of a frame. `st2110videosrc` is a
`g2g-launch` element. Every ST 2110 receive source waits for packets until it
is stopped, and a nonzero `idle-timeout` ends the stream after that long
without a packet.

Each sampling is a `Layout` reading or writing one pgroup at a time, so the
packetizer and depacketizer stay layout-agnostic across four mappings: RGBA 8-bit,
packed and byte-identical, YCbCr-4:2:2 8-bit, packed `Yuyv` with luma and chroma
bytes swapped to the wire, and YCbCr-4:2:2 10-bit, the broadcast norm, from the
planar `I422p10` buffer where the four 10-bit samples Cb0 Y0 Cr0 Y1 are MSB-first
bit-packed into a 5-octet pgroup, crossing both a planar-to-packed and a
byte-to-bit boundary. RFC 4175 has no grayscale sampling, so a `Gray8`
frame goes out as YCbCr-4:2:2 8-bit with both chroma samples at 128, and a
`Gray8` receiver keeps the luma.

A frame can carry a classification label. `g2g_core::rtp::ClassificationExtension`
is a one-byte RFC 8285 header extension holding a confidence byte (0 to 255 for
0.0 to 1.0) and a UTF-8 class name, so a name is at most 15 bytes.
`FramePackets::with_marker_extensions` puts extensions on the frame's last
packet and shrinks every packet's payload budget by their length, so the
packets keep equal sizes. `RawVideoRtpSend::with_trailer_extension(id)` sends
the bytes a source writes after the picture as that extension, since MCU frames
carry no meta. `st2110videosrc classification-extension-id=<id>` (0, the
default, ignores extensions) attaches each label as an `AnalyticsMeta`
`Classification` to its frame, and `analyticsoverlay` and `vellooverlay` draw a
classification with no `Classifies` relation as a caption at the frame's top
left.

For object detections, `st2110videosrc detection-extension-id=<id>` reads a
g2g RFC 8285 extension on the same last packet. Each record carries a
length-prefixed UTF-8 class name, four big-endian normalized 16-bit edges (left,
top, right, bottom) and an 8-bit confidence. The extension's length bounds the
list, which can use the two-byte RFC 8285 form. Both transports use
`g2g_core::rtp::RtpAnalyticsExtensions` to attach classification and detection
nodes to the same frame. The normalized boxes render at the downstream display
size. `RawVideoRtpSend::with_prefixed_trailer_extension` reads a length byte and
optional extension data before the classification trailer.

On Unix, `st2110videosrc serial-device=/dev/ttyACM0` receives the same RFC 4175
RTP packets from a raw serial device instead of binding UDP. `g2g_core::rtpserial`
uses an RFC 4571 length prefix inside SLIP framing so the reader can recover
after a partial packet. The source shares the frame reassembly and metadata
handling of the UDP input. When the device hangs up, as an unplugged USB board
does, the source reopens the same path until it returns or `idle-timeout`
passes, then restarts its timeline, so a board that rebooted keeps the
timestamps increasing.

### SDP

The source's geometry comes from properties, or from the stream's SDP. `st2110sdp`
(RFC 4566 plus SMPTE ST 2110-10, -20, -30 and -40) is the sans-IO generator and
parser for the out-of-band description a receiver configures from, carrying the
essence (video sampling, size and rate, audio depth, rate, channels and ptime, or
ancillary), the payload type, the multicast group and port, and the `a=ts-refclk`
PTP grandmaster all the streams share. Every sink has an `sdp()` that publishes its
stream and every source an `apply_sdp()` that auto-configures from a parsed one, so
a stream self-describes end to end across video, audio and ancillary.

SDP covers all essences, including -22 (`jxsv`), and `St2110Session` bundles video,
audio and ancillary into one multi-section session document, each media tagged with
`a=mid` and a shared `a=ts-refclk`, so a whole program self-describes.

### JPEG XS

`st2110jxs` (ST 2110-22, RFC 9134) carries the compressed mezzanine essence, JPEG
XS. The packetizer slices an opaque codestream into codestream-mode packets, the
4-octet RFC 9134 payload header carrying transmode, packetmode, last-packet, frame
counter and packet counter, with the marker bit ending the frame and every packet on
the same 90 kHz media clock. `st2110jxsrtp`, giving `St2110JxsSink` and
`St2110JxsSrc`, puts it on UDP, taking and emitting `Caps::CompressedVideo{JpegXs}`
frames.

The JPEG XS codec itself is `SvtJpegXsEnc` and `SvtJpegXsDec` (`jpegxs` feature),
hand-rolled FFI to Intel SVT-JPEG-XS (ISO/IEC 21122, with no libavcodec), covering
planar 4:2:0 and 4:2:2 8-bit and 4:2:2 10-bit, with the encoder targeting a
bits-per-pixel budget and the decoder discovering geometry from the first
codestream. So a plant can move visually lossless video at a fraction of -20's
bandwidth with sub-frame latency, end to end from raw through encode and -22 to
decode.

Interleaved raw video codes as two field codestreams in one buffer, top field
first, as GStreamer's `svtjpegxsenc` writes it. Each field is handed to SVT with a
doubled stride, so it reads or writes every other row of the frame. The compressed
caps mark such buffers `BitstreamAlignment::FieldPair`, printed as gst's
`interlace-mode=fields`, and the decoder finds the second codestream with
`svt_jpeg_xs_decoder_get_single_frame_size`. `St2110JxsSink` refuses `FieldPair`,
as gst's `rtpjxsvpay` refuses interlaced input.

### Redundancy and pacing

`st2110dup` implements ST 2110-7 seamless protection: a receive-side sequence-number
merge of two identical redundant streams, first arrival winning so a loss on one path
is filled by the other, with `a=group:DUP` in the session SDP. `SeamlessDedup` is the
sans-IO core, and `RedundantRtpReceiver`, behind the `st2110` feature, is the
socket-bound sibling that binds several receive paths, polls them round-robin so two
in-order streams merge back into sequence order, and yields deduplicated packets.
`St2110VideoSrc` adopts it behind a `redundant` property, a second blue path, and
being essence-agnostic it can serve the other essences the same way.

`st2110pacing` implements ST 2110-21 sender pacing: a schedule spreading a frame's
packets across the frame period, linear or gapped, which both `St2110VideoSink` and
the -22 `St2110JxsSink` realize through a shared `PacedSender` thread, so the
network sees a smooth flow instead of a burst. The thread sleeps and spins to each
deadline, then writes every packet already due at once. On Linux each run of
equal-size packets goes out as one UDP GSO write (`UDP_SEGMENT`), falling back to
one `send` per packet when the kernel or route refuses it. The -20 packetizer RTP
pads every packet but a frame's last to `max-packet` so a frame forms long runs.
On loopback a GSO write costs about 0.65 us per packet against 5.5 us for `send`,
which lets 10-bit 4:2:2 1080p60 (3608 packets) meet the gapped schedule. `VrxValidator` is the full
per-format -21 compliance check, the leaky-bucket virtual-receive-buffer model where
a receiver drains one packet every `TRS` after a `TR_OFFSET` head start, which over a
run of actual emission offsets reports the peak buffer occupancy, whether a packet
arrived late and starved the receiver, and whether it stays within the profile's
`Cmax`.

What is built spans -10, -20, -21, -22, -30, -40 and -7 plus SDP, written from the
RFCs and loopback-tested, not yet interop-validated against reference gear.
Multicast interop remains.

## RIST

`ristsink` and `ristsrc` (`rist` feature) speak the VSF TR-06-1 Simple Profile,
interoperable with GStreamer's elements of the same names. The sink
takes an MPEG-TS byte stream and payloads it as RTP MP2T itself (payload type 33,
90 kHz, seven TS packets per RTP packet as `rtpmp2tpay` does), and the source
outputs the byte stream, so the gst `rtpmp2tpay ! ristsink` and `ristsrc !
rtpmp2tdepay` pairs each collapse to one element. Tunnelling and encryption are
not built.

The wire pieces are sans-IO and always compiled. `rtcp.rs` builds and parses APP
packets and the CNAME-only SDES every RIST compound carries. `rist.rs` holds the
RIST-specific parts: the SSRC rule (low bit 0 on originals, 1 on
retransmissions, which are otherwise the original packet), the range NACK (APP
subtype 0, name `RIST`, at most 16 ranges per packet), the choice between it and
the RFC 4585 generic NACK (whichever is shorter, generic on a tie, the rule
GStreamer's `ristsrc` uses), the RTT echo response, the sender's retransmission
history and the receiver's NACK schedule.

The sink sends RTP to `port` and SR + SDES to `port + 1` from one socket, at
most `min-rtcp-interval` apart, and answers both NACK forms and RTT echo
requests on it. Its history keeps `sender-buffer` ms of packets, capped at half
the 16-bit sequence space so a sequence number names one packet. A frame whose
time is not past the last one, as every frame of a source without times, gets the
time since the first frame was sent (`SendTimestamps`, shared with `srtsink`):
gst's `ristsrc` requests no lost packet of a stream with one RTP timestamp. Between
frames a task answers the receivers and sends the reports that are due
(`AnsweredSockets`, which `srtsink` uses too), so a packet lost right before a pause
is still resent. At EOS that goes on for `sender-buffer` ms before the sink sends BYE.

The source binds `port` and `port + 1` and replies with RR + SDES to the source
address of the sender's last RTCP packet, the TR-06-1 NAT rule. The RTP jitter
buffer runs in a constant-delay mode: every packet is held `receiver-buffer` ms
after arrival, and a packet that fills a gap late takes the release slot of the
packet after it. A hole is first requested once it is `reorder-section` ms old,
then again every `(receiver-buffer - reorder-section) / max-rtx-retries` ms up
to `max-rtx-retries` requests. The source reports `receiver-buffer` as live
latency and ends once the sender's BYE has drained through the buffer. RTT
echo requests are answered on both ends and never originated. An original packet
with a new SSRC is a restarted sender: as in librist, the source drops what the
old stream left buffered and starts over on the new one, and drops later packets
of the old SSRC.

Bonding follows GStreamer's `ristsink` / `ristsrc`. `bonding-addresses` lists
the links, and `address`, `port` and `multicast-iface` set the first one. Each
link has its own socket, RTCP and sender report counters. The sender either
sends every packet on every link (`broadcast`) or one link after the other
(`round-robin`). Its single retransmission history records which link carried
each packet, so a NACK is answered only on the link it came in on, with packets
that link carried. The receiver merges all links into one jitter buffer, which
drops duplicate sequence numbers, keeps reception statistics per link, and sends
RR and NACK on every link whose RTCP destination it knows. A multicast link
binds the port on every interface with `SO_REUSEADDR`, joins the group, and
sends RTCP to the group at port + 1.

The TR-06-2 header extension (profile `RI`, one word: N/E flags, original TS
packet count, 204-byte flag, the null-deletion bitmap of the first seven TS
packets, and the high 16 bits of a 32-bit sequence number) is written by
`ristsink` when `sequence-number-extension` or `drop-null-ts-packets` is set.
`ristsrc` always strips it, restores null packets as `47 1F FF 10` plus zeros,
and drops a packet more than 32767 behind the highest extended sequence number,
as `ristrtpdeext` does.

Validated through a relay that drops a burst and scattered media packets:
g2g to g2g, GStreamer `ristsink` into `ristsrc`, and `ristsink` into GStreamer
`ristsrc`, each byte-exact (the GStreamer interop tests are ignored without
`gst-launch-1.0`). Bonding, multicast and the extension are validated g2g to
g2g, both directions against GStreamer (`ristrtpext` / `ristrtpdeext` across the
sequence wrap), and against librist's `ristsender` / `ristreceiver` (those legs
skip without the peer). `ristreceiver` outputs both copies of every packet from
two simple-profile inputs, so it is tested on one link. GStreamer's `rtpmp2tpay` never sends the last seven TS
packets it holds at EOS, so its stream ends one RTP payload short of what
`mpegtsmux` produced.

## ROUTE

ROUTE (ATSC 3.0 A/331) delivers files over UDP as LCT objects, one object per
file, named by a TSI (transport session) and a TOI (object). GStreamer has no
ROUTE elements, so the reference peer is GPAC's `routeout` and `routein`. g2g
carries a DASH session over it: `dashsink route-address` sends the files it
writes, and `routesrc` streams one representation of a received session for
`fmp4demux`, or plays its video and audio from two pads. Both are behind the
`route` feature. FEC repair packets are not built.

`route.rs` holds the wire format and the receiver, `routesender.rs` the sender.
`routesettings.rs` holds `dashsink`'s `route-*` and `atsc-*` properties. Every
packet is ALC with a 32-bit TSI and TOI, PSI `b10`, an `EXT_TOL` (24 bits, or 48
past 16 MiB) and a 32-bit start offset, at most 1472 bytes. TSI 0 carries the
signalling package, a `multipart/related` body with the MPD and the S-TSID. Its
TOI has bit 17 set for the S-TSID, bit 18 for an MPD and bit 31 when the package
is gzipped, and the version in the low byte. The S-TSID has one `LS` per
representation, with an EFDT naming the init segment at TOI `0xFFFFFFFF` and
`afdt:fileTemplate` mapping the other TOIs to segment names, and a `MediaInfo`
with the representation ID and content type.

The sender numbers the representations from TSI 1, in the order their init
segments arrive. The tracks of an H.265 tile set are one flow each, and every
one of those flows repeats the init segment they share. It sends the signalling
and init segment when a representation starts, then the signalling (unless a
copy went out in the last 100 ms), the init segment and the segment for every
segment, so a receiver that tunes in mid-session has both before the next
segment, and the signalling again after every MPD write. The version moves on
whenever the S-TSID or MPD changes. `profile=on-demand` fails configure, as its
files are written at EOS.

A thread owns the socket and paces the packets, so no input of `dashsink` waits
for another's. Each representation is a flow with its own queue. The packets of
a segment are spread over 90 percent of its duration, and the next segment
starts at its media time after the previous one, or at once when it arrives
later than that, so a late segment is caught up over the following ones (GPAC's
`routeout` spreads over the whole duration and sends late packets in a burst).
The signalling and init segments are not paced. An MPD is held until every
segment it lists has been sent. A source faster than real time is held to it:
`process` waits once a flow has more than two unsent segments. The last EOS
returns when the final MPD has gone out.

`dashsink route-low-latency` queues each fragment of a segment as it is muxed
(`mp4mux chunk-duration` sets their length) instead of the closed segment. Those
packets have no `EXT_TOL`, and the ones queued when the segment closes, or one
empty packet when nothing is left, state its length, as GPAC's `llmode` does.
Each fragment is paced over its own duration. It works with `dashsink
low-latency`, which serves the same fragments over HTTP, and not with
`scte-35=inband`, whose boxes go ahead of a finished segment. `routesrc low-latency` streams the
whole `moof` and `mdat` pairs of a segment as its leading bytes arrive. A segment
with a lost packet stops at the gap and is given up when a later one has a whole
chunk.

`routesrc protocol=dvb-mabr` receives a DVB-MABR session (ETSI TS 103 769) over
FLUTE (RFC 6726) instead. `flute.rs` parses the packets and the File Delivery
Tables: TOI 0 of each transport session is an FDT naming the other TOIs, and a
packet's source block and symbol numbers give its offset. `dvbmabr.rs` reads
what `address` and `port` carry: the multicast gateway configuration, the MPD
and the init segments. The configuration gives the group, port and TSI of each
representation, and the MPD its content type and init segment, so the source
joins the groups of the pads it plays once both have arrived. A configuration
can list several services, each with an MPD and sessions of its own:
`mabr-service-id` picks one by its `serviceIdentifier`, the default being the
first (`m2919_mabr_service_selection`). Media files are
numbered in the order their FDTs list them, as TOIs wrap at 16 bits. A growing
segment arrives as files named after it and their offset, which are joined
again. `objectassembly.rs` rebuilds the objects of both protocols. GPAC's
`routeout` capture in `mabr_gpac_av.pcap` plays from both pads
(`m2877_dvb_mabr_source`).

`dashsink route-protocol=dvb-mabr` sends one, from the same paced queues.
`flutewrite.rs` writes the packets, in one source block, which caps a file at
65535 symbols of 1424 bytes. `mabrsender.rs` sends everything to
`route-address`: the signalling files with TSI 1, and each representation with a
TSI of its own and an FDT ahead of each file. The configuration states bitrates,
so a representation joins it with its first segment, once every input has
started. It has a `ServiceComponentIdentifier` for each Period the
representation has media in, with the ids of the MPD, and is sent again when
`splice-periods` starts a Period. Its carousel lists the MPD once there is one,
which changes the configuration, because `routein` looks for the MPD only while
it reads a new one. `mabr-service-id` sets the `serviceIdentifier`, and
`mabr-repair-urls` the HTTP directories that have the same files, as
`UnicastRepairParameters`. A signalling file gets a new TOI when its bytes change. With
`route-low-latency` each fragment is a file named `segment#offset`, the last one
`segment?isLast#offset`, as TS 103 769 clause F.2.2 names them.

`routesrc unicast-repair-hosts` fetches the bytes a DVB-MABR session lost over HTTP
(`unicastrepair.rs`, TS 103 769 clause 9). Anyone who can send to the group can
write a configuration, so only servers in that list, as `host` or `host:port`,
are asked, redirects included, and nothing is fetched while it is empty. A file
is repaired when it or a later file of its session has had a packet and none has
come for the configuration's reception timeout and back-off periods. Its missing
ranges are requested from one `BaseURL`, picked by weight, then from the others
if that fails. One file is fetched at a time, and the session never fetches more
bytes than the multicast has brought. Later segments of the representation are
held until the file is whole, or given up five seconds after its last packet. A
chunk of a growing segment is a range of that segment's file. Test captures from
`routeout` lose a packet of each kind (`m2920_mabr_unicast_repair`), and `routein
repair=full` repairs a `dashsink` session.

Both protocols carry `splice-periods` and `scte-35`, whose Periods and events are
in the MPD and segments they send. MPEG-TS inputs are refused.

ATSC 3.0 service discovery is in `atsclls.rs`. `dashsink atsc-service-id` sends
a service list table, gzipped XML after a four-byte header, to 224.0.23.60:4937
every second, naming the ROUTE session of the service, and a system time table
with the offset of TAI from UTC. `atsc-global-service-id`, `atsc-service-category`,
`atsc-major-channel` and `atsc-minor-channel` go into the service list, and
`atsc-time-zone` into the system time. `routesrc` with an empty
`address` waits for a table listing the service in its own `atsc-service-id`, or
any ROUTE service, and joins the session named there. `route-ttl-mc=0` keeps the
session and its announcement on the host.

The receiver keeps sixteen partial objects at most, with their declared or
received lengths summed under the 256 MiB segment cap, dropping the oldest. An
object is complete when its received byte ranges cover its transfer length, and
a packet past that length is dropped. Media TSIs are dropped until an S-TSID
names them, and an S-TSID `RS` for another port, or for another group when the
source joined a multicast group, is skipped. `routesrc` streams the
`representation` it is given, or the first video one, pushing the init segment
when its bytes change and segments in rising TOI order. The socket is bound at
configure.

With more than one linked pad, or one that takes audio (`routesrc name=r
r.video_0 ! h264parse ... r.audio_0 ! aacparse ...`), the parser builds
`RouteSrcN` under the same name. It receives until the S-TSID lists a
representation of each content type in `streams` and their init segments have
arrived, so the pads are negotiated with the real codecs. `fmp4merge.rs` joins
those init segments into one `moov`, renumbering the tracks because DASH init
segments all use track 1, and the segments' `tfhd` boxes to match, and one
`Mp4DemuxN` demuxes the result, which puts both streams on one timeline. Each
pad plays the first representation of its type, or the one named by
`video-representation` or `audio-representation`. When an init segment changes,
the joined `moov` is built again, and the pad whose track changed gets its new
caps. The segments of every flow can then start from a lower TOI once, as a
restarted sender's do (`m2917_route_representations`).

Both forms keep reading the socket while downstream is busy. Files or frames
wait in a queue per pad, up to 256 MiB, so a branch that plays in real time
holds up neither the socket nor the other branch.

GPAC's `routeout` capture in `tests/fixtures/route_gpac.pcap` (gzipped
signalling, `tools/route-fixture.sh`) replays into `routesrc`, and its four
segments demux to all 100 frames (`m2807_routesrc`). A second capture with video
and audio plays from both pads on one timeline (`m2874_route_av`). A `dashsink`
session replayed into `routein odir=` is written out byte for byte, and ffprobe
counts every frame through the MPD it receives. `routesrc` receives the files
`dashsink` writes, by representation (`m2808_dashsink_route`).
