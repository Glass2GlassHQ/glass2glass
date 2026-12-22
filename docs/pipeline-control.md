# Pipeline control and scripting

Run these examples from a checkout of the repository.

## Changing a running pipeline

You can add, remove and replace elements while a pipeline plays. Start the run
with `run_mutable` and you get a `GraphMutator` back along with the run future.
Keep polling the run, and make your edits from another task or from the other
side of a `join!`:

```rust
use std::time::Duration;

use g2g_core::property::PropValue;
use g2g_core::runtime::{parse_element, parse_launch, LatencyProfile, RunBuilder};
use g2g_plugins::clock::WallClock;
use g2g_plugins::registry::{default_registry, mutator_with_defaults};

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let registry = default_registry();
    let graph = parse_launch(
        &registry,
        "videotestsrc name=src num-buffers=300 ! clocksync ! autovideosink",
    )
    .expect("parse");
    let clock = WallClock::new();
    let (mutator, run) = RunBuilder::new(graph, &clock, LatencyProfile::Live).run_mutable();
    let mutator = mutator_with_defaults(mutator);

    let edits = async {
        tokio::time::sleep(Duration::from_secs(2)).await;
        let flip = parse_element(&registry, "videoflip method=rotate-180").expect("parse");
        let flip_name = mutator.insert_after("src", flip).await.expect("insert");

        tokio::time::sleep(Duration::from_secs(2)).await;
        let mirror = PropValue::Str("horizontal-flip".into());
        mutator.set_property(&flip_name, "method", mirror).await.expect("set");

        tokio::time::sleep(Duration::from_secs(2)).await;
        mutator.remove(&flip_name).await.expect("remove");
    };
    let (result, ()) = tokio::join!(run, edits);
    result.expect("run");
}
```

After two seconds the picture turns upside down. Two seconds later it switches
to a mirror image, and after two more it goes back to normal. The stream never
stops and no frame is dropped. `clocksync` plays the test pattern at its frame
rate. Without it all 300 frames would be done before the first edit.

You refer to elements by name. Give them one with `name=` in the launch line.
Anything unnamed gets the element type plus a number, like `VideoFlip0`. Every
insert returns the name of the element it added, and that's what you pass to
`remove` or `set_property` later.

An edit happens between two frames, the next time the element just upstream of
it sends something. If that element is stuck, say a network source that lost
its feed, the edit waits for it. `mutator_with_defaults` caps that wait at 5 s
and then fails with `TimedOut`. It also adds a `videoconvert` or
`audioconvert` after an inserted element whose output format the rest of the
pipeline can't take. A bare `GraphMutator` waits as long as it takes and
refuses the format change instead.

Every edit is checked against the format flowing on that link before anything
moves. If the check fails you get a `MutationError`, and the pipeline keeps
running exactly as before. A remove lets the element finish the frames it is
already holding before its neighbours are joined up. If the element was
changing the format and the next one can't take the original, the remove is
refused and the element stays in.

| Method | What it does |
| :--- | :--- |
| `insert_after(node, element)` | Adds `element` on the link leaving `node` and returns its name. |
| `insert_before(node, element)` | Adds `element` on the link coming into `node`. A tee or demux branch is reached this way, by naming the element at the far end of the branch. |
| `insert_chain_after` / `insert_chain_before` | The same for several elements, all or none. `parse_chain(&registry, "identity ! valve")` builds the list. |
| `validate_insert_after` / `validate_insert_before` | Runs an insert's checks without changing anything. |
| `remove(node)` | Takes a transform out and hands it back to you. |
| `replace_source(node, source)` / `replace_sink(node, sink)` | Swaps out the element at either end and hands the old one back. The old sink gets its queued frames and an end of stream first, so a file sink finishes its file. |
| `add_branch(tee, chain)` / `remove_branch(sink)` | Adds a branch under a tee, ending in its own sink, or drops one. |
| `add_input(muxer, source)` | Connects a new source to a free input of a muxer. |
| `set_property(node, name, value)` / `get_property(node, name)` | Reads or writes a property on a running element. A source takes only the ones it can change while it runs, such as `dashsrc visible-region`, and is `NotMutable` when it has none. |

The errors you'll see most are `UnknownNode` (no element has that name),
`NotMutable` (that spot can't be edited) and `DownstreamRefused` (the elements
below won't accept the new format). `GraphEnded` means the run is already over.
A tee, demux or muxer has several links on one side, so naming it there
doesn't say which link you mean, and you get `NotMutable`. Name the element at
the other end of the link instead.

To replace a transform with a different one, `remove` it and `insert_after`
its upstream neighbour. If you know when you build the graph that one element
will be swapped often, wrap it in an `ElementSlot` and call `swap` through its
`SwapHandle`. That switch is immediate and doesn't wait for a frame, but
nothing checks the format for you: call `configure_pipeline` on the new element
with the link's current caps before you swap it in.

The thread-per-arm runner works the same way through `run_threaded_mutable`.
The Python, C, C++, C#, Kotlin and Swift bindings have the same operations minus the validate calls,
and take launch-line text for the elements ([g2g-pyapi](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-pyapi/README.md),
[g2g-capi](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-capi/README.md),
[g2g-dotnet](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-dotnet/README.md),
[g2g-uniffi](https://github.com/Glass2GlassHQ/glass2glass/blob/master/g2g-uniffi/README.md)). The `g2g-mcp` server can edit a running
pipeline too.
[examples/g2g-mutate-demo](https://github.com/Glass2GlassHQ/glass2glass/tree/master/examples/g2g-mutate-demo) does this to a live RTSP
feed in a window. If you're coming from GStreamer pad probes, PORTING.md §5.2
maps each recipe to its call here.

## Scripting: config files and Rhai

A launch string is the one-liner. Three more surfaces build on the same
registry and negotiation, so any element, caps, or policy works in each:

- **Declarative graphs (JSON / YAML), `--graph`.** `nodes` and `edges`, a
  `{ id, caps }` capsfilter shorthand, and a top-level `pipeline:` escape
  hatch. Roles follow link degree (source, sink, muxer, auto-tee), and property
  values are typed by the target element as in a launch string.

  ```sh
  cargo install g2g-plugins --features declarative-yaml --bin g2g-launch
  g2g-launch --graph pipe.yaml
  ```
  ```yaml
  # pipe.yaml
  nodes:
    - { id: src,  element: videotestsrc, props: { num-buffers: 30 } }
    - { id: cf,   caps: "video/x-raw,format=NV12" }   # a capsfilter shorthand
    - { id: sink, element: autovideosink }
  edges:
    - { from: src, to: cf }
    - { from: cf,  to: sink }
  ```

- **Rhai builder scripts, `--script`.** A document is a fixed graph. A script
  computes one, with loops, parameters, and conditionals, through a builder
  API (`add` / `caps` / `set` / `link` / `link_leaky`) that emits the same
  graph model. Rhai is pure Rust, so this runs on the same wasm and embedded
  targets as the core (`--features script-rhai`).

  ```rhai
  // Fan N cameras into one funnel, sized at runtime.
  add("funnel", "mix");
  for i in 0..num_cams { let id = "cam" + i; add("rtspsrc", id); set(id, "location", cams[i]); link(id, "mix"); }
  add("autovideosink", "screen"); link("mix", "screen");
  ```

- **`scriptelement`: per-frame logic in Rhai.** A raw-video transform whose
  `process(frame)` runs on every frame, the pure-Rust cousin of `pyelement`.
  `frame` is a zero-copy handle to the live buffer.

  ```
  g2g-launch videotestsrc ! scriptelement script="fn process(f){ f.invert(); }" ! autovideosink
  ```
  ```rhai
  fn process(frame) {
      // frame.width / .height / .format / .pts / .sequence / .len
      frame[3] = 128;          // per-pixel edit in place (interpreted)
      frame.invert();          // whole-frame native ops: fill(v) / invert() / apply_lut(lut)
  }
  ```

  The script is the control plane and native code is the data plane, as in
  NumPy. A per-pixel Rhai loop over an HD frame takes seconds, so use the
  script for logic, metadata, and small regions. Whole-frame work goes through
  the native ops (`invert()` is about 1 ms per frame), and a per-value
  transform (brightness, gamma, threshold) is a 256-entry `apply_lut(lut)`.
  Heavy per-pixel math needs a compiled element.

- **`scriptrouter`: script-decided routing to N outputs.** A 1-to-N demux
  whose `route(frame)` returns the output port for each buffer: an index, a
  negative number to drop it, or an array like `[0, 1]` to multicast one buffer
  to several ports. With an `appsink channel=...` on each branch, every channel
  is pulled live from Python, C, or Rust like a GStreamer `appsink`. It is
  media-agnostic. `route` reads `frame.pts` / `.sequence` / `.keyframe` / `.len`
  and can peek bytes with `frame[i]`.

  ```
  # Split an audio stream to two consumers by parity; pull each from your app.
  g2g-launch 'whepsrc location=http://localhost:8889/audio/whep media=audio ! opusdec ! audioconvert !
    scriptrouter name=r script="fn route(f){ f.sequence % 2 }"
    r.0 ! appsink channel=even   r.1 ! appsink channel=odd'
  ```
  ```python
  even, odd = g2g.AppSink("even"), g2g.AppSink("odd")   # pull() each, feed anywhere
  ```

  End-to-end demo with two pull channels drained live, in a clone:
  `cargo run -p g2g-plugins --features script-rhai --example scriptrouter_appsink_egress`
