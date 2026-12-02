# glass2glass (`g2g`)

[![CI](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml/badge.svg)](https://github.com/Glass2GlassHQ/glass2glass/actions/workflows/ci.yml)

glass2glass is a Rust framework for low-latency multimedia pipelines. Its
typed, async core runs from heap-free microcontrollers to GPU servers and
browsers. Compose pipelines in Rust or run them from the command line.

## Quick start

Get `g2g-launch` and `g2g-inspect` from the
[release binaries](https://github.com/Glass2GlassHQ/glass2glass/releases/latest) or follow the
[Cargo and Rust quick start](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/getting-started.md#quick-start).
Run a test pattern through a headless pipeline.

```sh
g2g-launch 'videotestsrc num-buffers=30 ! videoconvert ! fakesink'
```

## Documentation

**[Read the chaptered g2g guide](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/guide.md)** for the design, codecs, streaming, GPU pipelines, and ML.

- [Pipeline examples](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/pipelines.md) and [element reference](https://glass2glasshq.github.io/glass2glass/elements.html)
- [Build features and system dependencies](https://github.com/Glass2GlassHQ/glass2glass/blob/master/docs/build.md)
- [Architecture](https://github.com/Glass2GlassHQ/glass2glass/blob/master/design/README.md) and [developer tooling](https://github.com/Glass2GlassHQ/glass2glass/blob/master/DEVTOOLS.md)
- [Authoring elements](https://github.com/Glass2GlassHQ/glass2glass/blob/master/AUTHORING.md) and [porting from GStreamer](https://github.com/Glass2GlassHQ/glass2glass/blob/master/PORTING.md)

## License

[MPL-2.0](https://github.com/Glass2GlassHQ/glass2glass/blob/master/LICENSE).
