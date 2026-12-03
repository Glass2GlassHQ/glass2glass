# g2g documentation

Start with the [g2g guide](guide.md) for a short tour of the framework.

- [Getting started](getting-started.md) covers installation, Rust, and language bindings.
- [Pipeline examples](pipelines.md) covers capture, playback, recording, and transport.
- [Remote rendering with Bevy](guide.md#61-remote-rendering-with-bevy) shows how to stream an app's rendered frames.
- [Pipeline control and scripting](pipeline-control.md) covers live graph changes, JSON, YAML, and Rhai.
- [Build and features](build.md) lists Cargo features and system dependencies.
- [Deployment targets](platforms.md) covers native, embedded, and browser pipelines.
- [Testing and host validation](validation.md) covers smoke tests, Android, and hardware runs.

## GitHub Pages site

This directory is the source for the project's GitHub Pages site at
<https://glass2glasshq.github.io/glass2glass/>.

The [Pages workflow](../.github/workflows/pages.yml) publishes this directory
when documentation changes land on `master`. The repository's Pages source
is set to **GitHub Actions**.

The workflow uploads this directory as static files. `index.html` is the
landing page, `elements.html` is the generated Linux reference, and the
landing page links to the Markdown guides as rendered on GitHub.
[Element reference generation](../DEVTOOLS.md#element-reference-g2g-inspect-and-the-web-page)
