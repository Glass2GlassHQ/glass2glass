# g2g documentation

Start with the [g2g guide](guide.md) for a short tour of the framework.

- [Getting started](getting-started.md) covers installation, Rust, and language bindings.
- [Pipeline examples](pipelines.md) covers capture, playback, recording, and transport.
- [Pipeline control and scripting](pipeline-control.md) covers live graph changes, JSON, YAML, and Rhai.
- [Build and features](build.md) lists Cargo features and system dependencies.
- [Deployment targets](platforms.md) covers native, embedded, and browser pipelines.
- [Testing and host validation](validation.md) covers smoke tests, Android, and hardware runs.

## GitHub Pages site

This directory is the source for the project's GitHub Pages site at
<https://glass2glasshq.github.io/glass2glass/>.

To publish: in the repo settings, set **Pages → Source = Deploy from a
branch**, pick `master`, and select **/docs** as the
folder. GitHub will serve `docs/index.html` at the site root within a
minute or two.

The site serves a static `index.html` and the generated `elements.html`
reference, with no Jekyll build step.
Modeled on the Aavaaz docs site (`~/src/Aavaaz/aavaaz/docs/site/`) but
re-themed for g2g (cyan accent on a near-black background, no audio
demo, content swapped to the multimedia/Rust framework story).
