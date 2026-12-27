# Sonic Atlas · fast-audio

The [live exhibition](https://anthealaffy.github.io/fast-audio/) pairs three original stereo soundscapes with celestial artwork. The field journal explains how each piece was composed. The developer library includes installation guides, runnable tutorials, an API index and dated benchmark comparisons in English, Simplified Chinese and Japanese.

The React, TypeScript and Vite site bundles its fonts, 4K artwork, audio and reference data. The gallery chooses from 720, 1600 and 3840 pixel images. The artwork viewer opens the full-size version. The waveform envelopes come from the same audio masters used for playback. The [artwork prompts](src/assets/atlas/prompts.json) record the visual direction.

## Development

Use Node.js 22 or later. From the website directory run:

```sh
npm ci
npm run dev
```

## Static deployment

```sh
npm run build
npm run preview
```

Publish the **contents** of `dist/` on any static host. Vite emits relative asset URLs. Routes and locale are in the fragment, so a direct link such as `#/ja/tutorials/spectrum` works at the domain root or any nested path with normal directory index serving. No rewrite or external font service is required.

The current GitHub Pages deployment serves the root of the `gh-pages` branch. Source development and CI use `main`. Website deployments are independent of the crate release cycle. Preserve the existing branch and any host-owned files when replacing the static output.

## Updating reference data

The Rust API page searches type names, fully qualified paths and method signatures. Module filters narrow the results. Related examples appear next to their declarations and in the code examples tab.

Generate the default-backend API index from the repository root:

```sh
cargo doc --locked --no-deps --lib
python3 website/scripts/index-api.py target/doc/fast_audio
```

Tutorials render the downloadable Rust files in `src/examples/` directly. Run these as examples of the framework when their code changes.

The benchmark explorer reads the latest eligible A4, A5, A6, B1 and B2 records from `src/data/benchmarkReceipts.json`. Each registered producer writes the shared v1 format under `benchmarks/receipts/v1/<id>/<run-id>.json`. `benchmark-sources.json` registers stable suite and hardware IDs. The updater selects the greatest `measured_at`, skips non-current and non-publishable runs, and includes only metrics and comparator rows whose `publish` flag is true.

Before a build, the `prebuild` lifecycle refreshes these receipts automatically. To refresh without building, run `npm run benchmarks:refresh`. A receipt may remain in the archive with status `superseded`, `void` or `unscored`. Such a run cannot replace the latest current value.

```sh
npm run benchmarks:refresh -- --exclude-before 2026-12-20
npm run benchmarks:refresh -- --exclude-file benchmarks/receipts/v1/b2-t4/legacy-b2-t4-2026-12-21.json
```

The date cutoff is inclusive. Exclusions match the canonical receipt path or its source path. If a suite changes its receipt path, update the glob in `benchmark-sources.json`. The updater stops on ambiguous timestamps, invalid fields or units, and missing retained source artifacts. Historical records converted from date-only data keep day precision and explicitly identify retired raw sources.
