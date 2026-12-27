# Project website

| Task | Target | Also check |
| --- | --- | --- |
| Change the exhibition, audio or artwork | `Atlas.tsx`, `Hero.tsx`, `SignalPlayer.tsx`, `src/data/signals.ts`, `src/home.css` | The field journal spectrum, responsive artwork, audio transport and reduced motion |
| Add a guide, route or locale | `src/data/pages.ts`, `src/data/i18n.ts`, `src/App.tsx` | Search, guide navigation, alternate locale and historical inbound links |
| Change the developer directory or API lookup | `Navbar.tsx`, `CodeShowcase.tsx`, `ApiResults.tsx`, `src/data/apiSearch.ts` | Three locales, module and method matches, related examples and the mobile drawer |
| Update reference or measured data | Matching component and data module below | Published Rust API, operator contract or versioned measurement record |

Component filenames refer to `src/components/`. This table owns the website tree.

| Path | Purpose |
| --- | --- |
| `README.md` | Development, deployment, API index generation and portability checks |
| `index.html`, `src/main.tsx`, `src/App.tsx`, `src/vite-env.d.ts` | Metadata, startup, route content, accessible navigation and Vite asset types |
| `src/data/i18n.ts`, `src/data/pages.ts`, `src/data/release.ts` | Translations, locale-aware fragment paths, search catalog and project distribution links |
| `src/index.css` | Local type, navigation shell and shared controls |
| `src/home.css`, `src/reading.css`, `src/api.css` | Exhibition, player, developer directory, reading layouts and responsive API reference |
| `Navbar.tsx`, `Footer.tsx` | Exhibition navigation, developer directory, mobile drawer, site search, locale control and project links |
| `Atlas.tsx`, `Hero.tsx` | Exhibition, signal archive, field journal and full-resolution artwork viewer |
| `SignalPlayer.tsx`, `src/data/signals.ts`, `src/data/signal-peaks.json` | Localized soundscapes and listening notes, stereo playback and seekable waveform envelopes |
| `src/assets/atlas/`, `src/assets/audio/` | Four celestial artworks, 720/1600/3840 pixel variants, generation prompts and three stereo compositions |
| `src/assets/type/`, `public/licenses/` | Subsetted Chinese and Japanese exhibition headings and font license |
| `AudioCanvas.tsx`, `src/assets/veil-nebula.webp` | The journal's interactive synthetic spectrum and credited Hubble backdrop |
| `GuideCards.tsx` | Illustrated entry points to the working Rust examples |
| `QuickStart.tsx` | Dependency and source build selectors for portable CPU, Intel and NVIDIA |
| `TutorialPage.tsx`, `src/data/tutorials.ts`, `src/examples/{first_tensor,spectral_roundtrip,train_gain}.rs` | Three localized lessons with downloadable, executable Rust examples |
| `CodeShowcase.tsx`, `ApiResults.tsx`, `src/data/apiSearch.ts` | Symbol and example tabs, module filters, ranked type and method matches, declarations and related examples |
| `CodeBlock.tsx`, `SyntaxHighlight.tsx`, `src/data/codeExamples.ts` | Localized examples mapped to qualified Rust paths, code highlighting, clipboard and download |
| `scripts/index-api.py`, `src/data/api-index.json` | Default-feature Rustdoc declarations, item kinds, method names and signatures |
| `BenchmarkArena.tsx`, `ReceiptBenchmarks.tsx`, `BenchmarkCharts.tsx`, `PointwiseHeatmap.tsx`, `src/data/benchmarks.ts`, `src/data/benchmarkCatalog.ts`, `src/data/benchmarkReceipts.json` | Three-tier benchmark explorer grouped by six audio AI capabilities and hardware, trilingual case decoder, speedup charts, 56-case pointwise layout heatmap, diagnostics/history/archive views and CSV export |
| `benchmark-sources.json`, `scripts/update-benchmarks.py` | Latest structured-receipt selectors, date/file exclusions, legacy extraction and benchmark publication receipt v1 consumer |
| `ArchitectureStack.tsx`, `CoverageMatrix.tsx`, `RoadmapSection.tsx`, `src/data/coverage.ts` | Execution layers, FP32 capabilities and release milestones |
| `package.json`, `package-lock.json`, `tsconfig.json`, `vite.config.ts`, `public/.nojekyll` | Dependencies, type checks and deployable static output |

Dependencies, build output, TypeScript build state and checkout-local hosting metadata are excluded.
