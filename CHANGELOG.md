# Changelog — Artificial Intelligence Learning Hub

Seluruh perubahan utama hingga persiapan rilis stabil **Phase 27**.

## [Unreleased / Release Candidate Phase 27]

### Ditambahkan
- **Ekspor Peta Pembelajaran (Phase 27):**
  - Dukungan ekspor **Vector SVG** dan **High-Resolution PNG (2x)** pada halaman `#roadmap` ([`src/roadmap/export.ts`](src/roadmap/export.ts)).
  - Lima cakupan ekspor: Peta Lengkap 40 Chapter, Per Level (1–4), Per Jalur Spesialisasi (Track A–E), *Selected Structured Learning Path* (4 Tahap), dan *Selected Detailed Graph* (DAG Fokus).
  - Pilihan latar **Ikuti Tema**, **Terang (Light)**, dan **Gelap (Dark)** dengan penamaan berkas otomatis serta bebas pemotongan (*clipping*) meskipun kanvas sedang di-zoom atau digeser.
  - Uji QA ekspor browser otomatis ([`scripts/qa-roadmap-export.mjs`](scripts/qa-roadmap-export.mjs)) dan uji unit Phase 27 ([`scripts/tests.mjs`](scripts/tests.mjs)).
- **Interactive Learning Roadmap & Parity Redesign (Phase 26 & 26B):**
  - Peta Pembelajaran interaktif pada `#roadmap` untuk `40 chapter`, `4 level`, `5 specialization tracks`, dan `66 relasi DAG`.
  - Mode Fokus (*Alur Terstruktur* 4 tahap & *Diagram Graf* obstacle-aware), *hover isolation*, pencarian, filter level/track/topik pengayaan, zoom/pan terpadu, tampilan daftar aksesibel, dan QA browser ([`scripts/qa-roadmap-browser.mjs`](scripts/qa-roadmap-browser.mjs)).
- **Pengayaan Akademik & Pemulihan ONNX Runtime (Phase 25B & 25C):**
  - Pengayaan materi, slide, kode Python terverifikasi, dan notebook untuk *Vision Transformers* (Ch 26/28), *DQN* (Ch 35), *SQL & Pandas* (Ch 07/08/36), *Neural Segmentation U-Net* (Ch 26), *PID Control* & *RRT/PRM Motion Planning* (Track E), serta *Convex Optimization* (Ch 06).
  - Pemulihan paket `onnx==1.23.2`, `onnxscript==0.7.2`, `onnxruntime==1.32.0` di `.venv` dengan verifikasi nyata `REAL_ONNX_VERIFIED` pada [`content/level-4-advanced-ai/chapter-37/code/onnx_export_and_runtime_demo.py`](content/level-4-advanced-ai/chapter-37/code/onnx_export_and_runtime_demo.py).

### Diperbaiki
- Pemotongan judul/subjudul kolom pada ekspor *Structured Learning Path* diselesaikan agar seluruh teks berada rapi di dalam batas kolom.
- Sinkronisasi `TOPIC_ENRICHMENTS` pada [`src/roadmap/data.ts`](src/roadmap/data.ts) dan dokumentasi [`content/level-4-advanced-ai/chapter-37/index.md`](content/level-4-advanced-ai/chapter-37/index.md) dengan hasil eksekusi ONNX Runtime nyata.
