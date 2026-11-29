# Release Notes & Acceptance Checklist — Phase 27

**Project:** Artificial Intelligence Learning Hub  
**Phase:** 27 — Interactive Roadmap Export & Final Release Acceptance  
**Git Policy:** Strict No Commit — No Push — No Deploy (Menunggu Approval Gate Pengguna)

---

## 1. Ringkasan Cakupan Akademik
- **Kurikulum Utama:** `40 published chapters` di `4 curriculum levels` (`AI Foundations`, `Machine Learning`, `Deep Learning & Generative AI`, `Applied & Advanced AI Systems`).
- **Jalur Spesialisasi:** `5 published tracks` (`Track A Computer Vision`, `Track B NLP & LLM`, `Track C AIoT & Edge AI`, `Track D Telecommunications AI`, `Track E Robotics & Autonomous Systems`).
- **Graf Ketergantungan:** `66 relasi DAG` bebas siklus (*0 cycles*, *0 self-edges*).
- **Pengayaan Phase 25B & 25C:**
  - `26/27` topik roadmap eksternal berstatus **Lengkap** dengan teori, kode Python teruji, slide, dan notebook (termasuk ViT, DQN, SQL & Pandas, U-Net Segmentation, PID Control, RRT/PRM Motion Planning, Convex Optimization, serta **ONNX Export & ONNX Runtime CPU** berstatus `REAL_ONNX_VERIFIED`).
  - `1/27` topik opsional (`R Programming`) berstatus **Belum Ada (Opsional)** karena kurikulum menerapkan pendekatan *Python-first*.
  - Laporan rinci: [`docs/PHASE25C_ONNX_AND_FINAL_ACADEMIC_VERIFICATION.md`](PHASE25C_ONNX_AND_FINAL_ACADEMIC_VERIFICATION.md).

---

## 2. Ringkasan Fitur Baru Phase 27
- **Roadmap Export (`#roadmap`):**
  - Implementasi modul vektor mandiri [`src/roadmap/export.ts`](../src/roadmap/export.ts), kontrol UI di [`src/roadmap/RoadmapPage.tsx`](../src/roadmap/RoadmapPage.tsx), dan gaya responsif di [`src/theme/roadmap.css`](../src/theme/roadmap.css).
  - Mendukung ekspor **SVG vektor** dan **PNG resolusi tinggi (2x)** untuk 5 cakupan (Peta Lengkap 40 Chapter, Per Level, Per Track, *Structured Learning Path*, *Detailed Graph*) dalam tema Light/Dark tanpa *clipping* akibat zoom/pan.
  - Dokumentasi pengguna: [`docs/ROADMAP_EXPORT.md`](ROADMAP_EXPORT.md).

---

## 3. Release Acceptance Checklist

| Item Verifikasi | Perintah / Bukti | Status |
|---|---|---|
| Validasi konten & format (40 ch, 4 level, 5 track) | `npm run check:content` | **PASS** |
| TypeScript strict typecheck | `npm run typecheck` | **PASS** |
| ESLint static analysis | `npm run lint` | **PASS** |
| Automated unit & architecture tests | `npm test` (92/92) | **PASS** |
| Production build & bundle verification | `npm run build` | **PASS** |
| HTTP asset & manifest link check | `npm run test:http` (356 URLs) | **PASS** |
| Theme, WCAG AA, & KaTeX sweep | `npm run test:theme` (0 failures) | **PASS** |
| Browser QA Interactive Roadmap (Phase 26B) | `node scripts/qa-roadmap-browser.mjs` (11/11) | **PASS** |
| Browser QA Export SVG/PNG & visual check | `node scripts/qa-roadmap-export.mjs` (5/5) + inspeksi PNG | **PASS** |

---

## 4. Known Limitations
1. **R Programming (Opsional):** Tidak disediakan sebagai modul terpisah karena seluruh praktik komputasi distandardisasi menggunakan Python (`NumPy`, `Pandas`, `Scikit-learn`, `PyTorch`, `ONNX Runtime`).
2. **Font Ekspor SVG di Aplikasi Eksternal:** Ekspor SVG mengutamakan `'Google Sans Flex'` dan `'Google Sans Code'`; apabila dibuka di mesin tanpa font tersebut terpasang, peramban atau editor vektor akan otomatis menggunakan *fallback* `Segoe UI` / `system-ui` / `Consolas` / `monospace` dengan tata letak tetap terbaca.
3. **Skala PNG Browser:** Rasterisasi PNG menggunakan HTML5 `<canvas>` pada skala `2x` (`2800×1976 px` untuk peta penuh); ukuran ini sudah optimal untuk presentasi dan publikasi akademik serta aman di bawah batas memori kanvas peramban modern.
4. **ONNX Runtime Provider:** Verifikasi eksekusi ONNX pada `.venv` dilakukan menggunakan `CPUExecutionProvider` (tanpa akselerasi GPU/CUDA pada lingkungan uji lokal).

---

## 5. Rollback Instructions
Apabila rilis perlu dibatalkan sebelum atau sesudah publikasi:
1. **Sebelum Commit (Working Tree Lokal):**
   - Untuk mengembalikan hanya fitur ekspor Phase 27 tanpa menyentuh Phase 25B/25C/26B:
     ```powershell
     git checkout -- src/roadmap/RoadmapPage.tsx src/theme/roadmap.css scripts/tests.mjs README.md
     Remove-Item src/roadmap/export.ts, scripts/qa-roadmap-export.mjs, CHANGELOG.md, docs/ROADMAP_EXPORT.md, docs/RELEASE_NOTES_PHASE27.md -ErrorAction SilentlyContinue
     ```
2. **Sesudah Commit / Tag Rilis:**
   - Identifikasi commit stabil sebelumnya via `git log --oneline -n 10`.
   - Buat commit revert aman (tanpa `push --force`): `git revert <commit-hash>` lalu jalankan ulang `npm run build` dan `npm test` sebelum memicu workflow GitHub Pages (`workflow_dispatch`).
