# Dokumentasi Ekspor Peta Pembelajaran (`#roadmap`)

Fitur **Ekspor Peta** memungkinkan pengajar, mahasiswa, dan peneliti mengunduh diagram kurikulum **Artificial Intelligence Learning Hub** langsung dari peramban tanpa bergantung pada *viewport* layar saat ini.

## 1. Format yang Didukung
- **Vector SVG (`Unduh SVG`):**
  - Dokumen SVG mandiri (`xmlns="http://www.w3.org/2000/svg"`) dengan `<style>` internal dan palet warna hex eksplisit.
  - Menggunakan *font fallback* yang aman untuk lingkungan akademik (`'Google Sans Flex', 'Segoe UI', system-ui, -apple-system, Arial, sans-serif` dan `'Google Sans Code', 'Cascadia Code', Consolas, 'Courier New', monospace`).
  - Seluruh teks, ikon arah (`★`, `↑`, `↓`), panah (`<marker>`), dan konektor kurva Bézier tetap tajam pada pembesaran berapa pun (cocok untuk LaTeX, Inkscape, Illustrator, dan slide presentasi).
- **High-Resolution PNG (`Unduh PNG`):**
  - Dirender melalui HTML5 `<canvas>` pada skala **2x** (misalnya `2800×1976 px` untuk peta lengkap 40 chapter) sehingga tajam pada proyektor kelas maupun dokumen cetak.

## 2. Cakupan Ekspor
1. **Sesuai Tampilan Aktif (`auto`):** Mengikuti konteks aktif (Focus Mode *Alur Belajar*, Focus Mode *Graf Detail*, Filter Level, Filter Track, atau Peta Lengkap).
2. **Peta Lengkap 40 Chapter (`full`):** Seluruh 40 chapter di 4 level beserta 66 relasi prasyarat DAG.
3. **Per Level (`level-1` .. `level-4`):** Menampilkan zona level terpilih (10 chapter) beserta relasi internalnya secara ringkas.
4. **Per Jalur Spesialisasi (`track-*`):** Menyoroti seluruh chapter pada Track A–E beserta jalur prasyarat lintas levelnya.
5. **Alur Pembelajaran Terpilih (`learning-path`):** Diagram 4 tahap (*Tahap 1–4*) menuju chapter terpilih pada Focus Mode.
6. **Graf Detail Ketergantungan (`detailed-graph`):** Subgraf DAG Fokus dengan perutean kurva bebas tumpang tindih (*obstacle-aware*).

## 3. Penamaan Berkas Otomatis & Tema Latar
- Format nama berkas otomatis: `ai-roadmap-<cakupan>-<tema>.<svg|png>`
  - Contoh: `ai-roadmap-full-40ch-light.svg`, `ai-roadmap-level-2-dark.png`, `ai-roadmap-track-a-computer-vision-light.svg`, `ai-roadmap-ch35-learning-path-light.png`, `ai-roadmap-ch35-detailed-graph-dark.svg`.
- **Tema Latar:** Dapat diatur ke `Ikuti Tema`, `Terang (Light)`, atau `Gelap (Dark)`.
- **Bebas Viewport Clipping:** Zoom dan pan pada kanvas interaktif tidak memengaruhi hasil ekspor; seluruh diagram selalu dirender utuh.
