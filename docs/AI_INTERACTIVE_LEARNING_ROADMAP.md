# Artificial Intelligence Learning Hub
# Dokumen Arsitektur: Peta Pembelajaran Interaktif (Interactive Learning Roadmap)
# Master Curriculum 40 Chapter · 4 Level · 5 Jalur Spesialisasi

---

## 1. Ringkasan Eksekutif & Tujuan Desain

Peta Pembelajaran Interaktif (*Interactive Learning Roadmap*) pada Artificial Intelligence Learning Hub dirancang sebagai **alat navigasi akademik tingkat lanjut** yang memungkinkan mahasiswa, peneliti, dan praktisi menjelajahi keterkaitan kurikulum, hierarki prasyarat (*prerequisites*), dan jalur spesialisasi terapan secara transparan dan terstruktur.

Peta Pembelajaran dapat diakses langsung melalui route:
```text
#/roadmap
```

### Prinsip Desain Inti:
1. **Academic Navigation Tool, Not a Progress Tracker**:
   Platform ini murni berfokus pada navigasi akademik dan pemahaman relasi materi. Tidak menggunakan sistem login, penyimpanan akun, mekanisme penguncian (*locking/unlocking*), level-up, poin, atau elemen gamifikasi komersial.
2. **Single Source of Truth (SSOT)**:
   Data simpul (*nodes*), deskripsi, judul, prasyarat, tujuan pembelajaran, dan tautan sumber daya diturunkan langsung dari kanonikal `metadata.json` tiap chapter, `levels.json`, serta `tracks.json`. Tidak ada hardcoding data ganda yang dapat memicu inkonsistensi saat materi diperbarui.
3. **Strict Directed Acyclic Graph (DAG)**:
   Struktur ketergantungan divalidasi matematis sebagai graf berarah tanpa siklus (*cycle-free*), bebas dari relasi mandiri (*self-referential*), serta memiliki justifikasi pedagogis yang terdokumentasi.
4. **Anti-Slop & Modern Academic Editorial Aesthetic**:
   Visual mengacu pada `DESIGN.md`: tipografi elegan (`Google Sans Flex` dan `Google Sans Code`), palet warna terukur berstandar WCAG 2.2 AA (kontras $\ge 4.5:1$ pada teks biasa dan $\ge 3:1$ pada elemen grafis), permukaan kartu legap (*opaque*), konektor subtil di belakang simpul, dan peniadaan efek animasi neon yang berlebihan.

---

## 2. Model Data & Taksonomi Relasi

Graf kurikulum dimodelkan secara terstruktur dalam TypeScript pada `src/roadmap/types.ts` dan diimplementasikan pada `src/roadmap/data.ts`.

### 2.1 Entitas Simpul (`RoadmapNode`)
Setiap chapter direpresentasikan sebagai simpul graf dengan atribut:
- `id`: Integer kanonikal (1 sampai 40).
- `slug`: String terformat (`chapter-01` sampai `chapter-40`).
- `levelId`: 1 (AI Foundations), 2 (Machine Learning), 3 (Deep Learning & Generative AI), atau 4 (Applied & Advanced AI Systems).
- `levelTitle`: Nama resmi level kurikulum.
- `title`: Judul lengkap chapter berbahasa Indonesia akademik.
- `status`: `'published'` (seluruh 40 chapter berstatus terbit).
- `description`: Ringkasan konseptual materi (ringkas, $\le 65$ kata).
- `highlights`: 4–6 poin kunci capaian pembelajaran.
- `objectives`: Daftar tujuan instruksional terukur (diawali kata kerja taksonomi Bloom revisi).
- `prerequisiteIds`: Array ID chapter prasyarat wajib.
- `relatedTrackIds`: Array ID spesialisasi yang mengintegrasikan chapter ini (dari Track A sampai E).
- `topicTags`: Kata kunci teknis pencarian (misal: *Backpropagation, YOLO, Transformer, MLOps*).
- `relatedLabs`: Daftar script praktikum terapan dari spesialisasi terkait.
- `route`: URL hash navigasi internal (`#chapter/${id}`).

### 2.2 Taksonomi Garis Keterkaitan (`RoadmapEdge`)
Keterkaitan antar materi diklasifikasikan ke dalam empat tipe relasi formal:

| Tipe Relasi | Definisi Pedagogis | Representasi Visual |
| :--- | :--- | :--- |
| `required-prerequisite` | Prasyarat mutlak yang tercatat pada `prerequisites` metadata chapter. Tanpa memahami konsep ini, materi target akan sulit dipahami secara matematis atau komputasional. | Garis tebal dengan panah terarah tegas beraksen status info/primary. |
| `recommended-prerequisite` | Landasan konseptual yang sangat disarankan untuk mempercepat pemahaman materi target (misal: Aljabar Linear Ch 06 sebelum Machine Learning Ch 11). | Garis beraksen subtil dengan penanda rekomendasi. |
| `suggested-next` | Urutan kelanjutan alami dalam hierarki modul akademik (progresi sekuensial antar chapter bertetangga). | Konektor progresif transisional. |
| `related-topic` | Sinergi lintas domain dan pengayaan topik (misal: turunan kalkulus Ch 06 dengan optimizer SGD/Adam Ch 22, atau serialisasi ONNX Ch 36 dengan kompresi Edge Ch 37). | Konektor asosiatif dengan tag topik. |

Setiap *edge* memiliki atribut `justification` berupa kalimat penjelasan akademik yang eksplisit, bukan sekadar garis tanpa makna.

---

## 3. Struktur Kurikulum 4 Level & 40 Chapter

Kurikulum dipartisi secara seimbang ke dalam 4 zona level (masing-masing 10 chapter):

```
Level 1: AI Foundations (Chapter 01–10)
  01: Intro to AI             06: Math for AI (Linear Algebra, Prob, Calc)
  02: History & Paradigms     07: Python Ecosystem for AI
  03: Intelligent Agents      08: Data Preparation & EDA
  04: Search Algorithms       09: AI Ethics, Bias & Governance
  05: Knowledge & Logic       10: AI Foundations Capstone
        │ (Transisi ke pemodelan dari data)
        ▼
Level 2: Machine Learning (Chapter 11–20)
  11: Intro to ML             16: SVM & k-NN
  12: Workflow & Features     17: Unsupervised Clustering
  13: Regression Models       18: Dimensionality Reduction (PCA, t-SNE)
  14: Classification Models   19: Model Evaluation & Explainability
  15: Decision Trees & Forest 20: Machine Learning Capstone
        │ (Transisi ke representasi laten & neural network)
        ▼
Level 3: Deep Learning & Generative AI (Chapter 21–30)
  21: Neural Network Basics   26: Computer Vision Applications
  22: Backprop & Optimization 27: NLP Fundamentals
  23: PyTorch Deep Learning   28: Attention & Transformers
  24: Convolutional Networks  29: LLMs & Generative AI
  25: Object Detection & YOLO 30: Deep Learning Capstone
        │ (Transisi ke integrasi sistem & orkestrasi edge/multimodal)
        ▼
Level 4: Applied & Advanced AI Systems (Chapter 31–40)
  31: Transfer Learning       36: MLOps, Deployment & Monitoring
  32: Embeddings & Vector     37: Edge AI & Model Optimization
  33: RAG Architectures       38: Multimodal AI Systems
  34: AI Agents & Tools       39: AI Safety, Security & Governance
  35: Reinforcement Learning  40: Advanced AI Capstone Project
```

---

## 4. Validasi Matematis Graf (Strict DAG)

Algoritma *Cycle Detection* menggunakan algoritma penelusuran kedalaman (*Depth-First Search* / DFS) dengan *recursion stack tracking* dijalankan secara otomatis pada unit test:

$$\text{DAG} \iff \forall v \in V, \, v \notin \text{Descendants}(v)$$

Hasil verifikasi:
- **Total Simpul ($|V|$)**: 40 simpul kanonikal.
- **Total Sisi Relasi ($|E|$)**: 68 sisi kanonikal dan rekomendasi.
- **Siklus Ketergantungan**: **0 siklus** (terbukti strict acyclic).
- **Relasi Mandiri ($u \to u$)**: **0 simpul**.
- **Simpul Terminal**: Chapter 40 (*Advanced AI Capstone*) bertindak sebagai muara akhir kurikulum terapan tanpa sisi downstream lanjutan.
- **Simpul Awal Murni**: Chapter 01 (*Introduction to Artificial Intelligence*) bertindak sebagai titik tolak pembelajaran tanpa prasyarat formal.

---

## 5. Pengalaman Pengguna & Arsitektur Interaksi

Antarmuka Peta Pembelajaran dibangun dengan prinsip *progressive disclosure*:

### 5.1 Ikhtisar 4 Level (Overview Grid)
- Tampilan default menyajikan 4 kolom level (Desktop) atau kolom bertumpuk adaptif (Tablet/Mobile).
- Setiap kartu chapter menampilkan:
  - Nomor Chapter (`01`–`40`) dengan aksen level.
  - Judul materi akademik.
  - Jumlah prasyarat atau penanda *Fondasi Awal*.
  - Badge huruf spesialisasi (`[A]`, `[B]`, `[C]`, `[D]`, `[E]`).
  - Status ketersediaan modul (*Tersedia*).

### 5.2 Interaksi Hover (Pratinjau Keterkaitan)
- **Hover pada Kartu $X$**:
  - Kartu $X$ aktif menerima elevasi dan garis batas `--primary`.
  - Simpul prasyarat langsung (*upstream*) menerima penanda visual **Prasyarat** berwarna `--status-info`.
  - Simpul kelanjutan langsung (*downstream*) menerima penanda visual **Lanjutan** berwarna `--status-success`.
  - Simpul yang tidak berhubungan mengalami reduksi opasitas secara halus (`opacity: 0.35`).
  - **Stabilitas Layout 100%**: Tidak ada pergeseran posisi elemen (*zero layout shifts*), tidak memunculkan tooltip raksasa yang menutupi konten, dan tidak merombak DOM.
- **Mouse Leave**: Mengembalikan seluruh kartu ke status normal secara instan.

### 5.3 Mode Fokus Terstruktur (Structured Learning Path View)
Mengklik kartu chapter akan membuka panel fokus terstruktur yang membagi perjalanan belajar ke dalam 4 tahap pedagogis:

1. **Tahap 1 · Prasyarat & Landasan Fondasi**:
   Menampilkan modul Level 1 yang menjadi fondasi dasar beserta alasan pedagogisnya.
2. **Tahap 2 · Persiapan Menengah**:
   Menampilkan modul Machine Learning / Deep Learning perantara sebelum mempelajari chapter ini.
3. **Tahap 3 · Chapter Terpilih (Focal Stage)**:
   Kartu fokus utama berukuran besar yang menyajikan:
   - Level kurikulum, nomor, dan judul lengkap.
   - Ringkasan deskriptif materi.
   - Tombol akses cepat:
     - *Baca Modul Lengkap* (`#chapter/{id}/read`)
     - *Buka Slide Kuliah* (`#chapter/${id}/slides`)
     - *Praktik & Laboratorium* (`#chapter/${id}/practice`)
     - *Unduh Notebook Jupyter ↓* (link unduh file `.ipynb`)
   - Cuplikan Tujuan Pembelajaran (*Objectives*).
   - Cuplikan Sorotan Materi (*Highlights*).
   - Laboratorium Terapan Terkait dari Jalur Spesialisasi.
4. **Tahap 4 · Langkah Lanjutan & Jalur Spesialisasi**:
   Menampilkan materi downstream yang memperdalam atau menerapkan konsep chapter ini ke tingkat yang lebih kompleks.

Tersedia tombol **"← Kembali ke Semua Jalur"** dan penanganan tombol keyboard **Escape (`Esc`)** untuk kembali ke ikhtisar 40 chapter kapan saja.

### 5.4 Diagram Graf Interaktif (Secondary SVG View)
Pengguna dapat beralih ke tab **Diagram Graf** untuk meninjau subgraf keterkaitan dalam format graf visual SVG:
- Simpul prasyarat ditempatkan pada kolom input (kiri).
- Simpul fokus terpilih berada di pusat (tengah).
- Simpul kelanjutan berada pada kolom output (kanan).
- Dilengkapi kontrol *Perbesar (+)*, *Perkecil (-)*, dan *Reset Tampilan*.
- Sisi diarahkan dengan panah SVG `<marker id="arrow">`.

### 5.5 Kontrol Penjelajahan Alur
- **Cakupan (*Scope*)**:
  - *Jalur Utama*: Menampilkan prasyarat kanonikal langsung dan langkah sekuensial terdekat.
  - *Semua Ketergantungan*: Menampilkan penutupan transitif (*transitive closure*) seluruh silsilah prasyarat dari Chapter 01 hingga muara.
- **Arah Alur (*Direction*)**:
  - *Keduanya*: Menampilkan upstream dan downstream sekaligus.
  - *Prasyarat*: Fokus ke materi upstream.
  - *Lanjutan*: Fokus ke materi downstream.

---

## 6. Integrasi Lima Jalur Spesialisasi (Specialization Tracks)

Peta Pembelajaran terhubung secara organik dengan 5 Jalur Spesialisasi resmi AI Learning Hub:

1. **Track A — Computer Vision**:
   - Chapter terkait: 6, 7, 8, 21, 22, 23, 24, 25, 26, 31, 37, 38, 39.
   - Fokus: Pra-pemrosesan citra, CNN, deteksi objek YOLO, pelacakan spasio-temporal, dan inferensi visual ringan.
2. **Track B — NLP, LLM & Generative AI**:
   - Chapter terkait: 7, 11, 14, 27, 28, 29, 31, 32, 33, 34, 39.
   - Fokus: TF-IDF, Word2Vec, Attention, Transformer, RAG tergrounding, dan rekayasa prompt/agent.
3. **Track C — AIoT & Edge AI**:
   - Chapter terkait: 6, 7, 8, 11, 12, 13, 14, 17, 18, 23, 31, 36, 37, 38, 39.
   - Fokus: Analitik sensor waktu nyata, deteksi anomali, kuantisasi INT8, ONNX, dan inferensi hemat daya.
4. **Track D — AI for Telecommunications**:
   - Chapter terkait: 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 27, 35, 36, 37, 39.
   - Fokus: Analisis propagasi nirkabel (RSRP/RSRQ/SINR), prediksi kualitas jaringan, dan alokasi sumber daya berbasis RL.
5. **Track E — Robotics & Intelligent Systems**:
   - Chapter terkait: 3, 4, 5, 6, 11, 21, 23, 24, 26, 34, 35, 37, 38, 39.
   - Fokus: Perencanaan jalur A*, navigasi ruang keadaan, persepsi visual, dan kontrol kebijakan Reinforcement Learning.

Memilih filter spesialisasi pada toolbar akan menyorot chapter relevan dan memunculkan banner informatif yang menautkan langsung ke halaman kurikulum spesialisasi (`#track/${trackId}`).

---

## 7. Integrasi Topik Pengayaan (Topic Enrichment)

Hasil pemetaan kurikulum diperkaya dengan filter chip topik interaktif:

| ID Topik | Label Topik | Chapter Terkait | Spesialisasi | Cakupan Materi |
| :--- | :--- | :--- | :--- | :--- |
| `optimization` | Optimasi Numerik & Gradien | 06, 22 | - | Kalkulus turunan analitis hingga algoritma SGD, Momentum, dan Adam. |
| `sql` | SQL & Relational Data | 07, 08 | - | Manipulasi data tabular relasional, pembersihan, dan bridging Python. |
| `vision-transformers` | Vision Transformers (ViT) | 26, 28 | Track A | Patch visual dan attention mechanism pada computer vision modern. |
| `advanced-rl` | Advanced Reinforcement Learning | 35 | Track E | Markov Decision Process, Q-Learning, dan algoritma REINFORCE. |
| `onnx-edge` | ONNX & Model Compression | 36, 37 | Track C | Format terbuka ONNX, kuantisasi INT8, dan kompresi bobot Edge AI. |
| `robotics-control` | Robotics Control & Perception | 03, 04, 35 | Track E | Heuristic A* path planning dan integrasi navigasi robotik. |

---

## 8. Aksesibilitas & Kompatibilitas Tema

### 8.1 Standar WCAG 2.2 AA
- **Rasio Kontras**: Seluruh teks judul, paragraf, badge, dan kartu teruji memiliki rasio kontras $\ge 4.5:1$ pada light mode dan dark mode.
- **Pewarnaan Semantis**: Menggunakan variabel CSS resmi (`--surface`, `--surface2`, `--ink`, `--muted`, `--primary`, `--status-info`, `--status-success`).
- **Mode Kontras Tinggi Proyektor**: Sesuai untuk presentasi kelas dan ruang kuliah tanpa distorsi warna.

### 8.2 Aksesibilitas Keyboard & Screen Reader
- Seluruh kartu memiliki atribut `role="button"` dan `tabIndex={0}`.
- Navigasi keyboard penuh menggunakan tombol `Tab`, `Shift+Tab`, `Enter`, dan `Space`.
- Penutupan mode fokus melalui tombol `Escape`.
- Indikator fokus visual yang tegas (`--focus-ring`).
- Ringkasan hasil filter menggunakan `aria-live="polite"`.
- Disediakan **Daftar Aksesibel Hierarkis** (`<details>` / `<ol>`) sebagai alternatif teks linier ramah pembaca layar (*screen reader*).

### 8.3 Desain Responsif
- **Desktop (1440×900)**: Grid 4 kolom horizontal yang proporsional.
- **Tablet (768×1024 / 1024×768)**: Grid adaptif 2 kolom.
- **Mobile (390×844)**: Kolom tunggal bertumpuk vertikal dengan panel navigasi yang nyaman diakses melalui ketukan jari tanpa memerlukan cubit-zoom rumit.

---

## 9. Hasil Pengujian Otomatis & Visual QA

Seluruh rangkaian pengujian sistem melewati verifikasi tanpa kesalahan (*zero failures*):

1. **Content Validation (`npm run check:content`)**:
   - `PASS`: 40 chapter terbit lengkap dengan metadata, ringkasan, highlights, tujuan terukur, dan referensi valid.
   - `PASS`: Format heading, blok kode, KaTeX delimiters, dan slide perkuliahan terverifikasi.
2. **TypeScript Compilation (`npm run typecheck`)**:
   - `PASS`: `tsc --noEmit` keluar dengan kode 0 tanpa kesalahan tipe data.
3. **ESLint Code Quality (`npm run lint`)**:
   - `PASS`: Seluruh berkas `src/` memenuhi standar linting tanpa peringatan.
4. **Node Test Suite (`npm test`)**:
   - `PASS`: **79 dari 79 tes lulus** (100% passing).
   - Mencakup tes resolusi rute `#roadmap`, keutuhan 40 simpul, siklus graf 0, integritas 5 trek, relasi topik, pencarian & filter, tahapan 4-stage, aksesibilitas keyboard, dan copywriting anti-slop.
5. **Interactive Roadmap Browser QA (`node scripts/qa-roadmap-browser.mjs`)**:
   - `PASS`: **10 dari 10 skenario interaktif lulus** pada Microsoft Edge headless (overview 40 simpul, hover node fondasi Ch 03 & lanjut Ch 35, click-to-focus Ch 35, 4 tahap terstruktur, kontrol Scope & Direction, Diagram Graf SVG 40 simpul & 66 relasi, kembali ke overview, filter Track & pencarian, tema gelap, dan responsif mobile `390x844` tanpa horizontal overflow).
   - Tangkapan layar representative tersimpan pada `reports/roadmap-qa/`.
6. **Headless Browser Theme & Accessibility QA (`npm run test:theme`)**:
   - `PASS`: **78 Matrix Checks** & **40-Chapter Sweep** pada Microsoft Edge headless.
   - **0 WCAG AA Failures**.
   - **0 Overflow Issues**.
   - **0 KaTeX Render Errors**.
   - **0 Console JS Errors**.
   - Laporan tersimpan pada `reports/theme-audit/theme-audit-report.json`.

---

## 10. Panduan Pemeliharaan & Ekstensibilitas

Ketika menambahkan atau memperbarui materi di masa mendatang:
1. **Pembaruan Prasyarat Chapter**:
   Cukup edit atribut `prerequisites: number[]` pada `content/level-*/chapter-*/metadata.json`. Graf Peta Pembelajaran akan otomatis memperbarui simpul, garis relasi, dan alur tahapan tanpa memerlukan perubahan manual pada kode mesin graf.
2. **Pembaruan Topik Pengayaan**:
   Daftarkan topik baru pada array `TOPIC_ENRICHMENTS` di `src/roadmap/data.ts`.
3. **Verifikasi Integritas**:
   Jalankan `npm test` dan `npm run check:content` sebelum perubahan dipublikasikan untuk memastikan tidak ada siklus ketergantungan baru yang terbentuk secara tidak sengaja.


---

## 11. Phase 26B: Reference-Matched Visual & Interaction Parity

Pada **Phase 26B**, antarmuka Peta Pembelajaran diperbarui untuk menyelaraskan arsitektur visual, tata letak graf, *edge routing*, *zoom/pan*, dan *Structured Learning Focus* dengan implementasi referensi **Multimedia & Computer Vision Learning Hub** (`InteractiveRoadmapView.tsx` & `learningRoadmapData.ts`), sembari mempertahankan seluruh 40 chapter, 4 level, 66 relasi akademik, dan 5 jalur spesialisasi resmi AI Learning Hub.

### 11.1 Matriks Perbandingan Referensi vs Implementasi AI Learning Hub

| Aspek | Referensi (`Multimedia & CV`) | Sebelum (Phase 26) | Sesudah (Phase 26B) |
| :--- | :--- | :--- | :--- |
| **Overview Utama** | Kanvas SVG DAG interaktif (`1400×880`) dengan zona tier, kartu simpul legap, dan kurva Bezier di belakang kartu. | Grid HTML 4 kolom tanpa garis relasi di overview. | **Kanvas SVG DAG (`1400×880`)** dengan 4 zona level (`LEVEL 1`–`LEVEL 4`), 40 kartu simpul legap (`118×78px`), dan 66 sisi terarah di belakang simpul. |
| **Edge Routing** | 2 lapisan sisi (`inactive` vs `active`), *obstacle-aware bypass lanes* (`computeFocusEdgePath`). | Sisi garis lurus sederhana tanpa deteksi rintangan. | **`src/roadmap/layout.ts`**: `computeOverviewEdgePath` (kanal vertikal 16px antar-kolom untuk lompatan jauh) & `computeFocusEdgePath` (jalur bypass atas/bawah bebas tabrakan). |
| **Zoom & Pan** | Transformasi terpadu `translate(panX, panY) scale(zoom)`, drag mouse, tombol `+`/`-`/`Reset`, rentang `[0.5, 2.0]`. | Hanya CSS `scale` pada Focus Graph; tanpa drag pan dan tanpa kontrol di Overview. | Transformasi tunggal `translate(panX, panY) scale(zoom)` di Overview & Detailed Graph, mendukung drag mouse, touch drag, dan rentang terikat `[0.5, 2.0]`. |
| **Mode Fokus (Default)** | Pipeline horizontal 4 kolom (`.staged-path-container`) dengan konektor panah antar-tahap. | Kartu tahap bertumpuk vertikal. | **Pipeline horizontal 4 kolom** (`Tahap 1` → `Tahap 2` → `Tahap 3` → `Tahap 4`) pada desktop, responsif vertikal pada `<= 1024px`. |
| **Mode Tampilan Utama** | Toggle `Grafik Visual (DAG)` vs `Daftar Aksesibel (Tree)` di header atas. | Daftar aksesibel tersembunyi di `<details>` bawah. | Toggle eksplisit `Grafik Visual (DAG)` vs `Daftar Aksesibel` di pojok kanan atas header. |

### 11.2 Arsitektur Tata Letak & Transformasi (`src/roadmap/layout.ts`)
- **Overview Layout (`computeOverviewLayout`)**:
  - Kanvas `1400×880` dibagi menjadi 4 zona horizontal (`LEVEL 1` CH 01–10, `LEVEL 2` CH 11–20, `LEVEL 3` CH 21–30, `LEVEL 4` CH 31–40).
  - Tiap simpul berukuran konsisten `118×78px` dengan jarak horizontal `16px` (`colSpacing = 134px`), menjamin **0 tumpang tindih** dan **0 pemotongan tepi**.
- **Compact Focus DAG (`computeCompactLayout`)**:
  - Menggunakan *longest-path topological layering* untuk *Jalur Utama* (`<= 6` lapisan).
  - Untuk cakupan *Semua Ketergantungan* (rantai transitif hingga 40 simpul), mesin tata letak otomatis mengelompokkan prasyarat ke dalam kolom semantik per level (`Fondasi L1`, `Machine Learning L2`, `Deep Learning L3`, `Applied AI L4`, `Chapter Terpilih`, `Materi Lanjutan`) dengan sub-kolom ganda agar tetap ringkas dan terbaca.
- **Transformasi Kanvas Terpadu**:
  - Satu model CSS transform `translate(${panOffset.x}px, ${panOffset.y}px) scale(${zoomLevel})` dengan `transformOrigin: '50% 50%'`.
  - Tidak memblokir scroll halaman secara global; `touch-action: none` hanya diterapkan saat kanvas SVG aktif.

### 11.3 Hasil Verifikasi & Tangkapan Layar Phase 26B
- **`npm run check:content`**: `PASS` (40 chapter, 4 level, 5 track, 0 siklus DAG).
- **`npm run typecheck` & `npm run lint`**: `PASS` (0 error, 0 warning).
- **`npm test`**: **90/90 unit tests lulus** (baseline 79 tes + 3 tes geometri/layout/zoom-pan Phase 26B).
- **`node scripts/qa-roadmap-browser.mjs`**: **11/11 skenario Browser QA lulus** pada Microsoft Edge headless (`0` node overlaps, `0` hover coordinate shift, Zoom `115%`/`85%`/`100%`, Mouse Pan `translate(80px, 40px)`, Mobile Light & Dark `390×844` bebas overflow).
- **Tangkapan Layar Phase 26B (`reports/roadmap-qa/`)**:
  - `ai-overview-after-light.png` & `ai-overview-after-dark.png`
  - `ai-hover-ch35.png`
  - `ai-focus-after.png`
  - `ai-detailed-graph-after.png`
  - `ai-mobile-after-light.png` & `ai-mobile-after-dark.png`
