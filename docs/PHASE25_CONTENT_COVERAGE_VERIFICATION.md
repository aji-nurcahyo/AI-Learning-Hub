# Verifikasi Cakupan Konten Phase 25 Terhadap Roadmap AI Eksternal

**Dokumen:** `docs/PHASE25_CONTENT_COVERAGE_VERIFICATION.md`  
**Repositori Target:** Artificial Intelligence Learning Hub (40 Chapter · 4 Level · 5 Jalur Spesialisasi)  
**Metodologi Audit:** Pemeriksaan langsung terhadap seluruh berkas modul (`index.md`), slide (`slides/deck.json`), panduan praktik (`practice.md`), skrip Python (`code/*.py`, `tracks/*/labs/*.py`), notebook (`notebooks/*.ipynb`), serta bukti eksekusi/audit (`audit.md`, `experiments/results_ch*.json`).  
**Prinsip Audit:** Suatu topik **tidak** diklasifikasikan sebagai *Lengkap* hanya karena terdaftar di `TOPIC_ENRICHMENTS` (`src/roadmap/data.ts`) atau disebut sepintas di dalam teks.

---

## 1. Ringkasan Eksekutif & Matriks Klasifikasi

| No | Topik Roadmap Eksternal | Status Klasifikasi | Lokasi Utama di Kurikulum | Catatan Kesenjangan (*Gap*) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **SQL** | **Sebagian** | Ch 36 (`sqlite3` MLOps); disebut di `gs-06.md`, Ch 01, 05, 12, 33 | Implementasi nyata memakai `sqlite3` di Ch 36 (*experiment tracker & model registry*). Belum ada modul/kode query SQL (`SELECT/JOIN/GROUP BY`) di Ch 07–08 meski `TOPIC_ENRICHMENTS` menautkan `sql` ke `[7, 8]`. |
| 2 | **R (Bahasa Pemrograman R)** | **Belum Ada** | — | 0 berkas. Seluruh kurikulum memakai ekosistem Python (`NumPy`, `Pandas`, `Scikit-learn`, `PyTorch`). |
| 3 | **Convex Optimization** | **Sebagian** | Ch 13, 14, 16, 17, 18 | Mencakup formulasi konveks ElasticNet (Ch 13), BCE vs MSE (Ch 14), QP konveks & Dual Lagrange SVM (Ch 16), dan Pengali Lagrange PCA (Ch 18). Belum ada modul teori optimasi konveks mandiri (KKT penuh, *interior-point*). |
| 4 | **Vision Transformers (ViT)** | **Hanya Disebutkan** | Ch 02, Ch 22 (catatan slide), `TOPIC_ENRICHMENTS` | Hanya disebut sebagai catatan konseptual. Belum ada materi, kode *Patch Embedding*, slide, atau notebook ViT di Ch 26/28 maupun Track A. |
| 5 | **Segmentation** | **Sebagian** | Ch 26, Track A (`computer-vision`) | Lengkap untuk segmentasi klasik (Otsu, Adaptive Thresholding, HSV, Connected Components) & metrik Mask IoU/Dice (`segmentation_metrics.py`). Segmentasi Deep Learning (U-Net, Mask R-CNN) belum ada implementasi kode/latihannya. |
| 6 | **DQN (Deep Q-Network)** | **Belum Ada** | Ch 35 notebook (L241, 1 kalimat batasan Q-Table) | Hanya disebut 1 kalimat sebagai batasan skala tabular pada notebook Ch 35. Belum ada materi, slide, kode *Experience Replay* / *Target Network*, atau notebook DQN. |
| 7 | **Policy Gradient** | **Lengkap** | Ch 35, Track E (`robotics`) | Lengkap dengan penurunan matematis, slide, kode PyTorch `policy_gradient_reinforce.py`, `rl_policy_comparison.py`, notebook, dan bukti uji `results_ch35.json` untuk algoritma **REINFORCE** (+ baseline). *(Catatan: PPO/Actor-Critic tidak tercakup).* |
| 8 | **ONNX** | **Hanya Disebutkan** | Ch 37 (`index.md`, `edge_hardware_constraints.py`), `REFERENCE_MAPPING.md` | Hanya disebut sebagai contoh format konversi di teks dan `print(...)`. Belum ada ekspor `torch.onnx.export` maupun inferensi `onnxruntime`. |
| 9 | **Motion Planning** | **Sebagian** | Ch 04, Track E (`robotics`) | Lengkap untuk *discrete graph/grid path planning* (`astar_search.py`, `bfs_search.py`, `robotics_navigation_lab.py`). Belum mencakup *continuous motion planning* (RRT/RRT*, PRM, *trajectory planning*). |
| 10 | **Control Systems** | **Belum Ada** | Ch 03 (`slides/deck.json` L300, 1 kalimat studi kasus) | Tidak ada teori, formulasi, kode, atau notebook sistem kendali (`PID`, `LQR`, `MPC`, *state-space feedback control*). |

**Rekapitulasi:**
- **Lengkap:** 1 topik (*Policy Gradient — REINFORCE*)
- **Sebagian:** 4 topik (*SQL*, *Convex Optimization*, *Segmentation*, *Motion Planning*)
- **Hanya Disebutkan:** 2 topik (*Vision Transformers*, *ONNX*)
- **Belum Ada:** 3 topik (*R*, *DQN*, *Control Systems*)

---

## 2. Detail Verifikasi Bukti per Topik

### 2.1 SQL
- **Klasifikasi:** **Sebagian**
- **Modul & Bagian Materi:**
  - `content/level-4-advanced-ai/chapter-36/index.md` (L44, L85, L296): Penggunaan SQLite lokal (`mlops_tracker.db`, `model_registry.db`) untuk *Experiment Tracking* dan *Model Registry*.
  - Penyebutan konseptual saja di: `content/getting-started/gs-06.md` (L17, L35), `content/level-1-ai-foundations/chapter-01/index.md` (L212, L285), `content/level-1-ai-foundations/chapter-05/index.md` (L267), `content/level-2-machine-learning/chapter-12/index.md` (L167), dan `content/level-4-advanced-ai/chapter-33/index.md` (L112).
- **Slide:**
  - `content/level-4-advanced-ai/chapter-36/slides/deck.json` (L53–L60): Pelacakan eksperimen berbasis SQLite.
- **Kode Python:**
  - `content/level-4-advanced-ai/chapter-36/code/experiment_tracking.py` (`import sqlite3`)
  - `content/level-4-advanced-ai/chapter-36/code/local_model_registry.py` (`import sqlite3`)
  - `content/level-4-advanced-ai/chapter-36/code/experiment_comparison.py`
  - `content/level-4-advanced-ai/chapter-36/code/mlops_pipeline_demo.py`
- **Notebook:**
  - `content/level-4-advanced-ai/chapter-36/notebooks/chapter_36_companion.ipynb` (Sel pelacakan eksperimen & registri model SQLite).
- **Bukti Pengujian:**
  - `content/level-4-advanced-ai/chapter-36/audit.md` dan `content/level-4-advanced-ai/chapter-36/experiments/results_ch36.json` beserta artefak `.db` (`mlops_tracker.db`, `model_registry.db`).
- **Catatan Kesenjangan:** Pada `src/roadmap/data.ts`, `TOPIC_ENRICHMENTS` dengan id `sql` saat ini tertaut ke `chapters: [7, 8]`, namun Ch 07 & Ch 08 hanya membahas manipulasi CSV/DataFrame Pandas (`pandas_csv.py`, `pandas_dataframe.py`) dan belum memiliki materi query SQL relasional (`SELECT`, `JOIN`, `GROUP BY`).

---

### 2.2 Bahasa Pemrograman R
- **Klasifikasi:** **Belum Ada**
- **Modul / Slide / Kode / Notebook / Pengujian:** Tidak ditemukan di seluruh `content/` maupun `docs/` (`0` berkas).
- **Catatan:** Master Curriculum 40 chapter AI Learning Hub secara konsisten distandardisasi pada ekosistem Python.

---

### 2.3 Convex Optimization (Optimasi Konveks)
- **Klasifikasi:** **Sebagian**
- **Modul & Bagian Materi:**
  - `content/level-2-machine-learning/chapter-13/index.md` (L331): Kombinasi konveks penalti $L_1$ dan $L_2$ pada ElasticNet.
  - `content/level-2-machine-learning/chapter-14/index.md` (L184): Analisis konveksitas fungsi biaya Binary Cross-Entropy vs non-konveksitas MSE + Sigmoid.
  - `content/level-2-machine-learning/chapter-16/index.md` (L71, L106): Masalah *quadratic programming* konveks Hard/Soft-Margin SVM dan formulasi Dual Lagrange.
  - `content/level-2-machine-learning/chapter-17/index.md` (L130, L216, L232): Sifat fungsi biaya non-konveks pada K-Means dan klaster non-konveks.
  - `content/level-2-machine-learning/chapter-18/index.md` (L105): Penurunan PCA dengan metode Pengali Lagrange (*Lagrange Multipliers*).
- **Slide:**
  - `content/level-2-machine-learning/chapter-14/slides/deck.json` (L71–L72)
  - `content/level-2-machine-learning/chapter-16/slides/deck.json` (L66, L83)
  - `content/level-2-machine-learning/chapter-18/slides/deck.json` (L41–L42)
- **Kode Python:**
  - `content/level-2-machine-learning/chapter-13/code/elasticnet_regression.py`
  - `content/level-2-machine-learning/chapter-16/code/hard_soft_margin_demo.py`, `linear_svm.py`
  - `content/level-2-machine-learning/chapter-18/code/pca_from_scratch.py`
- **Notebook & Bukti Pengujian:**
  - Tercakup pada notebook pendamping Ch 13, 16, 18 serta terverifikasi pada `audit.md` masing-masing chapter (`content/level-2-machine-learning/chapter-16/audit.md`, `chapter-18/audit.md`).
- **Catatan Kesenjangan:** Tidak ada modul khusus teori *Convex Optimization* (himpunan konveks, kondisi KKT lengkap, dualitas kuat, *interior-point solver*).

---

### 2.4 Vision Transformers (ViT)
- **Klasifikasi:** **Hanya Disebutkan**
- **Modul & Slide:**
  - `content/level-1-ai-foundations/chapter-02/index.md` (L462) & `slides/deck.json` (L188): Penyebutan konseptual Transformer sebagai arsitektur serbaguna di Computer Vision.
  - `content/level-3-deep-learning/chapter-22/slides/deck.json` (L144): Catatan presenter mengenai Warmup dan Cosine Annealing untuk melatih LLM dan Vision Transformer.
- **Kode Python / Notebook / Pengujian:** Tidak ada (`0` implementasi *Patch Embedding* atau blok encoder ViT).
- **Catatan Kesenjangan:** `TOPIC_ENRICHMENTS` dengan id `vision-transformers` pada `src/roadmap/data.ts` menautkan ke Ch 26, Ch 28, dan Track A, namun Ch 26 berfokus pada pengolahan citra klasik/CNN-YOLO dan Ch 28 berfokus pada arsitektur Transformer untuk sekuens teks.

---

### 2.5 Segmentation (Segmentasi Citra)
- **Klasifikasi:** **Sebagian**
- **Modul & Bagian Materi:**
  - `content/level-3-deep-learning/chapter-26/index.md` (L3, L16): Spektrum tugas Computer Vision (Semantic Segmentation, Instance Segmentation), metode ambang batas Global/Otsu/Adaptif, dan Connected Components.
  - `content/tracks/computer-vision/overview.md` (L3, L19, L35) & `content/tracks/computer-vision/practice.md` (L28–L30).
- **Slide:**
  - `content/level-3-deep-learning/chapter-26/slides/deck.json`: Materi segmentasi citra dan komponen terhubung.
- **Kode Python:**
  - `content/level-3-deep-learning/chapter-26/code/threshold_segmentation.py` (Global, Otsu, Adaptive Thresholding, Connected Components)
  - `content/level-3-deep-learning/chapter-26/code/segmentation_metrics.py` (Mask IoU / Jaccard Index, Dice Coefficient, Pixel Accuracy)
  - `content/level-3-deep-learning/chapter-26/code/color_space_conversion.py` (HSV color thresholding)
  - `content/level-3-deep-learning/chapter-26/code/computer_vision_pipeline.py`
- **Notebook:**
  - `content/level-3-deep-learning/chapter-26/notebooks/chapter_26_companion.ipynb` (L14, L245).
- **Bukti Pengujian:**
  - `content/level-3-deep-learning/chapter-26/audit.md` (L73, L79: Pengujian 6 & Pengujian 7) dan `content/level-3-deep-learning/chapter-26/experiments/results_ch26.json` (`segmentation_metrics`).
- **Catatan Kesenjangan:** Segmentasi berbasis Deep Learning (misal U-Net, DeepLab, Mask R-CNN) hanya disebut sebagai entri korpus contoh pada `content/level-4-advanced-ai/chapter-33/data/ai_course_corpus.json` (L182) dan soal latihan konseptual Ch 31 (L386), belum ada implementasi model segmentasi neural.

---

### 2.6 DQN (Deep Q-Network)
- **Klasifikasi:** **Belum Ada**
- **Lokasi Kemunculan:**
  - `content/level-4-advanced-ai/chapter-35/notebooks/chapter_35_companion.ipynb` (L241) & `generate_notebook.py` (L165): Hanya disebut 1 kalimat sebagai penjelasan mengapa tabel $Q(s, a)$ tidak berskala pada ruang state kontinu/besar (*catatan: bahkan akronim DQN tidak dieksplorasi sebagai algoritma*).
- **Kode Python / Slide / Pengujian:** Tidak ada implementasi *Experience Replay*, *Target Network*, atau *Deep Q-Network*.

---

### 2.7 Policy Gradient
- **Klasifikasi:** **Lengkap** *(untuk REINFORCE dengan PyTorch)*
- **Modul & Bagian Materi:**
  - `content/level-4-advanced-ai/chapter-35/index.md` (L19, L323): *Bagian I: Pengantar Policy Gradients & Algoritme REINFORCE*.
  - `content/level-4-advanced-ai/chapter-35/practice.md` (L111–L121): *Langkah 15: Policy Gradient (REINFORCE dengan PyTorch)*.
  - `content/tracks/robotics/capstone.md` (L12, L23): Opsi pelatihan kebijakan RL dengan Q-Learning atau REINFORCE.
- **Slide:**
  - `content/level-4-advanced-ai/chapter-35/slides/deck.json` (L5, L17, L167).
- **Kode Python:**
  - `content/level-4-advanced-ai/chapter-35/code/policy_gradient_reinforce.py` (Implementasi jaringan kebijakan Softmax PyTorch dengan *running baseline*).
  - `content/level-4-advanced-ai/chapter-35/code/rl_policy_comparison.py` (Benchmark 4 paradigma: Random, Value Iteration, Q-Learning, REINFORCE).
- **Notebook:**
  - `content/level-4-advanced-ai/chapter-35/notebooks/chapter_35_companion.ipynb` (L18–L19, L208).
- **Bukti Pengujian:**
  - `content/level-4-advanced-ai/chapter-35/audit.md` (L34: *PyTorch REINFORCE (det eval): 100.0% success, 9.446 avg return, 6.54 avg steps*) dan `content/level-4-advanced-ai/chapter-35/experiments/results_ch35.json` (L54, L84) serta grafik `experiments/rl_policy_comparison.png`.
- **Catatan Cakupan:** Algoritma lanjutan seperti *Actor-Critic (A2C/A3C)* atau *PPO* tidak termasuk dalam cakupan Ch 35.

---

### 2.8 ONNX
- **Klasifikasi:** **Hanya Disebutkan**
- **Modul & Slide:**
  - `content/level-4-advanced-ai/chapter-37/index.md` (L46, L184): Disebut sebagai contoh format serialisasi portabel (*TFLite Micro / ONNX*).
  - `docs/REFERENCE_MAPPING.md` (L43): Tautan referensi `https://onnxruntime.ai/docs/` untuk Ch 37.
- **Kode Python / Notebook / Pengujian:**
  - `content/level-4-advanced-ai/chapter-37/code/edge_hardware_constraints.py` (L69): Hanya muncul dalam string `print(...)`. Tidak ada `import onnx`, `import onnxruntime`, atau `torch.onnx.export` di skrip maupun notebook Ch 36/37.

---

### 2.9 Motion Planning
- **Klasifikasi:** **Sebagian**
- **Modul & Bagian Materi:**
  - `content/level-1-ai-foundations/chapter-04/index.md`: Algoritma pencarian jalur pada graf dan grid (*BFS, DFS, Uniform Cost Search, Greedy Best-First, A* Search*).
  - `content/tracks/robotics/overview.md` (L19) & `content/tracks/robotics/practice.md` (L11, L17).
- **Slide:**
  - `content/level-1-ai-foundations/chapter-04/slides/deck.json`.
- **Kode Python:**
  - `content/level-1-ai-foundations/chapter-04/code/astar_search.py`
  - `content/level-1-ai-foundations/chapter-04/code/bfs_search.py`, `uniform_cost_search.py`, `compare_search_algorithms.py`
  - `content/tracks/robotics/labs/robotics_navigation_lab.py` (Perencanaan jalur A* 8 langkah pada navigasi robotik).
- **Notebook & Bukti Pengujian:**
  - `content/level-1-ai-foundations/chapter-04/notebooks/chapter_04_companion.ipynb` dan `content/level-1-ai-foundations/chapter-04/audit.md`.
- **Catatan Kesenjangan:** Terbatas pada *discrete graph/grid path planning* (A* dan varian search). Belum mencakup *continuous motion planning* robotika (*RRT/RRT\**, *PRM*, *potential fields*, atau *kinodynamic trajectory optimization*).

---

### 2.10 Control Systems (Sistem Kendali)
- **Klasifikasi:** **Belum Ada**
- **Lokasi Kemunculan:**
  - `content/level-1-ai-foundations/chapter-03/slides/deck.json` (L300): Hanya berupa 1 kalimat tugas evaluasi studi kasus konseptual sistem kendali suhu gedung cerdas.
- **Kode Python / Notebook / Pengujian:** Tidak ada (`0` implementasi PID, LQR, MPC, maupun pemodelan fungsi alih / *state-space control*).

---

## 3. Rekomendasi Tindak Lanjut (Tanpa Mengubah Master Curriculum 40 Chapter)

1. **Keselarasan `TOPIC_ENRICHMENTS` di Peta Pembelajaran (`src/roadmap/data.ts`):**
   - Tautan topik `sql` sebaiknya diperjelas agar mencerminkan penggunaan praktis `sqlite3` pada **Ch 36** (atau diberi keterangan bahwa Ch 07–08 berfokus pada data tabular Pandas/CSV).
   - Topik `vision-transformers` dan `onnx-edge` perlu tetap ditandai sebagai pengayaan konseptual/pengantar pada UI agar tidak memberi ekspektasi bahwa kode ViT atau ONNX Runtime sudah tersedia di repositori.
2. **Prioritas Penambahan Materi Masa Depan (Opsional):**
   - Jika suatu saat dilakukan ekspansi lab/kode tambahan pada chapter terkait:
     - **Ch 07 / Ch 08:** Tambahan lab ringkas `sqlite3` SQL query (`SELECT`, `WHERE`, `JOIN`, `GROUP BY`) bridging ke Pandas `read_sql_query`.
     - **Ch 26 / Track A:** Tambahan demo inferensi segmentasi semantik atau *Patch Embedding* ViT sederhana di PyTorch.
     - **Ch 37 / Track C:** Tambahan skrip ekspor `torch.onnx.export` + benchmark inferensi `onnxruntime` CPU.


---

## 4. Pembaruan Pasca-Implementasi Phase 25B (*Verified Content Gap Closure*)

Seluruh kesenjangan yang teridentifikasi pada audit awal Phase 25 telah ditindaklanjuti melalui penambahan materi akademik, slide, kode Python CPU-first, sel notebook pendamping, serta integrasi Track A, Track C, Track E, dan sinkronisasi `TOPIC_ENRICHMENTS` pada `src/roadmap/data.ts` (tetap mempertahankan 40 chapter, 4 level, 5 track, dan 66 relasi DAG).

### 4.1 Matriks Status Awal vs Status Akhir (Phase 25B)

| Topik | Status Awal | Status Akhir | Lokasi Modul & Slide | Kode Python & Notebook | Track Terkait | Hasil Uji & Observasi Nyata | Sisa Keterbatasan |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Policy Gradient** | **Lengkap** | **Lengkap** | `chapter-35/index.md` (Bagian I), `slides/deck.json` | `policy_gradient_reinforce.py`, `rl_policy_comparison.py`, `chapter_35_companion.ipynb` | Track E | `audit.md` & `results_ch35.json`: `100.0%` success, `9.446` avg return. | PPO/Actor-Critic belum termasuk (fokus REINFORCE). |
| **SQL & Data Engineering** | **Sebagian** | **Lengkap** | `chapter-07/index.md` (10B), `chapter-08/index.md` (10B), `chapter-36/index.md`, `chapter-07/slides/deck.json` | `chapter-07/code/sql_sqlite_pandas_demo.py`, `chapter_07_companion.ipynb`, `chapter-36/code/experiment_tracking.py` | — | `sql_sqlite_pandas_demo.py`: `INNER JOIN`, `LEFT JOIN` (deteksi `NaN`), paritas `SQL AVG == Pandas groupby.mean()` (`{3: 33.0, 2: 29.0, 1: 25.0}`). | Menggunakan SQLite in-memory/lokal (bukan server PostgreSQL terpisah). |
| **Vision Transformers (ViT)** | **Hanya Disebutkan** | **Lengkap** *(CPU Synthetic)* | `chapter-28/index.md` (15B), `chapter-26/index.md` (12B), `chapter-28/slides/deck.json` | `chapter-28/code/vision_transformer_demo.py`, `chapter_28_companion.ipynb` | Track A | `[Shape Check PASS]` `Patches=(2,16,32)`, `Attn=(2,17,17)`, `Logits=(2,4)`. `TinyCNN` (`4,932` params, `100.0%`, `1.13ms`) vs `TinyViT` (`9,860` params, `100.0%`, `4.08ms`). | Model mini pada citra sintetis `16x16` bukan pengganti pretrained ViT-B/16 produksi. |
| **Deep Q-Network (DQN)** | **Belum Ada** | **Lengkap** *(CPU GridWorld)* | `chapter-35/index.md` (Bagian M), `chapter-35/slides/deck.json` | `chapter-35/code/dqn_gridworld.py`, `chapter_35_companion.ipynb` | Track E | `[Math Check PASS]` `TD target=[5.5, 10.0], Bellman MSE=0.6250`; Seed `42` & `123` mencapai `Success=True, Return=9.30, Steps=8`. | Menggunakan 5×5 GridWorld CPU-first (bukan Atari/GPU). |
| **Segmentation** | **Sebagian** | **Lengkap** *(Klasik + Semantic U-Net)* | `chapter-26/index.md` (12B), `chapter-26/slides/deck.json` | `threshold_segmentation.py`, `segmentation_metrics.py`, `unet_segmentation_demo.py`, `chapter_26_companion.ipynb` | Track A | `TinyUNet`: `[Shape Check PASS] (2,1,32,32)->(2,1,32,32)`, `Mean Mask IoU=0.9362`, `Mean Dice=0.9666`. | Instance segmentation (Mask R-CNN) dibahas konseptual saja. |
| **Robotics Control Systems** | **Belum Ada** | **Lengkap** *(Simulasi PID)* | `tracks/robotics/overview.md` (Bagian 4), `tracks/robotics/practice.md` (Lab 10) | `tracks/robotics/labs/pid_control_simulation.py` | Track E | `P-only`: `SS Error=0.3125`; `PI`: `Overshoot 1.5%, Settling 9 steps, SS Error 0.0000`; `PID`: `Overshoot 0.3%, Settling 11 steps, Post-Dist Error 0.0001`. | Simulasi plant diskrit orde-1 (bukan validasi hardware fisik); LQR/MPC bersifat konseptual. |
| **Motion Planning** | **Sebagian** | **Lengkap** *(Diskrit A* + RRT/PRM)* | `chapter-04/index.md`, `tracks/robotics/overview.md` (Bagian 4), `tracks/robotics/practice.md` (Lab 11) | `chapter-04/code/astar_search.py`, `tracks/robotics/labs/rrt_prm_motion_planning.py` | Track E | 5 seeds: `RRT` `5/5` sukses (panjang rata-rata `14.96`, non-optimal); `PRM` `5/5` sukses (`13.49`); batas bawah Euclidean `11.88`. | RRT* optimal asimtotik & kinodynamic planning tidak diimplementasikan penuh. |
| **Convex Optimization** | **Sebagian** | **Lengkap** *(Fondasi & KKT)* | `chapter-06/index.md` (9B), `chapter-22/index.md` (8B), `chapter-06/slides/deck.json` | `chapter-06/code/convex_optimization_demo.py`, `chapter_06_companion.ipynb` | — | `[Convexity Check PASS]` eigenvalues `[2.382, 4.618] > 0`; `[Optimum Check PASS]` `||err||=0.00e+00`; `[KKT Check PASS]` `x_kkt=[2.0, 1.0], lambda*=1.0`. | *Interior-point solver* dibahas sebagai konsep lanjutan. |
| **ONNX & Interoperability** | **Hanya Disebutkan** | **Sebagian** *(`BLOCKED_BY_DEPENDENCY` pada eksekusi runtime)* | `chapter-37/index.md` (Bagian J), `chapter-36/index.md` (M2), `chapter-37/slides/deck.json` | `chapter-37/code/onnx_export_and_runtime_demo.py`, `chapter_37_companion.ipynb` | Track C | PyTorch baseline berjalan (`shape=(8,3), 0.363 ms`). Ekspor `torch.onnx.export` & `onnxruntime` di `.venv` melaporkan **`STATUS: BLOCKED_BY_DEPENDENCY`** karena paket `onnx` & `onnxruntime` gagal terpasang akibat *timeout* PyPI. | Membutuhkan `pip install onnx onnxscript onnxruntime` di lingkungan dengan akses PyPI untuk eksekusi real ONNX Runtime. |
| **R (Bahasa Pemrograman R)** | **Belum Ada** | **Optional / Outside Core** | `chapter-07/index.md` (10B.3), `chapter-07/slides/deck.json` | — | — | Perbandingan ekosistem Python vs R + interoperabilitas CSV/Parquet/Arrow terdokumentasi. | Sengaja tidak dijadikan dependensi wajib. |


---

## PHASE 25C UPDATE — ONNX RUNTIME RECOVERY & FINAL STATUS

Pada Phase 25C, kendala instalasi `onnx` dan `onnxruntime` pada `.venv` berhasil dipulihkan secara terisolasi tanpa memodifikasi Python global:
- **Paket Terpasang di `.venv`:** `onnx==1.23.2`, `onnxscript==0.7.2`, `onnxruntime==1.32.0` (`CPUExecutionProvider` aktif).
- **Eksekusi Nyata [`onnx_export_and_runtime_demo.py`](../content/level-4-advanced-ai/chapter-37/code/onnx_export_and_runtime_demo.py):** `STATUS: REAL_ONNX_VERIFIED` — ekspor `torch.onnx.export`, validasi `onnx.checker.check_model`, paritas bentuk dinamis (*batch* `1`, `8`, `16`), ukuran `1.27 KB` vs `3.00 KB` (PyTorch `state_dict`), *Max Abs Error* `5.96e-08`, *Mean Abs Error* `1.09e-08`, *Max Rel Error* `2.37e-06`, serta latensi CPU rata-rata `0.017 ms` (P95 `0.020 ms`) pada ONNX Runtime vs `0.015 ms` (P95 `0.018 ms`) pada PyTorch.
- **Status Akhir ONNX:** **Lengkap** (berubah dari *Sebagian / `BLOCKED_BY_DEPENDENCY`* pada Phase 25B).
- **Laporan Lengkap Phase 25C:** Lihat [`docs/PHASE25C_ONNX_AND_FINAL_ACADEMIC_VERIFICATION.md`](PHASE25C_ONNX_AND_FINAL_ACADEMIC_VERIFICATION.md).
