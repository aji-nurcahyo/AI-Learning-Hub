# PHASE 25C — ONNX RUNTIME RECOVERY & FINAL ACADEMIC CONTENT VERIFICATION

**Repository:** `D:\Workstation\Repo My Corses\Kecerdasan Buatan`  
**Scope:** Pemulihan dependensi ONNX pada environment terisolasi `.venv`, verifikasi nyata ekspor PyTorch-to-ONNX dan inferensi ONNX Runtime CPU, audit akhir seluruh 27 topik roadmap eksternal, sinkronisasi `Interactive Learning Roadmap`, serta validasi sistem menyeluruh.  
**Git Policy:** Strict No Commit — No Push — No Deploy.

---

## 1. Environment Diagnosis & Safe ONNX Recovery

### 1.1 Kondisi Awal
- **Python Terisolasi (`.venv`):** `Python 3.12.10` (`D:\Workstation\Repo My Corses\Kecerdasan Buatan\.venv\Scripts\python.exe`), `pip 25.0.1`. Sudah terpasang `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, `numpy 2.5.4`, `pandas 3.1.1`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`.
- **Disk & Jaringan:** Drive `D:` bebas `20.56 GB`, Drive `C:` bebas `44.1 GB`. Tidak ada proxy (`HTTP_PROXY=`, `HTTPS_PROXY=`). Koneksi ke `pypi.org` berhasil (`HTTP 200`), namun kecepatan unduh dari `files.pythonhosted.org` lambat (`~37–82 KB/s`), yang sebelumnya menyebabkan `ReadTimeoutError` pada timeout default pip (15 detik).
- **Global Python:** Tidak dimodifikasi sama sekali; seluruh instalasi dilakukan secara terisolasi di `.venv` dengan verifikasi sertifikat SSL tetap aktif.

### 1.2 Hasil Pemulihan Paket (`.venv`)
Instalasi terisolasi dengan `--timeout 120 --retries 3` berhasil memasang seluruh paket yang dibutuhkan:
- `onnx==1.23.2` (beserta `protobuf==7.36.2`, `ml_dtypes==0.7.0`)
- `onnxscript==0.7.2` (beserta `onnx_ir==1.1.0`)
- `onnxruntime==1.32.0` (beserta `flatbuffers==25.12.19`)
- **Available Execution Providers:** `['AzureExecutionProvider', 'CPUExecutionProvider']`

---

## 2. Real PyTorch-to-ONNX Export & ONNX Runtime CPU Verification

Skrip [`content/level-4-advanced-ai/chapter-37/code/onnx_export_and_runtime_demo.py`](../content/level-4-advanced-ai/chapter-37/code/onnx_export_and_runtime_demo.py) diperbarui dan dieksekusi langsung di `.venv` (`SensorClassifierMLP`: `4 -> 16 (ReLU) -> 3`).

### 2.1 Bukti Eksekusi Nyata
- **Status:** `STATUS: REAL_ONNX_VERIFIED | Dynamic batches (1, 8, 16) & CPUExecutionProvider PASS`
- **Validasi Graf:** `onnx.checker.check_model(onnx_model)` lulus tanpa error (ekspor `torch.onnx.export` dengan `opset_version=17` dan `dynamic_axes` pada dimensi *batch*).
- **Execution Provider:** `CPUExecutionProvider` terkonfirmasi aktif pada `onnxruntime.InferenceSession`.
- **Paritas Bentuk (*Shape Parity*):** Terverifikasi identik `(batch, 3)` untuk *batch* `1`, `8`, dan `16`.
- **Perbandingan Ukuran Berkas:**
  - PyTorch `state_dict` (`.pt`): `3.00 KB`
  - Model ONNX (`.onnx`): `1.27 KB`
- **Paritas Numerik (`batch=8`, FP32):**
  - *Max Absolute Error:* `5.96e-08` (jauh di bawah ambang batas `< 1e-5`)
  - *Mean Absolute Error:* `1.09e-08`
  - *Max Relative Error (epsilon-safe):* `2.37e-06`
- **Benchmark Latensi CPU (10 warm-up, 100 iterasi):**
  - PyTorch Baseline: rata-rata `0.015 ms`, P95 `0.018 ms`
  - ONNX Runtime (`CPUExecutionProvider`): rata-rata `0.017 ms`, P95 `0.020 ms`

### 2.2 Sinkronisasi Materi & Roadmap
- [`content/level-4-advanced-ai/chapter-37/index.md`](../content/level-4-advanced-ai/chapter-37/index.md) Bagian J.3 diperbarui dari `BLOCKED_BY_DEPENDENCY` menjadi hasil verifikasi nyata `REAL_ONNX_VERIFIED`.
- [`src/roadmap/data.ts`](../src/roadmap/data.ts) entri `onnx-edge` pada `TOPIC_ENRICHMENTS` diperbarui untuk mencerminkan status ekspor ONNX & inferensi ONNX Runtime yang sudah terverifikasi.

---

## 3. Verifikasi Cakupan 27 Topik Roadmap Eksternal

Pemindaian langsung terhadap `content/` (modul `index.md`, `practice.md`, `overview.md`, skrip Python `.py`, notebook `.ipynb`, dan slide `deck.json`) menghasilkan matriks cakupan berikut:

| # | Topik Eksternal | Lokasi Utama (Chapter / Track) | Aset Terverifikasi | Status |
|---|---|---|---|---|
| 1 | Mathematics (Linear Algebra, Calculus, Probability, Statistics) | Ch 03–06 | 4 modul, 4 slide, 4 notebook, 27 `.py` (`convex_optimization_demo.py`, `matrix_operations.py`, `bayes_theorem.py`, dll.) | **Lengkap** |
| 2 | Python Ecosystem (NumPy, Pandas, Matplotlib, Scikit-learn) | Ch 07–10 | 4 modul, 4 slide, 4 notebook, 35 `.py` | **Lengkap** |
| 3 | SQL | Ch 07, Ch 08, Ch 36 | 3 modul, 3 slide, 3 notebook, `sql_sqlite_pandas_demo.py` (SQLite + Pandas parity PASS) | **Lengkap** |
| 4 | Classical Search (BFS, DFS, A*, Heuristic) | Ch 02, Ch 04 | 2 modul, 2 slide, 1 notebook, 9 `.py` (`bfs_search.py`, `dfs_search.py`, `astar_search.py`) | **Lengkap** |
| 5 | Convex Optimization | Ch 06, Ch 22 | 2 modul, 2 slide, 2 notebook, `convex_optimization_demo.py` (Hessian & KKT PASS) | **Lengkap** |
| 6 | Supervised ML | Ch 11–16 | 6 modul, 6 slide, 6 notebook, 67 `.py` | **Lengkap** |
| 7 | Unsupervised ML | Ch 17–19 | 3 modul, 3 slide, 3 notebook, 37 `.py` | **Lengkap** |
| 8 | Neural Networks | Ch 21–23 | 3 modul, 3 slide, 3 notebook, 31 `.py` | **Lengkap** |
| 9 | CNN | Ch 25–26 | 2 modul, 2 slide, 2 notebook, 22 `.py` | **Lengkap** |
| 10 | RNN / LSTM / GRU | Ch 27 | 1 modul, 1 slide, 1 notebook, 12 `.py` | **Lengkap** |
| 11 | Transformer | Ch 28 | 1 modul, 1 slide, 1 notebook, 14 `.py` | **Lengkap** |
| 12 | Vision Transformer | Ch 26, Ch 28, Track A | 2 modul + Track A, 2 slide, 2 notebook, `vision_transformer_demo.py` | **Lengkap** |
| 13 | NLP | Ch 24, Ch 29, Track B | 2 modul + Track B, 2 slide, 2 notebook, 21 `.py` | **Lengkap** |
| 14 | LLM | Ch 29, Ch 30, Track B | 2 modul + Track B, 2 slide, 2 notebook, 23 `.py` | **Lengkap** |
| 15 | Computer Vision | Ch 26, Track A | 1 modul + Track A, 1 slide, 1 notebook, 13 `.py` | **Lengkap** |
| 16 | Neural Segmentation | Ch 26, Track A | 1 modul + Track A, 1 slide, 1 notebook, `unet_segmentation_demo.py` (IoU `0.9362`, Dice `0.9666`) | **Lengkap** |
| 17 | Reinforcement Learning | Ch 34–35 | 2 modul, 2 slide, 2 notebook, 33 `.py` | **Lengkap** |
| 18 | DQN | Ch 35, Track E | 1 modul + Track E, 1 slide, 1 notebook, `dqn_gridworld.py` | **Lengkap** |
| 19 | Policy Gradient | Ch 35 | 1 modul, 1 slide, 1 notebook, 18 `.py` | **Lengkap** |
| 20 | Model Serving | Ch 36, Ch 38 | 2 modul, 2 slide, 2 notebook, 35 `.py` | **Lengkap** |
| 21 | ONNX | Ch 36, Ch 37, Track C | 2 modul + Track C, 2 slide, 2 notebook, `onnx_export_and_runtime_demo.py` (`REAL_ONNX_VERIFIED`) | **Lengkap** |
| 22 | Quantization | Ch 37, Track C | 1 modul + Track C, 1 slide, 1 notebook, 19 `.py` | **Lengkap** |
| 23 | MLOps | Ch 38–39 | 2 modul, 2 slide, 2 notebook, 32 `.py` | **Lengkap** |
| 24 | Motion Planning | Track E (Robotics) | Track E (`overview.md`, `practice.md`, `capstone.md`), `rrt_prm_motion_planning.py` | **Lengkap** |
| 25 | Control Systems | Track E (Robotics) | Track E (`overview.md`, `practice.md`, `capstone.md`), `pid_control_simulation.py` | **Lengkap** |
| 26 | Responsible AI | Ch 39–40 | 2 modul, 2 slide, 2 notebook, 26 `.py` | **Lengkap** |
| 27 | R Programming (Optional) | Tidak dimasukkan | Kurikulum berbasis Python (`Python-first`), R hanya disinggung sebagai pembanding ekosistem | **Belum Ada (Opsional)** |

---

## 4. Kesimpulan Integritas Akademik

- **Master Curriculum Terjaga:** Tetap `40 chapter`, `4 level`, `5 specialization tracks`, dan `66 relasi prasyarat/lintas-domain` pada `Interactive Learning Roadmap`.
- **Tidak Ada Klaim Palsu:** Seluruh topik inti AI, ML, DL, RL, Deployment/ONNX, Robotics Control/Motion Planning, dan Responsible AI kini memiliki bukti teori, kode Python teruji, serta sinkronisasi roadmap yang valid.
