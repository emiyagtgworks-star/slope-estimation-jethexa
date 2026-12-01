# Estimasi Sudut Kemiringan Berbasis Depth Point Cloud dan RANSAC pada Hexapod JetHexa (ROS)

Capstone RET701, Politeknik Negeri Batam. Ruang lingkup: **vision** (estimasi sudut). Gerak/gait bukan bagian repo ini.

Kamera depth Orbbec DaBai DCW → ROI → point cloud → bidang RANSAC → sudut θ, dijalankan sebagai node ROS (Melodic) di Jetson Nano pada robot Hiwonder JetHexa.

## Alur per frame
depth (uint16, mm) → ROI (kolom tengah 38–62%, naik dari bawah) → titik 3D (0,3–3,0 m) → RANSAC (ambang 0,01 m, 3 titik, 1000 iterasi) → `θ_raw = atan2(−nz, −ny)` → `θ = θ_raw − θ0` (θ0 = sudut mentah lantai kosong, 30 frame) → rata-rata 3 frame valid → `/slope/angle`.

Topik: `/slope/angle`, `/slope/angle_frame`, `/slope/info` (`[sudut, sudut_frame, mentah, inlier %, titik, waktu hitung ms, latensi ms, valid]`), plus `/slope/viz/*` untuk RViz.

## Struktur repo
| Folder | Isi |
|---|---|
| `program/` | Program di robot: `slope_node_robot.py`, `slope_core.py`, `slope_demo_robot.py` (+ RViz), `pemandu_papan.py`, `slope_robot.rviz`, `demo_robot.sh` |
| `analisis/` | Skrip pembuat gambar dan statistik (path di dalam skrip perlu disesuaikan) |
| `hasil/papan_triplek/` | CSV tiap sudut, offset awal/akhir, log kalibrasi, ringkasan statistik |
| `hasil/tangga_sar/` | CSV tangga SAR (sesi 3), offset awal/akhir |
| `gambar/` | Depth, ROI, point cloud, bidang RANSAC, mentah vs koreksi, grafik hasil |
| `docs/` | Turunan rumus sudut acuan papan |

## Hasil ringkas
**Papan triplek** (robot di atas kardus, kamera ±35 cm, tepi bawah papan 45–55 cm dari lensa; 6 sudut × 5 ulangan × 10 frame, N = 30)

| MAE | RMSE | Galat maks | Bias | SD antar ulangan |
|---|---|---|---|---|
| 0,48° | 0,55° | 1,00° | −0,48° | 0,04–0,11° |

Batas yang ditetapkan: MAE ≤ 2,0°, RMSE ≤ 2,5°, galat maks ≤ 3,5° (terpenuhi). Offset awal −4,567°, akhir −4,445° (drift 0,12°). Waktu hitung 149 ms/frame, latensi 259 ms saat RViz berjalan di Jetson yang sama (target ≤ 200 ms belum tercapai).

**Tangga SAR** (10 ulangan × 10 frame + cek-balik): rata-rata terkoreksi 29,29° terhadap acuan 29,9° → galat −0,61°, SD antar ulangan 0,04°, inlier 90,6%. Hasil eksploratif.

## Cara pakai (di robot, folder `~/uji_beb`)
```
python slope_node_robot.py --kalibrasi 30 --offset-file hasil/offset.txt   # robot di lantai datar
python slope_node_robot.py --offset-file hasil/offset.txt                   # jalan terus (publish ke ROS)
bash demo_robot.sh          # node demo + visualisasi;  bash demo_robot.sh rviz  (terminal lain)
python pemandu_papan.py --H 25.1 --L 58 --offset-file hasil/offset.txt --out hasil/papan25.csv
```
Detail opsi ada di bagian atas tiap file (`--help`). Node `slope_estimator` dipakai bersama oleh `slope_node_robot.py` dan `slope_demo_robot.py`, jadi keduanya tidak boleh berjalan bersamaan.

## Catatan data (baca sebelum memakai angka)
- Kolom `sudut_ref_deg` dan `error_deg` di CSV papan memakai acuan cepat `asin(H/L)` dari pemandu. Hasil di tabel/laporan memakai acuan eksak (lihat `docs/rumus_acuan.md`), sehingga MAE di laporan 0,48° (dengan acuan pemandu: 0,28°).
- `papan2_10.csv` memuat 20 frame ulangan 99 yang tersimpan di file yang salah (milik sudut 15°); dikeluarkan dari analisis.
- `data_tangga3.csv` menyimpan acuan lama 30,30°; acuan final dari pembimbing 29,9° (galat −0,61° terhadap 29,9°, −1,01° terhadap 30,3°).
- Tangga SAR milik tim SAR, bagian atas dan bawah sedikit berbeda sudut. Papan bening tidak terbaca kamera depth (harus buram/matte).
- Uji dilakukan dengan robot diam di dalam ruangan; belum diuji saat robot berjalan atau di lantai tanpa kardus.
- Data mentah depth (`.npy`) tidak disertakan karena besar.

## Keterbatasan
Satu papan dan satu tangga; ulangan adalah pengukuran berulang pada setup yang sama (bukan sampel independen); penyebab bias negatif ±0,5° belum dipisahkan (parameter lensa, offset lantai, atau acuan).
