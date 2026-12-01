# Rumus sudut acuan papan

Papan panjang **L**, tebal **t**, ujung bawah di lantai, ujung atas diangkat. Yang diukur dengan meteran:
**a** = tinggi sisi atas ujung atas papan dari lantai (a = H + t).

1. Tinggi ujung atas: `a = L sin θ + t cos θ`
2. Gabung dengan identitas jumlah sudut (tan φ = t/L): `a = D sin(θ + φ)`, `D = √(L² + t²)`
3. Balik: **`θ = arcsin(a / √(L² + t²)) − arctan(t / L)`**

Sumber: trigonometri dasar (turunan sendiri dari geometri papan, bukan dari paper).

Contoh (L = 58 cm, t = 1,7 cm, H = 25,1 cm): a = 26,8 → arcsin(26,8/58,025) = 27,51° → 27,51° − 1,68° = **25,83°**.

Pemandu (`program/pemandu_papan.py`) memakai pendekatan `asin(H/L)` dengan H = a − t sebagai acuan cepat di terminal
(selisih 0,03° pada 10° sampai 0,48° pada 39°). Analisis memakai rumus eksak di atas.

Pengecekan: kasus batas (t = 0 → arcsin(a/L)), cek balik numerik (selisih < 0,001 cm), pembanding clinometer HP.
