# jarnir-sa

Kode referensi Tugas Besar mata kuliah **Jaringan Nirkabel** (S1 Informatika, Telkom University):
optimasi isolator antena MIMO strip kompak dengan *Simulated Annealing* (SA), perbandingan
dengan GA dan PSO+BPSO, serta kerangka untuk modifikasi SA.

Paper acuan: Q.-Q. Li, Q.-X. Chu, dan Y.-L. Chang, "Design of Compact High-Isolation MIMO
Antenna With Multiobjective Mixed Optimization Algorithm," *IEEE Antennas and Wireless
Propagation Letters*, vol. 19, no. 8, hlm. 1306-1310, 2020.

> **Catatan penting.** `surrogate_antena.py` dan `kanal_mimo.py` adalah model pembelajaran
> (sintetis). Keduanya bukan simulasi elektromagnetik gelombang-penuh maupun hasil pengukuran
> kanal, dan tidak mereproduksi angka pada paper.

## Isi

| Berkas | Fungsi |
|---|---|
| `surrogate_antena.py` | Model pengganti antena: variabel `d`, `l1`, `w1`, pola biner 10x10 -> `S11`, `S12`, objektif `f1`, `f2` |
| `kanal_mimo.py` | Sepuluh kasus lingkungan kanal (LOS, Rician, Rayleigh, Nakagami-m) dan biaya `g_env = 1 - C/C_ideal` |
| `tubes_reproduce.py` | Eksperimen RS, SA, GA, PSO+BPSO: statistik, uji Wilcoxon, kurva konvergensi, boxplot |
| `msa_contoh_dosen.py` | Contoh modifikasi SA (tetangga adaptif + reheating) |

## Instalasi

```bash
pip install -r requirements.txt
```

## Menjalankan

```bash
python surrogate_antena.py                  # vektor uji U1-U3 evaluator
python kanal_mimo.py                        # C_ideal tiap lingkungan
python tubes_reproduce.py --kelompok 4      # skenario S1 + kasus lingkungan kelompok 4
python tubes_reproduce.py --kelompok 4 --skenario E --runs 5 --budget 2000   # uji cepat
```

Luaran disimpan di `hasil_K<kelompok>/`: `statistik.txt`, `hasil_<skenario>.csv`,
`konvergensi_<skenario>.png`, `boxplot_<skenario>.png`, `desain_terbaik_<skenario>.png`.

## Skenario

- **S1** (umum, sama untuk semua kelompok): `d` bebas pada 0,8-3 mm; biaya Tchebycheff terhadap
  target `S11 <= -10 dB` dan `S12 <= -15 dB`; benih 2026-2055.
- **E** (kasus lingkungan kelompok): `d` dikunci 1 mm; biaya `g_env`; benih `1000k ... 1000k+29`.

| Kelompok | Lingkungan | Parameter | SNR | Ukuran kapasitas |
|---|---|---|---|---|
| 1 | LOS murni (ruang bebas) | K -> inf | 20 dB | rata-rata |
| 2 | Rician, LOS kuat | K = 10 dB | 20 dB | rata-rata |
| 3 | Rician, LOS lemah | K = 3 dB | 20 dB | rata-rata |
| 4 | Rayleigh i.i.d. | K = 0 | 20 dB | rata-rata |
| 5 | Rayleigh berkorelasi | rho_env = 0,7 | 20 dB | rata-rata |
| 6 | Rayleigh di tepi sel | K = 0 | 5 dB | outage 10% |
| 7 | Rayleigh + shadowing log-normal | sigma = 8 dB | 15 dB | outage 10% |
| 8 | Nakagami-m | m = 2 | 15 dB | outage 10% |
| 9 | Rician berkorelasi | K = 6 dB, rho_env = 0,5 | 20 dB | rata-rata |
| 10 | Rayleigh dekat BS | K = 0 | 30 dB | outage 10% |

## Menambah modifikasi SA

Tulis fungsi yang hanya memanggil `prob.cost(x)` dan memakai tepat anggaran evaluasi yang
diberikan, lalu daftarkan di kamus `ALGOS` pada `tubes_reproduce.py`:

```python
def xsa(prob, budget, rng):
    x = prob.random(rng); fx = prob.cost(x)
    while not prob.habis:
        ...

ALGOS["xSA"] = xsa
```

`msa_contoh_dosen.py` adalah contoh yang sudah terdaftar otomatis sebagai `mSA`.
