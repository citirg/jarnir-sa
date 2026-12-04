"""
surrogate_antena.py -- Model pengganti (surrogate) untuk Tugas Besar Jaringan Nirkabel.

PENTING: ini BUKAN simulasi gelombang-penuh (HFSS/CST). Model ini adalah fungsi
sintetis yang meniru perilaku kualitatif antena MIMO dua elemen dengan isolator
bertipe fragmen pada Li, Chu & Chang, IEEE AWPL 19(8), 2020, agar algoritma
optimasi dapat diuji tanpa perangkat lunak EM.

Variabel desain:
  d   : jarak tepi-ke-tepi dua elemen (mm),      0.8 <= d  <= 3
  l1  : panjang isolator (mm),                   1   <= l1 <= 5
  w1  : lebar isolator (mm),                     d   <= w1 <= d + 4
  B   : matriks biner 10x10 (setengah kiri isolator; kanan = cermin)
"""
import numpy as np

F = 4.78 + 0.04 * np.arange(32)      # 32 titik sampel, 4.78 ... 6.02 GHz
FA, QA = 5.36, 2.8                   # resonansi & faktor-Q radiator (tetap)
EPS_E = 2.9                          # permitivitas efektif
A_MAX = 14.0                         # kedalaman takik maksimum (dB)
K_ETA = 4.0                          # pembagi pembebanan radiator
Q0 = 10.0                            # faktor-Q isolator saat w1 = d

def komponen_terbesar(B):
    """Ukuran komponen logam terbesar yang terhubung-4 (atas/bawah/kiri/kanan)."""
    B = np.asarray(B).reshape(10, 10)
    try:
        from scipy import ndimage
        lab, n = ndimage.label(B)
        return int(np.bincount(lab.ravel())[1:].max()) if n else 0
    except ImportError:
        seen = np.zeros((10, 10), bool); best = 0
        for i in range(10):
            for j in range(10):
                if B[i, j] and not seen[i, j]:
                    stack, size = [(i, j)], 0; seen[i, j] = True
                    while stack:
                        a, b = stack.pop(); size += 1
                        for u, v in ((a+1, b), (a-1, b), (a, b+1), (a, b-1)):
                            if 0 <= u < 10 and 0 <= v < 10 and B[u, v] and not seen[u, v]:
                                seen[u, v] = True; stack.append((u, v))
                    best = max(best, size)
        return best

def fitur(B):
    """rho   = rasio isi logam (semua sel bernilai 1);
       rho_c = rasio sel pada komponen logam terhubung terbesar;
       tau   = fraksi dari 180 pasangan sel bertetangga yang nilainya berbeda."""
    B = np.asarray(B).reshape(10, 10)
    rho = B.sum() / 100.0
    beda = np.sum(B[:, 1:] != B[:, :-1]) + np.sum(B[1:, :] != B[:-1, :])
    return rho, komponen_terbesar(B) / 100.0, beda / 180.0

def sparam(d, l1, w1, B):
    """Kembalikan (S11_dB, S12_dB) pada 32 titik frekuensi F."""
    rho, rho_c, tau = fitur(B)
    # --- pembebanan radiator oleh isolator -> S11
    eta = rho * l1 * w1 / (K_ETA * d)
    fa = FA * (1.0 - 0.03 * eta)
    r = 1.0 + 0.5 * eta
    nu = F / fa - fa / F
    z = r + 1j * QA * nu
    s11 = 20 * np.log10(np.abs((z - 1) / (z + 1)) + 1e-12)
    # --- kopling antarelemen dan takik isolator -> S12
    L = (2 * l1 + w1) * (0.6 + 1.2 * tau)            # panjang lintasan arus (mm)
    fi = 300.0 / (4.0 * L * np.sqrt(EPS_E))          # resonansi seperempat-gelombang (GHz)
    qi = Q0 / (1.0 + (w1 - d))
    nui = F / fi - fi / F
    s12 = -7.0 - 1.5 * d - A_MAX * rho_c / (1.0 + (qi * nui) ** 2)
    return s11, s12

def objektif(d, l1, w1, B):
    """f1, f2 = rata-rata S-parameter terpotong (interpretasi 'max', lihat soal B.4)."""
    s11, s12 = sparam(d, l1, w1, B)
    return float(np.mean(np.maximum(s11, -10.0))), float(np.mean(np.maximum(s12, -15.0)))

def tchebycheff(f, lam=(0.5, 0.5), z=(-10.0, -15.0)):
    return max(lam[0] * abs(f[0] - z[0]), lam[1] * abs(f[1] - z[1]))

if __name__ == "__main__":
    B1 = np.zeros((10, 10), dtype=int)                       # tanpa isolator
    B2 = (np.add.outer(np.arange(10), np.arange(10)) % 2)    # papan catur
    B3 = np.zeros((10, 10), dtype=int); B3[::2, :] = 1       # garis horizontal
    for nama, x in [("U1", (1.0, 2.0, 1.6, B1)), ("U2", (1.0, 2.0, 1.6, B2)),
                    ("U3", (2.0, 3.0, 4.0, B3))]:
        rho, rho_c, tau = fitur(x[3]); f = objektif(*x)
        print(f"{nama}: rho={rho:.2f} rho_c={rho_c:.2f} tau={tau:.4f} f1={f[0]:.4f} f2={f[1]:.4f} g={tchebycheff(f):.4f}")
