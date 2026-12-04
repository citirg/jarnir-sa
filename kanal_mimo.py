"""
kanal_mimo.py -- Kasus lingkungan kanal per kelompok (Tugas Besar Jaringan Nirkabel).

Menilai antena MIMO 2x2 pada level sistem: kehilangan kapasitas terhadap antena
ideal di lingkungan kanal milik kelompok,

    g_env = 1 - C / C_ideal,        C = log2 det(I + (SNR/2) H H^H)

dengan
    H = sqrt(eta) * [ sqrt(K/(K+1)) H_LOS + sqrt(1/(K+1)) R^(1/2) H_w ]
    eta   = rerata_f ( 1 - |S11|^2 - |S12|^2 )            (efisiensi total)
    rho_a = sqrt( rerata_f ECC ),  ECC = (2|S11||S12|)^2 / (1-|S11|^2-|S12|^2)^2
    r     = 1 - (1 - rho_a)(1 - rho_env)                  (korelasi terminal)
    R     = [[1, r], [r, 1]]

Antena ideal: eta = 1, rho_a = 0 (di lingkungan yang sama). Sebanyak 2000 realisasi
kanal dikunci (benih tetap) sehingga evaluasi deterministik. Sama seperti
surrogate_antena.py, ini model pembelajaran, bukan hasil pengukuran.
"""
import numpy as np
from surrogate_antena import sparam

N_REAL = 2000         # jumlah realisasi kanal yang dikunci (1000 + 1000 kembaran antitetik)
BENIH_KANAL = 12345

# kelompok: (nama, K linear [inf = LOS murni], rho_env, SNR dB, sigma shadowing dB,
#            m Nakagami [None = Rayleigh], ukuran: "rata" atau "outage")
KASUS = {
    1: ("LOS murni (ruang bebas)",                 np.inf, 0.0, 20.0, 0.0, None, "rata"),
    2: ("Rician LOS kuat, K = 10 dB",              10.0,   0.0, 20.0, 0.0, None, "rata"),
    3: ("Rician LOS lemah, K = 3 dB",              10**0.3, 0.0, 20.0, 0.0, None, "rata"),
    4: ("Rayleigh i.i.d. (NLOS, hamburan kaya)",   0.0,    0.0, 20.0, 0.0, None, "rata"),
    5: ("Rayleigh berkorelasi (sebaran sudut sempit)", 0.0, 0.7, 20.0, 0.0, None, "rata"),
    6: ("Rayleigh tepi sel, SNR 5 dB",             0.0,    0.0,  5.0, 0.0, None, "outage"),
    7: ("Rayleigh + shadowing log-normal 8 dB",    0.0,    0.0, 15.0, 8.0, None, "outage"),
    8: ("Nakagami-m, m = 2",                       0.0,    0.0, 15.0, 0.0, 2.0,  "outage"),
    9: ("Rician K = 6 dB berkorelasi",             10**0.6, 0.5, 20.0, 0.0, None, "rata"),
   10: ("Rayleigh dekat BS, SNR 30 dB",            0.0,    0.0, 30.0, 0.0, None, "outage"),
}

def antena_ke_sistem(d, l1, w1, B):
    """Kembalikan (eta, rho_a) dari parameter-S model pengganti."""
    s11, s12 = sparam(d, l1, w1, B)
    a2, b2 = 10 ** (s11 / 10), 10 ** (s12 / 10)          # |S11|^2, |S12|^2
    eta_f = np.maximum(1 - a2 - b2, 1e-3)
    ecc_f = 4 * a2 * b2 / eta_f ** 2                     # batas atas (suku sefase)
    return float(eta_f.mean()), float(min(np.sqrt(ecc_f.mean()), 0.99))

class Lingkungan:
    def __init__(self, kelompok):
        (self.nama, self.K, self.rho_env, snr_db, sigma, m, self.ukuran) = KASUS[kelompok]
        rng = np.random.default_rng(BENIH_KANAL)
        n = N_REAL // 2
        fase = lambda: np.exp(1j * rng.uniform(0, 2 * np.pi, (n, 2, 2)))
        if m is None:                                    # Rayleigh
            self.Hw = (rng.normal(size=(n, 2, 2)) + 1j * rng.normal(size=(n, 2, 2))) / np.sqrt(2)
        else:                                            # Nakagami-m, fase seragam
            self.Hw = np.sqrt(rng.gamma(m, 1 / m, (n, 2, 2))) * fase()
        tr, tt = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
        ar = np.stack([np.ones(n), np.exp(1j * tr)], 1)  # LOS: rank-1
        at = np.stack([np.ones(n), np.exp(1j * tt)], 1)
        self.Hlos = ar[:, :, None] * at[:, None, :].conj()
        self.snr = 10 ** ((snr_db + rng.normal(0, sigma, n)) / 10) if sigma > 0 \
            else np.full(n, 10 ** (snr_db / 10))
        # kembaran antitetik: baris kedua H_w dibalik tandanya. Suku silang <h1, h2>
        # saling meniadakan, sehingga daya kanal rata-rata tidak bergantung pada r
        # dan pengaruh korelasi tidak tertutup derau sampel.
        tanda = np.array([1.0, -1.0])[None, :, None]
        self.Hw = np.concatenate([self.Hw, self.Hw * tanda])
        self.Hlos = np.concatenate([self.Hlos, self.Hlos])
        self.snr = np.concatenate([self.snr, self.snr])
        # --- prakomputasi: H = P + a*Q1 + b*Q2, sehingga |H|_F^2 dan det H adalah
        #     polinom derajat 2 dalam (a, b) -> evaluasi cepat
        if np.isinf(self.K):
            c1, c2 = 1.0, 0.0
        else:
            c1, c2 = np.sqrt(self.K / (self.K + 1)), np.sqrt(1 / (self.K + 1))
        P, Q1, Q2 = c1 * self.Hlos, c2 * self.Hw, c2 * self.Hw[:, ::-1, :]
        ip = lambda X, Y: (X.conj() * Y).sum((1, 2)).real
        det = lambda X: X[:, 0, 0] * X[:, 1, 1] - X[:, 0, 1] * X[:, 1, 0]
        mix = lambda X, Y: (X[:, 0, 0] * Y[:, 1, 1] + Y[:, 0, 0] * X[:, 1, 1]
                            - X[:, 0, 1] * Y[:, 1, 0] - Y[:, 0, 1] * X[:, 1, 0])
        self._f = (ip(P, P), ip(Q1, Q1), ip(Q2, Q2), 2 * ip(P, Q1), 2 * ip(P, Q2), 2 * ip(Q1, Q2))
        self._d = (det(P), det(Q1), det(Q2), mix(P, Q1), mix(P, Q2), mix(Q1, Q2))
        self._k10 = N_REAL // 10 - 1                     # indeks kuantil 10%
        self.C_ideal = self.kapasitas(1.0, 0.0)

    def kapasitas(self, eta, rho_a):
        """Kapasitas rata-rata, atau kuantil 10% (nilai terkecil ke-200 dari 2000)."""
        r = 1 - (1 - rho_a) * (1 - self.rho_env)
        a = (np.sqrt(1 + r) + np.sqrt(1 - r)) / 2        # R^(1/2) = [[a, b], [b, a]]
        b = (np.sqrt(1 + r) - np.sqrt(1 - r)) / 2
        f, dd = self._f, self._d
        fro = f[0] + a * a * f[1] + b * b * f[2] + a * f[3] + b * f[4] + a * b * f[5]
        dt = dd[0] + a * a * dd[1] + b * b * dd[2] + a * dd[3] + b * dd[4] + a * b * dd[5]
        g = eta * self.snr / 2                           # det(I+gHH^H) = 1+g|H|_F^2+g^2|det H|^2
        C = np.log2(1 + g * fro + g * g * (dt.real ** 2 + dt.imag ** 2))
        return float(C.mean() if self.ukuran == "rata" else np.partition(C, self._k10)[self._k10])

    def g_env(self, d, l1, w1, B):
        eta, rho_a = antena_ke_sistem(d, l1, w1, B)
        return 1 - self.kapasitas(eta, rho_a) / self.C_ideal

if __name__ == "__main__":
    B0 = np.zeros((10, 10), dtype=int)                   # tanpa isolator, d = 1 mm
    eta, rho = antena_ke_sistem(1.0, 2.0, 1.6, B0)
    print(f"Tanpa isolator (d=1): eta={eta:.4f} rho_a={rho:.4f}")
    for k in KASUS:
        L = Lingkungan(k)
        print(f"K{k}: C_ideal={L.C_ideal:7.4f} bit/s/Hz  g_env(tanpa isolator)={L.g_env(1.0, 2.0, 1.6, B0):.4f}  {L.nama}")
