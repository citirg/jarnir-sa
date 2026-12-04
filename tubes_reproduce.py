"""
tubes_reproduce.py -- Kode referensi Tugas Besar Jaringan Nirkabel.

Mereproduksi eksperimen pembanding pada model pengganti antena MIMO strip
(surrogate_antena.py): Random Search (RS), Simulated Annealing (SA),
Genetic Algorithm (GA), dan PSO+BPSO, dengan anggaran evaluasi yang sama.

Pemakaian:
    python tubes_reproduce.py --kelompok 4          # S1 + kasus lingkungan kelompok 4
    python tubes_reproduce.py --kelompok 4 --skenario E --runs 5 --budget 2000
    python tubes_reproduce.py --kelompok 4 --algos SA GA

Skenario:
    S1 : skenario umum (sama untuk semua kelompok). d bebas pada [0.8, 3] mm,
         biaya = Tchebycheff g(x | lambda, z*) terhadap target S11 <= -10 dB dan
         S12 <= -15 dB. Benih 2026, 2027, ...
    E  : kasus lingkungan kanal milik kelompok (kanal_mimo.py). d dikunci 1 mm
         (antena kompak seperti pada paper), biaya = g_env = 1 - C/C_ideal.
         Benih 1000*kelompok, 1000*kelompok + 1, ...

Luaran (folder hasil_K<kelompok>/): hasil_<skenario>.csv, statistik.txt,
konvergensi_<skenario>.png, boxplot_<skenario>.png, desain_terbaik_<skenario>.png

Menambah algoritma sendiri (mis. modifikasi SA): tulis fungsi
    def algoritmaku(prob, budget, rng) -> None
yang hanya memanggil prob.cost(x), lalu daftarkan di kamus ALGOS.
"""
import argparse, os
import numpy as np
from surrogate_antena import objektif, sparam, tchebycheff, F
from kanal_mimo import Lingkungan, antena_ke_sistem

# ---------------------------------------------------------------- masalah
class Problem:
    """Membungkus evaluator, menghitung evaluasi, dan mencatat kurva konvergensi.
    Solusi x = (c, B): c = [d, l1, w1] (float), B = vektor 100 bit."""
    def __init__(self, d_fix=None, budget=6750, lingkungan=None):
        self.d_fix, self.budget, self.lingkungan = d_fix, budget, lingkungan
        self.n, self.best, self.xbest = 0, np.inf, None
        self.hist = np.empty(budget)

    def repair(self, c):
        c = np.array(c, dtype=float)
        c[0] = self.d_fix if self.d_fix is not None else np.clip(c[0], 0.8, 3.0)
        c[1] = np.clip(c[1], 1.0, 5.0)
        c[2] = np.clip(c[2], c[0], c[0] + 4.0)      # batas w1 bergantung pada d
        return c

    def random(self, rng):
        d = rng.uniform(0.8, 3.0)
        c = self.repair([d, rng.uniform(1, 5), rng.uniform(d, d + 4)])
        if self.d_fix is not None:
            c[2] = rng.uniform(c[0], c[0] + 4)
        return c, rng.integers(0, 2, 100)

    @property
    def habis(self):
        return self.n >= self.budget

    def cost(self, x):
        """Setiap panggilan = 1 evaluasi. Tanpa lingkungan: Tchebycheff
        g(x | lambda=(0.5,0.5), z*=(-10,-15)); dengan lingkungan: g_env = 1 - C/C_ideal."""
        if self.habis:
            return np.inf
        c, B = x
        if self.lingkungan is None:
            g = tchebycheff(objektif(c[0], c[1], c[2], B))
        else:
            g = self.lingkungan.g_env(c[0], c[1], c[2], B)
        if g < self.best:
            self.best, self.xbest = g, (c.copy(), B.copy())
        self.hist[self.n] = self.best
        self.n += 1
        return g

# ---------------------------------------------------------------- algoritma
def random_search(prob, budget, rng):
    while not prob.habis:
        prob.cost(prob.random(rng))

def tetangga(prob, x, rng, m=1, sigma=(0.15, 0.3, 0.3)):
    """Operator tetangga campuran: balik m bit ATAU gangguan Gauss + repair."""
    c, B = x
    if rng.random() < 0.5:
        B = B.copy(); B[rng.choice(100, m, replace=False)] ^= 1
    else:
        c = prob.repair(c + rng.normal(0, sigma))
    return c, B

def simulated_annealing(prob, budget, rng, T0=1.0, alpha=0.95, Tstop=1e-3, M=50, m=1):
    x = prob.random(rng); fx = prob.cost(x); T = T0
    while not prob.habis:
        for _ in range(M):
            y = tetangga(prob, x, rng, m); fy = prob.cost(y)
            if fy <= fx or rng.random() < np.exp(-(fy - fx) / T):   # Metropolis
                x, fx = y, fy
        T = max(T * alpha, Tstop)                                    # geometrik

def genetic_algorithm(prob, budget, rng, npop=50, pc=0.9, pm_bit=0.01, pm_c=0.2, elit=2):
    pop = [prob.random(rng) for _ in range(npop)]
    fit = np.array([prob.cost(x) for x in pop])
    def turnamen():
        i, j = rng.integers(0, npop, 2)
        return pop[i] if fit[i] < fit[j] else pop[j]
    while not prob.habis:
        urut = np.argsort(fit)
        anak = [pop[i] for i in urut[:elit]]; fanak = [fit[i] for i in urut[:elit]]
        while len(anak) < npop and not prob.habis:
            (c1, B1), (c2, B2) = turnamen(), turnamen()
            if rng.random() < pc:
                mask = rng.integers(0, 2, 100).astype(bool)          # uniform crossover
                B = np.where(mask, B1, B2)
                a = rng.random(3); c = a * c1 + (1 - a) * c2         # aritmetik
            else:
                B, c = B1.copy(), c1.copy()
            B = B ^ (rng.random(100) < pm_bit)                       # mutasi bit
            if rng.random() < pm_c:
                c = c + rng.normal(0, (0.15, 0.3, 0.3))              # mutasi Gauss
            x = (prob.repair(c), B.astype(int))
            anak.append(x); fanak.append(prob.cost(x))
        pop, fit = anak, np.array(fanak)

def pso_bpso(prob, budget, rng, npart=30, w=0.7, c1=1.5, c2=1.5, vmax_b=4.0):
    """PSO (bagian kontinu) + BPSO Kennedy-Eberhart 1997 (bagian biner), topologi gbest."""
    X = [prob.random(rng) for _ in range(npart)]
    C = np.array([x[0] for x in X]); B = np.array([x[1] for x in X])
    Vc = np.zeros_like(C); Vb = rng.uniform(-1, 1, B.shape)
    f = np.array([prob.cost((C[i], B[i])) for i in range(npart)])
    Pc, Pb, pf = C.copy(), B.copy(), f.copy()
    while not prob.habis:
        g = int(np.argmin(pf))
        for i in range(npart):
            if prob.habis: break
            r1, r2 = rng.random(3), rng.random(3)
            Vc[i] = w * Vc[i] + c1 * r1 * (Pc[i] - C[i]) + c2 * r2 * (Pc[g] - C[i])
            C[i] = prob.repair(C[i] + Vc[i])
            r1, r2 = rng.random(100), rng.random(100)
            Vb[i] = np.clip(w * Vb[i] + c1 * r1 * (Pb[i] - B[i]) + c2 * r2 * (Pb[g] - B[i]),
                            -vmax_b, vmax_b)
            B[i] = (rng.random(100) < 1 / (1 + np.exp(-Vb[i]))).astype(int)
            f[i] = prob.cost((C[i], B[i]))
            if f[i] < pf[i]:
                pf[i], Pc[i], Pb[i] = f[i], C[i].copy(), B[i].copy()

ALGOS = {"RS": random_search, "SA": simulated_annealing,
         "GA": genetic_algorithm, "PSO": pso_bpso}
try:                                   # modifikasi SA (opsional, berkas terpisah)
    from msa_contoh_dosen import msa
    ALGOS["mSA"] = msa
except ImportError:
    pass

# ---------------------------------------------------------------- eksperimen
def jalankan(algos, skenario, runs, budget, kelompok):
    if skenario == "S1":
        d_fix, ling, seed0 = None, None, 2026
    else:
        d_fix, ling, seed0 = 1.0, Lingkungan(kelompok), 1000 * kelompok
    hasil = {}
    for a in algos:
        final, hist, xb = [], [], []
        for r in range(runs):
            prob = Problem(d_fix, budget, ling)
            ALGOS[a](prob, budget, np.random.default_rng(seed0 + r))
            assert prob.n == budget, f"{a}: memakai {prob.n} evaluasi, seharusnya {budget}"
            final.append(prob.best); hist.append(prob.hist.copy()); xb.append(prob.xbest)
        hasil[a] = dict(final=np.array(final), hist=np.array(hist), xbest=xb)
        print(f"  {skenario} {a:4s} selesai: rerata g = {np.mean(final):.4f}")
    return hasil, ling

def statistik(hasil, skenario, ling=None, eps=1e-9):
    from scipy.stats import ranksums
    brs = [f"Skenario {skenario}" + (f" -- {ling.nama}; C_ideal = {ling.C_ideal:.4f} bit/s/Hz "
                                     f"({'rata-rata' if ling.ukuran == 'rata' else 'outage 10%'})" if ling else ""),
           f"{'Algo':5s} {'terbaik':>9s} {'median':>9s} {'rerata':>9s} {'std':>9s} {'terburuk':>9s} "
           f"{'sukses%':>8s} {'eval->g=0':>10s}"]
    for a, h in hasil.items():
        v = h["final"]; ok = v < eps
        first = [int(np.argmax(hh < eps)) + 1 for hh, o in zip(h["hist"], ok) if o]
        ev = f"{np.mean(first):10.0f}" if first else f"{'-':>10s}"
        brs.append(f"{a:5s} {v.min():9.4f} {np.median(v):9.4f} {v.mean():9.4f} {v.std(ddof=1):9.4f} "
                   f"{v.max():9.4f} {100 * ok.mean():8.1f} {ev}")
    if ling:
        brs.append("Desain terbaik tiap algoritma (g terkecil dari semua ulangan):")
        for a, h in hasil.items():
            c, B = h["xbest"][int(np.argmin(h["final"]))]
            eta, rho_a = antena_ke_sistem(c[0], c[1], c[2], B)
            brs.append(f"  {a:4s}: l1={c[1]:.2f} w1={c[2]:.2f} eta={eta:.4f} rho_a={rho_a:.4f} "
                       f"C={ling.kapasitas(eta, rho_a):.4f} bit/s/Hz")
    if "SA" in hasil:
        brs.append("Uji Wilcoxon rank-sum terhadap SA (dua sisi):")
        for a, h in hasil.items():
            if a != "SA":
                p = ranksums(hasil["SA"]["final"], h["final"]).pvalue
                brs.append(f"  SA vs {a:4s}: p = {p:.3e}  ({'berbeda nyata' if p < 0.05 else 'tidak berbeda nyata'} pada 5%)")
    return "\n".join(brs)

def gambar(hasil, skenario, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for a, h in hasil.items():
        ax.plot(np.arange(1, h["hist"].shape[1] + 1), h["hist"].mean(0) + 1e-6, label=a)
    ax.set(xscale="log", yscale="log", xlabel="jumlah evaluasi",
           ylabel="rerata g terbaik (+1e-6)", title=f"Konvergensi, skenario {skenario}")
    ax.grid(alpha=.3, which="both"); ax.legend(); fig.tight_layout()
    fig.savefig(f"{out}/konvergensi_{skenario}.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.boxplot([h["final"] for h in hasil.values()]); ax.set_xticklabels(list(hasil.keys()))
    ax.set(ylabel="g akhir", title=f"Sebaran hasil akhir, skenario {skenario}"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/boxplot_{skenario}.png", dpi=200); plt.close(fig)

    a = min(hasil, key=lambda k: hasil[k]["final"].min())       # desain terbaik
    c, B = hasil[a]["xbest"][int(np.argmin(hasil[a]["final"]))]
    s11, s12 = sparam(c[0], c[1], c[2], B)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    a1.plot(F, s11, label="$S_{11}$"); a1.plot(F, s12, label="$S_{12}$")
    a1.axhline(-10, ls="--", c="gray", lw=.8); a1.axhline(-15, ls=":", c="gray", lw=.8)
    a1.set(xlabel="frekuensi (GHz)", ylabel="dB",
           title=f"{a}: d={c[0]:.2f}, l1={c[1]:.2f}, w1={c[2]:.2f} mm"); a1.legend(); a1.grid(alpha=.3)
    Bm = B.reshape(10, 10); a2.imshow(np.hstack([Bm, Bm[:, ::-1]]), cmap="gray_r")
    a2.set(title="pola isolator (20x10, dicerminkan)", xticks=[], yticks=[])
    fig.tight_layout(); fig.savefig(f"{out}/desain_terbaik_{skenario}.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--budget", type=int, default=6750)
    ap.add_argument("--algos", nargs="+", default=list(ALGOS))
    ap.add_argument("--skenario", nargs="+", default=["S1", "E"], choices=["S1", "E"])
    ap.add_argument("--kelompok", type=int, required=True, choices=range(1, 11))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); a.out = a.out or f"hasil_K{a.kelompok}"; os.makedirs(a.out, exist_ok=True)
    teks = [f"kelompok={a.kelompok} runs={a.runs} budget={a.budget}"]
    for s in a.skenario:
        h, ling = jalankan(a.algos, s, a.runs, a.budget, a.kelompok)
        np.savetxt(f"{a.out}/hasil_{s}.csv", np.column_stack([h[k]["final"] for k in h]),
                   delimiter=",", header=",".join(h), comments="", fmt="%.6f")
        teks.append(statistik(h, s, ling)); gambar(h, s, a.out)
    open(f"{a.out}/statistik.txt", "w").write("\n\n".join(teks) + "\n")
    print("\n" + "\n\n".join(teks))
