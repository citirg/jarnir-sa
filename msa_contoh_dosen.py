"""
msa_contoh_dosen.py -- CONTOH modifikasi SA (referensi dosen; jangan dibagikan
bila mahasiswa diminta merancang modifikasinya sendiri).

mSA = SA + dua modifikasi:
  (1) tetangga adaptif: jumlah bit yang dibalik dan simpangan Gauss mengecil
      mengikuti suhu (eksplorasi lebar di awal, penghalusan di akhir);
  (2) reheating: bila L tingkat suhu berturut-turut tanpa perbaikan solusi
      terbaik, kembali ke solusi terbaik dan naikkan suhu.
"""
import numpy as np

def msa(prob, budget, rng, T0=1.0, alpha=0.95, Tstop=1e-3, M=50, m_max=4, L=40, panas=0.02):
    x = prob.random(rng); fx = prob.cost(x); T = T0
    xb, fb, macet = x, fx, 0
    while not prob.habis:
        skala = np.sqrt(T / T0)
        m = max(1, int(round(m_max * skala)))
        sigma = np.maximum(np.array([0.15, 0.3, 0.3]) * 3 * skala, [0.02, 0.04, 0.04])
        membaik = False
        for _ in range(M):
            c, B = x
            if rng.random() < 0.5:
                B = B.copy(); B[rng.choice(100, m, replace=False)] ^= 1
            else:
                c = prob.repair(c + rng.normal(0, sigma))
            y = (c, B); fy = prob.cost(y)
            if fy <= fx or rng.random() < np.exp(-(fy - fx) / T):
                x, fx = y, fy
            if fx < fb:
                xb, fb, membaik = x, fx, True
        macet = 0 if membaik else macet + 1
        T = max(T * alpha, Tstop)
        if macet >= L and fb > 0:              # reheating dari solusi terbaik
            x, fx, T, macet = xb, fb, panas * T0, 0
