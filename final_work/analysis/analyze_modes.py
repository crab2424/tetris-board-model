"""
analyze_modes.py
盤面の地形を，熱方程式（ノイマン境界）の固有モード（コサイン波）に分けて，
モードごとの「戻る速さ（減衰率）γ_k」を求める．

    u_i = Σ_k a_k cos(π k (i + 1/2) / N)      （k = 1, …, N-1）
    a_k^{n+1} = (1 - γ_k) a_k^n + ノイズ        → γ_k を最小二乗で推定

モデルの予測:
    拡散     :  γ_k = D * 4 sin^2(π k / 2N)     （細かい波（k 大）ほど速く平らになる）
    緩和     :  γ_k = κ                        （波の細かさによらない）
    拡散＋緩和:  γ_k = κ + 4 D sin^2(π k / 2N)

使い方（modeling フォルダで）:  python3 final_work/analysis/analyze_modes.py
"""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analyze_lv1 as lv1
from analyze_human import load as load_human, fit

plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "fig")
N = 10
K = np.arange(1, N)
PHI = np.array([np.cos(np.pi * k * (np.arange(N) + 0.5) / N) for k in K])   # (9, 10)
PHI /= np.linalg.norm(PHI, axis=1, keepdims=True)
LAM = 4 * np.sin(np.pi * K / (2 * N)) ** 2                                  # -（ラプラシアンの固有値）


def gamma_k(games):
    num = np.zeros(len(K))
    den = np.zeros(len(K))
    for g in games:
        U = g["H"] - g["H"].mean(axis=1, keepdims=True)
        A = U @ PHI.T                     # モードの振幅 a_k(n)
        a0, a1 = A[:-1], A[1:]
        num += ((a1 - a0) * a0).sum(axis=0)
        den += (a0 * a0).sum(axis=0)
    return -num / den


def main():
    sets = {
        "CPU lv1（標準）": lv1.load(os.path.join(DATA, "lv1", "lv1_flat1_eps0.csv")),
        "CPU lv1（flat×3）": lv1.load(os.path.join(DATA, "lv1", "lv1_flat3_eps0.csv")),
        "人：端開け平積み": [load_human(os.path.join(DATA, "human", "tetlabo-marathon-iwell-9-0.csv"))],
        "人：雑に置く": [load_human(os.path.join(DATA, "human", f"tetlabo-marathon-eps{i}.csv")) for i in (3, 4)],
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (name, games), c in zip(sets.items(), plt.cm.tab10(np.arange(len(sets)))):
        g = gamma_k(games)
        p = fit(games, shape=False)
        # γ_k を直線 κ + D λ_k で当てはめる
        X = np.stack([np.ones_like(LAM), LAM], axis=1)
        (kap, D), *_ = np.linalg.lstsq(X, g, rcond=None)
        print(f"{name:16s} γ_k = " + " ".join(f"{v:.3f}" for v in g) + f"  → 直線: κ={kap:.3f}, D={D:.3f}（モデル2: κ={p['kappa']:.3f}, D={p['D']:.3f}）")
        ax.plot(K, g, "o", color=c, label=name)
        kk = np.linspace(1, N - 1, 100)
        ax.plot(kk, kap + D * 4 * np.sin(np.pi * kk / (2 * N)) ** 2, "-", color=c, lw=0.8)
    kk = np.linspace(1, N - 1, 100)
    ax.plot(kk, 0.05 * 4 * np.sin(np.pi * kk / (2 * N)) ** 2, "k--", lw=1, label="純粋な拡散の形（D=0.05）")
    ax.set_xlabel("モードの番号 k（大きいほど細かい凸凹）")
    ax.set_ylabel("1手あたりの減衰率 γ_k")
    ax.set_title("モードごとの戻る速さ（点：データ，線：κ + 4D sin²(πk/2N)）")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "mode_decay.png"), dpi=150)


if __name__ == "__main__":
    main()
