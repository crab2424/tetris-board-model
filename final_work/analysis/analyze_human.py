"""
analyze_human.py
人のプレイ（リプレイから取り出した final_work/data/human/*.csv）を，CPU lv1 と同じモデルで解析する．

モデル（u_i = h_i - mean(h)，n = 置いたミノの数）:
    モデル2（拡散＋緩和）        : Δu = D L u - κ u + η
    モデル3（拡散＋緩和＋形の項）: Δu = D L u - κ u + b + η
        b_i は列ごとの定数（和は0）．「この列は低く保つ（縦穴）」のような，プレイヤーが狙っている
        盤面の形を表す．定常状態の平均の形は  (D L - κ I) ū + b = 0  の解．
        ⇔  Δu = D L (u - φ) - κ (u - φ) + η  （φ：目標の形）と同じ．

やること:
  1. 条件ごと（ファイル名から）にモデル2・3を推定し，定常の粗さをデータと比べる
  2. レベル（落下速度）帯ごとに D, κ を推定（人は速くなると平らにする余裕が減るか？）
  3. 平均の盤面の形と，モデル3が予測する形を比べる
  4. CPU lv1（標準の重み）と比べる

使い方（modeling フォルダで）:  python3 final_work/analysis/analyze_human.py
"""
import csv
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "fig")
os.makedirs(FIG, exist_ok=True)
COLS = 10
T_STEADY = 20

# ファイル名 → 条件（グループ）
# eps1, eps2 は雑に置こうとしても 6-3積みの癖が残っていたので使わない
GROUPS = {
    "雑に置く": ["tetlabo-marathon-eps3", "tetlabo-marathon-eps4"],
    "6-3積み": ["tetlabo-marathon-iwell-6-3", "tetlabo-marathon-iwell-6-3-Tspin"],
    "端開け平積み": ["tetlabo-marathon-iwell-9-0"],
}
LEVEL_BANDS = [(1, 5), (6, 10), (11, 15)]


def laplacian_matrix(n=COLS):
    L = np.zeros((n, n))
    for i in range(n):
        if i > 0:
            L[i, i - 1] += 1
            L[i, i] -= 1
        if i < n - 1:
            L[i, i + 1] += 1
            L[i, i] -= 1
    return L


L = laplacian_matrix()


def load(path):
    rows = list(csv.DictReader(open(path)))
    H = np.array([[0] * COLS] + [[int(r[f"h{c}"]) for c in range(COLS)] for r in rows], float)
    level = np.array([1] + [int(r["level"]) for r in rows])
    holes = np.array([0] + [int(r["holes"]) for r in rows])
    t = np.array([int(rows[0]["time_ms"])] + [int(r["time_ms"]) for r in rows], float)
    return {"H": H, "level": level, "holes": holes, "t": t - t[0]}


def deviation(H):
    return H - H.mean(axis=1, keepdims=True)


def fit(games, shape=False, mask=None):
    """Δu = D Lu - κ u (+ b) を最小二乗．mask(game) → その遷移を使うかの bool 配列"""
    X, Y = [], []
    for g in games:
        U = deviation(g["H"])
        dU, U0 = U[1:] - U[:-1], U[:-1]
        sel = mask(g) if mask else np.ones(len(dU), bool)
        dU, U0 = dU[sel], U0[sel]
        LU = U0 @ L.T
        m = len(dU)
        cols = [LU.ravel(), -U0.ravel()]
        if shape:
            # b_i（列ごとの定数）．和が0になるよう，列 0〜8 の9個を推定し b_9 = -Σ
            E = np.zeros((m, COLS, COLS - 1))
            for i in range(COLS - 1):
                E[:, i, i] = 1
                E[:, COLS - 1, i] = -1
            cols += [E[:, :, i].ravel() for i in range(COLS - 1)]
        X.append(np.stack(cols, axis=1))
        Y.append(dU)
    Xa, Ya = np.concatenate(X), np.concatenate(Y)
    coef, *_ = np.linalg.lstsq(Xa, Ya.ravel(), rcond=None)
    D, kappa = coef[0], coef[1]
    b = np.zeros(COLS)
    if shape:
        b[:-1] = coef[2:]
        b[-1] = -coef[2:].sum()
    resid = (Ya.ravel() - Xa @ coef).reshape(-1, COLS)
    Q = np.cov(resid.T, bias=True)
    r2 = 1 - (resid ** 2).sum() / (Ya ** 2).sum()
    return dict(D=D, kappa=kappa, b=b, Q=Q, r2=r2)


def steady(p, iters=5000):
    """定常状態: 平均の形 ū と，ゆらぎの共分散 C．粗さ W = sqrt(mean(ū^2) + tr C / N)"""
    M = p["D"] * L - p["kappa"] * np.eye(COLS)
    ubar = np.linalg.lstsq(M, -p["b"], rcond=None)[0]
    ubar -= ubar.mean()
    A = np.eye(COLS) + M
    C = np.zeros((COLS, COLS))
    for _ in range(iters):
        Cn = A @ C @ A.T + p["Q"]
        if np.abs(Cn - C).max() < 1e-10:
            C = Cn
            break
        C = Cn
    W = np.sqrt((ubar ** 2).mean() + np.trace(C) / COLS)
    return ubar, C, W


def data_W(games):
    U = np.concatenate([deviation(g["H"])[T_STEADY:] for g in games])
    return np.sqrt((U ** 2).mean()), U.mean(axis=0)


def main():
    files = {os.path.basename(f)[:-4]: load(f) for f in sorted(glob.glob(os.path.join(DATA, "human", "*.csv")))}
    unknown = [k for k in files if not any(k in v for v in GROUPS.values())]
    if unknown:
        print("使わないファイル:", unknown)

    # CPU lv1（標準の重み）を比べる相手として読む
    import analyze_lv1 as cpu
    cpu_games = cpu.load(os.path.join(DATA, "lv1", "lv1_flat1_eps0.csv"))
    cpu_games = [{"H": g["H"], "holes": g["holes"]} for g in cpu_games]

    results = {}
    print("── 条件ごと ──")
    for gname, keys in list(GROUPS.items()) + [("CPU lv1（標準）", None)]:
        games = cpu_games if keys is None else [files[k] for k in keys if k in files]
        p2 = fit(games, shape=False)
        p3 = fit(games, shape=True)
        _, _, W2 = steady(p2)
        ubar3, _, W3 = steady(p3)
        Wd, ubar_d = data_W(games)
        holes = np.mean(np.concatenate([g["holes"][T_STEADY:] for g in games]))
        meanh = np.mean(np.concatenate([g["H"][T_STEADY:].mean(axis=1) for g in games]))
        results[gname] = dict(p2=p2, p3=p3, W2=W2, W3=W3, Wd=Wd, ubar_d=ubar_d, ubar3=ubar3, holes=holes, meanh=meanh)
        print(f"{gname:14s} 平均の高さ {meanh:5.2f}  穴 {holes:4.2f} | モデル2 D={p2['D']:.3f} κ={p2['kappa']:.3f} W={W2:.2f} "
              f"| モデル3 D={p3['D']:.3f} κ={p3['kappa']:.3f} W={W3:.2f} R2={p3['r2']:.3f} | データ W={Wd:.2f}")

    # レベル帯ごと（人の全ゲーム，形の項あり．形は条件ごとに違うのでグループごとに推定してから平均）
    print("── レベル帯ごと（モデル3）──")
    band_res = {}
    for gname, keys in GROUPS.items():
        games = [files[k] for k in keys if k in files]
        for lo, hi in LEVEL_BANDS:
            p = fit(games, shape=True, mask=lambda g, lo=lo, hi=hi: (g["level"][:-1] >= lo) & (g["level"][:-1] <= hi))
            band_res[(gname, lo)] = p
            print(f"{gname:14s} Lv{lo:2d}-{hi:2d}: D={p['D']:.3f} κ={p['kappa']:.3f}")

    # 1手あたりの時間（レベル帯ごと）
    print("── 1手あたりの時間 ──")
    for lo, hi in LEVEL_BANDS:
        dts = []
        for g in files.values():
            sel = (g["level"][1:] >= lo) & (g["level"][1:] <= hi)
            dts.append(np.diff(g["t"])[sel])
        dts = np.concatenate(dts)
        print(f"Lv{lo:2d}-{hi:2d}: 平均 {dts.mean():.0f} ms/手（{1000 / dts.mean():.2f} 手/秒）")

    # 図5: 平均の盤面の形（データとモデル3）
    names = list(results.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.2), sharey=True)
    for ax, k in zip(axes, names):
        v = results[k]
        ax.bar(range(COLS), v["ubar_d"], color="#9ecae1", label="データ")
        ax.plot(range(COLS), v["ubar3"], "o-", color="#d62728", label="モデル3")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(k, fontsize=10)
        ax.set_xlabel("列 x")
        ax.set_xticks(range(COLS))
    axes[0].set_ylabel("平均からのずれ ⟨u⟩")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "human_mean_profile.png"), dpi=150)

    # 図6: 粗さ（データ・モデル2・モデル3）
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(names))
    ax.bar(x - 0.25, [results[k]["Wd"] for k in names], 0.25, label="データ", color="k")
    ax.bar(x, [results[k]["W2"] for k in names], 0.25, label="モデル2：拡散＋緩和")
    ax.bar(x + 0.25, [results[k]["W3"] for k in names], 0.25, label="モデル3：＋形の項")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("定常状態の粗さ W")
    ax.legend(fontsize=8)
    ax.set_title("人のプレイと CPU：粗さ")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "human_roughness.png"), dpi=150)

    # 図7: レベル帯ごとの D, κ
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for gname in GROUPS:
        xs = [f"{lo}-{hi}" for lo, hi in LEVEL_BANDS]
        ax[0].plot(xs, [band_res[(gname, lo)]["D"] for lo, _ in LEVEL_BANDS], "o-", label=gname)
        ax[1].plot(xs, [band_res[(gname, lo)]["kappa"] for lo, _ in LEVEL_BANDS], "o-", label=gname)
    ax[0].set_title("拡散係数 D")
    ax[1].set_title("緩和係数 κ")
    for a in ax:
        a.set_xlabel("レベル帯")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "human_level_bands.png"), dpi=150)

    # 図8: 盤面の高さの時間変化の例（端開け平積み）
    g = files.get("tetlabo-marathon-iwell-9-0")
    if g is not None:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        im = ax.imshow(g["H"].T, aspect="auto", origin="lower", cmap="viridis", interpolation="nearest")
        ax.set_xlabel("置いたミノの数 n")
        ax.set_ylabel("列 x")
        ax.set_title("列の高さ h(x, n)（人・端開け平積み）")
        fig.colorbar(im, ax=ax, label="高さ")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "human_heatmap_9-0.png"), dpi=150)

    with open(os.path.join(HERE, "summary_human.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["group", "mean_h", "holes", "D2", "kappa2", "W2", "D3", "kappa3", "R2_3", "W3", "W_data", "b"])
        for k, v in results.items():
            w.writerow([k, f"{v['meanh']:.2f}", f"{v['holes']:.2f}", f"{v['p2']['D']:.4f}", f"{v['p2']['kappa']:.4f}", f"{v['W2']:.3f}",
                        f"{v['p3']['D']:.4f}", f"{v['p3']['kappa']:.4f}", f"{v['p3']['r2']:.3f}", f"{v['W3']:.3f}", f"{v['Wd']:.3f}",
                        " ".join(f"{x:.3f}" for x in v["p3"]["b"])])
    print("図:", FIG)


if __name__ == "__main__":
    main()
