"""
analyze_lv1.py
CPU lv1 の盤面ログ（final_work/data/lv1/*.csv のうち eps=0 の 4 条件）から，拡散モデルのパラメータを推定して比べる．

モデル（平均からのずれ u_i = h_i - mean(h)，時間 n = 置いたミノの数）:
    u^{n+1} = u^n + D * (L u^n) - kappa * u^n + eta^n
    モデル1（拡散のみ）     : kappa = 0
    モデル2（拡散＋緩和）   : kappa も推定する．「いちばん低い所に置く」という，隣の列によらない
                              平均へ戻す力（lv1 の評価にある「最大−最小の高さ」の項に当たる）
    L : 離散ラプラシアン（壁はノイマン境界．端の列は隣が1つだけ）
    eta : ノイズ（どのミノがどこに落ちたか）．平均0．列どうしの相関あり．
ライン消去は全部の列を同じだけ下げるので，u には効かない．

やること:
  1. 粗さ W(n) = sqrt(mean_i u_i^2) の時間変化
  2. D（と kappa）を最小二乗法で推定:  Δu = D * Lu - kappa * u + eta
  3. 残差からノイズの共分散 Q を求める
  4. 推定した D, Q でモデルを数値計算（陽解法＋ノイズ）し，粗さを実データと比べる
  5. 定常状態の粗さを理論（離散リアプノフ方程式 C = A C A^T + Q）でも求める

使い方（modeling フォルダで）:  python3 final_work/analysis/analyze_lv1.py
出力: final_work/analysis/fig/*.png, final_work/analysis/summary_lv1.csv
NumPy と matplotlib だけを使う．
"""
import csv
import glob
import json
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
T_STEADY = 50          # これ以降を「定常状態」とみなす（手数）
RNG = np.random.default_rng(0)


# ── 離散ラプラシアン（ノイマン境界）─────────────────────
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


# ── データの読み込み ─────────────────────────────
def load(path):
    """seed ごとに高さの配列 H[n, 10] を返す（n=0 は空の盤面）"""
    games = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            s = int(r["seed"])
            games.setdefault(s, {"h": [], "holes": [], "lines": []})
            games[s]["h"].append([int(r[f"h{c}"]) for c in range(COLS)])
            games[s]["holes"].append(int(r["holes"]))
            games[s]["lines"].append(int(r["lines"]))
    return [
        {"H": np.array(g["h"], float), "holes": np.array(g["holes"]), "lines": np.array(g["lines"])}
        for g in games.values()
    ]


def deviation(H):
    return H - H.mean(axis=1, keepdims=True)


def roughness(U):
    return np.sqrt((U ** 2).mean(axis=1))


# ── D とノイズの推定 ─────────────────────────────
def fit_D(games, relax=False):
    """Δu = D Lu (- kappa u) + eta を全ゲーム・全手でまとめて最小二乗．(D, kappa, Q, R2) を返す"""
    X, Y = [], []
    for g in games:
        U = deviation(g["H"])
        if len(U) < 2:
            continue
        dU = U[1:] - U[:-1]
        LU = U[:-1] @ L.T
        cols = [LU] + ([-U[:-1]] if relax else [])
        X.append(np.stack([c.ravel() for c in cols], axis=1))
        Y.append(dU)
    Xa = np.concatenate(X)
    Ya = np.concatenate(Y)                         # (手の数, 10)
    coef, *_ = np.linalg.lstsq(Xa, Ya.ravel(), rcond=None)
    D = coef[0]
    kappa = coef[1] if relax else 0.0
    resid = (Ya.ravel() - Xa @ coef).reshape(-1, COLS)
    Q = np.cov(resid.T, bias=True)                 # ノイズの共分散（10×10）
    r2 = 1 - (resid ** 2).sum() / (Ya ** 2).sum()  # 決定係数
    return D, kappa, Q, r2


# ── モデルの数値計算（陽解法＋ノイズ）───────────────────
def simulate(D, kappa, Q, steps, runs=200):
    """u^{n+1} = u^n + D L u^n - kappa u^n + eta,  eta ~ N(0, Q)"""
    A = (1 - kappa) * np.eye(COLS) + D * L
    # Q は「和が0」の方向に縮退しているので固有値分解でノイズを作る
    w, V = np.linalg.eigh(Q)
    S = V * np.sqrt(np.clip(w, 0, None))
    u = np.zeros((runs, COLS))
    W = np.zeros((steps + 1, runs))
    for n in range(steps):
        u = u @ A.T + RNG.standard_normal((runs, COLS)) @ S.T
        u -= u.mean(axis=1, keepdims=True)
        W[n + 1] = np.sqrt((u ** 2).mean(axis=1))
    return W


def steady_roughness(D, kappa, Q, iters=5000):
    """離散リアプノフ方程式 C = A C A^T + Q を反復で解き，定常の粗さ sqrt(tr C / N)"""
    A = (1 - kappa) * np.eye(COLS) + D * L
    C = np.zeros_like(Q)
    for _ in range(iters):
        C_new = A @ C @ A.T + Q
        if np.abs(C_new - C).max() < 1e-10:
            C = C_new
            break
        C = C_new
    return np.sqrt(np.trace(C) / COLS), C


# ── 実行 ───────────────────────────────────────
def label_of(path):
    m = json.load(open(path.replace(".csv", ".meta.json")))
    return m["flat"], m["eps"], m


def main():
    # 凸凹の重み flat だけを変えた 4 条件を使う（eps=0．ランダムに置く条件は人の「雑に置く」で調べる）
    files = sorted(glob.glob(os.path.join(DATA, "lv1", "lv1_flat*_eps0.csv")))
    rows = []
    results = {}
    for f in files:
        flat, eps, meta = label_of(f)
        games = load(f)
        D1, _, Q1, r2_1 = fit_D(games, relax=False)
        D, kappa, Q, r2 = fit_D(games, relax=True)
        W_data = [roughness(deviation(g["H"])) for g in games]
        long_games = [w[T_STEADY:] for w in W_data if len(w) > T_STEADY]
        steady = np.concatenate(long_games) if long_games else np.concatenate([w[1:] for w in W_data])
        W_rms_data = np.sqrt((steady ** 2).mean())
        W_th1, _ = steady_roughness(D1, 0.0, Q1)
        W_th, _ = steady_roughness(D, kappa, Q)
        life = np.mean([len(g["H"]) - 1 for g in games])
        holes = np.mean(np.concatenate([g["holes"][1:] for g in games]))
        name = os.path.basename(f).replace(".csv", "")
        results[name] = dict(flat=flat, eps=eps, D1=D1, Q1=Q1, D=D, kappa=kappa, Q=Q, r2=r2,
                             W_data=W_data, W_rms=W_rms_data, W_th1=W_th1, W_th=W_th, life=life)
        rows.append([name, flat, eps, f"{D1:.4f}", f"{W_th1:.3f}", f"{D:.4f}", f"{kappa:.4f}", f"{r2_1:.3f}", f"{r2:.3f}",
                     f"{np.trace(Q) / COLS:.3f}", f"{W_rms_data:.3f}", f"{W_th:.3f}", f"{life:.0f}", f"{holes:.2f}"])
        print(f"{name:20s} [拡散のみ] D={D1:.3f} W={W_th1:.2f} | [拡散+緩和] D={D:.3f} kappa={kappa:.3f} W={W_th:.2f} | "
              f"W(データ)={W_rms_data:.2f}  寿命={life:.0f}手  穴={holes:.2f}")

    header = ["tag", "flat", "eps", "D_diffonly", "W_model_diffonly", "D", "kappa", "R2_diffonly", "R2", "noise_var", "W_data_rms", "W_model", "life", "holes"]
    with open(os.path.join(HERE, "summary_lv1.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(header)
        w.writerows(rows)

    # 図1: flat を変えたときの粗さの時間変化（データ vs モデル）
    flat_runs = sorted([k for k, v in results.items() if v["eps"] == 0], key=lambda k: results[k]["flat"])
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(flat_runs)))
    for c, k in zip(colors, flat_runs):
        v = results[k]
        n_max = 200
        Wd = [w[: n_max + 1] for w in v["W_data"] if len(w) > n_max]
        if Wd:
            ax.plot(np.mean(Wd, axis=0), color=c, lw=1.5, label=f"データ flat={v['flat']}")
        Wm = simulate(v["D"], v["kappa"], v["Q"], n_max)
        ax.plot(Wm.mean(axis=1), color=c, lw=1.2, ls="--", label=f"モデル D={v['D']:.3f}, κ={v['kappa']:.3f}")
    ax.set_xlabel("置いたミノの数 n")
    ax.set_ylabel("粗さ W（高さの標準偏差）")
    ax.set_title("盤面の粗さの時間変化（CPU lv1）")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "roughness_time.png"), dpi=150)

    # 図2: 凸凹の重み flat と推定したパラメータ・粗さ
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    fl = [results[k]["flat"] for k in flat_runs]
    ax[0].plot(fl, [results[k]["D"] for k in flat_runs], "o-", label="拡散係数 D")
    ax[0].plot(fl, [results[k]["kappa"] for k in flat_runs], "s-", label="緩和係数 κ")
    ax[0].set_xlabel("凸凹の重みの倍率 flat")
    ax[0].set_ylabel("推定値")
    ax[0].set_title("重みとパラメータ（拡散＋緩和モデル）")
    ax[0].legend()
    ax[1].plot(fl, [results[k]["W_rms"] for k in flat_runs], "o-", color="k", label="データ")
    ax[1].plot(fl, [results[k]["W_th1"] for k in flat_runs], "^:", label="モデル1：拡散のみ")
    ax[1].plot(fl, [results[k]["W_th"] for k in flat_runs], "s--", label="モデル2：拡散＋緩和")
    ax[1].set_xlabel("凸凹の重みの倍率 flat")
    ax[1].set_ylabel("定常状態の粗さ W")
    ax[1].legend(fontsize=8)
    ax[1].set_title("粗さ：データとモデル")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "D_vs_flat.png"), dpi=150)

    # 図2b: 全条件で，データの粗さとモデルの粗さ
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    wd = [v["W_rms"] for v in results.values()]
    ax.scatter(wd, [v["W_th1"] for v in results.values()], marker="^", label="モデル1：拡散のみ")
    ax.scatter(wd, [v["W_th"] for v in results.values()], marker="s", label="モデル2：拡散＋緩和")
    lim = [0, max(max(wd), max(v["W_th1"] for v in results.values())) * 1.05]
    ax.plot(lim, lim, color="gray", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("データの粗さ W")
    ax.set_ylabel("モデルの粗さ W（定常理論）")
    ax.set_title(f"全{len(results)}条件")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "W_data_vs_model.png"), dpi=150)

    # 図4: 時間平均の地形 <u_i>（左右の偏りがあるか → 移流項の手がかり）
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for c, k in zip(colors, flat_runs):
        U = np.concatenate([deviation(g["H"])[T_STEADY:] for g in load(os.path.join(DATA, "lv1", k + ".csv")) if len(g["H"]) > T_STEADY])
        ax.plot(range(COLS), U.mean(axis=0), "o-", color=c, label=f"flat={results[k]['flat']}")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("列 x")
    ax.set_ylabel("平均からのずれの時間平均 ⟨u⟩")
    ax.set_title("平均的な盤面の形")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "mean_profile.png"), dpi=150)
    print("図:", FIG)


if __name__ == "__main__":
    main()
