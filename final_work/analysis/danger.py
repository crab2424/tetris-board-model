"""
danger.py
「危険度」の指標をモデル3から作り，ログで確かめる．知らせ方（色の決まり）もログに当てはめて確かめる．

モデル3:  u^{n+1} = A u^n + b + η,   A = I + D L - κ I,   η ~ (平均0, 共分散 Q)
    目標の形  φ = 定常状態の平均の形（A φ + b = φ）．b = φ - Aφ で書き直せる．
    平均の高さ h̄ は 1 手ごとにランダムに変わる（ラインを消すと下がる）: h̄^{n+1} = h̄^n + ξ，ξ ~ (0, s^2)

指標1：ずれの大きさ   E = |u - φ|^2 / tr(C∞)
        C∞ は定常状態のゆらぎの共分散．ふだんの盤面なら E ≈ 1．大きいほど「いつもの形から崩れている」．
指標2：K 手先の最大の高さの予測（モンテカルロ）
        今の盤面から S 通りの未来を K 手ぶんモデルで動かし，最大の高さ max_i (h̄ + u_i) の分布を作る．
        危険度 = その 90% 点 / 20（20 で天井）．
        比べるもの：(a) 今の最大の高さのまま，(b) ノイズなしでモデルを動かした予測（平均の形への戻りだけ）．
知らせ方：余裕 m = floor(20 − 90% 点)（0〜20）と E から色を決める．
        赤の点滅 m ≤ 1，赤 m ≤ 3，黄 E ≥ 2，緑 それ以外（上ほど優先）．

使い方（modeling フォルダで）:  python3 final_work/analysis/danger.py   （CPU 数秒）
出力: fig/danger_forecast.png, fig/danger_E_holes.png, summary_danger.csv, summary_colors.csv
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_human import load as load_human, fit, steady, deviation, L, COLS, T_STEADY

plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIG = os.path.join(HERE, "fig")
K = 5            # 何手先を予測するか
S = 200          # モンテカルロの本数
Q_LEVEL = 0.9    # 危険度に使う分位点
ROWS = 20
E_FORM, WARN_MARGIN, ALERT_MARGIN = 2.0, 3, 1   # 色のしきい値
COLORS = ["緑", "黄", "赤", "赤の点滅"]


def hum(*names):
    return [load_human(os.path.join(DATA, "human", f"tetlabo-marathon-{n}.csv")) for n in names]


# パラメータの組（人のプレイの型ごと．知らせる相手は遊んでいる人なので CPU は入れない）
SETS = {
    "EPS": ("人：雑に置く", lambda: hum("eps3", "eps4")),
    "W63": ("人：6-3積み", lambda: hum("iwell-6-3", "iwell-6-3-Tspin")),
    "W90": ("人：端開け平積み", lambda: hum("iwell-9-0")),
}


def model(p, games):
    A = np.eye(COLS) + p["D"] * L - p["kappa"] * np.eye(COLS)
    phi, Cinf, _ = steady(p)
    w, V = np.linalg.eigh(p["Q"])                  # Q は和が0の方向に退化しているので固有値分解で G を作る
    G = V @ np.diag(np.sqrt(np.clip(w, 0, None)))
    dh = np.concatenate([np.diff(g["H"].mean(axis=1))[T_STEADY:] for g in games])
    return dict(A=A, phi=phi, G=G, trC=np.trace(Cinf), s_h=dh.std(),
                hbar=np.mean(np.concatenate([g["H"][T_STEADY:].mean(axis=1) for g in games])))


def forecast(H, m, rng):
    """すべての手 n について，K 手先の最大の高さ（ノイズなし予測，MC 平均，MC の 90% 点）と E"""
    T = len(H)
    hb = H.mean(axis=1)
    e = deviation(H) - m["phi"]
    E = (e ** 2).sum(axis=1) / m["trC"]
    det = e.copy()
    for _ in range(K):
        det = det @ m["A"].T
    det_max = (hb[:, None] + m["phi"] + det).max(axis=1)
    Ue = np.repeat(e[:, None, :], S, axis=1)       # (T, S, N)
    HB = np.repeat(hb[:, None], S, axis=1)
    for _ in range(K):
        Ue = Ue @ m["A"].T + rng.standard_normal((T, S, COLS)) @ m["G"].T
        HB = HB + m["s_h"] * rng.standard_normal((T, S))
    mx = (HB[:, :, None] + m["phi"] + Ue).max(axis=2)
    return E, det_max, mx.mean(axis=1), np.quantile(mx, Q_LEVEL, axis=1)


def evaluate(games, m, rng):
    out = {k: [] for k in ("act", "pers", "det", "mc", "q", "E", "dholes")}
    for g in games:
        H = g["H"]
        E, det, mc, q = forecast(H, m, rng)
        n = len(H) - K
        s = slice(T_STEADY, n)
        out["act"].append(H[K:].max(axis=1)[T_STEADY:])
        out["pers"].append(H.max(axis=1)[s])
        out["det"].append(det[s])
        out["mc"].append(mc[s])
        out["q"].append(q[s])
        out["E"].append(E[s])
        ho = g["holes"]
        out["dholes"].append((ho[np.minimum(np.arange(len(H)) + 10, len(H) - 1)] - ho)[s])
    o = {k: np.concatenate(v) for k, v in out.items()}
    rmse = lambda x: np.sqrt(((x - o["act"]) ** 2).mean())
    o.update(rmse_pers=rmse(o["pers"]), rmse_det=rmse(o["det"]), rmse_mc=rmse(o["mc"]), cover=(o["act"] <= o["q"]).mean())
    return o


def colors(r):
    """余裕 m と E から色（0 緑，1 黄，2 赤，3 赤の点滅）を決める"""
    m = np.clip(np.floor(ROWS - r["q"]), 0, ROWS)
    c = np.where(r["E"] >= E_FORM, 1, 0)
    c = np.where(m <= WARN_MARGIN, 2, c)
    return np.where(m <= ALERT_MARGIN, 3, c)


def main():
    rng = np.random.default_rng(0)
    models, fits, res, data, rows = {}, {}, {}, {}, []
    for key, (label, loader) in SETS.items():
        games = loader()
        p = fit(games, shape=True)
        m = model(p, games)
        r = evaluate(games, m, rng)
        models[key], fits[key], res[key], data[key] = m, p, r, games
        hi = r["E"] >= np.quantile(r["E"], 0.8)   # E の上位 20%
        dh_hi, dh_lo = r["dholes"][hi].mean(), r["dholes"][~hi].mean()
        print(f"{key} {label:14s} D={p['D']:.3f} κ={p['kappa']:.3f} s_h={m['s_h']:.2f} | {K}手先の最大の高さ RMSE: "
              f"今のまま {r['rmse_pers']:.2f}，ノイズなし {r['rmse_det']:.2f}，MC 平均 {r['rmse_mc']:.2f}，"
              f"90%点に入る割合 {r['cover']:.2f} | E 平均 {r['E'].mean():.2f}，10手で増える穴 E上位20% {dh_hi:+.2f} / 残り {dh_lo:+.2f}")
        rows.append([key, label, f"{p['D']:.4f}", f"{p['kappa']:.4f}", f"{m['s_h']:.3f}", f"{r['rmse_pers']:.3f}",
                     f"{r['rmse_det']:.3f}", f"{r['rmse_mc']:.3f}", f"{r['cover']:.3f}", f"{r['E'].mean():.3f}",
                     f"{dh_hi:.3f}", f"{dh_lo:.3f}"])

    with open(os.path.join(HERE, "summary_danger.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["set", "label", "D", "kappa", "s_h", "rmse_persist", "rmse_det", "rmse_mc", "cover_q90", "E_mean",
                    "dholes10_Etop20", "dholes10_rest"])
        w.writerows(rows)

    # 色の決まりをログに当てはめる：色の割合と，その 5 手後の実際の最大の高さ
    crow, n17, hit17 = [], 0, 0
    print("色の割合（緑/黄/赤/点滅）と 5 手後の最大の高さの平均（緑/黄/赤以上）")
    for key, (label, _) in SETS.items():
        r = res[key]
        c = colors(r)
        frac = [(c == i).mean() for i in range(4)]
        after = [r["act"][c == 0].mean(), r["act"][c == 1].mean(), r["act"][c >= 2].mean()]
        big = r["act"] >= 17
        n17 += big.sum()
        hit17 += (c[big] >= 2).sum()
        old = (r["q"] >= 15).mean()
        print(f"{key} {label:14s} " + " ".join(f"{x:.2f}" for x in frac) + " | "
              + " ".join(f"{x:.1f}" for x in after) + f" | 赤以上の手 {(c >= 2).sum()} | 17段以上 {big.sum()} 回中 "
              f"{(c[big] >= 2).sum()} 回で 5 手前に赤以上 | 旧基準（90%点≥15）の割合 {old:.2f}")
        crow.append([key, label] + [f"{x:.3f}" for x in frac] + [f"{x:.2f}" for x in after]
                    + [int((c >= 2).sum()), int(big.sum()), int((c[big] >= 2).sum()), f"{old:.3f}"])
    print(f"全体: 5 手後に 17 段以上 {n17} 回中 {hit17} 回（{hit17 / n17:.0%}）で 5 手前に赤以上")
    with open(os.path.join(HERE, "summary_colors.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["set", "label", "green", "yellow", "red", "blink", "after_green", "after_yellow", "after_red_or_more",
                    "n_red_or_more", "n_ge17", "n_ge17_warned", "old_rule_q90ge15"])
        w.writerows(crow)

    # 図1：人（端開け平積み）の1ゲームでの予測と実際
    m, H = models["W90"], data["W90"][0]["H"]
    E, det, mc, q = forecast(H, m, rng)
    t = np.arange(len(H))
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    ax[0].plot(t[K:], H[K:].max(axis=1), "k-", lw=1, label="実際の最大の高さ")
    ax[0].plot(t[K:], mc[:-K], "C0-", lw=0.8, label=f"モデルの予測（{K}手前の盤面から，MC 平均）")
    ax[0].fill_between(t[K:], mc[:-K], q[:-K], color="C0", alpha=0.2, label="90% 点まで（危険度に使う）")
    ax[0].axhline(ROWS, color="r", lw=0.8, ls="--")
    ax[0].set_ylabel("最大の高さ")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[1].plot(t, E, "C1-", lw=0.8)
    ax[1].axhline(1, color="gray", lw=0.8)
    ax[1].set_ylabel("ずれ E")
    ax[1].set_xlabel("置いたミノの数")
    fig.suptitle(f"危険度の指標（{SETS['W90'][0]}）", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "danger_forecast.png"), dpi=150)

    # 図2：E の大きさと，その後10手で増えた穴
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for c, key in zip(plt.cm.tab10(range(len(SETS))), SETS):
        r = res[key]
        qs = np.quantile(r["E"], np.linspace(0, 1, 6))
        idx = np.clip(np.searchsorted(qs, r["E"], side="right") - 1, 0, 4)
        ax.plot(range(1, 6), [r["dholes"][idx == i].mean() for i in range(5)], "o-", color=c, label=SETS[key][0])
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(range(1, 6), ["小", "", "中", "", "大"])
    ax.set_xlabel("ずれ E（5等分）")
    ax.set_ylabel("その後10手で増えた穴")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "danger_E_holes.png"), dpi=150)


if __name__ == "__main__":
    main()
