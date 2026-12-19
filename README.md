# テトリスの盤面の時間変化を表す数理モデル：データとプログラム

授業「モデリング」の最終課題の報告書「熱方程式を改造してテトリスの盤面の時間変化を表す数理モデル」で使ったデータとプログラムです。
報告書の数値実験（4 章）は，このリポジトリのファイルだけで再現できます。

ゲームには自作の TETLABO v2.7.1（コミット `7ccd4ffbc9cb7bfa9b77c9ebe7b84720a4dbd110`）を使いました：<https://github.com/crab2424/TETLABO>

## 中身

```
final_work/
  data/
    lv1/      CPU lv1 の盤面の記録（凸凹の重み flat = 0, 0.3, 1, 3．各 10 ゲーム，最大 1000 手）
              *.csv は 1 手 1 行，*.meta.json は実行条件
    human/    人のプレイのリプレイから取り出した盤面の記録（5 ゲーム）
    replays/  人のプレイのリプレイ（TETLABO v2.7.1，リプレイのエンジンの版 26）
  sim/        データ集め（lv1_board_log.mjs，extract_replays.js，replay_bridge.py）
  analysis/   モデルの推定と数値実験（analyze_lv1.py，analyze_human.py，analyze_modes.py，danger.py）
```

人のプレイは，どれも MARATHON モード（150 ライン，レベル 1 から）です。

| ファイル名 | 報告書での呼び方 |
|---|---|
| `tetlabo-marathon-eps3`，`eps4` | 雑に置く |
| `tetlabo-marathon-iwell-6-3`，`iwell-6-3-Tspin` | 6-3積み |
| `tetlabo-marathon-iwell-9-0` | 端開け平積み |

CSV の列は `seed, step, piece, rot, x, lines, total_lines, holes, max_h, mean_h, h0, …, h9` です（`h0`〜`h9` は左から各列の高さ，`step` = 0 は空の盤面）。

## 解析の実行

Python 3.12，NumPy，matplotlib を使います（報告書では Python 3.12.11，NumPy 2.5.3，matplotlib 3.11.2）。
このリポジトリの一番上のフォルダで，次の順に実行します。全部で数秒です。

```bash
python3 final_work/analysis/analyze_lv1.py
python3 final_work/analysis/analyze_human.py
python3 final_work/analysis/analyze_modes.py
python3 final_work/analysis/danger.py
```

図は `final_work/analysis/fig/`，表の数値は `final_work/analysis/summary_*.csv` に出ます。
乱数のシードは固定しているので，同じ結果になります。

## データ集めのやり直し（任意）

CPU lv1 の記録は，TETLABO を手元に置いて次のように作り直せます（`--game` に TETLABO のフォルダを渡す）。

```bash
node final_work/sim/lv1_board_log.mjs --flat=1 --game=/path/to/TETLABO
```

人のプレイの記録は，`python3 final_work/sim/replay_bridge.py` を起動してから，
TETLABO の開発サーバーを開いたブラウザのコンソールで `final_work/sim/extract_replays.js` を実行すると，リプレイから取り出し直せます。
