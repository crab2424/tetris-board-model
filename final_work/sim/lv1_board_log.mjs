// lv1_board_log.mjs
// TETLABO の CPU lv1 に画面なしで打たせ，1手（1ミノ）ごとの盤面の列の高さを CSV に書き出す．
//
// ・ゲーム本体（TETLABO）のファイルは「読むだけ」．本体のリポジトリは変更しない．
//     core/base.js（Block / Mino / Field）… ミノの形・ライン消去（Field.checkLine）
//     game/tet/board.js, rotation.js     … 出現判定（_placeAtSpawn）
//     cpu/tet/lv1/cpu.js                 … 探索（searchBestMove）と評価関数（evaluateBoard）
// ・時間の単位は「置いたミノの数」．重力・操作の待ち時間・フレームは動かさない（速く・省電力にするため）．
//   lv1 は HOLD を使わないので，探索が選んだ位置に直接置いても本番と同じ盤面になる．
// ・ツモは 7-bag（7種1巡）．シードごとに同じ順番になる．
//
// 使い方（modeling フォルダで）:
//   node final_work/sim/lv1_board_log.mjs [--seeds=10] [--pieces=1000] [--seed0=1]
//        [--flat=1.0] [--eps=0] [--w=heightDiff:-3,flat:2] [--tag=名前] [--out=final_work/data/lv1]
//        [--game=/path/to/tetra programming]
//   --flat : 凸凹に関する重み（heightDiff, flat, step1Good, step1Bad, step2Plus）をまとめて何倍にするか．
//            拡散係数 D を変える実験用．0 にすると凸凹を気にしない CPU になる．
//   --eps  : 1手ごとにこの確率で「生き残れる置き場所の中からランダムに」置く（下手なプレイヤーの代わり）．
//   --w    : 個別の重みを上書き（--flat を掛けた後に適用）．
//   省電力にしたいときは nice を付けて優先度を下げる:  nice -n 10 node final_work/sim/lv1_board_log.mjs ...
//
// 出力:
//   <out>/<tag>.csv       1手1行: seed,step,piece,rot,x,lines,total_lines,holes,max_h,mean_h,h0,...,h9
//                         （step=1 の行は 1 個目を置いた後．各ゲームの先頭に step=0（空の盤面）の行がある）
//   <out>/<tag>.meta.json 実行条件（重み・シード・ゲームオーバーまでの手数など）
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

// ── 引数 ─────────────────────────────────────
const args = process.argv.slice(2);
const opt = (name, def) => {
    const a = args.find(s => s.startsWith(`--${name}=`));
    return a ? a.slice(name.length + 3) : def;
};
const GAME_DIR = opt('game', process.env.TETLABO_DIR || '/Users/crab2424/Documents/tetra programming');
const PUB = path.join(GAME_DIR, 'public');
const SEEDS = parseInt(opt('seeds', '10'), 10);
const SEED0 = parseInt(opt('seed0', '1'), 10);
const PIECES = parseInt(opt('pieces', '1000'), 10);
const FLAT = parseFloat(opt('flat', '1'));
const EPS = parseFloat(opt('eps', '0'));
const W_OVERRIDE = opt('w', '');
const TAG = opt('tag', `lv1_flat${FLAT}_eps${EPS}`);
const OUT = path.resolve(opt('out', 'final_work/data/lv1'));

const COLS = 10, ROWS = 20;
const FLAT_KEYS = ['heightDiff', 'flat', 'step1Good', 'step1Bad', 'step2Plus'];

// ── 本番の JS を vm で読み込む ─────────────────────
function makeEnv() {
    const ctx = {
        console: { log() {}, warn() {}, error: console.error },
        Math, JSON, Set, Map, Array, Uint8Array, Int32Array, Promise, Object, Number, String, Infinity,
        performance: { now: () => 0 },
        setTimeout: () => 0, clearTimeout: () => {}, setInterval: () => 0, clearInterval: () => {},
        requestAnimationFrame: () => 0, cancelAnimationFrame: () => {},
        document: { createElement: () => ({ getContext: () => ({}), style: {}, appendChild() {} }), getElementById: () => null, querySelector: () => null },
        localStorage: { getItem: () => null, setItem() {} },
    };
    ctx.window = ctx;
    vm.createContext(ctx);
    const base = readFileSync(path.join(PUB, 'core/base.js'), 'utf8');
    const i = base.indexOf('class Block {'), j = base.indexOf('Field.TOP_PAD = 20', i);
    if (i < 0 || j < 0) throw new Error('core/base.js に Block〜Field の定義が見つかりません');
    vm.runInContext(`
const BLOCK_SIZE = 32, COLS_COUNT = ${COLS}, ROWS_COUNT = ${ROWS};
const LEVEL_SPEEDS = [0, 1000, 793, 618, 473, 355, 262, 190, 135, 94, 64, 43, 28, 18, 11, 7];
const Asset = { blockImages: [] };
${base.slice(i, j + 'Field.TOP_PAD = 20'.length)}
class Game {}
globalThis.Block = Block; globalThis.Mino = Mino; globalThis.Field = Field; globalThis.Game = Game;
`, ctx);
    const load = (f) => vm.runInContext(readFileSync(path.join(PUB, f), 'utf8'), ctx, { filename: f });
    load('core/cpu_port.js');
    load('game/tet/board.js');
    load('game/tet/rotation.js');
    vm.runInContext('Object.assign(Game.prototype, CpuPort);', ctx);
    load('cpu/tet/lv1/cpu.js');
    return ctx;
}

// ── 乱数（xorshift32．シードごとに再現できる）─────────────
function makeRng(seed) {
    let s = (seed * 2654435761) >>> 0 || 1;
    return () => { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; return s / 4294967296; };
}

// ── 盤面 → 列の高さ・穴 ─────────────────────────
function boardStats(blocks) {
    const top = new Array(COLS).fill(ROWS);   // 各列のいちばん上のブロックの y（無ければ ROWS）
    const cnt = new Array(COLS).fill(0);
    for (const b of blocks) {
        if (b.y < top[b.x]) top[b.x] = b.y;
        cnt[b.x]++;
    }
    const h = top.map(y => ROWS - y);         // 高さ（隠し段に出ると 20 を超える）
    let holes = 0;
    for (let c = 0; c < COLS; c++) holes += h[c] - cnt[c];
    return { h, holes };
}

// ── 1 ゲーム ─────────────────────────────────
function runGame(ctx, cpu, seed, rows) {
    const { Game, Mino, Field } = ctx;
    const rnd = makeRng(seed);
    let bag = [];
    const nextType = () => {
        if (!bag.length) {
            bag = [0, 1, 2, 3, 4, 5, 6];
            for (let k = 6; k > 0; k--) { const r = Math.floor(rnd() * (k + 1)); [bag[k], bag[r]] = [bag[r], bag[k]]; }
        }
        return bag.pop();
    };
    const pick = makeRng(seed + 1000003);   // eps 用（ツモとは別の乱数列）

    const g = Object.create(Game.prototype);
    Object.assign(g, {
        field: new Field(), mino: null, nextQueue: [], holdMino: null, canHold: true,
        topLimit: -5, zoneActive: false, isPaused: false, state: 'playing',
        playSe() {}, requestRedraw() {}, drawAll() {},
    });
    for (let k = 0; k < 6; k++) g.nextQueue.push(new Mino(nextType()));
    cpu.game = g;

    let totalLines = 0, over = false, step = 0;
    const record = (piece, rot, x, lines) => {
        const { h, holes } = boardStats(g.field.blocks);
        const maxH = Math.max(...h);
        const meanH = h.reduce((a, v) => a + v, 0) / COLS;
        rows.push([seed, step, piece, rot, x, lines, totalLines, holes, maxH, meanH.toFixed(2), ...h].join(','));
    };
    record(-1, -1, -1, 0);   // step=0: 空の盤面

    while (step < PIECES) {
        const m = g.nextQueue.shift();
        g.nextQueue.push(new Mino(nextType()));
        if (!g._placeAtSpawn(m, 0)) { over = true; break; }    // 出現できない → ゲームオーバー
        g.mino = m;

        cpu._randomThisMove = EPS > 0 && pick() < EPS;
        const mv = cpu.searchBestMove(m);
        if (!mv) { over = true; break; }

        // 探索と同じ手順でミノを回し，選ばれた (x, y) に置く
        const sim = new Mino(m.type);
        for (let r = 0; r < mv.rot; r++) { sim.rotate(); sim.rotation = (sim.rotation + 1) % 4; }
        for (const b of sim.blocks) { b.x += mv.x; b.y += mv.y; }
        const lockOut = sim.blocks.every(b => b.y < 0);
        g.field.blocks = g.field.blocks.concat(sim.blocks);
        g.field.markDirty();
        const n = g.field.checkLine();
        totalLines += n;
        g.mino = null;
        step++;
        record(m.type, mv.rot, mv.x, n);
        if (lockOut) { over = true; break; }
    }
    return { seed, pieces: step, lines: totalLines, gameOver: over };
}

// ── 実行 ─────────────────────────────────────
const t0 = process.hrtime.bigint();
const cpuTime0 = process.cpuUsage();
const ctx = makeEnv();
const cpu = new ctx.CPU(null);
cpu.isAutoPlay = false;

// 重みの設定（--flat → --w の順）
for (const k of FLAT_KEYS) cpu.weights[k] *= FLAT;
for (const kv of W_OVERRIDE.split(',').filter(Boolean)) {
    const [k, v] = kv.split(':');
    if (!(k in cpu.weights)) throw new Error(`知らない重み: ${k}（${Object.keys(cpu.weights).join(', ')}）`);
    cpu.weights[k] = parseFloat(v);
}
// eps: その手だけ評価値を乱数にする（「生き残れる手を優先」は searchBestMove の中でそのまま効く）
const evalOrig = cpu.evaluateBoard.bind(cpu);
const evalRnd = makeRng(SEED0 * 7919 + 17);
cpu.evaluateBoard = function (...a) { return this._randomThisMove ? evalRnd() : evalOrig(...a); };

const rows = ['seed,step,piece,rot,x,lines,total_lines,holes,max_h,mean_h,' + Array.from({ length: COLS }, (_, c) => `h${c}`).join(',')];
const games = [];
for (let s = SEED0; s < SEED0 + SEEDS; s++) games.push(runGame(ctx, cpu, s, rows));

mkdirSync(OUT, { recursive: true });
const csvPath = path.join(OUT, `${TAG}.csv`);
writeFileSync(csvPath, rows.join('\n') + '\n');
const wall = Number(process.hrtime.bigint() - t0) / 1e6;
const cu = process.cpuUsage(cpuTime0);
const meta = {
    tag: TAG, cpu: 'lv1', seeds: [SEED0, SEED0 + SEEDS - 1], piecesMax: PIECES, flat: FLAT, eps: EPS,
    weights: { ...cpu.weights }, games,
    wallMs: Math.round(wall), cpuMs: Math.round((cu.user + cu.system) / 1000),
    gameDir: GAME_DIR, createdAt: new Date().toISOString(),
};
writeFileSync(path.join(OUT, `${TAG}.meta.json`), JSON.stringify(meta, null, 1));

const overN = games.filter(g => g.gameOver).length;
const meanPieces = games.reduce((a, g) => a + g.pieces, 0) / games.length;
console.log(`${TAG}: ${games.length} ゲーム，平均 ${meanPieces.toFixed(0)} 手，ゲームオーバー ${overN}，` +
    `ライン合計 ${games.reduce((a, g) => a + g.lines, 0)}，時間 ${(wall / 1000).toFixed(2)} s（CPU ${(meta.cpuMs / 1000).toFixed(2)} s）`);
console.log(`→ ${path.relative(process.cwd(), csvPath)}`);
