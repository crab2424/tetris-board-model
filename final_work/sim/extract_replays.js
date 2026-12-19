// extract_replays.js
// TETLABO の開発サーバー（http://localhost:5173）を開いたブラウザのコンソールで実行する．
// replay_bridge.py（localhost:8765）からリプレイを受け取り，ゲーム自身の ReplayManager.verify() で
// 描画せずに再生する．そのあいだ Game.prototype.secureMino に一時的にフックを付けて，
// 1手（1ミノ）ごとの列の高さを記録し，CSV を replay_bridge.py に送って保存する．
// 終わったら secureMino を元に戻す．ONLY に名前を入れるとそのファイルだけ処理する．
(async (ONLY = null) => {
  const BRIDGE = 'http://127.0.0.1:8765';
  const orig = Game.prototype.secureMino;
  let log = null;
  Game.prototype.secureMino = function (...a) {
    const type = this.mino ? this.mino.type : -1;
    const lines0 = this.lines || 0;
    const r = orig.apply(this, a);
    if (log) {
      const top = new Array(10).fill(20), cnt = new Array(10).fill(0);
      for (const b of this.field.blocks) { if (b.y < top[b.x]) top[b.x] = b.y; cnt[b.x]++; }
      const h = top.map(y => 20 - y);
      let holes = 0;
      for (let c = 0; c < 10; c++) holes += h[c] - cnt[c];
      log.step++;
      log.rows.push([log.step, type, (this.lines || 0) - lines0, this.lines || 0, this.level,
        Math.round(this.clock.now()), holes, Math.max(...h), (h.reduce((s, v) => s + v, 0) / 10).toFixed(2), ...h].join(','));
    }
    return r;
  };
  const loadReplay = async (name) => {
    const buf = await fetch(`${BRIDGE}/replays/${name}`).then(r => r.arrayBuffer());
    const ds = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
    return JSON.parse(await new Response(ds).text());
  };
  const out = [];
  try {
    let names = await fetch(`${BRIDGE}/replays`).then(r => r.json());
    if (ONLY) names = names.filter(n => ONLY.includes(n));
    for (const name of names) {
      const data = await loadReplay(name);
      log = { step: 0, rows: ['step,piece,lines,total_lines,level,time_ms,holes,max_h,mean_h,' + Array.from({ length: 10 }, (_, c) => 'h' + c).join(',')] };
      const res = ReplayManager.verify(data);   // 全手の盤面ハッシュを照合する
      await fetch(`${BRIDGE}/save?name=${name.replace('.tlreplay', '.csv')}`, { method: 'POST', body: log.rows.join('\n') + '\n' });
      out.push({ name, ok: !!(res && res.ok), locks: res && res.locks, logged: log.step, result: data.result.boards[0] });
      log = null;
    }
  } finally {
    Game.prototype.secureMino = orig;
  }
  return out;
})
