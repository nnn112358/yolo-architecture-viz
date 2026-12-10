/* ================= 右ペイン: 詳細ビュー・一覧・3 スケール比較 ================= */
function renderQuickBar() {
  if (!D.classOrder || !D.classOrder.length) return "";
  if (!IS_POSE) return renderClassQuickBar(D, selCls);
  if (selCls !== null) {
    return `<div class="cls-quick"><span class="lbl">表示関節:</span>`
      + `<span class="mini active">kpt${selCls} ${esc(PICK_NAMES[selCls])}</span>`
      + `<button type="button" class="mini" data-set-cls="">全 17 関節に戻す</button>`
      + `<button type="button" class="act-btn" data-open-picker="1">17 関節から変更 ▾</button></div>`;
  }
  const topIds = [0, 5, 6, 7, 9, 11];
  let s = `<div class="cls-quick"><span class="lbl">関節 (17点):</span><button type="button" class="mini active" data-set-cls="">全 17 関節</button>`;
  for (const kid of topIds) s += `<button type="button" class="mini" data-set-cls="${kid}">${kid}:${esc(PICK_NAMES[kid])}</button>`;
  return s + `<button type="button" class="act-btn" data-open-picker="1">17 関節から選ぶ ▾</button></div>`;
}

function renderFnStrip(sc, sid) {
  const fns = fnListOf(selScale, sid);
  if (!fns.length) return "";
  const isExp = expandedStages.has(sid);
  const expBtn = `<button type="button" class="act-btn" data-exp-st="${sid}" style="margin-left:auto">${isExp ? "⊟ 左図を折りたたむ" : "⊞ 左図で展開"}</button>`;
  if (gran === "onnx") {
    const chips = fns.map((u, k) => `<button type="button" class="fn-chip fam-${UFAM[u.kind] || "structure"}${selFn === k ? " active" : ""}" data-pick-fn="${k}" title="${esc(u.onnxName + " · " + u.lhs + " = " + u.rhs)}">${k + 1}. ${esc(onnxLabel(u))}</button>`).join(`<span class="arr">→</span>`);
    return `<div class="fn-strip"><span class="lbl">ONNX 演算 (${fns.length} · ${esc(HEAD_ONNX.file)}):</span>${chips}${expBtn}</div>`;
  }
  const chips = fns.map((fn, k) => `<button type="button" class="fn-chip fam-${fn.fam || "structure"}${selFn === k ? " active" : ""}" data-pick-fn="${k}" title="${esc(fn.code)}">${k + 1}. ${esc(fn.label)}</button>`).join(`<span class="arr">→</span>`);
  return `<div class="fn-strip"><span class="lbl">PyTorch 関数 (${fns.length}):</span>${chips}${expBtn}</div>`;
}

function renderFnOutputGrid(fd, histTitle, isVec = false) {
  let d = `<div class="tensors">`;
  d += `<div class="tbox"><div class="t">${esc(fd.op)} 出力マップ</div>${canv(`data-fn-main="1"`, 136)}</div>`;
  if (!isVec) d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-fn-ov="1"`, 136)}</div>`;
  if (fd.stats) d += `<div class="tbox dfl">${histSVG(fd.stats, histTitle)}</div>`;
  (fd.ch || []).forEach((c, ci) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-fn-ch="${ci}"`, 84)}</div>`; });
  return d + `</div>`;
}

/* ---------- Classify / Depth / Semantic / RT-DETR 専用パネル ---------- */
function renderClassifyPanel() {
  if (!D.cls) return "";
  let d = `<div class="sec">ImageNet ${D.cls.nc} クラス予測 Top-${D.cls.top.length}（クリックでそのクラスの HiResCAM を各層で表示）</div><div class="prob-list">`;
  const mxP = Math.max(0.01, D.cls.top[0].prob);
  for (const t of D.cls.top) {
    const w = Math.max(2, Math.round(t.prob / mxP * 100));
    d += `<div class="prob-row${selCls === t.id ? " active" : ""}" data-pick-cls="${t.id}" title="クリックで #${t.id} ${esc(t.name)} の HiResCAM を表示"><span class="pn">#${t.id} ${esc(t.name)}</span><span class="pb"><i style="width:${w}%"></i></span><span class="pv">${(t.prob * 100).toFixed(1)}%</span></div>`;
  }
  return d + `</div><div class="formula">Softmax 後の上位確率。クラスをクリックすると、conv 層に対する寄与マップ（HiResCAM）を左図で確認できます。</div>`;
}

function renderDepthPanel() {
  if (!D.depth) return "";
  const dp = D.depth;
  let d = `<div class="sec">単眼深度推定マップ (${OUT_SHAPE.join(", ")})（近距離が明るい逆深度 1/d と生深度 d）</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">逆深度 1/d（近いほど明るい）</div>${canv(`data-depth-inv="1"`, 168)}</div>`;
  d += `<div class="tbox"><div class="t">元画像 + 逆深度重ね合わせ</div>${canv(`data-depth-ov="1"`, 168)}</div>`;
  d += `<div class="tbox"><div class="t">生深度 d（遠いほど明るい）</div>${canv(`data-depth-raw="1"`, 168)}</div>`;
  d += `<div class="tbox dfl">${histSVG(dp.stats, "推定深度 d の分布", 168)}</div></div>`;
  return d + `<div class="formula">min=${dp.min} · median=${dp.median} · mean=${dp.mean} · max=${dp.max} · std=${dp.std}（出力解像度 ${dp.H}×${dp.W}）</div>`;
}

function renderSemPanel(cd) {
  if (!D.sem) return "";
  let d = `<div class="sec">Cityscapes ${D.sem.nc} クラス セマンティックセグメンテーション（${D.sem.H}×${D.sem.W}）</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">クラス色分けマスク</div>${canv(`data-sem-mask="1"`, 172)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-sem-ov="1"`, 172)}</div>`;
  if (cd && cd.probImg) d += `<div class="tbox"><div class="t">ch${cd.id} ${esc(cd.name)} 確率マップ</div>${canv(`data-sem-prob="1"`, 172)}</div>`;
  d += `</div><div class="sec">予測クラス面積割合（クリックでそのクラスの確率マップ &amp; HiResCAM を表示）</div><div class="prob-list">`;
  const mxPct = Math.max(1, D.sem.shares[0].pct);
  for (const sh of D.sem.shares) {
    const w = sh.pct > 0 ? Math.max(2, Math.round(sh.pct / mxPct * 100)) : 0;
    d += `<div class="prob-row${selCls === sh.id ? " active" : ""}" data-pick-cls="${sh.id}" title="クリックで ${esc(sh.name)} の HiResCAM を表示"><span class="sem-swatch" style="background:${sh.color}"></span><span class="pn">${sh.id}: ${esc(sh.name)}</span><span class="pb"><i style="width:${w}%;background:${sh.color}"></i></span><span class="pv">${sh.pct.toFixed(1)}%</span></div>`;
  }
  return d + `</div>`;
}

function renderRtdetrPanel() {
  if (!D.rtdetr) return "";
  const fCands = filteredCands(), fBoxes = filteredBoxes();
  let d = renderQuickBar();
  d += `<div class="sec">RT-DETR ${D.rtdetr.numQueries} オブジェクトクエリ直接検出（NMS 不要 · conf ≥ 0.35: ${fBoxes.length} 個 / conf ≥ 0.15: ${fCands.length} 個）</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">クエリ候補 ${fCands.length} 個 (≥0.15)</div>${canv(`id="fig-cand"`, 172)}</div>`;
  d += `<div class="tbox"><div class="t">検出結果 ${fBoxes.length} 個 (≥0.35, NMSなし)</div>${canv(`id="fig-final"`, 172)}</div>`;
  d += `<div class="tbox dfl">${histSVG(D.rtdetr.scoreStats, "全 300 クエリの確信度分布", 168)}</div>`;
  const listHtml = fBoxes.length
    ? fBoxes.slice(0, 12).map(b => `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>ch${b.cls} ${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
    : `<div class="formula">確信度 0.35 以上のクエリなし</div>`;
  d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
  d += `<div class="sec">上位オブジェクトクエリ（全 ${D.rtdetr.numQueries} クエリ中 Top-${D.rtdetr.topQueries.length}）</div><div class="prob-list">`;
  for (const q of D.rtdetr.topQueries.slice(0, 10)) {
    d += `<div class="prob-row${selCls === q.cls ? " active" : ""}" data-pick-cls="${q.cls}"><span class="pn">Q#${q.q} · ${esc(q.name)}</span><span class="pb"><i style="width:${Math.round(q.conf * 100)}%;background:${CLS_COLOR(q.name)}"></i></span><span class="pv">${q.conf.toFixed(3)}</span></div>`;
  }
  return d + `</div>`;
}

/* ---------- Segment / Pose 専用パネル ---------- */
function renderSegSynthPanel() {
  if (!IS_SEG || !D.seg) return "";
  const fBoxes = filteredBoxes();
  const idx = Math.min(selInst, Math.max(0, fBoxes.length - 1)), sb = fBoxes[idx];
  let d = `<div class="sec">インスタンスマスク合成: 32 枚ベースマスク（ProtoNet 160×160）× 32ch マスク係数</div>`;
  if (fBoxes.length > 1) {
    d += `<div class="cls-quick"><span class="lbl">確認する物体:</span>` + fBoxes.slice(0, 8).map((b, bi) => `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">#${bi + 1} ${esc(b.name)} (${b.conf.toFixed(2)})</button>`).join("") + `</div>`;
  }
  if (sb && sb.mc) {
    d += `<div class="tensors"><div class="tbox dfl">${segCoeffSVG(sb)}</div><div class="tbox"><div class="t">合成＋箱切り抜き (#${idx + 1} ${esc(sb.name)})</div>${canv(`id="fig-seg-one" data-inst="${idx}"`, 160)}</div></div>`;
    const ranked = sb.mc.map((v, k) => ({ k, v, a: Math.abs(v) })).sort((p, q) => q.a - p.a);
    const list = showAllProtos ? D.seg.protos.map(p => ({ k: p.idx, v: sb.mc[p.idx] })) : ranked.slice(0, 8);
    d += `<div class="cls-quick" style="margin-top:6px"><span class="lbl">${showAllProtos ? "全 32 枚のベースマスク（P0–P31）" : "寄与が大きいベースマスク上位 8 枚（|係数| 順）"}:</span><button type="button" class="mini" data-toggle-protos="1">${showAllProtos ? "上位 8 枚に戻す" : "全 32 枚を見る"}</button></div>`;
    d += `<div class="proto-grid">` + list.map(p => `<div class="tbox"><div class="t">P${p.k} (${p.v >= 0 ? "+" : ""}${p.v.toFixed(2)})</div>${canv(`data-proto="${p.k}"`, 58)}</div>`).join("") + `</div>`;
  } else {
    d += `<div class="formula" style="margin-bottom:4px">このクラスは確信度 0.25 以上の検出なし（参考: ProtoNet ベースマスク先頭 8 枚）。</div>`;
    d += `<div class="proto-grid">` + D.seg.protos.slice(0, 8).map(p => `<div class="tbox"><div class="t">P${p.idx}</div>${canv(`data-proto="${p.idx}"`, 58)}</div>`).join("") + `</div>`;
  }
  return d;
}

function renderPosePersonPanel() {
  const fBoxes = filteredBoxes();
  if (!IS_POSE || !D.pose || !fBoxes.length) return "";
  const idx = Math.min(selInst, fBoxes.length - 1), pb = fBoxes[idx], kNames = D.pose.kptNames;
  let d = `<div class="sec">検出人物ごとの 17 キーポイント骨格（${fBoxes.length} 人）</div>`;
  if (fBoxes.length > 1) {
    d += `<div class="cls-quick"><span class="lbl">確認する人物:</span>` + fBoxes.map((b, bi) => {
      const vis = (b.kpts || []).filter(k => k[2] >= 0.25).length;
      return `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">Person #${bi + 1} (${b.conf.toFixed(2)} · ${vis}/17点)</button>`;
    }).join("") + `</div>`;
  }
  d += `<div class="tensors"><div class="tbox"><div class="t">Person #${idx + 1} の骨格${selCls !== null ? `（強調: ${esc(PICK_NAMES[selCls])}）` : ""}</div>${canv(`id="fig-pose-one" data-inst="${idx}"`, 168)}</div>`;
  d += `<div class="kpt-grid" style="flex:1;min-width:240px">` + pb.kpts.map((kp, ki) => {
    const pct = Math.round(kp[2] * 100), col = ki < 5 ? "#38bdf8" : ki < 11 ? "#f59e0b" : "#ec4899";
    return `<div class="kpt-row${kp[2] < 0.25 ? " low" : ""}${selCls === ki ? " active" : ""}" data-set-cls="${selCls === ki ? "" : ki}" title="クリックで ${ki}:${kNames[ki]} にフォーカス (${kp[0]}, ${kp[1]}) conf=${kp[2].toFixed(3)}"><span class="kn">${ki}:${kNames[ki]}</span><span class="kb"><i style="width:${pct}%;background:${col}"></i></span><span class="kv">${kp[2].toFixed(2)}</span></div>`;
  }).join("") + `</div></div>`;
  return d;
}

/* ---------- 関数ステップ詳細（ONNX / PyTorch） ---------- */
function onnxFnDetail(sc, sid, k) {
  const ops = onnxListOf(selScale, sid), u = ops[k];
  const title = sid === "out" ? "3 スケール結合" : sc.stages[sid].title;
  const fam = UFAM[u.kind] || "structure";
  let d = `<div class="hdr fam-${fam}"><span class="badge">${sid === "out" ? HEAD_NAME : `${sc.name} · ${esc(title)}`} → ${esc(u.onnxOp)}</span><span class="spec">${esc(onnxLabel(u))}</span><button type="button" class="act-btn" data-fn-back="1">↑ ${esc(title)} 全体に戻る</button></div>`;
  d += renderFnStrip(sc, sid);
  d += `<div class="onnx-path">${esc(u.onnxName)}${u.shared && !sid.startsWith("proto_") && sid !== "out" ? " · （3 スケール結合後の共有演算）" : ""}</div>`;
  d += `<div class="codeline">${hl(`${u.lhs} = ${u.rhs}`)}</div>`;
  d += `<div class="formula">出力 ${tup(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""} · L${HEAD_ONNX.layer} (${esc(HEAD_ONNX.file)} ノード #${u.u})</div>`;
  d += renderOnnxInspector(u);

  const fd = (sid !== "out" && u.ptFn !== null && u.ptFn !== undefined) ? fnResolved(selScale, sid, u.ptFn) : null;
  if (fd) {
    const isVec = Boolean(sc.stages[sid] && sc.stages[sid].isVec);
    d += `<div class="sec">対応する PyTorch 出力（${esc(fd.op)}）${tup(fd.outShape)}</div>`;
    d += `<div class="codeline">${hl(fd.code)}</div>`;
    d += renderFnOutputGrid(fd, "値の分布（橙線 = 0）", isVec);
  }
  if (ops.length > 1) {
    d += `<div class="sec">${esc(title)} 内の全 ONNX 原始演算一覧（行クリックで切替）</div>`;
    d += `<table class="fn-tbl"><thead><tr><th>#</th><th>ONNX Op</th><th>ノード名</th><th>出力 shape</th><th>params</th></tr></thead><tbody>`;
    ops.forEach((o, oi) => {
      d += `<tr class="fn-row${oi === k ? " active" : ""}" data-pick-fn="${oi}"><td>${oi + 1}</td><td><b>${esc(onnxLabel(o))}</b></td><td>${esc(o.onnxName)}</td><td>${esc(tup(o.out))}</td><td>${o.params ? fmt(o.params) : "0"}</td></tr>`;
    });
    d += `</tbody></table>`;
  }
  return d;
}

function fnDetail(sc, sid, k) {
  const st = sc.stages[sid], fd = fnResolved(selScale, sid, k), fns = st.funcs || [];
  let d = `<div class="hdr fam-${fd.fam || "structure"}"><span class="badge">${sc.name} · ${esc(st.title)} → ${esc(fd.op)}</span><span class="spec">${esc(fd.mod)}</span><button type="button" class="act-btn" data-fn-back="1">↑ ${esc(st.title)} 全体に戻る</button></div>`;
  d += renderFnStrip(sc, sid);
  d += `<div class="formula">モジュール: ${esc(fd.path)}${fd.weights ? ` · ${esc(fd.weights)}` : ""} · ${tup(fd.inShape)} → ${tup(fd.outShape)}${fd.params ? ` · ${fmt(fd.params)} params` : ""}</div>`;
  d += `<div class="codeline">${hl(fd.code)}</div>`;
  d += `<p class="desc">${esc(fd.desc)}</p>`;
  d += `<div class="sec">${esc(fd.op)} の実際の出力 ${tup(fd.outShape)}（クリックで他の関数ステップと比較）</div>`;
  d += renderFnOutputGrid(fd, "この関数出力の値の分布（橙線 = 0）", Boolean(st.isVec));
  if (fns.length > 1) {
    d += `<div class="sec">${esc(st.title)} 内の全 PyTorch 関数ステップ比較（行クリックで切替）</div>`;
    d += `<table class="fn-tbl"><thead><tr><th>#</th><th>PyTorch 関数</th><th>入力 → 出力</th><th>params</th><th>min / mean / max (std)</th></tr></thead><tbody>`;
    fns.forEach((f, fi) => {
      const r = fnResolved(selScale, sid, fi), stt = r.stats;
      const stTxt = stt ? `${stt.min} / ${stt.mean} / ${stt.max} (${stt.std})` : "-";
      d += `<tr class="fn-row${fi === k ? " active" : ""}" data-pick-fn="${fi}"><td>${fi + 1}</td><td><b>${esc(f.label)}</b></td><td>${tup(f.inShape)} → ${tup(f.outShape)}</td><td>${f.params ? fmt(f.params) : "0"}</td><td>${stTxt}</td></tr>`;
    });
    d += `</tbody></table>`;
  }
  return d;
}

/* ---------- ステージ詳細（種別ごとの専用レンダラ） ---------- */
function renderKptStage(sc, st, cd, csc) {
  let d = renderQuickBar();
  if (cd) {
    d += `<div class="sec">関節 ${cd.id}「${esc(cd.name)}」の予測マップ（dx / dy / 可視確信度 sigmoid）· ${sc.name} (${sc.H}×${sc.W})</div><div class="tensors">`;
    d += `<div class="tbox"><div class="t">可視確信度 (person 重み付) · 最大 ${fmtScore(csc.kptMaxVis)}</div>${canv(`data-st-main="1"`, 136)}</div>`;
    d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 136)}</div>`;
    d += `<div class="tbox"><div class="t">dx (x オフセット · ch ${cd.id * 3})</div>${canv(`data-kpt-comp="dx"`, 116)}</div>`;
    d += `<div class="tbox"><div class="t">dy (y オフセット · ch ${cd.id * 3 + 1})</div>${canv(`data-kpt-comp="dy"`, 116)}</div>`;
    d += `<div class="tbox dfl">${histSVG(csc.visProbStats, `可視確信度 sigmoid(ch ${cd.id * 3 + 2}) の分布`)}</div></div>`;
    d += `<div class="formula">各マスが <code>(dx*2 + anchor_x - 0.5) * ${sc.stride}</code>, <code>(dy*2 + anchor_y - 0.5) * ${sc.stride}</code> で「${esc(cd.name)}」の位置を指し、<code>sigmoid(vis)</code> で見えている確信度を出す。</div>`;
  } else {
    d += `<div class="sec">全 17 関節の可視確信度マップ（クリックでその関節を詳しく見る）· ${sc.name}</div><div class="kpt-map-grid">`;
    for (const km of st.kptMaps) {
      d += `<div class="kpt-map-card" data-set-cls="${km.id}" title="クリックで ${km.id}:${km.name} を選択 (最大 ${km.maxscore})"><div class="t">${km.id}:${esc(km.name)}</div>${canv(`data-kpt-grid="${km.id}"`, 60)}<div class="s">最大 ${fmtScore(km.maxscore)}</div></div>`;
    }
    d += `</div>`;
  }
  return d + renderPosePersonPanel();
}

function renderClsLogitStage(sc, sid, cd, csc) {
  const isSig = sid === "sig", stats = isSig ? csc.sigStats : csc.logitStats;
  let d = renderQuickBar();
  d += `<div class="sec">クラス ch ${cd.id}「${esc(cd.name)}」の${isSig ? "確信度（sigmoid 後）" : "生ロジット（sigmoid 前）"} · ${sc.name} (${sc.H}×${sc.W})</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">ch ${cd.id} ${esc(cd.name)} · 最大 ${fmtScore(csc.maxscore)}</div>${canv(`data-st-main="1"`, 152)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 152)}</div>`;
  d += `<div class="tbox dfl">${histSVG(stats, isSig ? "確信度の分布（0〜1）" : "生ロジットの分布（橙線 = 0）")}</div></div>`;
  d += `<div class="formula">${isSig ? "3 スケール（P3/P4/P5）共通の明るさ基準で表示。0.25 以上が NMS 候補になる。" : "正の値ほどそのクラスらしさが強く、sigmoid(0)=0.5。背景の多くは -5〜-12 付近の負の値になる。"}</div>`;
  return d;
}

function renderAngStage(sc, st, cd, csc) {
  let d = renderQuickBar();
  d += `<div class="sec">${sc.name} · OBB 回転角 θ = (sigmoid(a2) − 0.25) × π (${sc.H}×${sc.W})${cd ? ` · ch ${cd.id}「${esc(cd.name)}」領域` : ""}</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">${cd ? `ch ${cd.id} 角度 θ マップ` : "予測角度 θ マップ ([-45°, +135°])"}</div>${canv(`data-st-main="1"`, 144)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 144)}</div>`;
  if (D.obb && D.obb.angleStats) d += `<div class="tbox dfl">${histSVG(D.obb.angleStats, "全 8400 アンカーの予測角度 θ (°) 分布")}</div>`;
  else d += `<div class="tbox dfl">${histSVG(st.stats, "角度 θ (rad) の分布")}</div>`;
  d += `</div><div class="formula">各アンカーが出力する 1ch ロジット a2 を <code>(sigmoid(a2) - 0.25) * π</code> で [-π/4, 3π/4]（-45°〜+135°）の回転角へ写像し、箱 (cx, cy, w, h) に結合して回転矩形 (xywhr) を作ります。</div>`;
  return d;
}

function renderCamStage(sc, sid, cd, csc) {
  const camObj = csc.cams && csc.cams[sid];
  const isBox = sid.startsWith("cv2"), isProto = sid.startsWith("proto_");
  const isMask = IS_SEG && sid.startsWith("cv4"), isKpt = IS_POSE && (sid.startsWith("cv4") || sid === "in");
  const isAng = IS_OBB && sid.startsWith("cv4");
  let d = renderQuickBar();
  if (sid === "cv2_2") d += cv2NoteHtml();
  if (IS_POSE && sid === "cv4_2") d += `<div class="note">51 チャンネルの内訳: 関節 <code>k</code>（0〜16）に対し <code>ch 3k</code>=dx、<code>ch 3k+1</code>=dy、<code>ch 3k+2</code>=可視性ロジット。現在選択中「${cd.id}:${esc(cd.name)}」は <code>ch ${cd.id * 3}–${cd.id * 3 + 2}</code> です。</div>`;

  const subj = IS_POSE ? (isKpt ? `関節 ${cd.id}「${esc(cd.name)}」` : "person（人物）") : `ch ${cd.id}「${esc(cd.name)}」`;
  const methodLbl = isBox ? "cv2 内 Box 勾配寄与"
    : isProto ? "ProtoNet 内マスク合成 HiResCAM"
    : isMask ? "cv4 内マスク係数勾配寄与"
    : isAng ? "cv4 内 Angle 勾配寄与"
    : isKpt ? "cv4 内 キーポイント HiResCAM"
    : IS_SPECIAL ? `${HEAD_NAME} 内 HiResCAM` : "cv3 内 HiResCAM";
  d += `<div class="sec">${isProto ? "P3 共有" : sc.name} · ${subj}に対する寄与（${methodLbl}）</div>`;
  if (camObj && camObj.cam) {
    d += `<div class="tensors"><div class="tbox"><div class="t">${subj} 寄与マップ</div>${canv(`data-st-main="1"`, 144)}</div>`;
    d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 144)}</div>`;
    if (IS_POSE && sid === "cv4_2") {
      d += `<div class="tbox"><div class="t">dx (ch ${cd.id * 3})</div>${canv(`data-kpt-comp="dx"`, 96)}</div>`;
      d += `<div class="tbox"><div class="t">dy (ch ${cd.id * 3 + 1})</div>${canv(`data-kpt-comp="dy"`, 96)}</div>`;
      d += `<div class="tbox"><div class="t">vis logit (ch ${cd.id * 3 + 2})</div>${canv(`data-kpt-comp="vis"`, 96)}</div>`;
    }
    const noImg = [];
    camObj.ch.forEach((c, k) => {
      const pct = c.share ? ` · ${Math.max(1, Math.round(c.share * 100))}%` : "";
      if (c.img) d += `<div class="tbox"><div class="t">ch ${c.idx}${pct}</div>${canv(`data-cam-ch="${k}"`, 84)}</div>`;
      else noImg.push(`ch ${c.idx}${pct}`);
    });
    d += `</div>`;
    if (noImg.length) d += `<div class="ch-list"><span class="formula" style="align-self:center">寄与上位チャンネル:</span>${noImg.map(t => `<span class="ch-tag">${esc(t)}</span>`).join("")}</div>`;
    const infoTxt = isBox ? csc.boxInfo : isProto ? csc.protoInfo : isMask ? csc.maskInfo : isAng ? csc.angInfo : isKpt ? csc.kptInfo : csc.targetInfo;
    if (infoTxt) d += `<div class="formula">${esc(infoTxt)}。</div>`;
  } else d += `<div class="note">この層からの寄与は 0 でした。</div>`;
  if (IS_SEG && (sid === "proto_cv3" || sid === "cv4_2")) d += renderSegSynthPanel();
  return d;
}

function renderDflStage(sc, st, cd, csc) {
  const f = dflEntryFor("dfl"), sides = cd ? csc.dflSides : st.sides;
  let d = renderQuickBar();
  d += `<div class="sec">${cd && !IS_POSE ? `ch ${cd.id}「${esc(cd.name)}」の領域に絞った 4 辺の距離マップ（グリッド単位 · ×${sc.stride} でピクセル）` : `各マスが予測する 4 辺の距離マップ（グリッド単位 · ×${sc.stride} でピクセル）`}</div><div class="tensors">`;
  sides.forEach((sd, k) => {
    d += `<div class="tbox"><div class="t">${cd && !IS_POSE ? esc(sd.name) : `${esc(sd.name)} · 平均 ${sd.mean} / 最大 ${sd.max}`}</div>${canv(`data-dfl-side="${k}"`, 112)}</div>`;
  });
  d += `</div>`;
  d += dflBoxSection(f, `${esc(f.cls)} · ${sc.name} のマス (${f.gx}, ${f.gy}) · 確信度 ${fmtScore(f.score)}`, 176);
  return d;
}

function renderDefaultStage(sc, sid, st) {
  if (IS_SEG && sid === "proto_cv3") return renderQuickBar() + renderSegSynthPanel();
  const cd = clsData();
  let d = "";
  if (sid === "cv3_2" || sid === "sig" || IS_SPECIAL) d += renderQuickBar();
  if (sid === "cv2_2") d += cv2NoteHtml();
  if (IS_POSE && sid === "cv4_2") {
    d += renderQuickBar();
    d += `<div class="note">51 チャンネルの内訳: COCO 17 関節 × 3（<code>ch 3k</code>=dx オフセット、<code>ch 3k+1</code>=dy オフセット、<code>ch 3k+2</code>=可視性ロジット）。上のバーから関節を選ぶとその関節専用の寄与と dx/dy/vis マップを見られます。</div>`;
  } else if (sid.startsWith("cv4") || sid.startsWith("proto_")) {
    d += renderQuickBar();
  }
  const mainLabel = sid === "sig"
    ? (IS_POSE ? "person 確信度 (1ch)" : `${NC || 80}ch 最大確信度`)
    : sid === "cv3_2"
      ? (IS_POSE ? "person 生ロジット (1ch)" : `${NC || 80}ch 平均ロジット`)
      : st.isVec
        ? (st.H === 1 ? `出力ベクトル (${st.C} 次元)` : `クエリ行列 (${st.H}×${st.W})`)
        : `全 ${st.C}ch の |値| 平均`;
  const shapeLabel = st.isVec ? (st.H === 1 ? `(1,${st.C})` : `(1,${st.H},${st.W})`) : `(1,${st.C},${st.H},${st.W})`;
  d += `<div class="sec">${sid.startsWith("proto_") ? "P3 共有" : sc.name} · ${esc(st.title)} の実際の出力 ${shapeLabel}</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">${mainLabel}</div>${canv(`data-st-main="1"`, st.isVec ? 168 : 136)}</div>`;
  if (!st.isVec) d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 136)}</div>`;
  d += `<div class="tbox dfl">${histSVG(st.stats)}</div>`;
  (st.ch || []).forEach((c, k) => {
    const chLbl = IS_POSE && sid === "cv4_2" ? `ch ${c.idx} (${PICK_NAMES[Math.floor(c.idx / 3)]} ${["dx", "dy", "vis"][c.idx % 3]})` : `ch ${c.idx}`;
    d += `<div class="tbox"><div class="t">${esc(chLbl)}</div>${canv(`data-ch="${k}"`, 84)}</div>`;
  });
  d += `</div>`;
  if (st.ch && st.ch.length) d += `<div class="formula">標準偏差が大きい上位 ${st.ch.length} チャンネルを表示。明るいほど値が大きい。</div>`;
  if (IS_SEG && sid === "cv4_2") d += renderSegSynthPanel();
  if (D.headType === "classify" && sid === "softmax") d += renderClassifyPanel();
  if (D.headType === "depth" && sid === "head_out") d += renderDepthPanel();
  if (D.headType === "sem" && sid === "softmax") d += renderSemPanel(cd);
  return d;
}

function stageDetail(sc, sid) {
  const st = sc.stages[sid], cd = clsData(), csc = cd ? cd.scales[selScale] : null;
  const shapeLabel = st.isVec ? (st.H === 1 ? `(1,${st.C})` : `(1,${st.H},${st.W})`) : `(1,${st.C},${st.H},${st.W})`;
  let d = `<div class="hdr fam-${stageFam(sid)}"><span class="badge">${sc.name} · ${esc(st.title)}</span><span class="spec">${esc(st.op)}</span></div>`;
  d += `<div class="formula">モジュール: ${esc(st.path)} · 出力 ${shapeLabel}${st.params ? ` · ${fmt(st.params)} params` : ""}</div>`;
  d += `<div class="codeline">${hl(st.code)}</div>`;
  d += `<p class="desc">${esc(st.desc)}</p>`;
  d += renderFnStrip(sc, sid);

  if (IS_POSE && sid === "kpt") return d + renderKptStage(sc, st, cd, csc);
  if (IS_OBB && sid === "ang") return d + renderAngStage(sc, st, cd, csc);
  if ((sid === "cv3_2" || sid === "sig") && !IS_POSE && cd) return d + renderClsLogitStage(sc, sid, cd, csc);
  if (D.headType === "sem" && (sid === "cls_1" || sid === "softmax") && cd) {
    let sd = renderQuickBar();
    sd += `<div class="sec">クラス ch ${cd.id}「${esc(cd.name)}」の${sid === "softmax" ? "確率マップ（softmax 後）" : "生ロジット（softmax 前）"} · ${sc.H}×${sc.W}</div><div class="tensors">`;
    sd += `<div class="tbox"><div class="t">ch ${cd.id} ${esc(cd.name)}</div>${canv(`data-st-main="1"`, 152)}</div>`;
    sd += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 152)}</div></div>`;
    return d + sd + renderSemPanel(cd);
  }
  if (cd && CAM_STAGES.has(sid)) return d + renderCamStage(sc, sid, cd, csc);
  if (sid === "dfl") return d + renderDflStage(sc, st, cd, csc);
  return d + renderDefaultStage(sc, sid, st);
}

function outDetail() {
  const cd = clsData();
  if (D.headType === "classify" && D.cls) {
    let d = `<div class="hdr fam-output"><span class="badge">${HEAD_NAME} 最終出力</span><span class="spec">(${OUT_SHAPE.join(", ")})</span></div>`;
    d += `<div class="formula">${HEAD_NAME} 全体パラメータ: ${fmt(D.detectParams)} · ONNX ${HEAD_ONNX.total} ops (${esc(HEAD_ONNX.file)}) · ImageNet ${D.cls.nc} クラス分類</div>`;
    d += renderFnStrip(curScale(), "out");
    return d + renderClassifyPanel();
  }
  if (D.headType === "depth" && D.depth) {
    let d = `<div class="hdr fam-output"><span class="badge">${HEAD_NAME} 最終出力</span><span class="spec">(${OUT_SHAPE.join(", ")})</span></div>`;
    d += `<div class="formula">${HEAD_NAME} 全体パラメータ: ${fmt(D.detectParams)} · ONNX ${HEAD_ONNX.total} ops (${esc(HEAD_ONNX.file)}) · 単眼深度推定 (FPN 融合 + ConvTranspose ↑2)</div>`;
    d += renderFnStrip(curScale(), "out");
    return d + renderDepthPanel();
  }
  if (D.headType === "sem" && D.sem) {
    let d = `<div class="hdr fam-output"><span class="badge">${HEAD_NAME} 最終出力</span><span class="spec">(${OUT_SHAPE.join(", ")})</span></div>`;
    d += `<div class="formula">${HEAD_NAME} 全体パラメータ: ${fmt(D.detectParams)} · ONNX ${HEAD_ONNX.total} ops (${esc(HEAD_ONNX.file)}) · Cityscapes ${D.sem.nc} クラス</div>`;
    d += renderFnStrip(curScale(), "out");
    return d + renderSemPanel(cd);
  }
  if (D.headType === "rtdetr" && D.rtdetr) {
    let d = `<div class="hdr fam-output"><span class="badge">${HEAD_NAME} 最終出力 (NMS 不要)</span><span class="spec">(${OUT_SHAPE.join(", ")})</span></div>`;
    d += `<div class="formula">${HEAD_NAME} 全体パラメータ: ${fmt(D.detectParams)} · ONNX ${HEAD_ONNX.total} ops (${esc(HEAD_ONNX.file)}) · 6層 Deformable Transformer Decoder (${D.rtdetr.numQueries} queries)</div>`;
    d += renderFnStrip(curScale(), "out");
    return d + renderRtdetrPanel();
  }

  const fCands = filteredCands(), fBoxes = filteredBoxes(), f = dflEntryFor("out");
  let d = `<div class="hdr fam-output"><span class="badge">${HEAD_NAME} 最終出力 &amp; ${IS_OBB ? "回転 NMS" : "NMS"}</span><span class="spec">(${OUT_SHAPE.join(", ")})</span></div>`;
  d += `<div class="formula">${HEAD_NAME} 全体パラメータ: ${fmt(D.detectParams)} · ONNX ${HEAD_ONNX.total} ops (${esc(HEAD_ONNX.file)}) · P3 (6400) + P4 (1600) + P5 (400) = 8400 アンカー</div>`;
  d += renderFnStrip(curScale(), "out");
  d += renderQuickBar();
  d += `<div class="sec">${IS_POSE ? "person 確信度（解像度ごと）" : (cd ? `ch ${cd.id}「${esc(cd.name)}」の確信度（3 スケール共通基準）` : `全 ${NC || 80} クラスの最大確信度（解像度ごと）`)}</div><div class="tensors">`;
  D.scales.forEach((sc, s) => { d += `<div class="tbox"><div class="t">${sc.name} · ${sc.H}×${sc.W} · 最大 ${fmtScore(cd ? cd.scales[s].maxscore : sc.maxscore)}</div>${canv(`data-out-lv="${s}"`, 148)}</div>`; });
  d += `</div><div class="sec">${IS_OBB ? "回転 NMS" : "NMS"}${!IS_POSE && cd ? `（ch ${cd.id}: ${esc(cd.name)}）` : ""}: 候補 ${fCands.length} 個 → 最終検出 ${fBoxes.length} 個${IS_POSE ? "（+ 17 関節骨格）" : IS_SEG ? "（+ マスク）" : IS_OBB ? "（回転矩形）" : ""}</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">候補 ${fCands.length} 個</div>${canv(`id="fig-cand"`, 172)}</div><div class="tbox"><div class="t">${IS_OBB ? "回転 NMS 後" : "NMS 後"} ${fBoxes.length} 個</div>${canv(`id="fig-final"`, 172)}</div>`;
  const listHtml = fBoxes.length
    ? fBoxes.slice(0, 12).map((b, bi) => IS_POSE
      ? `<div class="det-item${selInst === bi ? " active" : ""}" data-inst="${bi}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>Person #${bi + 1} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">${(b.kpts || []).filter(k => k[2] >= 0.25).length}/17点 [${b.xyxy.map(Math.round).join(", ")}]</span></div>`
      : `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>ch${b.cls} ${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">${b.angleDeg !== undefined ? `${b.angleDeg}° ` : ""}[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
    : `<div class="formula">${cd ? `ch ${cd.id}「${esc(cd.name)}」は確信度 0.25 以上の検出なし（最大 ${fmtScore(cd.maxscore)}）` : "検出なし"}</div>`;
  d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
  if (IS_OBB && D.obb) {
    d += `<div class="sec">OBB 回転角 θ の予測分布（cv4 枝 · [-45°, +135°]）</div><div class="tensors"><div class="tbox dfl">${histSVG(D.obb.angleStats, "予測角度 θ (°) の分布", 172)}</div></div>`;
  }
  if (IS_SEG) d += renderSegSynthPanel();
  if (IS_POSE) d += renderPosePersonPanel();
  if (f) d += dflBoxSection(f, `${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3}/${f.stride} マス (${f.gx}, ${f.gy})`, 172);
  return d;
}

/* ---------- 一覧モード・3 スケール比較モード ---------- */
function renderBranchAll(body) {
  const sc = curScale(), cd = clsData();
  const cardOf = sid => {
    const st = sc.stages[sid];
    return `<div class="card fam-${stageFam(sid)}${selStage === sid ? " active" : ""}" data-jump="${selScale},${sid}"><div class="h"><b>${esc(st.title)}</b></div><canvas data-all-st="${selScale},${sid}"></canvas><div class="s">${st.C}ch · ${st.H}×${st.W}</div></div>`;
  };
  let html = `<div class="formula" style="margin-bottom:10px">${sc.name}（${sc.role}）の ${HEAD_NAME} 全中間層${cd ? ` · 選択中: ${IS_POSE ? "kpt" : "ch"}${cd.id} ${esc(cd.name)}` : ""}。クリックで詳細を見る。</div>`;
  html += `<div class="branch-sec"><div class="sec">入力（PAN 出力）</div><div class="branch-grid">${cardOf("in")}</div></div>`;
  for (const br of headBranches(sc)) {
    html += `<div class="branch-sec"><div class="sec">${br.secTitle}</div><div class="branch-grid">${br.ids.map(cardOf).join("")}</div></div>`;
  }
  body.innerHTML = html;
  for (const c of body.querySelectorAll("canvas[data-all-st]")) { const [s, sid] = c.dataset.allSt.split(","); colorized(stageMapSrc(+s, sid), c); }
}

function renderMatrix(body) {
  const cd = clsData();
  let html = `<div class="formula" style="margin-bottom:8px">全 3 スケール（P3/8・P4/16・P5/32）の ${HEAD_NAME} 中間層を横並び比較${cd ? `（${IS_POSE ? "関節" : "クラス"}: ${cd.id}:${esc(cd.name)}）` : ""}。セルをクリックでそのスケール・層を選択。</div>`;
  html += `<div class="mat-wrap"><table class="mat"><thead><tr><th>層 / ステージ</th>${D.scales.map(sc => `<th>${sc.name}<br>${sc.H}×${sc.W} · ${sc.role}</th>`).join("")}</tr></thead><tbody>`;
  for (const sid of D.stageOrder) {
    const title = sid === "in" ? `入力 (${IN_LABEL})` : D.scales[0].stages[sid].title;
    html += `<tr><td class="st-col">${esc(title)}<span class="sub">${esc(MAT_SUB[sid] || "")}</span></td>`;
    for (let s = 0; s < 3; s++) {
      const st = D.scales[s].stages[sid], act = selScale === s && selStage === sid ? " active" : "";
      const extra = cd && (sid === "cv3_2" || sid === "sig") ? `最大 ${fmtScore(cd.scales[s].maxscore)}`
        : cd && sid === "kpt" ? `最大 ${fmtScore(cd.scales[s].kptMaxVis)}`
        : `${st.C}ch · ${st.H}×${st.W}`;
      html += `<td class="cell${act}" data-jump="${s},${sid}"><canvas data-all-st="${s},${sid}"></canvas><div class="meta">${extra}</div></td>`;
    }
    html += `</tr>`;
  }
  body.innerHTML = html + `</tbody></table></div>`;
  for (const c of body.querySelectorAll("canvas[data-all-st]")) { const [s, sid] = c.dataset.allSt.split(","); colorized(stageMapSrc(+s, sid), c); }
}

function renderValues() {
  const body = $("val-body");
  $("mode-sel").classList.toggle("active", mode === "sel");
  $("mode-branch").classList.toggle("active", mode === "branch");
  $("mode-matrix").classList.toggle("active", mode === "matrix");
  if (mode === "branch") return renderBranchAll(body);
  if (mode === "matrix") return renderMatrix(body);

  const sc = curScale(), cd = clsData(), fBoxes = filteredBoxes(), isOut = selStage === "out";
  const isVecStage = !isOut && Boolean(sc.stages[selStage]?.isVec);
  const cardTitle = cd
    ? (IS_POSE ? `入力 · 関節 ${cd.id}:${esc(cd.name)}（検出 ${cd.count}/${D.boxes.length}人）` : `入力 · ch${cd.id} ${esc(cd.name)}（${fBoxes.length ? fBoxes.length + "個" : fmtScore(cd.maxscore)}）`)
    : `入力画像${D.boxes.length ? ` + 検出結果${IS_POSE ? "（骨格）" : IS_SEG ? "（マスク）" : IS_OBB ? "（回転矩形）" : ""}` : ""}`;
  const branchInfo = IS_SPECIAL
    ? `${HEAD_NAME} · ${fmt(D.detectParams)}p · ONNX ${HEAD_ONNX.total} ops`
    : IS_SEG
      ? `Box ${fmt(sc.boxParams)}p / Cls ${fmt(sc.clsParams)}p / Mask ${fmt(sc.maskParams)}p / Proto ${fmt(sc.protoParams)}p`
      : IS_POSE
        ? `Box ${fmt(sc.boxParams)}p / Cls ${fmt(sc.clsParams)}p / Pose ${fmt(sc.kptParams)}p`
        : IS_OBB
          ? `Box ${fmt(sc.boxParams)}p / Cls ${fmt(sc.clsParams)}p / Angle ${fmt(sc.angParams)}p`
          : `Box 枝 ${fmt(sc.boxParams)}p / Class 枝 ${fmt(sc.clsParams)}p`;
  const card = `<div class="input-card"><div class="card-head"><span class="card-title">${cardTitle}</span><span class="card-shape">${sc.name}</span></div>
    <canvas id="in-canvas" width="${IMGSZ}" height="${IMGSZ}"></canvas>
    <div class="mini-row"><button type="button" class="mini${showHeat && !isOut && !isVecStage ? "" : " active"}" data-heat="0">入力${D.boxes.length ? "と検出" : "画像"}</button>${!isOut && !isVecStage ? `<button type="button" class="mini${showHeat ? " active" : ""}" data-heat="1">${selFn !== null ? "この関数の反応を重ねる" : "この層の反応を重ねる"}</button>` : ""}</div>
    <div class="tip">${esc(D.source)} · 元 ${D.orig[0]}×${D.orig[1]}<br>${sc.name} (${sc.H}×${sc.W} · ${sc.role})<br>${branchInfo}</div></div>`;

  let detailHtml;
  if (selFn !== null && gran === "onnx" && onnxListOf(selScale, selStage)[selFn]) {
    detailHtml = onnxFnDetail(sc, selStage, selFn);
  } else if (selFn !== null && !isOut && fnResolved(selScale, selStage, selFn)) {
    detailHtml = fnDetail(sc, selStage, selFn);
  } else {
    detailHtml = isOut ? outDetail() : stageDetail(sc, selStage);
  }
  body.innerHTML = `<div class="val-layout">${card}<div class="detail">${detailHtml}</div></div>`;
  fillValues();
}
