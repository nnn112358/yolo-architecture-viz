/* ================= 右下ペイン: 詳細パネル・タスク別 Head・全層一覧 ================= */
function renderLayerCam(i, l, cd) {
  const cl = cd.layers[i], mLabel = cd.method === "hirescam" ? "HiResCAM" : "空間相関重み付け";
  let d = `<div class="sec">L${i} の出力 ${tup(outShape(i))} · 「${esc(cd.name)}」に対する寄与（${mLabel}）</div>`;
  if (!cl.active) {
    d += `<div class="note">「${esc(cd.name)}」の最大反応アンカーは L${i} の出力を経由しないため、この層からの寄与は 0 です（${esc(cd.targetInfo)}）。</div>`;
    return d + `<div class="tensors"><div class="tbox"><div class="t">参考: 全 ${l.C}ch の |値| 平均</div>${canv(`data-raw-mean="${i}"`, 132)}</div></div>`;
  }
  d += `<div class="tensors"><div class="tbox"><div class="t">ch${cd.id} ${esc(cd.name)} 寄与マップ</div>${canv(`data-mean="${i}"`, 132)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-cam-ov="${i}"`, 132)}</div>`;
  const noImg = [];
  cl.ch.forEach((c, k) => {
    const pctTxt = c.share ? ` · ${Math.max(1, Math.round(c.share * 100))}%` : "";
    if (chImg(i, c)) d += `<div class="tbox"><div class="t">ch ${c.idx}${pctTxt}</div>${canv(`data-ch="${i},${k}"`, 84)}</div>`;
    else noImg.push(`ch ${c.idx}${pctTxt}`);
  });
  d += `</div>`;
  if (noImg.length) d += `<div class="ch-list"><span class="formula" style="align-self:center">寄与上位チャンネル:</span>${noImg.map(t => `<span class="ch-tag">${esc(t)}</span>`).join("")}</div>`;
  const methodDesc = cd.method === "hirescam"
    ? "勾配 × 活性値（<code>ReLU(Σ ∂y/∂A · A)</code>）で寄与を計算し、寄与が大きい順にチャンネルを表示。"
    : "出力のクラス確信度マップとの空間相関が大きいチャンネルで重み付けして表示（ブラウザ推論では逆伝播なしの近似）。";
  return d + `<div class="formula">${esc(cd.targetInfo)}。${methodDesc}</div>`;
}

function renderClassifyHead() {
  let d = `<div class="sec">ImageNet ${D.cls.nc} クラス予測 Top-${D.cls.top.length}（クリックでそのクラスの HiResCAM を全層で表示）</div><div class="prob-list">`;
  const mxP = Math.max(0.01, D.cls.top[0].prob);
  for (const t of D.cls.top) {
    const w = Math.max(2, Math.round(t.prob / mxP * 100));
    d += `<div class="prob-row${selCls === t.id ? " active" : ""}" data-pick-cls="${t.id}" title="クリックで #${t.id} ${esc(t.name)} の HiResCAM を表示"><span class="pn">#${t.id} ${esc(t.name)}</span><span class="pb"><i style="width:${w}%"></i></span><span class="pv">${(t.prob * 100).toFixed(1)}%</span></div>`;
  }
  return d + `</div><div class="formula">Softmax 後の上位確率。クラスをクリックすると、Backbone L0–L${HEAD - 1} のどの領域がその予測に寄与したかを HiResCAM で確認できます。</div>`;
}

function renderDepthHead() {
  const dp = D.depth;
  let d = `<div class="sec">単眼深度推定マップ ${tup(D.out_shape)}（近距離が明るい逆深度 1/d と生深度 d）</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">逆深度 1/d（近いほど明るい）</div>${canv(`data-depth-inv="1"`, 170)}</div>`;
  d += `<div class="tbox"><div class="t">元画像 + 逆深度重ね合わせ</div>${canv(`data-depth-ov="1"`, 170)}</div>`;
  d += `<div class="tbox"><div class="t">生深度 d（遠いほど明るい）</div>${canv(`data-depth-raw="1"`, 170)}</div>`;
  d += `<div class="tbox dfl">${histSVG(dp.stats, "推定深度 d の分布", 170)}</div></div>`;
  return d + `<div class="formula">min=${dp.min} · median=${dp.median} · mean=${dp.mean} · max=${dp.max} · std=${dp.std}（出力解像度 ${dp.H}×${dp.W}）</div>`;
}

function renderSemHead(cd) {
  let d = `<div class="sec">Cityscapes ${D.sem.nc} クラス セマンティックセグメンテーション（${D.sem.H}×${D.sem.W}）</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">クラス色分けマスク</div>${canv(`data-sem-mask="1"`, 180)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-sem-ov="1"`, 180)}</div>`;
  if (cd && cd.probImg) d += `<div class="tbox"><div class="t">ch${cd.id} ${esc(cd.name)} 確率マップ</div>${canv(`data-sem-prob="1"`, 180)}</div>`;
  d += `</div><div class="sec">予測クラス面積割合（クリックでそのクラスの確率マップ &amp; 全層 HiResCAM を表示）</div><div class="prob-list">`;
  const mxPct = Math.max(1, D.sem.shares[0].pct);
  for (const sh of D.sem.shares) {
    const w = sh.pct > 0 ? Math.max(2, Math.round(sh.pct / mxPct * 100)) : 0;
    d += `<div class="prob-row${selCls === sh.id ? " active" : ""}" data-pick-cls="${sh.id}" title="クリックで ${esc(sh.name)} の HiResCAM を表示"><span class="sem-swatch" style="background:${sh.color}"></span><span class="pn">${sh.id}: ${esc(sh.name)}</span><span class="pb"><i style="width:${w}%;background:${sh.color}"></i></span><span class="pv">${sh.pct.toFixed(1)}%</span></div>`;
  }
  return d + `</div>`;
}

function renderRtdetrHead() {
  const fCands = filteredCands(), fBoxes = filteredBoxes();
  let d = renderClassQuickBar(D, selCls);
  d += `<div class="sec">RT-DETR 300 オブジェクトクエリ直接検出（NMS 不要 · conf ≥ 0.35: ${fBoxes.length} 個 / conf ≥ 0.15: ${fCands.length} 個）</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">クエリ候補 ${fCands.length} 個 (≥0.15)</div>${canv(`id="fig-cand"`, 180)}</div>`;
  d += `<div class="tbox"><div class="t">検出結果 ${fBoxes.length} 個 (≥0.35, NMSなし)</div>${canv(`id="fig-final"`, 180)}</div>`;
  d += `<div class="tbox dfl">${histSVG(D.rtdetr.scoreStats, "全 300 クエリの確信度分布", 170)}</div>`;
  const listHtml = fBoxes.length
    ? fBoxes.slice(0, 12).map(b => `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
    : `<div class="formula">確信度 0.35 以上のクエリなし</div>`;
  d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
  d += `<div class="sec">上位オブジェクトクエリ（全 ${D.rtdetr.numQueries} クエリ中 Top-${D.rtdetr.topQueries.length}）</div><div class="prob-list">`;
  for (const q of D.rtdetr.topQueries.slice(0, 10)) {
    d += `<div class="prob-row${selCls === q.cls ? " active" : ""}" data-pick-cls="${q.cls}"><span class="pn">Q#${q.q} · ${esc(q.name)}</span><span class="pb"><i style="width:${Math.round(q.conf * 100)}%;background:${CLS_COLOR(q.name)}"></i></span><span class="pv">${q.conf.toFixed(3)}</span></div>`;
  }
  return d + `</div>`;
}

function renderSegPanel(fBoxes) {
  const idx = Math.min(selInst, Math.max(0, fBoxes.length - 1)), sb = fBoxes[idx];
  let d = `<div class="sec">Segment: 32 枚のベースマスク（ProtoNet 160×160）× 32ch マスク係数 → インスタンスマスク</div>`;
  if (fBoxes.length > 1) {
    d += `<div class="cls-quick"><span class="lbl">確認する物体:</span>` + fBoxes.slice(0, 8).map((b, bi) => `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">#${bi + 1} ${esc(b.name)} (${b.conf.toFixed(2)})</button>`).join("") + `</div>`;
  }
  if (sb && sb.mc) {
    d += `<div class="tensors"><div class="tbox dfl">${segCoeffSVG(sb)}</div><div class="tbox"><div class="t">合成＋切り抜き結果 (#${idx + 1} ${esc(sb.name)})</div>${canv(`id="fig-seg-one" data-inst="${idx}"`, 160)}</div></div>`;
    const ranked = sb.mc.map((v, k) => ({ k, v, a: Math.abs(v) })).sort((p, q) => q.a - p.a);
    const list = showAllProtos ? D.seg.protos.map(p => ({ k: p.idx, v: sb.mc[p.idx] })) : ranked.slice(0, 8);
    d += `<div class="cls-quick" style="margin-top:6px"><span class="lbl">${showAllProtos ? "全 32 枚のベースマスク（P0–P31）" : "寄与が大きいベースマスク上位 8 枚（|係数| 順）"}:</span><button type="button" class="mini" data-toggle-protos="1">${showAllProtos ? "上位 8 枚に戻す" : "全 32 枚を見る"}</button></div>`;
    d += `<div class="proto-grid">` + list.map(p => `<div class="tbox"><div class="t">P${p.k} (${p.v >= 0 ? "+" : ""}${p.v.toFixed(2)})</div>${canv(`data-proto="${p.k}"`, 58)}</div>`).join("") + `</div>`;
  } else {
    d += `<div class="proto-grid">` + D.seg.protos.slice(0, 8).map(p => `<div class="tbox"><div class="t">P${p.idx}</div>${canv(`data-proto="${p.idx}"`, 58)}</div>`).join("") + `</div>`;
  }
  return d;
}

function renderPosePanel(fBoxes) {
  const idx = Math.min(selInst, fBoxes.length - 1), pb = fBoxes[idx], kNames = D.pose.kptNames;
  let d = `<div class="sec">Pose: COCO 17 キーポイント骨格（検出 ${fBoxes.length} 人）</div>`;
  if (fBoxes.length > 1) {
    d += `<div class="cls-quick"><span class="lbl">確認する人物:</span>` + fBoxes.map((b, bi) => {
      const vis = (b.kpts || []).filter(k => k[2] >= 0.25).length;
      return `<button type="button" class="mini${bi === idx ? " active" : ""}" data-inst="${bi}">Person #${bi + 1} (${b.conf.toFixed(2)} · ${vis}/17点)</button>`;
    }).join("") + `</div>`;
  }
  if (pb && pb.kpts) {
    d += `<div class="tensors"><div class="tbox"><div class="t">Person #${idx + 1} の骨格</div>${canv(`id="fig-pose-one" data-inst="${idx}"`, 168)}</div>`;
    d += `<div class="kpt-grid" style="flex:1;min-width:240px">` + pb.kpts.map((kp, ki) => {
      const pct = Math.round(kp[2] * 100), col = ki < 5 ? "#38bdf8" : ki < 11 ? "#f59e0b" : "#ec4899";
      return `<div class="kpt-row${kp[2] < 0.25 ? " low" : ""}" title="${kNames[ki]}: (${kp[0]}, ${kp[1]}) conf=${kp[2].toFixed(3)}"><span class="kn">${ki}:${kNames[ki]}</span><span class="kb"><i style="width:${pct}%;background:${col}"></i></span><span class="kv">${kp[2].toFixed(2)}</span></div>`;
    }).join("") + `</div></div>`;
  }
  return d;
}

function renderDetectHead(cd) {
  const lvs = activeLevels(), fCands = filteredCands(), fBoxes = filteredBoxes(), f = activeDfl();
  let d = renderClassQuickBar(D, selCls);
  d += `<div class="sec">${cd ? `クラス ch ${cd.id}「${esc(cd.name)}」の確信度（sigmoid 後）· 解像度ごと（3 スケール共通基準）` : `クラス（${NC}ch）の最大確信度（sigmoid 後）· 解像度ごと`}</div><div class="tensors">`;
  lvs.forEach((v, k) => {
    const pLv = Math.round(Math.log2(v.stride));
    d += `<div class="tbox"><div class="t">P${pLv}/${v.stride} · ${v.H}×${v.W} · 最大 ${fmtScore(v.maxscore)}</div>${canv(`data-level="${k}"`, 150)}</div>`;
  });
  d += `</div><div class="sec">${TASK === "obb" ? "回転 NMS" : "NMS"}${cd ? `（ch ${cd.id}: ${esc(cd.name)}）` : ""}: 確信度 0.25 以上の候補 ${fCands.length} 個 → 重なりを除いて ${fBoxes.length} 個</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">候補 ${fCands.length} 個</div>${canv(`id="fig-cand"`, 180)}</div><div class="tbox"><div class="t">NMS 後 ${fBoxes.length} 個${TASK === "seg" ? "（+ マスク）" : TASK === "pose" ? "（+ 骨格）" : TASK === "obb" ? "（回転矩形）" : ""}</div>${canv(`id="fig-final"`, 180)}</div>`;
  const listHtml = fBoxes.length
    ? fBoxes.slice(0, 12).map(b => `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}" title="${selCls === b.cls ? "クリックで全クラスに戻す" : "クリックでこのクラスに絞る"}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">${b.angleDeg !== undefined ? `${b.angleDeg}° ` : ""}[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
      + (fBoxes.length > 12 ? `<div class="formula">ほか ${fBoxes.length - 12} 個</div>` : "")
    : `<div class="formula">${cd ? `ch ${cd.id}「${esc(cd.name)}」は確信度 0.25 以上の検出なし（最大確信度 ${fmtScore(cd.maxscore)}）。下の図は最大反応アンカーの予測。` : "確信度 0.25 以上の検出なし"}</div>`;
  d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
  if (TASK === "obb" && D.obb) {
    d += `<div class="sec">OBB 回転角 θ の予測分布（[-45°, +135°] · cv4 枝）</div><div class="tensors">`;
    D.levels.forEach((v, k) => { if (v.angleHeat) d += `<div class="tbox"><div class="t">P${Math.round(Math.log2(v.stride))}/${v.stride} 角度 θ マップ</div>${canv(`data-obb-ang="${k}"`, 132)}</div>`; });
    d += `<div class="tbox dfl">${histSVG(D.obb.angleStats, "予測角度 θ (°) の分布", 170)}</div></div>`;
  }
  if (TASK === "seg" && D.seg) d += renderSegPanel(fBoxes);
  if (TASK === "pose" && D.pose && fBoxes.length) d += renderPosePanel(fBoxes);
  const boxHdr = f.probs
    ? `DFL: 箱の 4 辺を ${REG_MAX} 段階の確率分布で予測し、期待値を距離にする（${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3} のマス (${f.gx}, ${f.gy}) · stride ${f.stride}）`
    : `箱の直接回帰（DFL なし, reg_max=1）: 4 辺の距離を直接予測（${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3} のマス (${f.gx}, ${f.gy}) · stride ${f.stride}）`;
  const figLbl = f.probs ? `期待値 × ${f.stride} = 中心からの距離` : `予測値 × ${f.stride} = 中心からの距離`;
  d += `<div class="sec">${boxHdr}</div>`;
  return d + `<div class="tensors"><div class="tbox dfl">${dflSVG(f)}</div><div class="tbox"><div class="t">${figLbl}</div>${canv(`id="fig-dfl"`, 180)}</div></div>`;
}

function tensorsOf(i) {
  let d = "";
  const cd = clsData();
  if (i >= 0 && i < HEAD) {
    const l = D.layers[i];
    if (cd) d += renderLayerCam(i, l, cd);
    else {
      d += `<div class="sec">L${i} の出力 ${tup(outShape(i))} · ${D.sample ? esc(D.source) : "読み込んだ画像"}で実際に計算した値</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">全 ${l.C}ch の |値| 平均</div>${canv(`data-mean="${i}"`, 132)}</div>`;
      l.ch.forEach((c, k) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-ch="${i},${k}"`, 84)}</div>`; });
      d += `</div><div class="formula">ばらつき（標準偏差）が大きい順に 8 チャンネル。明るいほど値が大きい。</div>`;
    }
  }
  if (ATTN_LAYER !== null && i === ATTN_LAYER && activeAttn()) {
    const at = activeAttn();
    d += `<div class="sec">自己注意の重み: 「${esc(at.qname)}」の中心のマス（白枠）が、${at.H * at.W} マスのどこを見ているか</div><div class="tensors">`;
    for (let h = 0; h < at.heads; h++) d += `<div class="tbox"><div class="t">head ${h} · softmax(q·k/√d)</div>${canv(`data-attn="${h}"`, 168)}</div>`;
    d += `</div>`;
  }
  if (i === HEAD) {
    if (TASK === "classify" && D.cls) d += renderClassifyHead();
    else if (TASK === "depth" && D.depth) d += renderDepthHead();
    else if (TASK === "sem" && D.sem) d += renderSemHead(cd);
    else if (TASK === "rtdetr" && D.rtdetr) d += renderRtdetrHead();
    else d += renderDetectHead(cd);
  }
  if (i === -1) {
    const chs = IN_CH === 1 ? ["Gray (Y)"] : ["R", "G", "B"];
    d += `<div class="sec">チャンネルごとの値</div><div class="tensors">${chs.map((c, k) => `<div class="tbox"><div class="t">x[0, ${k}] (${c})</div>${canv(`data-rgb="${k}"`, 120)}</div>`).join("")}</div>`;
  }
  return d;
}

/* ---------- ユニット詳細（ONNX / PyTorch） ---------- */
function onnxUnitDetail(i, k) {
  const us = ONNX_OPS[i].units, u = us[k], isLast = Boolean(u.isOut) || k === us.length - 1;
  let d = `<div class="hdr fam-${UFAM[u.kind] || "structure"}"><span class="badge">L${i} · ${esc(u.onnxOp)}</span><span class="spec">${esc(unitLabel(u))}</span>
    <button type="button" class="act-btn" data-up="${i}">↑ L${i} 全体に戻る</button></div>`;
  d += `<div class="onnx-path">${esc(u.onnxName)}</div>`;
  d += `<div class="codeline">${hlCode(`${u.lhs} = ${u.rhs}`)}</div>`;
  const srcs = [...u.ext, ...u.srcs.map(j => us[j].lhs)];
  d += `<div class="formula">入力 ${srcs.map(esc).join(", ") || "（定数）"} → 出力 ${shapeTxt(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""}</div>`;
  d += renderOnnxInspector(u);

  const ptIdx = u.ptUnit;
  if (ptIdx !== null && ptIdx !== undefined && OPS[i].units[ptIdx]) {
    const pu = OPS[i].units[ptIdx];
    d += `<div class="sec">対応する PyTorch 実装（${esc(pu.lhs)} = ${esc(unitLabel(pu))}）</div>`;
    d += `<div class="codeline">${hlCode(`${pu.lhs} = ${pu.rhs}`)}</div>`;
    const firstCode = pu.ops.find(o => o.code);
    if (firstCode && firstCode.code) {
      d += `<div class="formula">${esc(firstCode.code.file)}:${firstCode.code.line} · <code>${esc(firstCode.code.text)}</code></div>`;
    }
  }
  if (NOTES[i]) d += `<div class="note">${NOTES[i]}</div>`;
  if (isLast) d += `<div class="formula">この ONNX 演算の出力が L${i} の出力 ${vname(i)} になる。</div>` + tensorsOf(i);
  else if (ptIdx !== null && ptIdx !== undefined && OPS[i].units[ptIdx]) d += unitTensors(i, ptIdx);
  return d;
}

function unitDetail(i, k) {
  if (gran === "onnx") return onnxUnitDetail(i, k);
  const u = OPS[i].units[k], last = k === OPS[i].units.length - 1;
  let d = `<div class="hdr fam-${UFAM[u.kind] || "structure"}"><span class="badge">L${i} · ${esc(u.lhs)}</span><span class="spec">${esc(unitLabel(u))}</span>
    <button type="button" class="act-btn" data-up="${i}">↑ L${i} 全体に戻る</button></div>`;
  d += `<div class="codeline">${hlCode(`${u.lhs} = ${u.rhs}`)}</div>`;
  const srcs = [...u.ext, ...u.srcs.map(j => OPS[i].units[j].lhs)];
  d += `<div class="formula">入力 ${srcs.map(esc).join(", ") || "（定数）"} → 出力 ${shapeTxt(u.out)}${u.params ? ` · ${fmt(u.params)} params` : ""}</div>`;
  d += `<div class="sec">実際に呼ばれた PyTorch の関数（${u.ops.length} 回）</div><table class="ops">`;
  for (const o of u.ops) {
    const rep = o.repr ? (o.repr.startsWith("SiLU") ? "nn.SiLU()" : "nn." + o.repr.replace(/, eps=.*\)$/, ")")) : "";
    d += `<tr><td class="fn">${esc(o.op)}</td><td><div><b>${esc(o.path)}</b> <span style="color:var(--muted)">(${esc(o.mod)})</span></div>`;
    if (rep) d += `<div>${esc(rep)}${o.params ? ` · ${fmt(o.params)} params` : ""}</div>`;
    d += `<div style="color:var(--muted)">${o.ins.map(shapeTxt).join(" , ")} → ${shapeTxt(o.out)}</div>`;
    if (o.code) d += `<div class="src">${esc(o.code.file)}:${o.code.line}  <b>${esc(o.code.text)}</b></div>`;
    if (o.site) d += `<div class="src">← ${esc(o.site.file)}:${o.site.line}  ${esc(o.site.text)}</div>`;
    d += `</td></tr>`;
  }
  d += `</table>`;
  if (u.ops.some(o => o.op === "F.batch_norm")) d += `<div class="formula">F.batch_norm の実際の引数: (input, bn.running_mean, bn.running_var, bn.weight, bn.bias, training=False, eps=0.001)</div>`;
  if (NOTES[i]) d += `<div class="note">${NOTES[i]}</div>`;
  if (last) d += `<div class="formula">この演算の出力が L${i} の出力 ${vname(i)} になる。</div>` + tensorsOf(i);
  else d += unitTensors(i, k);
  return d;
}

function unitTensors(i, k) {
  const vs = UVALS[i] && UVALS[i][k], u = OPS[i].units[k], cd = clsData();
  let head = "";
  if (i === HEAD && CLS_UNITS[k]) {
    const lvs = activeLevels();
    head += renderClassQuickBar(D, selCls);
    head += `<div class="sec">${cd ? `クラス ch ${cd.id}「${esc(cd.name)}」の確信度（sigmoid 後）` : "全 80 クラスの最大確信度（sigmoid 後）"}</div><div class="tensors">`;
    for (const li of CLS_UNITS[k]) {
      const v = lvs[li];
      head += `<div class="tbox"><div class="t">P${li + 3}/${v.stride} · ${v.H}×${v.W} · 最大 ${fmtScore(v.maxscore)}</div>${canv(`data-level="${li}"`, 150)}</div>`;
    }
    head += `</div>`;
  }
  if (!vs) return head;
  if (!D.sample) return head + `<div class="formula">層の途中の演算の値は、サンプル画像（${esc(SAMPLE.source)}）で計算したものだけを持っている。「サンプルに戻す」を押すと表示される。読み込んだ画像では層の出力（最後の演算）だけを計算する。</div>`;
  const names = u.lhs.split(", ");
  let d = head + (cd && !(i === HEAD && CLS_UNITS[k]) ? `<div class="formula">※ 層内の途中演算の値はクラス非依存の実際の出力テンソルです。「${esc(cd.name)}」別の寄与は L${i} 全体（または最後の演算）で確認できます。</div>` : "");
  vs.forEach((v, o) => {
    const shape = Array.isArray(u.out[0]) ? u.out[o] : u.out;
    d += `<div class="sec">${esc(names[o] || u.lhs)} ${tup(shape)} · ${esc(SAMPLE.source)} で実際に計算した値</div><div class="tensors">`;
    if (v.kind === "map") {
      d += `<div class="tbox"><div class="t">全 ${shape[1]}ch の |値| 平均</div>${canv(`data-uv="${i},${k},${o},m"`, 132)}</div>`;
      v.ch.forEach((c, j) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-uv="${i},${k},${o},${j}"`, 84)}</div>`; });
    } else {
      const dw = 300, dh = Math.max(44, Math.min(170, Math.round(dw * v.rows / v.cols)));
      d += `<div class="tbox"><div class="t">${fmt(v.rows)} 行 × ${fmt(v.cols)} 列に並べた値</div>${canv(`data-uv="${i},${k},${o},m"`, dw, dh)}</div>`;
    }
    d += `<div class="tbox dfl">${histSVG(v, "値の分布（橙の線 = 0）", 168)}</div></div>`;
  });
  return d + `<div class="formula">${vs[0].kind === "map" ? "ばらつき（標準偏差）が大きい順に 4 チャンネル。" : "最後の次元を横に、それより前の次元をまとめて縦に並べた。"}明るいほど値が大きい。</div>`;
}

function renderAll(body) {
  const cd = clsData(), fBoxes = filteredBoxes(), dfl = activeDfl();
  const hdr = cd ? `各層の「${esc(cd.name)}」に対する寄与（${cd.method === "hirescam" ? "HiResCAM" : "空間相関"}）。クリックでその層を選ぶ。` : `各層の出力（全チャンネルの |値| 平均）。クリックでその層を選ぶ。`;
  let s = `<div class="formula" style="margin-bottom:8px">${hdr}</div><div class="all">`;
  s += `<div class="card fam-structure${sel.layer === -1 ? " active" : ""}" data-l="-1"><div class="h"><b>x</b>入力</div><canvas data-final="0"></canvas><div class="s">${IN_CH}×${IMGSZ}×${IMGSZ}</div></div>`;
  for (let i = 0; i < N; i++) {
    const [, C, H, W] = outShape(i);
    s += `<div class="card fam-${famOf(i)}${sel.layer === i ? " active" : ""}" data-l="${i}"><div class="h"><b>L${i}</b>${esc(NAME[i])}</div>`;
    if (i < HEAD) s += `<canvas data-mean="${i}"></canvas><div class="s">${cd && !cd.layers[i].active ? "寄与なし · " : ""}${C}×${H}×${W}</div>`;
    else if (TASK === "depth" && D.depth) s += `<canvas data-depth-inv="1"></canvas><div class="s">${tup(D.out_shape)} · ${D.depth.min}–${D.depth.max}m</div>`;
    else if (TASK === "sem" && D.sem) s += `<canvas data-sem-mask="1"></canvas><div class="s">${tup(D.out_shape)} · ${D.sem.nc}ch</div>`;
    else if (TASK === "classify" && D.cls) s += `<canvas data-final="0"></canvas><div class="s">${esc(D.cls.top[0].name)} (${(D.cls.top[0].prob * 100).toFixed(0)}%)</div>`;
    else s += `<canvas data-final="1"></canvas><div class="s">${tup(D.out_shape)} → ${cd && !fBoxes.length ? `最大 ${fmtScore(cd.maxscore)}` : `${fBoxes.length} 個`}</div>`;
    s += `</div>`;
  }
  body.innerHTML = s + "</div>";
  paintAllModeCanvases(body, cd, fBoxes, dfl);
}

function renderValues() {
  const body = $("val-body");
  $("mode-sel").classList.toggle("active", mode === "sel");
  $("mode-all").classList.toggle("active", mode === "all");
  if (mode === "all") return renderAll(body);

  const i = sel.layer, cd = clsData(), fBoxes = filteredBoxes();
  const cardTitle = cd ? `入力 · ch${cd.id} ${esc(cd.name)}（${fBoxes.length ? fBoxes.length + "個" : fmtScore(cd.maxscore)}）` : `入力画像${D.boxes.length ? " + 検出結果" : ""}`;
  const heatBtn = cd ? `L${i} の ${esc(cd.name)} 寄与を重ねる` : `L${i} の反応を重ねる`;
  const inferTip = META.canInfer ? "<br>画像をドロップ・貼り付けしても差し替えられる（全層をブラウザで再計算）" : "";
  const card = `<div class="input-card" id="input-card"><div class="card-head"><span class="card-title">${cardTitle}</span><span class="card-shape">(1,${IN_CH},${IMGSZ},${IMGSZ})</span></div>
    <canvas id="in-canvas" width="640" height="640"></canvas>
    <div class="mini-row"><button type="button" class="mini${showHeat && i >= 0 && i < HEAD ? "" : " active"}" data-heat="0">入力と検出</button>${i >= 0 && i < HEAD ? `<button type="button" class="mini${showHeat ? " active" : ""}" data-heat="1">${heatBtn}</button>` : ""}</div>
    <div class="tip">${esc(D.source)} · 元 ${D.orig[0]}×${D.orig[1]}${inferTip}</div></div>`;

  let d = "";
  if (sel.unit !== null) {
    d = unitDetail(i, sel.unit);
  } else {
    const ins = i >= 0 ? inputsOf(i) : [];
    d += `<div class="hdr fam-${famOf(i)}"><span class="badge">${i < 0 ? "入力 x" : `L${i} · ${typ(i)}`}</span>${i >= 0 ? `<span class="spec">${esc(spec(i))}</span>` : ""}`;
    if (i >= 0) d += `<button type="button" class="act-btn" data-exp="${i}">${expanded.has(i) ? "⊟ 展開を閉じる" : (gran === "onnx" ? `⊞ ONNX の演算に展開 (${ONNX_OPS[i].units.length} ops)` : `⊞ PyTorch の演算に展開 (${OPS[i].units.length} units)`)}</button>`;
    const hp = HEAD_PAGES[META.id];
    if (i === HEAD && hp) d += `<a class="act-btn" href="${hp[0]}" style="text-decoration:none;display:inline-flex;align-items:center">${hp[1]}</a>`;
    d += `</div><div class="formula">${i >= 0 ? `入力 ${ins.map(j => `${vname(j)} ${tup(outShape(j))}`).join(" + ")} → ` : ""}出力 ${tup(outShape(i))}${i >= 0 ? ` · ${fmt(paramsOf(i))} params` : ""}</div>`;
    d += `<p class="desc">${descOf(i)}</p>`;
    if (i >= 0) {
      const us = usersOf(i);
      d += `<div class="strip">中身 (${gran === "onnx" ? "ONNX" : "PyTorch"}): ${unitsOf(i).map(u => esc(unitLabel(u))).join(" → ")}</div>`;
      d += `<div class="formula">${ROLE[i] ? ROLE[i] + " · " : ""}${us.length ? `この出力を使う層: ${us.map(j => "L" + j).join(", ")}` : "最終出力"}</div>`;
    }
    if (NOTES[i]) d += `<div class="note">${NOTES[i]}</div>`;
    d += tensorsOf(i);
  }
  body.innerHTML = `<div class="val-layout">${card}<div class="detail">${d}</div></div>`;
  fillValues();
}
