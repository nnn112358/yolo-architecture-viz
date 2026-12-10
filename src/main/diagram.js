/* ================= 左ペイン: SVG 構造図・展開レイアウト・画像表示トグル ================= */
const NW = 184, NH = 52, CGAP = 58, TOP = 64, DET_H = 120;
const SW = 150, SH = 34, SGX = 14, SGY = 20, SHEAD = 28, SPAD = 18;
const subCache = {};
const svgThumb = {};
let geo = null, zoom = 1;

function nodeDims() {
  if (thumbSize <= 48) return { nw: Math.max(NW, thumbSize + 142), nh: Math.max(NH, thumbSize + 22), stack: false };
  return { nw: Math.max(NW, thumbSize + 24), nh: 22 + thumbSize + 20, stack: true };
}

function subLayout(i) {
  const ck = gran + ":" + i;
  if (subCache[ck]) return subCache[ck];
  const units = unitsOf(i), ins = [];
  units.forEach(u => u.ext.forEach(e => { if (!ins.includes(e)) ins.push(e); }));
  const depth = [];
  units.forEach((u, k) => { depth[k] = Math.max(0, ...u.srcs.map(s => depth[s])) + 1; });
  const levels = [ins.map(n => ({ io: n }))];
  units.forEach((u, k) => { (levels[depth[k]] ||= []).push({ u: k }); });
  for (let d = 0; d < levels.length; d++) levels[d] ||= [];
  const per = Math.max(...levels.map(l => l.length));
  const w = Math.max(NW + 60, SPAD * 2 + per * SW + (per - 1) * SGX, `L${i} · self.model[${i}] · ${spec(i)}`.length * 6 + 84);
  const h = SHEAD + SPAD + levels.length * SH + (levels.length - 1) * SGY + SPAD;
  const pos = { io: {}, u: [] };
  levels.forEach((lv, d) => {
    if (d > 0) {
      const bx = n => {
        const u = units[n.u];
        const xs = [...u.srcs.map(s => pos.u[s].cx), ...u.ext.map(e => pos.io[e].cx)];
        return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : w / 2;
      };
      lv.forEach(n => n.bx = bx(n));
      lv.sort((a, b) => a.bx - b.bx);
    }
    const tot = lv.length * SW + (lv.length - 1) * SGX;
    let x = (w - tot) / 2;
    const y = SHEAD + SPAD + d * (SH + SGY);
    lv.forEach(n => {
      const p = { x, y, w: SW, h: SH, cx: x + SW / 2 };
      if (n.io) pos.io[n.io] = p; else pos.u[n.u] = p;
      x += SW + SGX;
    });
  });
  return subCache[ck] = { w, h, pos, ins };
}

function layout() {
  const { nw, nh } = nodeDims(), COMPACT_H = 42;
  const rowH = Array(NROWS).fill(COMPACT_H + 14), colW = Array(NCOLS).fill(NW), sizes = {};
  for (let i = 0; i < N; i++) {
    let w, h;
    if (expanded.has(i)) { const s = subLayout(i); w = s.w; h = s.h; }
    else if (i === HEAD) { w = NW; h = DET_H; }
    else if (hasImg(i)) { w = nw; h = nh; }
    else { w = NW; h = COMPACT_H; }
    sizes[i] = { w, h };
    rowH[ROW[i]] = Math.max(rowH[ROW[i]], h + (expanded.has(i) ? 18 : 14));
    colW[COL(i)] = Math.max(colW[COL(i)], w);
  }
  const rowY = [TOP];
  for (let r = 1; r <= NROWS; r++) rowY[r] = rowY[r - 1] + rowH[r - 1];
  const colX = [24];
  for (let c = 1; c < NCOLS; c++) colX[c] = colX[c - 1] + colW[c - 1] + CGAP;
  const box = {};
  for (let i = 0; i < N; i++) {
    const c = COL(i), r = ROW[i], cx = colX[c] + colW[c] / 2, { w, h } = sizes[i];
    const y = expanded.has(i) ? rowY[r] : rowY[r] + (rowH[r] - 14 - h) / 2;
    box[i] = { x: cx - w / 2, y, w, h, cx };
  }
  box[-1] = { x: box[0].cx - 22, y: Math.max(20, box[0].y - 40), w: 44, h: 22, cx: box[0].cx };
  const bottom = Math.max(...Object.values(box).map(b => b.y + b.h));
  return { box, W: colX[NCOLS - 1] + colW[NCOLS - 1] + 30, H: bottom + 24, colX, colW, rowY };
}

const portY = (i, box) => box.y + (expanded.has(i) ? 26 : box.h / 2);

function edgePath(a, b, k, nIn) {
  const A = geo.box[a], B = geo.box[b];
  if (a < 0 || COL(a) === COL(b)) {
    return B.y > A.y ? `M${A.cx},${A.y + A.h} L${B.cx},${B.y - 2}` : `M${A.cx},${A.y} L${B.cx},${B.y + B.h + 2}`;
  }
  const sy = portY(a, A);
  const ty = b === HEAD && !expanded.has(HEAD) ? B.y + 46 + k * 20 : portY(b, B) + (nIn > 1 ? (k - (nIn - 1) / 2) * 10 : 0);
  const xm = B.x - 14 - k * 9;
  return `M${A.x + A.w},${sy} L${xm},${sy} L${xm},${ty} L${B.x - 2},${ty}`;
}

/* ---------- 中間層サムネイル表示トグル ---------- */
function updateLayerVisBtn() {
  const btn = $("layer-vis-btn");
  btn.textContent = `画像表示 ${HEAD - hiddenImgs.size}/${HEAD}`;
  btn.classList.toggle("filtered", hiddenImgs.size > 0 && !layerDrawerOpen);
  btn.classList.toggle("active", layerDrawerOpen);
  btn.setAttribute("aria-expanded", String(layerDrawerOpen));
}

function toggleLayerDrawer(open) {
  layerDrawerOpen = open ?? !layerDrawerOpen;
  $("layer-drawer").hidden = !layerDrawerOpen;
  updateLayerVisBtn();
  if (layerDrawerOpen) renderLayerDrawer();
}

function renderLayerDrawer() {
  $("layer-groups").innerHTML = LAYER_GROUPS.map((g, gi) => {
    const allOff = g.ids.every(i => hiddenImgs.has(i));
    const chips = g.ids.map(i => `<button type="button" class="lv-chip fam-${famOf(i)}${hiddenImgs.has(i) ? " off" : ""}" data-lvis="${i}" title="L${i} ${esc(NAME[i])} の画像を ON/OFF"><b>L${i}</b>${esc(NAME[i])}</button>`).join("");
    return `<div class="lg-row"><button type="button" class="lg-head${allOff ? " off" : ""}" data-lgrp="${gi}" title="${g.name} の画像をまとめて切替">${g.name}</button><div class="lg-chips">${chips}</div></div>`;
  }).join("");
}

function toggleLayerImg(i, hide) {
  if (i < 0 || i >= HEAD) return;
  const wantHide = hide ?? !hiddenImgs.has(i);
  if (wantHide) hiddenImgs.add(i); else hiddenImgs.delete(i);
  if (layerDrawerOpen) renderLayerDrawer();
  renderDiagram();
}

function applyLayerPreset(kind) {
  hiddenImgs.clear();
  const detIds = inputsOf(HEAD), bbIds = LAYER_GROUPS[0].ids;
  const keeps = { key: new Set([0, 1, 4, 6, bbIds[bbIds.length - 1], ...detIds]), det: new Set(detIds), backbone: new Set(bbIds), none: new Set() };
  if (kind in keeps) for (let i = 0; i < HEAD; i++) if (!keeps[kind].has(i)) hiddenImgs.add(i);
  if (layerDrawerOpen) renderLayerDrawer();
  renderDiagram();
}

/* ---------- ノード SVG 描画 ---------- */
function headCardLines() {
  if (TASK === "classify" && D.cls) {
    const top1 = D.cls.top[0];
    return { rows: ["GlobalAvgPool → 1280", `Linear → ${D.cls.nc} classes`, `Top-1: ${top1.name} (${(top1.prob * 100).toFixed(1)}%)`], foot: `→ ${tup(D.out_shape)} Softmax` };
  }
  if (TASK === "depth" && D.depth) {
    return { rows: ["P3/8 + P4/16 + P5/32 融合", `ConvTranspose ↑2 (${D.depth.H}×${D.depth.W})`, `深度 ${D.depth.min}–${D.depth.max}m`], foot: `→ ${tup(D.out_shape)} Depth` };
  }
  if (TASK === "sem" && D.sem) {
    const t2 = D.sem.shares.slice(0, 2).map(x => `${x.name} ${Math.round(x.pct)}%`).join(" · ");
    return { rows: [`P3 80×80 → ${D.sem.nc} クラス`, "ピクセル単位分類", t2], foot: `→ ${tup(D.out_shape)} ArgMax` };
  }
  if (TASK === "rtdetr") {
    return { rows: ["P3/8 · P4/16 · P5/32", "6 層 Deformable Decoder", "300 クエリ · NMS 不要"], foot: `→ ${tup(D.out_shape)} · ${D.boxes.length} 検出` };
  }
  if (TASK === "obb") {
    return { rows: ["P3/8 · 80×80 · 小", "P4/16 · 40×40 · 中", "P5/32 · 20×20 · 大"], foot: `→ ${tup(D.out_shape)} · 回転角 θ` };
  }
  const lvRows = D.levels && D.levels.length === 2
    ? ["P4/16 · 40×40 · 中", "P5/32 · 20×20 · 大", "2 スケール · 2000 マス"]
    : ["P3/8 · 80×80 · 小", "P4/16 · 40×40 · 中", "P5/32 · 20×20 · 大"];
  const foot = TASK === "seg" ? `→ ${tup(D.out_shape)} + 32 masks` : TASK === "pose" ? `→ ${tup(D.out_shape)} · 17 kpts` : `→ ${tup(D.out_shape)} → NMS`;
  return { rows: lvRows, foot };
}

function nodeSVG(i) {
  const b = geo.box[i], lit = sel.layer === i && sel.unit === null ? " lit" : "", [, C, H, W] = outShape(i);
  const showIm = hasImg(i), noImgCls = i < HEAD && !showIm ? " no-img" : "";
  let s = `<g class="node fam-${famOf(i)}${lit}${noImgCls}" data-l="${i}"><title>${esc(spec(i))}（ダブルクリックで中身を展開）</title>`;
  s += `<rect class="face" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="5"/>`;
  s += `<text class="lidx" x="${b.x + 6}" y="${b.y + 12}">L${i}</text>`;
  if (i < HEAD) s += `<text class="hide-btn" data-toggle-img="${i}" x="${b.x + b.w - 22}" y="${b.y + 13}" text-anchor="end"><title>${showIm ? "この層の画像を非表示にする" : "この層の画像を表示する"}</title>${showIm ? "◫×" : "◫+"}</text>`;
  s += `<text class="exp" data-exp="${i}" x="${b.x + b.w - 7}" y="${b.y + 14}" text-anchor="end">⊞</text>`;

  if (i < HEAD) {
    const cin = inputsOf(i).reduce((a, j) => a + outShape(j)[1], 0), k = thumbKey(i), ts = thumbSize;
    if (!showIm) {
      s += `<text class="label" x="${b.cx}" y="${b.y + 20}" text-anchor="middle">${esc(NAME[i])}</text>`;
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 34}" text-anchor="middle">${cin}→${C} · ${H}×${W}</text>`;
    } else if (nodeDims().stack) {
      s += `<text class="label" x="${b.cx}" y="${b.y + 14}" text-anchor="middle">${esc(NAME[i])}</text>`;
      s += `<image data-thumb="${i}" x="${b.cx - ts / 2}" y="${b.y + 21}" width="${ts}" height="${ts}" href="${svgThumb[k] || layerMapSrc(i)}" preserveAspectRatio="none"/>`;
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 21 + ts + 14}" text-anchor="middle">${cin}→${C} · ${H}×${W}</text>`;
    } else {
      const tx = b.x + (7 + ts + 6 + b.w - 6) / 2, cy = b.y + 16 + ts / 2;
      s += `<image data-thumb="${i}" x="${b.x + 7}" y="${b.y + 16}" width="${ts}" height="${ts}" href="${svgThumb[k] || layerMapSrc(i)}" preserveAspectRatio="none"/>`;
      s += `<text class="label" x="${tx}" y="${cy - 4}" text-anchor="middle">${esc(NAME[i])}</text>`;
      s += `<text class="sub-l" x="${tx}" y="${cy + 11}" text-anchor="middle">${cin}→${C} · ${H}×${W}</text>`;
    }
  } else {
    const { rows, foot } = headCardLines();
    s += `<text class="label" x="${b.cx}" y="${b.y + 30}" text-anchor="middle">${esc(NAME[i])}</text>`;
    rows.forEach((t, k) => { s += `<text class="sub-l" x="${b.cx}" y="${b.y + 50 + k * 20}" text-anchor="middle">${esc(t)}</text>`; });
    s += `<text class="sub-l" x="${b.cx}" y="${b.y + 110}" text-anchor="middle">${esc(foot)}</text>`;
  }
  return s + "</g>";
}

function subSVG(i) {
  const b = geo.box[i], S = subLayout(i), units = unitsOf(i), ox = b.x, oy = b.y;
  let s = `<g class="fam-${famOf(i)}"><rect class="outer" x="${ox}" y="${oy}" width="${b.w}" height="${b.h}" rx="9" data-l="${i}"/>`;
  s += `<text class="outer-head" x="${ox + 10}" y="${oy + 17}">L${i} · ${gran === "onnx" ? `ONNX (${units.length} ops)` : `self.model[${i}]`} · ${esc(spec(i))}</text>`;
  s += `<text class="outer-close" data-exp="${i}" x="${ox + b.w - 10}" y="${oy + 17}" text-anchor="end">⊟ 閉じる</text></g>`;
  const P = (p, end) => end ? [ox + p.cx, oy + p.y - 2] : [ox + p.cx, oy + p.y + p.h];
  const curve = (a, c) => { const my = (a[1] + c[1]) / 2; return `M${a[0]},${a[1]} C${a[0]},${my} ${c[0]},${my} ${c[0]},${c[1]}`; };
  const bow = (a, c, n) => { const o = 30 + n * 12; return `M${a[0]},${a[1]} C${a[0] - o},${a[1] + 24} ${c[0] - o},${c[1] - 24} ${c[0]},${c[1]}`; };

  units.forEach((u, k) => {
    const to = P(S.pos.u[k], true); let nb = 0;
    u.srcs.forEach(j => {
      const from = P(S.pos.u[j]), far = S.pos.u[k].y - S.pos.u[j].y > SH + SGY + 1;
      s += `<path class="edge sub" d="${far && Math.abs(from[0] - to[0]) < SW / 2 ? bow(from, to, nb++) : curve(from, to)}" marker-end="url(#ar)"/>`;
    });
    u.ext.forEach(e => { s += `<path class="edge sub" d="${curve(P(S.pos.io[e]), to)}" marker-end="url(#ar)"/>`; });
  });
  for (const n of S.ins) {
    const p = S.pos.io[n], j = n === "x" ? -1 : +n.slice(1);
    s += `<g class="node io pin fam-structure" data-l="${j}"><title>${n}: ${j < 0 ? "入力画像" : "L" + j + " の出力"}</title><rect class="face" x="${ox + p.x + 28}" y="${oy + p.y + 3}" width="${p.w - 56}" height="${p.h - 6}" rx="13"/>`;
    s += `<text class="ulabel" x="${ox + p.cx}" y="${oy + p.y + 16}" text-anchor="middle">${n}</text><text class="ushape" x="${ox + p.cx}" y="${oy + p.y + 27}" text-anchor="middle">${outShape(j).slice(1).join("×")}</text></g>`;
  }
  units.forEach((u, k) => {
    const p = S.pos.u[k], lit = sel.layer === i && sel.unit === k ? " lit" : "", last = (u.isOut || k === units.length - 1) ? " last" : "";
    const lhs = u.lhs.includes(",") ? u.lhs.replace(/_0,.*$/, "_*") : u.lhs;
    s += `<g class="node unit fam-${UFAM[u.kind] || "structure"}${lit}${last}" data-l="${i}" data-u="${k}"><title>${esc(u.lhs + " = " + u.rhs)}</title>`;
    s += `<rect class="face" x="${ox + p.x}" y="${oy + p.y}" width="${p.w}" height="${p.h}" rx="${u.kind === "conv" || u.kind === "convtranspose" ? 4 : 14}"/>`;
    s += `<text class="ulabel" x="${ox + p.cx}" y="${oy + p.y + 14}" text-anchor="middle">${esc(unitLabel(u))}</text>`;
    s += `<text class="ushape" x="${ox + p.cx}" y="${oy + p.y + 27}" text-anchor="middle">${esc(lhs)} · ${dimsShort(u.out)}</text></g>`;
  });
  return s;
}

function renderDiagram() {
  geo = layout();
  updateLayerVisBtn();
  const G = geo, el = $("canvas");
  let s = `<defs><marker id="ar" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow"/></marker>
    <marker id="ars" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow-skip"/></marker></defs>`;

  const inCol = c => [...Array(N).keys()].filter(i => COL(i) === c);
  COLS.forEach((t, c) => {
    const top = Math.min(...inCol(c).map(i => G.box[i].y)), bot = Math.max(...inCol(c).map(i => G.box[i].y + G.box[i].h));
    s += `<text class="col-title" x="${G.colX[c] + G.colW[c] / 2}" y="14" text-anchor="middle">${t}</text>`;
    s += `<rect class="group-box" x="${G.colX[c] - 12}" y="${top - 12}" width="${G.colW[c] + 24}" height="${bot - top + 24}" rx="9"/>`;
  });
  for (let i = 0; i < N; i++) {
    const ins = inputsOf(i);
    ins.forEach((j, k) => {
      const skip = j >= 0 && COL(j) !== COL(i);
      s += `<path class="edge${skip ? " skip" : ""}" d="${edgePath(j, i, k, ins.length)}" marker-end="url(#${skip ? "ars" : "ar"})"/>`;
    });
  }
  const tagged = new Set();
  for (let i = 0; i < N; i++) for (const j of inputsOf(i)) if (j >= 0 && COL(j) !== COL(i) && !tagged.has(j)) {
    tagged.add(j); const A = G.box[j];
    s += `<text class="tag" x="${A.x + A.w + 4}" y="${portY(j, A) - 4}">${vname(j)}</text>`;
  }
  const X = G.box[-1];
  s += `<g class="node io fam-structure${sel.layer === -1 ? " lit" : ""}" data-l="-1"><title>入力画像 x</title><rect class="face" x="${X.x}" y="${X.y}" width="${X.w}" height="${X.h}" rx="11"/><text class="io-t" x="${X.cx}" y="${X.y + 15}" text-anchor="middle">x</text></g>`;
  s += `<text class="tag" x="${X.x + X.w + 6}" y="${X.y + 14}">(1,${IN_CH},${IMGSZ},${IMGSZ})</text>`;
  for (let i = 0; i < N; i++) s += expanded.has(i) ? subSVG(i) : nodeSVG(i);

  el.innerHTML = `<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${G.W} ${G.H}">${s}</svg>`;
  fit();
  $("collapse-all").hidden = !expanded.size;
  $("expand-all").hidden = expanded.size >= N;
  const cd = clsData(), dc = $("diag-cls");
  if (cd) { dc.hidden = false; dc.innerHTML = `<span class="det-dot" style="background:${CLS_COLOR(cd.name)}"></span>${esc(cd.name)} で表示中 ×`; }
  else dc.hidden = true;

  for (const im of el.querySelectorAll("image[data-thumb]")) {
    const i = +im.dataset.thumb, src = layerMapSrc(i), k = thumbKey(i);
    if (!svgThumb[k]) colorURL(src).then(u => { if (layerMapSrc(i) === src) { svgThumb[k] = u; im.setAttribute("href", u); } });
  }
}

function fit() {
  const el = $("canvas"), svg = el.querySelector("svg"); if (!svg || !geo) return;
  const avail = Math.max(0, el.offsetWidth - 36);
  zoom = Math.min(1, Math.max(0.6, avail / geo.W));
  svg.setAttribute("width", Math.floor(geo.W * zoom));
  svg.setAttribute("height", Math.floor(geo.H * zoom));
}
new ResizeObserver(() => fit()).observe($("pane-left"));

function markDiagram() {
  for (const n of $("canvas").querySelectorAll(".node")) {
    const l = +n.dataset.l, u = n.dataset.u !== undefined ? +n.dataset.u : null;
    n.classList.toggle("lit", !n.classList.contains("pin") && l === sel.layer && u === sel.unit);
  }
}
