/* ================= 左ペイン: SVG 構造図レイアウト & 描画 ================= */
const svgThumb = {};
let geo = null, zoom = 1;
const FN_HEAD = 22, FN_H = 34, FN_GAP = 10, FN_PAD = 8;

function nodeDims() {
  const nCol = D.branches ? D.branches.length : (IS_SEG ? 4 : IS_POSE || IS_OBB ? 3 : 2);
  const minW = nCol >= 3 ? 182 : nCol === 1 ? 240 : 204;
  if (thumbSize <= 48) {
    const pad = nCol >= 4 ? 142 : nCol === 3 ? 136 : nCol === 1 ? 184 : 150;
    return { nw: Math.max(minW, thumbSize + pad), nh: Math.max(54, thumbSize + 20), gapY: 16, stack: false };
  }
  return { nw: Math.max(minW, thumbSize + 26), nh: 22 + thumbSize + 22, gapY: 16, stack: true };
}

const expandedHeight = count => FN_HEAD + count * FN_H + (count - 1) * FN_GAP + FN_PAD;

function stageBoxHeight(sid, nh) {
  const fns = fnListOf(selScale, sid);
  return (expandedStages.has(sid) && fns.length) ? expandedHeight(fns.length) : nh;
}

function layout() {
  const { nw, nh, gapY } = nodeDims();
  const branches = headBranches(curScale());
  const colGap = branches.length >= 4 ? 24 : branches.length === 3 ? 32 : 44, padX = 18, topY = 26;
  const rawW = padX * 2 + branches.length * nw + Math.max(0, branches.length - 1) * colGap;
  const totalW = Math.max(rawW, 340), midCx = totalW / 2;
  const colX = branches.length === 1
    ? [(totalW - nw) / 2]
    : branches.map((_, c) => padX + c * (nw + colGap));
  const box = {}, inW = Math.max(nw, 224);
  const inCx = IS_SEG ? (colX[0] + colX[2] + nw) / 2 : midCx;
  box.in = { x: inCx - inW / 2, y: topY, w: inW, h: nh, cx: inCx };

  const branchTop = box.in.y + nh + 56;
  const colBot = [];
  branches.forEach((br, c) => {
    let y = branchTop;
    for (const id of br.ids) {
      const h = stageBoxHeight(id, nh);
      box[id] = { x: colX[c], y, w: nw, h, cx: colX[c] + nw / 2 };
      y += h + gapY;
    }
    colBot.push(y - gapY);
  });

  const outY = Math.max(...colBot) + 34, outW = Math.max(nw + 84, 290);
  const outFns = fnListOf(selScale, "out");
  const outH = (expandedStages.has("out") && outFns.length) ? expandedHeight(outFns.length) : 58;
  box.out = { x: midCx - outW / 2, y: outY, w: outW, h: outH, cx: midCx };
  return { box, branchTop, colX, colBot, nw, nh, gapY, W: totalW, H: outY + outH + 22 };
}

function renderExpandedBox(sid, b, headerTitle, fns) {
  const isOut = sid === "out";
  const litOuter = selStage === sid && selFn === null ? " lit" : "";
  const headTxt = gran === "onnx" ? `${headerTitle} · ONNX (${fns.length})` : headerTitle;
  let s = `<g class="fam-${stageFam(sid)}"><rect class="fn-outer${litOuter}" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="7" data-st="${sid}"/>`;
  s += `<text class="fn-head" x="${b.x + 8}" y="${b.y + 15}" data-st="${sid}">${esc(headTxt)}</text>`;
  s += `<text class="fn-close" data-exp-st="${sid}" x="${b.x + b.w - 7}" y="${b.y + 15}" text-anchor="end" title="折りたたむ">⊟</text></g>`;

  const pad = 7, fw = b.w - pad * 2, fx = b.x + pad;
  fns.forEach((fn, k) => {
    const fy = b.y + FN_HEAD + k * (FN_H + FN_GAP), litFn = selStage === sid && selFn === k ? " lit" : "";
    if (k > 0) s += `<path class="edge" d="M${b.cx},${fy - FN_GAP} L${b.cx},${fy - 2}" marker-end="url(#ar)"/>`;

    if (gran === "onnx") {
      const pf = (!isOut && fn.ptFn !== null && fn.ptFn !== undefined) ? fnResolved(selScale, sid, fn.ptFn) : null;
      const fam = UFAM[fn.kind] || (isOut ? "output" : "structure");
      const rx = (!isOut && (fn.kind === "conv" || fn.kind === "convtranspose")) ? 4 : 12;
      s += `<g class="node fn-node fam-${fam}${litFn}" data-st="${sid}" data-fn="${k}"><title>${esc(fn.onnxOp + " (" + fn.onnxName + ") — " + fn.lhs + " = " + fn.rhs)}</title>`;
      s += `<rect class="face" x="${fx}" y="${fy}" width="${fw}" height="${FN_H}" rx="${rx}"/>`;
      if (pf && pf.mean) {
        const ts = 24, tx = fx + (5 + ts + 5 + fw - 4) / 2, ftk = `fn:${selScale}:${sid}:${fn.ptFn}`;
        s += `<image data-fn-thumb="${sid}:${fn.ptFn}" x="${fx + 5}" y="${fy + 5}" width="${ts}" height="${ts}" href="${svgThumb[ftk] || pf.mean}" preserveAspectRatio="none"/>`;
        s += `<text class="fn-label" x="${tx}" y="${fy + 14}" text-anchor="middle">${esc(onnxLabel(fn))}</text>`;
        s += `<text class="fn-shape" x="${tx}" y="${fy + 27}" text-anchor="middle">${esc(fn.lhs)} · ${esc(tup(fn.out))}</text></g>`;
      } else {
        const tx = fx + fw / 2;
        s += `<text class="fn-label" x="${tx}" y="${fy + 14}" text-anchor="middle">${esc(onnxLabel(fn))}</text>`;
        s += `<text class="fn-shape" x="${tx}" y="${fy + 27}" text-anchor="middle">${esc(fn.lhs)} · ${esc(tup(fn.out))}</text></g>`;
      }
      return;
    }

    const fd = fnResolved(selScale, sid, k), ftk = `fn:${selScale}:${sid}:${k}`;
    const ts = 24, tx = fx + (5 + ts + 5 + fw - 4) / 2;
    s += `<g class="node fn-node fam-${fn.fam || "structure"}${litFn}" data-st="${sid}" data-fn="${k}"><title>${esc(fn.op + " — " + fn.code)}</title>`;
    s += `<rect class="face" x="${fx}" y="${fy}" width="${fw}" height="${FN_H}" rx="5"/>`;
    s += `<image data-fn-thumb="${sid}:${k}" x="${fx + 5}" y="${fy + 5}" width="${ts}" height="${ts}" href="${svgThumb[ftk] || fd.mean || BLANK_IMG}" preserveAspectRatio="none"/>`;
    s += `<text class="fn-label" x="${tx}" y="${fy + 14}" text-anchor="middle">${esc(fn.label)}</text>`;
    s += `<text class="fn-shape" x="${tx}" y="${fy + 27}" text-anchor="middle">${esc(tup(fn.outShape))}</text></g>`;
  });
  return s;
}

function renderCollapsedStageBox(sid, sc, b, fns, stack) {
  const st = sc.stages[sid], lit = selStage === sid && selFn === null ? " lit" : "";
  const tk = stageThumbKey(selScale, sid), src = stageMapSrc(selScale, sid);
  const shapeTxt = st.isVec ? (st.H === 1 ? `${st.C}d` : `${st.H}×${st.W}`) : `${st.C}ch · ${st.H}×${st.W}`;
  const subTxt = `${shapeTxt}${st.params ? ` · ${fmt(st.params)}p` : ""}`;
  const expHint = gran === "onnx" ? `ONNX 演算（${fns.length} 個）に展開` : `PyTorch 関数（${fns.length} 個）に展開`;
  let s = `<g class="node fam-${stageFam(sid)}${lit}" data-st="${sid}"><title>${esc(st.title)} (${esc(st.op)})${fns.length ? " — ダブルクリックで " + expHint : ""}</title>`;
  s += `<rect class="face" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="6"/>`;
  if (fns.length) s += `<text class="exp" data-exp-st="${sid}" x="${b.x + b.w - 6}" y="${b.y + 13}" text-anchor="end" title="${expHint}">⊞</text>`;
  if (stack) {
    s += `<text class="label" x="${b.cx}" y="${b.y + 15}" text-anchor="middle">${esc(st.title)}</text>`;
    s += `<image data-thumb="${sid}" x="${b.cx - thumbSize / 2}" y="${b.y + 21}" width="${thumbSize}" height="${thumbSize}" href="${svgThumb[tk] || src}" preserveAspectRatio="none"/>`;
    s += `<text class="sub-l" x="${b.cx}" y="${b.y + 21 + thumbSize + 15}" text-anchor="middle">${esc(subTxt)}</text>`;
  } else {
    const ty = b.y + (b.h - thumbSize) / 2, tx = b.x + (8 + thumbSize + 6 + b.w - (fns.length ? 16 : 6)) / 2, cy = b.y + b.h / 2;
    s += `<image data-thumb="${sid}" x="${b.x + 8}" y="${ty}" width="${thumbSize}" height="${thumbSize}" href="${svgThumb[tk] || src}" preserveAspectRatio="none"/>`;
    s += `<text class="label" x="${tx}" y="${cy - 4}" text-anchor="middle">${esc(st.title)}</text>`;
    s += `<text class="sub-l" x="${tx}" y="${cy + 12}" text-anchor="middle">${esc(subTxt)}</text>`;
  }
  return s + `</g>`;
}

function renderCollapsedOutBox(ob, outFns, cd) {
  const fBoxes = filteredBoxes();
  let outTitle = `3 スケール結合 → NMS${IS_POSE ? " & 骨格" : IS_SEG ? " & マスク合成" : IS_OBB ? " (回転矩形)" : ""}`;
  let outSub;
  if (D.headType === "classify" && D.cls) {
    outTitle = "最終出力 · ImageNet Top-1";
    outSub = `(${OUT_SHAPE.join(", ")}) → #${D.cls.top[0].id} ${esc(D.cls.top[0].name)} (${(D.cls.top[0].prob * 100).toFixed(1)}%)`;
  } else if (D.headType === "depth" && D.depth) {
    outTitle = "最終出力 · 単眼深度マップ";
    outSub = `(${OUT_SHAPE.join(", ")}) → ${D.depth.min}〜${D.depth.max} m (中央値 ${D.depth.median})`;
  } else if (D.headType === "sem" && D.sem) {
    outTitle = `最終出力 · ${D.sem.nc}ch セマンティックマスク`;
    outSub = `(${OUT_SHAPE.join(", ")}) → ${esc(D.sem.shares[0].name)} ${D.sem.shares[0].pct.toFixed(1)}% 他`;
  } else if (D.headType === "rtdetr" && D.rtdetr) {
    outTitle = `最終出力 · ${D.rtdetr.numQueries} クエリ直接検出 (NMSなし)`;
    outSub = `(${OUT_SHAPE.join(", ")}) → ${cd ? `ch${cd.id} ${esc(cd.name)}: ${fBoxes.length}個` : `検出 ${D.boxes.length}個`}`;
  } else if (IS_POSE) {
    outSub = `(${OUT_SHAPE.join(", ")}) → 人物 ${D.boxes.length} 人 · 17 関節骨格`;
  } else if (IS_SEG) {
    outSub = `(${OUT_SHAPE.join(", ")}) + 32 masks → ${cd ? `ch${cd.id} ${esc(cd.name)}: ${fBoxes.length}個` : `検出 ${D.boxes.length}個`}`;
  } else {
    outSub = `(${OUT_SHAPE.join(", ")}) → ${cd ? `ch${cd.id} ${esc(cd.name)}: ${fBoxes.length}個` : `検出 ${D.boxes.length}個`}`;
  }
  let s = `<g class="node fam-output${selStage === "out" && selFn === null ? " lit" : ""}" data-st="out"><title>${esc(outTitle)}${outFns.length ? " — ダブルクリックで ONNX 演算に展開" : ""}</title>`;
  s += `<rect class="face" x="${ob.x}" y="${ob.y}" width="${ob.w}" height="${ob.h}" rx="7"/>`;
  if (outFns.length) s += `<text class="exp" data-exp-st="out" x="${ob.x + ob.w - 6}" y="${ob.y + 13}" text-anchor="end" title="ONNX 演算（${outFns.length} 個）に展開">⊞</text>`;
  s += `<text class="label" x="${ob.cx}" y="${ob.y + 23}" text-anchor="middle">${esc(outTitle)}</text>`;
  s += `<text class="sub-l" x="${ob.cx}" y="${ob.y + 41}" text-anchor="middle">${outSub}</text></g>`;
  return s;
}

function renderDiagram() {
  geo = layout();
  const G = geo, sc = curScale(), cd = clsData(), { stack } = nodeDims();
  const branches = headBranches(sc);
  let s = `<defs><marker id="ar" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow"/></marker></defs>`;

  const splitY = G.box.in.y + G.box.in.h + 14;
  const line = (a, b) => `<path class="edge" d="M${a.cx},${a.y + a.h} L${b.cx},${b.y - 2}" marker-end="url(#ar)"/>`;
  branches.forEach((col, ci) => {
    const ch = G.colBot[ci] - G.branchTop;
    const txTitle = col.align === "start" ? G.colX[ci] + col.dxPad : col.align === "end" ? G.colX[ci] + G.nw + col.dxPad : G.colX[ci] + G.nw / 2;
    s += `<rect class="group-box" x="${G.colX[ci] - 10}" y="${G.branchTop - 10}" width="${G.nw + 20}" height="${ch + 20}" rx="9"/>`;
    s += `<text class="col-title" x="${txTitle}" y="${G.branchTop - 15}" text-anchor="${col.align}">${col.colTitle}</text>`;
    const first = G.box[col.ids[0]], last = G.box[col.ids[col.ids.length - 1]];
    if (col.sharedProto && (selScale > 0 || D.isProto26)) {
      const shTxt = D.isProto26 ? `${(D.inNames || ["x16", "x19", "x22"]).join("+")} (3スケール融合)` : `${(D.inNames || ["x16"])[0]} (P3/8 共有)`;
      s += `<text class="shared-pill" x="${first.cx}" y="${G.box.in.y + G.box.in.h - 4}" text-anchor="middle">${shTxt}</text>`;
      s += `<path class="edge shared" d="M${first.cx},${G.box.in.y + G.box.in.h + 2} L${first.cx},${first.y - 2}" marker-end="url(#ar)"/>`;
    } else {
      s += `<path class="edge" d="M${G.box.in.cx},${G.box.in.y + G.box.in.h} L${G.box.in.cx},${splitY} L${first.cx},${splitY} L${first.cx},${first.y - 2}" marker-end="url(#ar)"/>`;
    }
    for (let k = 0; k < col.ids.length - 1; k++) s += line(G.box[col.ids[k]], G.box[col.ids[k + 1]]);
    const dx = branches.length === 1 ? 0 : branches.length === 4 ? (ci - 1.5) * 44 : branches.length === 3 ? (ci - 1) * 56 : (ci === 0 ? -42 : 42);
    const tx = G.box.out.cx + dx;
    s += `<path class="edge" d="M${last.cx},${last.y + last.h} L${last.cx},${G.box.out.y - 14} L${tx},${G.box.out.y - 14} L${tx},${G.box.out.y - 2}" marker-end="url(#ar)"/>`;
  });

  for (const sid of D.stageOrder) {
    const fns = fnListOf(selScale, sid);
    s += (expandedStages.has(sid) && fns.length)
      ? renderExpandedBox(sid, G.box[sid], sc.stages[sid].title, fns)
      : renderCollapsedStageBox(sid, sc, G.box[sid], fns, stack);
  }

  const outFns = fnListOf(selScale, "out");
  s += (expandedStages.has("out") && outFns.length)
    ? renderExpandedBox("out", G.box.out, IS_SPECIAL ? `${HEAD_NAME} 出力` : "3 スケール結合", outFns)
    : renderCollapsedOutBox(G.box.out, outFns, cd);

  const el = $("canvas");
  el.innerHTML = `<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${G.W} ${G.H}">${s}</svg>`;
  fit();
  syncDiagramControls(cd);
  hydrateSvgThumbs(el);
}

function syncDiagramControls(cd) {
  const expBtn = $("expand-all-fn");
  expBtn.textContent = expandedStages.size ? "⊟ 折りたたむ" : (gran === "onnx" ? "⊞ ONNX 展開" : "⊞ 関数展開");
  expBtn.classList.toggle("active", expandedStages.size > 0);
  for (const btn of $("scale-seg").querySelectorAll("button")) btn.classList.toggle("active", +btn.dataset.scale === selScale);
  const dc = $("diag-cls");
  if (cd) {
    dc.hidden = false;
    dc.innerHTML = `<span class="det-dot" style="background:${CLS_COLOR(cd.name)}"></span>${IS_POSE ? "kpt" : "ch"}${cd.id} ${esc(cd.name)} ×`;
  } else dc.hidden = true;
}

function hydrateSvgThumbs(el) {
  for (const im of el.querySelectorAll("image[data-thumb]")) {
    const sid = im.dataset.thumb, src = stageMapSrc(selScale, sid), tk = stageThumbKey(selScale, sid);
    if (!svgThumb[tk]) colorURL(src).then(u => { if (stageMapSrc(selScale, sid) === src) { svgThumb[tk] = u; im.setAttribute("href", u); } });
  }
  for (const im of el.querySelectorAll("image[data-fn-thumb]")) {
    const [sid, k] = im.dataset.fnThumb.split(":"), fd = fnResolved(selScale, sid, +k), ftk = `fn:${selScale}:${sid}:${k}`;
    if (fd && fd.mean && !svgThumb[ftk]) colorURL(fd.mean).then(u => { svgThumb[ftk] = u; im.setAttribute("href", u); });
  }
}

function fit() {
  const el = $("canvas"), svg = el.querySelector("svg"); if (!svg || !geo) return;
  const avail = Math.max(0, el.offsetWidth - 36);
  zoom = Math.min(1, Math.max(0.55, avail / geo.W));
  svg.setAttribute("width", Math.floor(geo.W * zoom));
  svg.setAttribute("height", Math.floor(geo.H * zoom));
}
new ResizeObserver(() => fit()).observe($("pane-left"));
