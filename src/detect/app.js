const D = /*__DETECT_DATA__*/;
const overlay = (canvas, heatSrc, alpha = 0.68, size = 640) => overlayImg(canvas, D.image, heatSrc, alpha, size);

function hl(t) {
  const h = t.indexOf("#"), code = h < 0 ? t : t.slice(0, h), cm = h < 0 ? "" : t.slice(h);
  const c = esc(code).replace(/(\b(?:F|torch)\.\w+|\.(?:view|softmax|sigmoid|sum)(?=\())/g, m => `<span class="f">${m}</span>`);
  return c + (cm ? `<span class="c">${esc(cm)}</span>` : "");
}

/* ================= 状態 ================= */
const BOX_IDS = ["cv2_0", "cv2_1", "cv2_2", "dfl"];
const CLS_IDS = ["cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1", "cv3_2", "sig"];
const NAV_ORDER = ["in", ...BOX_IDS, ...CLS_IDS, "out"];
const CAM_STAGES = new Set(["in", "cv2_0", "cv2_1", "cv2_2", "cv3_0_0", "cv3_0_1", "cv3_1_0", "cv3_1_1"]);

let selScale = 2, selStage = "cv3_2", selCls = null, mode = "sel", showHeat = false, thumbSize = 44;

const curScale = () => D.scales[selScale];
const clsData = () => selCls === null ? null : D.classes[String(selCls)] || null;
const filteredBoxes = () => selCls === null ? D.boxes : D.boxes.filter(b => b.cls === selCls);
const filteredCands = () => selCls === null ? D.cands : D.cands.filter(c => c.cls === selCls);
const stageFam = sid => sid === "in" ? "structure" : sid === "out" ? "output" : sid === "dfl" ? "router" : sid.startsWith("cv2") ? "ff" : sid === "sig" ? "output" : "conv";

function stageMapSrc(s, sid) {
  const st = D.scales[s].stages[sid], cd = clsData();
  if (!cd) return st.mean;
  const sc = cd.scales[s];
  if (sid === "cv3_2") return sc.logitImg;
  if (sid === "sig") return sc.sigImg || BLANK_IMG;
  if (sid === "dfl") return sc.dflCam || BLANK_IMG;
  if (CAM_STAGES.has(sid)) return (sc.cams[sid] && sc.cams[sid].cam) || BLANK_IMG;
  return st.mean;
}
const stageThumbKey = (s, sid) => `${s}:${sid}:${selCls === null ? "all" : selCls}`;

/* ================= 左ペイン: SVG 構造図 ================= */
const svgThumb = {};
let geo = null, zoom = 1;
function nodeDims() {
  if (thumbSize <= 48) return { nw: Math.max(204, thumbSize + 150), nh: Math.max(54, thumbSize + 20), gapY: 16, stack: false };
  return { nw: Math.max(204, thumbSize + 26), nh: 22 + thumbSize + 22, gapY: 16, stack: true };
}
function layout() {
  const { nw, nh, gapY } = nodeDims(), colGap = 44, padX = 24, topY = 26;
  const leftX = padX, rightX = padX + nw + colGap, totalW = rightX + nw + padX, midCx = totalW / 2;
  const box = {}, inW = Math.max(nw, 224);
  box.in = { x: midCx - inW / 2, y: topY, w: inW, h: nh, cx: midCx };
  const branchTop = box.in.y + nh + 56;
  BOX_IDS.forEach((id, k) => { box[id] = { x: leftX, y: branchTop + k * (nh + gapY), w: nw, h: nh, cx: leftX + nw / 2 }; });
  CLS_IDS.forEach((id, k) => { box[id] = { x: rightX, y: branchTop + k * (nh + gapY), w: nw, h: nh, cx: rightX + nw / 2 }; });
  const outY = branchTop + CLS_IDS.length * (nh + gapY) + 18, outW = Math.max(nw + 30, 250), outH = 58;
  box.out = { x: midCx - outW / 2, y: outY, w: outW, h: outH, cx: midCx };
  return { box, branchTop, leftX, rightX, nw, nh, gapY, W: totalW, H: outY + outH + 22 };
}
function renderDiagram() {
  geo = layout();
  const G = geo, sc = curScale(), cd = clsData(), { stack } = nodeDims();
  let s = `<defs><marker id="ar" viewBox="0 0 8 8" refX="7.5" refY="4" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L8,4 L0,8 z" class="arrow"/></marker></defs>`;
  const boxH = BOX_IDS.length * G.nh + (BOX_IDS.length - 1) * G.gapY;
  const clsH = CLS_IDS.length * G.nh + (CLS_IDS.length - 1) * G.gapY;
  s += `<rect class="group-box" x="${G.leftX - 10}" y="${G.branchTop - 10}" width="${G.nw + 20}" height="${boxH + 20}" rx="9"/>`;
  s += `<rect class="group-box" x="${G.rightX - 10}" y="${G.branchTop - 10}" width="${G.nw + 20}" height="${clsH + 20}" rx="9"/>`;

  const splitY = G.box.in.y + G.box.in.h + 14;
  const line = (a, b) => `<path class="edge" d="M${a.cx},${a.y + a.h} L${b.cx},${b.y - 2}" marker-end="url(#ar)"/>`;
  s += `<path class="edge" d="M${G.box.in.cx},${G.box.in.y + G.box.in.h} L${G.box.in.cx},${splitY} L${G.box.cv2_0.cx},${splitY} L${G.box.cv2_0.cx},${G.box.cv2_0.y - 2}" marker-end="url(#ar)"/>`;
  s += `<path class="edge" d="M${G.box.in.cx},${G.box.in.y + G.box.in.h} L${G.box.in.cx},${splitY} L${G.box.cv3_0_0.cx},${splitY} L${G.box.cv3_0_0.cx},${G.box.cv3_0_0.y - 2}" marker-end="url(#ar)"/>`;
  s += `<text class="col-title" x="${G.leftX - 8}" y="${G.branchTop - 15}" text-anchor="start">BOX 枝 · cv2.${sc.s} (${fmt(sc.boxParams)}p)</text>`;
  s += `<text class="col-title" x="${G.rightX + G.nw + 8}" y="${G.branchTop - 15}" text-anchor="end">CLASS 枝 · cv3.${sc.s} (${fmt(sc.clsParams)}p)</text>`;
  for (let k = 0; k < BOX_IDS.length - 1; k++) s += line(G.box[BOX_IDS[k]], G.box[BOX_IDS[k + 1]]);
  for (let k = 0; k < CLS_IDS.length - 1; k++) s += line(G.box[CLS_IDS[k]], G.box[CLS_IDS[k + 1]]);
  s += `<path class="edge" d="M${G.box.dfl.cx},${G.box.dfl.y + G.box.dfl.h} L${G.box.dfl.cx},${G.box.out.y - 14} L${G.box.out.cx - 42},${G.box.out.y - 14} L${G.box.out.cx - 42},${G.box.out.y - 2}" marker-end="url(#ar)"/>`;
  s += `<path class="edge" d="M${G.box.sig.cx},${G.box.sig.y + G.box.sig.h} L${G.box.sig.cx},${G.box.out.y - 14} L${G.box.out.cx + 42},${G.box.out.y - 14} L${G.box.out.cx + 42},${G.box.out.y - 2}" marker-end="url(#ar)"/>`;

  for (const sid of D.stageOrder) {
    const st = sc.stages[sid], b = G.box[sid], lit = selStage === sid ? " lit" : "";
    const tk = stageThumbKey(selScale, sid), src = stageMapSrc(selScale, sid);
    const subTxt = `${st.C}ch · ${st.H}×${st.W}${st.params ? ` · ${fmt(st.params)}p` : ""}`;
    s += `<g class="node fam-${stageFam(sid)}${lit}" data-st="${sid}"><title>${esc(st.title)} (${esc(st.op)})</title>`;
    s += `<rect class="face" x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="6"/>`;
    if (stack) {
      s += `<text class="label" x="${b.cx}" y="${b.y + 15}" text-anchor="middle">${esc(st.title)}</text>`;
      s += `<image data-thumb="${sid}" x="${b.cx - thumbSize / 2}" y="${b.y + 21}" width="${thumbSize}" height="${thumbSize}" href="${svgThumb[tk] || src}" preserveAspectRatio="none"/>`;
      s += `<text class="sub-l" x="${b.cx}" y="${b.y + 21 + thumbSize + 15}" text-anchor="middle">${esc(subTxt)}</text>`;
    } else {
      const ty = b.y + (b.h - thumbSize) / 2, tx = b.x + (8 + thumbSize + 8 + b.w - 6) / 2, cy = b.y + b.h / 2;
      s += `<image data-thumb="${sid}" x="${b.x + 8}" y="${ty}" width="${thumbSize}" height="${thumbSize}" href="${svgThumb[tk] || src}" preserveAspectRatio="none"/>`;
      s += `<text class="label" x="${tx}" y="${cy - 4}" text-anchor="middle">${esc(st.title)}</text>`;
      s += `<text class="sub-l" x="${tx}" y="${cy + 12}" text-anchor="middle">${esc(subTxt)}</text>`;
    }
    s += `</g>`;
  }

  const ob = G.box.out, fBoxes = filteredBoxes();
  s += `<g class="node fam-output${selStage === "out" ? " lit" : ""}" data-st="out"><title>3 スケールの出力を結合して NMS</title>`;
  s += `<rect class="face" x="${ob.x}" y="${ob.y}" width="${ob.w}" height="${ob.h}" rx="7"/>`;
  s += `<text class="label" x="${ob.cx}" y="${ob.y + 23}" text-anchor="middle">3 スケール結合 → NMS</text>`;
  s += `<text class="sub-l" x="${ob.cx}" y="${ob.y + 41}" text-anchor="middle">(1, 84, 8400) → ${cd ? `ch${cd.id} ${esc(cd.name)}: ${fBoxes.length}個` : `検出 ${D.boxes.length}個`}</text></g>`;

  const el = $("canvas");
  el.innerHTML = `<svg class="dg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${G.W} ${G.H}">${s}</svg>`;
  fit();
  for (const btn of $("scale-seg").querySelectorAll("button")) btn.classList.toggle("active", +btn.dataset.scale === selScale);
  const dc = $("diag-cls");
  if (cd) { dc.hidden = false; dc.innerHTML = `<span class="det-dot" style="background:${CLS_COLOR(cd.name)}"></span>ch${cd.id} ${esc(cd.name)} ×`; }
  else dc.hidden = true;
  for (const im of el.querySelectorAll("image[data-thumb]")) {
    const sid = im.dataset.thumb, src = stageMapSrc(selScale, sid), tk = stageThumbKey(selScale, sid);
    if (!svgThumb[tk]) colorURL(src).then(u => { if (stageMapSrc(selScale, sid) === src) { svgThumb[tk] = u; im.setAttribute("href", u); } });
  }
}
function fit() {
  const el = $("canvas"), svg = el.querySelector("svg"); if (!svg || !geo) return;
  zoom = Math.min(1, Math.max(0.6, (el.clientWidth - 16) / geo.W));
  svg.setAttribute("width", geo.W * zoom); svg.setAttribute("height", geo.H * zoom);
}
new ResizeObserver(() => fit()).observe($("canvas"));

/* ================= 右ペイン: 値・全層一覧・3 スケール比較 ================= */
function renderValues() {
  const body = $("val-body");
  $("mode-sel").classList.toggle("active", mode === "sel");
  $("mode-branch").classList.toggle("active", mode === "branch");
  $("mode-matrix").classList.toggle("active", mode === "matrix");
  if (mode === "branch") return renderBranchAll(body);
  if (mode === "matrix") return renderMatrix(body);

  const sc = curScale(), cd = clsData(), fBoxes = filteredBoxes(), isOut = selStage === "out";
  const cardTitle = cd ? `入力 · ch${cd.id} ${esc(cd.name)}（${fBoxes.length ? fBoxes.length + "個" : fmtScore(cd.maxscore)}）` : `入力画像 + 検出結果`;
  const card = `<div class="input-card"><div class="card-head"><span class="card-title">${cardTitle}</span><span class="card-shape">${sc.name}</span></div>
    <canvas id="in-canvas" width="640" height="640"></canvas>
    <div class="mini-row"><button type="button" class="mini${showHeat && !isOut ? "" : " active"}" data-heat="0">入力と検出</button>${!isOut ? `<button type="button" class="mini${showHeat ? " active" : ""}" data-heat="1">この層の反応を重ねる</button>` : ""}</div>
    <div class="tip">${esc(D.source)} · 元 ${D.orig[0]}×${D.orig[1]}<br>${sc.name} (${sc.H}×${sc.W} · ${sc.role})<br>Box 枝 ${fmt(sc.boxParams)}p / Class 枝 ${fmt(sc.clsParams)}p</div></div>`;
  body.innerHTML = `<div class="val-layout">${card}<div class="detail">${isOut ? outDetail() : stageDetail(sc, selStage)}</div></div>`;
  fillValues();
}

function stageDetail(sc, sid) {
  const st = sc.stages[sid], cd = clsData(), csc = cd ? cd.scales[selScale] : null;
  let d = `<div class="hdr fam-${stageFam(sid)}"><span class="badge">${sc.name} · ${esc(st.title)}</span><span class="spec">${esc(st.op)}</span></div>`;
  d += `<div class="formula">モジュール: ${esc(st.path)} · 出力 (1,${st.C},${st.H},${st.W})${st.params ? ` · ${fmt(st.params)} params` : ""}</div>`;
  d += `<div class="codeline">${hl(st.code)}</div>`;
  d += `<p class="desc">${esc(st.desc)}</p>`;

  if (sid === "cv3_2" || sid === "sig") {
    d += renderClassQuickBar(D, selCls);
    if (cd) {
      const isSig = sid === "sig", stats = isSig ? csc.sigStats : csc.logitStats;
      d += `<div class="sec">クラス ch ${cd.id}「${esc(cd.name)}」の${isSig ? "確信度（sigmoid 後）" : "生ロジット（sigmoid 前）"} · ${sc.name} (${sc.H}×${sc.W})</div><div class="tensors">`;
      d += `<div class="tbox"><div class="t">ch ${cd.id} ${esc(cd.name)} · 最大 ${fmtScore(csc.maxscore)}</div>${canv(`data-st-main="1"`, 152)}</div>`;
      d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 152)}</div>`;
      d += `<div class="tbox dfl">${histSVG(stats, isSig ? "確信度の分布（0〜1）" : "生ロジットの分布（橙線 = 0）")}</div></div>`;
      d += `<div class="formula">${isSig ? "3 スケール（P3/P4/P5）共通の明るさ基準で表示。0.25 以上が NMS 候補になる。" : "正の値ほどそのクラスらしさが強く、sigmoid(0)=0.5。背景の多くは -5〜-12 付近の負の値になる。"}</div>`;
      return d;
    }
  }

  if (cd && CAM_STAGES.has(sid)) {
    const camObj = csc.cams[sid], isBox = sid.startsWith("cv2");
    d += renderClassQuickBar(D, selCls);
    if (sid === "cv2_2") d += `<div class="note">64 チャンネルの内訳: <code>ch 0–15</code> が左辺、<code>ch 16–31</code> が上辺、<code>ch 32–47</code> が右辺、<code>ch 48–63</code> が下辺の 16 段階ビンに対応します。</div>`;
    d += `<div class="sec">${sc.name} · ch ${cd.id}「${esc(cd.name)}」に対する寄与（${isBox ? "cv2 内 Box 勾配寄与" : "cv3 内 HiResCAM"}）</div>`;
    if (camObj && camObj.cam) {
      d += `<div class="tensors"><div class="tbox"><div class="t">ch${cd.id} ${esc(cd.name)} 寄与マップ</div>${canv(`data-st-main="1"`, 144)}</div>`;
      d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 144)}</div>`;
      const noImg = [];
      camObj.ch.forEach((c, k) => {
        const pct = c.share ? ` · ${Math.max(1, Math.round(c.share * 100))}%` : "";
        if (c.img) d += `<div class="tbox"><div class="t">ch ${c.idx}${pct}</div>${canv(`data-cam-ch="${k}"`, 84)}</div>`;
        else noImg.push(`ch ${c.idx}${pct}`);
      });
      d += `</div>`;
      if (noImg.length) d += `<div class="ch-list"><span class="formula" style="align-self:center">寄与上位チャンネル:</span>${noImg.map(t => `<span class="ch-tag">${esc(t)}</span>`).join("")}</div>`;
      d += `<div class="formula">${esc(isBox ? csc.boxInfo : csc.targetInfo)}。${isBox ? "各チャンネルの勾配 × 活性値（<code>|∂d/∂A · A|</code>）で、このクラスの箱予測に寄与した領域だけを表示。" : "各チャンネルの勾配 × 活性値（<code>ReLU(∂y/∂A · A)</code>）で、このクラスの判定に寄与した領域だけを表示。"}</div>`;
    } else d += `<div class="note">この層からの「ch ${cd.id}: ${esc(cd.name)}」への寄与は 0 でした。</div>`;
    return d;
  }

  if (sid === "dfl") {
    const f = cd ? csc.dfl : D.classes[String(D.boxes[0]?.cls ?? 0)].scales[selScale].dfl;
    const sides = cd ? csc.dflSides : st.sides;
    d += renderClassQuickBar(D, selCls);
    d += `<div class="sec">${cd ? `ch ${cd.id}「${esc(cd.name)}」の領域に絞った 4 辺の距離マップ（グリッド単位 · ×${sc.stride} でピクセル）` : `各マスが予測する 4 辺の距離マップ（グリッド単位 · ×${sc.stride} でピクセル）`}</div><div class="tensors">`;
    sides.forEach((sd, k) => { d += `<div class="tbox"><div class="t">${cd ? esc(sd.name) : `${esc(sd.name)} · 平均 ${sd.mean} / 最大 ${sd.max}`}</div>${canv(`data-dfl-side="${k}"`, 112)}</div>`; });
    d += `</div><div class="sec">代表アンカーの DFL 16 段階分布（${esc(f.cls)} · ${sc.name} のマス (${f.gx}, ${f.gy}) · 確信度 ${fmtScore(f.score)}）</div>`;
    d += `<div class="tensors"><div class="tbox dfl">${dflSVG(f)}</div><div class="tbox"><div class="t">期待値 × ${f.stride} = 中心からの距離</div>${canv(`id="fig-dfl"`, 176)}</div></div>`;
    return d;
  }

  if (sid === "cv2_2") d += `<div class="note">64 チャンネルの内訳: <code>ch 0–15</code> が左辺、<code>ch 16–31</code> が上辺、<code>ch 32–47</code> が右辺、<code>ch 48–63</code> が下辺の 16 段階ビンに対応します。</div>`;
  const mainLabel = sid === "sig" ? "80ch 最大確信度" : sid === "cv3_2" ? "80ch 平均ロジット" : `全 ${st.C}ch の |値| 平均`;
  d += `<div class="sec">${sc.name} · ${esc(st.title)} の実際の出力 (1,${st.C},${st.H},${st.W})</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">${mainLabel}</div>${canv(`data-st-main="1"`, 136)}</div>`;
  d += `<div class="tbox"><div class="t">元画像に重ねた図</div>${canv(`data-st-ov="1"`, 136)}</div>`;
  d += `<div class="tbox dfl">${histSVG(st.stats)}</div>`;
  st.ch.forEach((c, k) => { d += `<div class="tbox"><div class="t">ch ${c.idx}</div>${canv(`data-ch="${k}"`, 84)}</div>`; });
  d += `</div><div class="formula">標準偏差が大きい上位 8 チャンネルを表示。明るいほど値が大きい。</div>`;
  return d;
}

function outDetail() {
  const cd = clsData(), fCands = filteredCands(), fBoxes = filteredBoxes(), f = cd ? cd.dfl : D.dfl;
  let d = `<div class="hdr fam-output"><span class="badge">Detect 最終出力 &amp; NMS</span><span class="spec">(1, 84, 8400)</span></div>`;
  d += `<div class="formula">Detect 全体パラメータ: ${fmt(D.detectParams)} · P3 (6400) + P4 (1600) + P5 (400) = 8400 アンカー</div>`;
  d += renderClassQuickBar(D, selCls);
  d += `<div class="sec">${cd ? `ch ${cd.id}「${esc(cd.name)}」の確信度（3 スケール共通基準）` : "全 80 クラスの最大確信度（解像度ごと）"}</div><div class="tensors">`;
  D.scales.forEach((sc, s) => { d += `<div class="tbox"><div class="t">${sc.name} · ${sc.H}×${sc.W} · 最大 ${fmtScore(cd ? cd.scales[s].maxscore : sc.maxscore)}</div>${canv(`data-out-lv="${s}"`, 148)}</div>`; });
  d += `</div><div class="sec">NMS${cd ? `（ch ${cd.id}: ${esc(cd.name)}）` : ""}: 候補 ${fCands.length} 個 → 最終検出 ${fBoxes.length} 個</div><div class="tensors">`;
  d += `<div class="tbox"><div class="t">候補 ${fCands.length} 個</div>${canv(`id="fig-cand"`, 172)}</div><div class="tbox"><div class="t">NMS 後 ${fBoxes.length} 個</div>${canv(`id="fig-final"`, 172)}</div>`;
  const listHtml = fBoxes.length
    ? fBoxes.slice(0, 12).map(b => `<div class="det-item${selCls === b.cls ? " active" : ""}" data-pick-cls="${b.cls}"><span class="det-dot" style="background:${CLS_COLOR(b.name)}"></span>ch${b.cls} ${esc(b.name)} <b>${b.conf.toFixed(3)}</b><span style="color:var(--muted)">[${b.xyxy.map(Math.round).join(", ")}]</span></div>`).join("")
    : `<div class="formula">${cd ? `ch ${cd.id}「${esc(cd.name)}」は確信度 0.25 以上の検出なし（最大 ${fmtScore(cd.maxscore)}）` : "検出なし"}</div>`;
  d += `<div class="det-list" style="flex:1;min-width:190px">${listHtml}</div></div>`;
  d += `<div class="sec">最良アンカーの DFL（${esc(f.cls)} · 確信度 ${fmtScore(f.score)} · P${f.level + 3}/${f.stride} マス (${f.gx}, ${f.gy})）</div>`;
  d += `<div class="tensors"><div class="tbox dfl">${dflSVG(f)}</div><div class="tbox"><div class="t">期待値 × ${f.stride} = 中心からの距離</div>${canv(`id="fig-dfl"`, 172)}</div></div>`;
  return d;
}

function renderBranchAll(body) {
  const sc = curScale(), cd = clsData();
  const cardOf = sid => {
    const st = sc.stages[sid];
    return `<div class="card fam-${stageFam(sid)}${selStage === sid ? " active" : ""}" data-jump="${selScale},${sid}"><div class="h"><b>${esc(st.title)}</b></div><canvas data-all-st="${selScale},${sid}"></canvas><div class="s">${st.C}ch · ${st.H}×${st.W}</div></div>`;
  };
  let html = `<div class="formula" style="margin-bottom:10px">${sc.name}（${sc.role}）の Detect Head 全中間層${cd ? ` · 表示クラス: ch${cd.id} ${esc(cd.name)}` : ""}。クリックで詳細を見る。</div>`;
  html += `<div class="branch-sec"><div class="sec">入力（PAN 出力）</div><div class="branch-grid">${cardOf("in")}</div></div>`;
  html += `<div class="branch-sec"><div class="sec">BOX 枝 · cv2.${sc.s}（通常の 3×3 Conv ×2 → 1×1 Conv 64ch → DFL）</div><div class="branch-grid">${BOX_IDS.map(cardOf).join("")}</div></div>`;
  html += `<div class="branch-sec"><div class="sec">CLASS 枝 · cv3.${sc.s}（DWConv 3×3 + PWConv 1×1 ×2 → 1×1 Conv 80ch → Sigmoid）</div><div class="branch-grid">${CLS_IDS.map(cardOf).join("")}</div></div>`;
  body.innerHTML = html;
  for (const c of body.querySelectorAll("canvas[data-all-st]")) { const [s, sid] = c.dataset.allSt.split(","); colorized(stageMapSrc(+s, sid), c); }
}

const MAT_SUB = {
  in: "入力 · PAN 出力 (x16 / x19 / x22)", cv2_0: "BOX 枝 · Conv(C_in→64, k=3)", cv2_1: "BOX 枝 · Conv(64→64, k=3)",
  cv2_2: "BOX 枝 · Conv2d(64→64, k=1)", dfl: "BOX 枝 · softmax(16) → 4辺距離",
  cv3_0_0: "CLASS 枝 · DWConv(C_in, k=3)", cv3_0_1: "CLASS 枝 · PWConv(C_in→80, k=1)",
  cv3_1_0: "CLASS 枝 · DWConv(80, k=3)", cv3_1_1: "CLASS 枝 · PWConv(80→80, k=1)",
  cv3_2: "CLASS 枝 · Conv2d(80→80 logits)", sig: "CLASS 枝 · sigmoid → 80ch 確信度",
};
function renderMatrix(body) {
  const cd = clsData();
  let html = `<div class="formula" style="margin-bottom:8px">全 3 スケール（P3/8・P4/16・P5/32）の Detect Head 中間層を横並び比較${cd ? `（クラス: ch${cd.id} ${esc(cd.name)}）` : ""}。セルをクリックでそのスケール・層を選択。</div>`;
  html += `<div class="mat-wrap"><table class="mat"><thead><tr><th>層 / ステージ</th>${D.scales.map(sc => `<th>${sc.name}<br>${sc.H}×${sc.W} · ${sc.role}</th>`).join("")}</tr></thead><tbody>`;
  for (const sid of D.stageOrder) {
    const title = sid === "in" ? "入力 (x16 / x19 / x22)" : D.scales[0].stages[sid].title;
    html += `<tr><td class="st-col">${esc(title)}<span class="sub">${esc(MAT_SUB[sid])}</span></td>`;
    for (let s = 0; s < 3; s++) {
      const st = D.scales[s].stages[sid], act = selScale === s && selStage === sid ? " active" : "";
      const extra = cd && (sid === "cv3_2" || sid === "sig") ? `最大 ${fmtScore(cd.scales[s].maxscore)}` : `${st.C}ch · ${st.H}×${st.W}`;
      html += `<td class="cell${act}" data-jump="${s},${sid}"><canvas data-all-st="${s},${sid}"></canvas><div class="meta">${extra}</div></td>`;
    }
    html += `</tr>`;
  }
  body.innerHTML = html + `</tbody></table></div>`;
  for (const c of body.querySelectorAll("canvas[data-all-st]")) { const [s, sid] = c.dataset.allSt.split(","); colorized(stageMapSrc(+s, sid), c); }
}

async function fillValues() {
  const body = $("val-body"), sc = curScale(), cd = clsData(), fBoxes = filteredBoxes(), fCands = filteredCands();
  const dflForInput = cd ? cd.dfl : D.dfl;
  const drawTarget = (g, s, lw, label) => {
    if (fBoxes.length) drawBoxes(g, fBoxes, D.names, s, lw, label);
    else if (cd) drawDflAnchorBox(g, dflForInput, s, lw, label);
  };
  const ic = $("in-canvas");
  if (ic) {
    if (showHeat && selStage !== "out") overlay(ic, stageMapSrc(selScale, selStage), 0.72).then(g => drawTarget(g, 1, 2, false));
    else overlay(ic, null).then(g => drawTarget(g, 1, 4, true));
  }
  if (selStage !== "out") {
    const st = sc.stages[selStage], mainSrc = stageMapSrc(selScale, selStage);
    for (const c of body.querySelectorAll("canvas[data-st-main]")) colorized(mainSrc, c);
    for (const c of body.querySelectorAll("canvas[data-st-ov]")) overlay(c, mainSrc, 0.72, 320).then(g => drawTarget(g, 0.5, 1.8, false));
    for (const c of body.querySelectorAll("canvas[data-ch]")) colorized(st.chPool[String(st.ch[+c.dataset.ch].idx)], c);
    if (cd && CAM_STAGES.has(selStage)) {
      const chs = cd.scales[selScale].cams[selStage]?.ch || [];
      for (const c of body.querySelectorAll("canvas[data-cam-ch]")) { const item = chs[+c.dataset.camCh]; if (item && item.img) colorized(item.img, c); }
    }
    if (selStage === "dfl") {
      const sides = cd ? cd.scales[selScale].dflSides : st.sides;
      for (const c of body.querySelectorAll("canvas[data-dfl-side]")) colorized(sides[+c.dataset.dflSide].img, c);
    }
  } else {
    for (const c of body.querySelectorAll("canvas[data-out-lv]")) overlay(c, stageMapSrc(+c.dataset.outLv, "sig"), 0.72, 320);
    const fc = $("fig-cand"); if (fc) overlay(fc, null, 0, 320).then(g => { g.globalAlpha = 0.6; drawBoxes(g, fCands, D.names, 0.5, 1.5, false); g.globalAlpha = 1; });
    const ff = $("fig-final"); if (ff) overlay(ff, null, 0, 320).then(g => drawTarget(g, 0.5, 2, true));
  }
  const fd = $("fig-dfl");
  if (fd) {
    const f = selStage === "dfl" ? (cd ? cd.scales[selScale].dfl : D.classes[String(D.boxes[0]?.cls ?? 0)].scales[selScale].dfl) : (cd ? cd.dfl : D.dfl);
    drawDflFigure(fd, D.image, f);
  }
}

/* ================= イベント・初期化 ================= */
function badge() {
  const cd = clsData();
  if (cd) { $("det-badge").textContent = `表示: ch${cd.id} ${cd.name}` + (cd.count ? ` ×${cd.count}` : ` (${fmtScore(cd.maxscore)})`); return; }
  const c = {}; for (const b of D.boxes) c[b.name] = (c[b.name] || 0) + 1;
  $("det-badge").textContent = "検出: " + Object.entries(c).map(([k, v]) => v > 1 ? `${k}×${v}` : k).join(" · ");
}
function strip() {
  const sc = curScale(), el = $("calc-strip");
  if (selStage === "out") { el.innerHTML = `Detect 出力 · (1, 84, 8400) <span class="m">· P3 (6400) + P4 (1600) + P5 (400) → NMS · Detect 合計 ${fmt(D.detectParams)} params</span>`; return; }
  const st = sc.stages[selStage];
  el.innerHTML = `${sc.name} · ${esc(st.title)} <span class="m">· ${esc(st.path)} · ${esc(st.op)} · → (1,${st.C},${st.H},${st.W})${st.params ? ` · ${fmt(st.params)} params` : ""}</span>`;
}
function renderAll() { renderDiagram(); renderValues(); strip(); }
function setClass(val) {
  selCls = val === "" || val === null || val === undefined ? null : +val;
  clsPicker.syncControls(); badge(); renderAll();
}
const clsPicker = createClassPicker({ getData: () => D, getSelected: () => selCls, getClassInfo: cid => D.classes[String(cid)], onSelect: setClass });

$("canvas").addEventListener("click", e => { const n = e.target.closest(".node[data-st]"); if (n) { selStage = n.dataset.st; mode = "sel"; renderAll(); } });
$("scale-seg").addEventListener("click", e => { const b = e.target.closest("button[data-scale]"); if (b) { selScale = +b.dataset.scale; renderAll(); } });
$("thumb-size").addEventListener("input", e => { thumbSize = +e.target.value; $("thumb-val").textContent = thumbSize + "px"; renderDiagram(); });
$("val-body").addEventListener("click", e => {
  const h = e.target.closest("[data-heat]"); if (h) { showHeat = h.dataset.heat === "1"; renderValues(); return; }
  const op = e.target.closest("[data-open-picker]"); if (op) { clsPicker.toggle(true); return; }
  const sc = e.target.closest("[data-set-cls]"); if (sc) { setClass(sc.dataset.setCls); return; }
  const pk = e.target.closest("[data-pick-cls]"); if (pk) { const cid = +pk.dataset.pickCls; setClass(selCls === cid ? null : cid); return; }
  const jp = e.target.closest("[data-jump]"); if (jp) { const [s, sid] = jp.dataset.jump.split(","); selScale = +s; selStage = sid; mode = "sel"; renderAll(); }
});
$("mode-sel").onclick = () => { mode = "sel"; renderValues(); };
$("mode-branch").onclick = () => { mode = "branch"; renderValues(); };
$("mode-matrix").onclick = () => { mode = "matrix"; renderValues(); };
addEventListener("keydown", e => {
  if (e.target.closest("input,textarea,button,select")) return;
  if (e.key === "1" || e.key === "2" || e.key === "3") { selScale = +e.key - 1; renderAll(); return; }
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    const idx = NAV_ORDER.indexOf(selStage);
    selStage = NAV_ORDER[Math.max(0, Math.min(NAV_ORDER.length - 1, idx + (e.key === "ArrowDown" ? 1 : -1)))];
    renderAll();
  }
});

bindDivider($("divider"), "pane-left", "pane-right", 120);
clsPicker.populate();
badge();
renderAll();
