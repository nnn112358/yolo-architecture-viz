/* ================= 右下ペイン Canvas 描画 ================= */
function makeDrawTarget(fBoxes, cd, dfl) {
  return async (g, s, lw, label, showExtras = true) => {
    if (fBoxes.length) {
      if (showExtras && TASK === "seg") await drawSegMasks(g, fBoxes, D.names, Math.round(640 * s), 0.45);
      drawBoxes(g, fBoxes, D.names, s, lw, label);
      if (showExtras && TASK === "pose") drawPoseSkeletons(g, fBoxes, D.pose, s);
    } else if (cd && dfl) {
      drawDflAnchorBox(g, dfl, s, lw, label);
    }
  };
}

function paintLayerCanvases(body, cd, lvs, at, drawTarget) {
  for (const c of body.querySelectorAll("canvas[data-mean]")) colorized(layerMapSrc(+c.dataset.mean), c);
  for (const c of body.querySelectorAll("canvas[data-raw-mean]")) colorized(D.layers[+c.dataset.rawMean].mean, c);
  for (const c of body.querySelectorAll("canvas[data-cam-ov]")) overlay(c, layerMapSrc(+c.dataset.camOv), 0.72, 320).then(g => drawTarget(g, 0.5, 1.8, false));
  for (const c of body.querySelectorAll("canvas[data-ch]")) {
    const [l, k] = c.dataset.ch.split(",").map(Number);
    const list = cd ? cd.layers[l].ch : D.layers[l].ch, src = list[k] && chImg(l, list[k]);
    if (src) colorized(src, c);
  }
  for (const c of body.querySelectorAll("canvas[data-uv]")) {
    const [l, k, o, w] = c.dataset.uv.split(","), v = UVALS[l][k][+o];
    colorized(w === "m" ? (v.kind === "map" ? v.mean_img : v.img) : v.ch[+w].img, c);
  }
  for (const c of body.querySelectorAll("canvas[data-level]")) overlay(c, lvs[+c.dataset.level].heat, 0.72, 320);
  for (const c of body.querySelectorAll("canvas[data-obb-ang]")) {
    const lv = D.levels[+c.dataset.obbAng];
    if (lv && lv.angleHeat) colorized(lv.angleHeat, c);
  }
  if (at) {
    const atMaps = attnMapsOf(at);
    for (const c of body.querySelectorAll("canvas[data-attn]")) {
      overlay(c, atMaps[+c.dataset.attn], 0.75, 320).then(g => {
        const s = 320 / at.W; g.strokeStyle = "#fff"; g.lineWidth = 2.5; g.strokeRect(at.qx * s, at.qy * s, s, s);
      });
    }
  }
}

function paintTaskCanvases(body, cd, fBoxes, fCands, dfl, drawTarget) {
  const fc = $("fig-cand");
  if (fc) overlay(fc, null, 0, 320).then(g => { g.globalAlpha = 0.6; drawBoxes(g, fCands, D.names, 0.5, 1.5, false); g.globalAlpha = 1; });
  const ff = $("fig-final");
  if (ff) overlay(ff, null, 0, 320).then(g => drawTarget(g, 0.5, 2, true, true));
  const fd = $("fig-dfl");
  if (fd && dfl) drawDflFigure(fd, D.image, dfl);

  if (D.depth) {
    for (const c of body.querySelectorAll("canvas[data-depth-inv]")) colorized(D.depth.invMap, c);
    for (const c of body.querySelectorAll("canvas[data-depth-raw]")) colorized(D.depth.map, c);
    for (const c of body.querySelectorAll("canvas[data-depth-ov]")) overlay(c, D.depth.invMap, 0.65, 320);
  }
  if (D.sem) {
    for (const c of body.querySelectorAll("canvas[data-sem-mask]")) {
      loadImg(D.sem.maskImg).then(im => { c.width = c.height = 180; const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(im, 0, 0, 180, 180); });
    }
    for (const c of body.querySelectorAll("canvas[data-sem-ov]")) {
      Promise.all([loadImg(D.image), loadImg(D.sem.maskImg)]).then(([im, mk]) => {
        c.width = c.height = 320; const g = c.getContext("2d");
        g.drawImage(im, 0, 0, 320, 320); g.globalAlpha = 0.52; g.imageSmoothingEnabled = false; g.drawImage(mk, 0, 0, 320, 320); g.globalAlpha = 1;
      });
    }
    if (cd && cd.probImg) for (const c of body.querySelectorAll("canvas[data-sem-prob]")) colorized(cd.probImg, c);
  }
  if (D.seg) {
    for (const c of body.querySelectorAll("canvas[data-proto]")) {
      const p = D.seg.protos[+c.dataset.proto];
      if (p) colorized(p.img, c);
    }
    const fso = $("fig-seg-one");
    if (fso) {
      const b = fBoxes[+fso.dataset.inst];
      if (b) overlay(fso, null, 0, 320).then(async g => { await drawSegMasks(g, [b], D.names, 320, 0.58); drawBoxes(g, [b], D.names, 0.5, 2.5, true); });
    }
  }
  const fpo = $("fig-pose-one");
  if (fpo && D.pose) {
    const b = fBoxes[+fpo.dataset.inst];
    if (b) overlay(fpo, null, 0, 320).then(g => { drawBoxes(g, [b], D.names, 0.5, 2, false); drawPoseSkeletons(g, [b], D.pose, 0.5); });
  }
}

async function paintRgbCanvases(body) {
  for (const c of body.querySelectorAll("canvas[data-rgb]")) {
    const k = +c.dataset.rgb, im = await loadImg(D.image);
    c.width = c.height = 160;
    const g = c.getContext("2d"); g.drawImage(im, 0, 0, 160, 160);
    const px = g.getImageData(0, 0, 160, 160);
    for (let p = 0; p < px.data.length; p += 4) { const v = px.data[p + k]; px.data[p] = LUT[v * 3]; px.data[p + 1] = LUT[v * 3 + 1]; px.data[p + 2] = LUT[v * 3 + 2]; }
    g.putImageData(px, 0, 0);
  }
}

function paintAllModeCanvases(body, cd, fBoxes, dfl) {
  for (const c of body.querySelectorAll("canvas[data-mean]")) colorized(layerMapSrc(+c.dataset.mean), c);
  if (D.depth) for (const c of body.querySelectorAll("canvas[data-depth-inv]")) colorized(D.depth.invMap, c);
  if (D.sem) for (const c of body.querySelectorAll("canvas[data-sem-mask]")) {
    loadImg(D.sem.maskImg).then(im => { c.width = c.height = 160; const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(im, 0, 0, 160, 160); });
  }
  for (const c of body.querySelectorAll("canvas[data-final]")) {
    overlay(c, null, 0, 320).then(async g => {
      if (c.dataset.final !== "1") return;
      if (fBoxes.length) {
        if (TASK === "seg") await drawSegMasks(g, fBoxes, D.names, 320, 0.45);
        drawBoxes(g, fBoxes, D.names, 0.5, 2, false);
        if (TASK === "pose") drawPoseSkeletons(g, fBoxes, D.pose, 0.5);
      } else if (cd && dfl) drawDflAnchorBox(g, dfl, 0.5, 2, false);
    });
  }
}

async function fillValues() {
  const body = $("val-body"), i = sel.layer, cd = clsData();
  const fBoxes = filteredBoxes(), fCands = filteredCands(), lvs = activeLevels(), at = activeAttn(), dfl = activeDfl();
  const drawTarget = makeDrawTarget(fBoxes, cd, dfl);

  const ic = $("in-canvas");
  if (ic) {
    if (showHeat && i >= 0 && i < HEAD) overlay(ic, layerMapSrc(i), 0.72).then(g => drawTarget(g, 1, 2, false, false));
    else overlay(ic, null).then(g => drawTarget(g, 1, 4, true, true));
  }
  paintLayerCanvases(body, cd, lvs, at, drawTarget);
  paintTaskCanvases(body, cd, fBoxes, fCands, dfl, drawTarget);
  await paintRgbCanvases(body);
}
