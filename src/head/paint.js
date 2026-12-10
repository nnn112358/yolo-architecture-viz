/* ================= 右ペイン Canvas 描画 ================= */
function makeDrawTarget(fBoxes, cd, focusKpt) {
  const dflForInput = dflEntryFor("out");
  return async (g, s, lw, label, showExtras = true) => {
    if (fBoxes.length) {
      if (IS_SEG && showExtras) await drawSegMasks(g, fBoxes, D.names, Math.round(640 * s), 0.45);
      drawBoxes(g, fBoxes, D.names, s, lw, label);
      if (IS_POSE && showExtras) drawPoseSkeletons(g, fBoxes, D.pose, s, 0.25, focusKpt);
    } else if (cd && dflForInput) {
      drawDflAnchorBox(g, dflForInput, s, lw, label);
    }
  };
}

function paintFnCanvases(body, fd, drawTarget) {
  if (!fd) return;
  for (const c of body.querySelectorAll("canvas[data-fn-main]")) colorized(fd.mean, c);
  for (const c of body.querySelectorAll("canvas[data-fn-ov]")) overlay(c, fd.mean, 0.72, 320).then(g => drawTarget(g, 0.5, 1.8, false, !IS_SEG));
  for (const c of body.querySelectorAll("canvas[data-fn-ch]")) {
    const item = fd.ch[+c.dataset.fnCh];
    if (item && item.img) colorized(item.img, c);
  }
}

function paintStageCanvases(body, sc, cd, drawTarget) {
  const st = sc.stages[selStage], mainSrc = stageMapSrc(selScale, selStage);
  for (const c of body.querySelectorAll("canvas[data-st-main]")) colorized(mainSrc, c);
  for (const c of body.querySelectorAll("canvas[data-st-ov]")) overlay(c, mainSrc, 0.72, 320).then(g => drawTarget(g, 0.5, 1.8, false, !IS_SEG));
  for (const c of body.querySelectorAll("canvas[data-ch]")) {
    const chItem = st.ch && st.ch[+c.dataset.ch];
    if (chItem && st.chPool) colorized(st.chPool[String(chItem.idx)], c);
  }

  if (cd && CAM_STAGES.has(selStage)) {
    const chs = cd.scales[selScale].cams?.[selStage]?.ch || [];
    for (const c of body.querySelectorAll("canvas[data-cam-ch]")) {
      const item = chs[+c.dataset.camCh];
      if (item && item.img) colorized(item.img, c);
    }
  }
  if (selStage === "dfl") {
    const sides = cd ? cd.scales[selScale].dflSides : st.sides;
    for (const c of body.querySelectorAll("canvas[data-dfl-side]")) colorized(sides[+c.dataset.dflSide].img, c);
  }
  if (IS_POSE && cd) {
    const csc = cd.scales[selScale];
    for (const c of body.querySelectorAll("canvas[data-kpt-comp]")) {
      const w = c.dataset.kptComp;
      colorized(w === "dx" ? csc.dxImg : w === "dy" ? csc.dyImg : csc.visLogitImg, c);
    }
  }
  if (IS_POSE && selStage === "kpt" && st.kptMaps) {
    for (const c of body.querySelectorAll("canvas[data-kpt-grid]")) {
      const km = st.kptMaps[+c.dataset.kptGrid];
      if (km) colorized(km.img || km.rawImg || BLANK_IMG, c);
    }
  }
}

function paintOutCanvases(body, fCands, drawTarget) {
  for (const c of body.querySelectorAll("canvas[data-out-lv]")) {
    const lv = +c.dataset.outLv;
    if (D.scales[lv]?.stages?.sig) overlay(c, stageMapSrc(lv, "sig"), 0.72, 320);
  }
  const fc = $("fig-cand");
  if (fc) overlay(fc, null, 0, 320).then(g => { g.globalAlpha = 0.6; drawBoxes(g, fCands, D.names, 0.5, 1.5, false); g.globalAlpha = 1; });
  const ff = $("fig-final");
  if (ff) overlay(ff, null, 0, 320).then(g => drawTarget(g, 0.5, 2, true, true));
}

function paintTaskCanvases(body, fBoxes, focusKpt, cd) {
  if (D.depth) {
    for (const c of body.querySelectorAll("canvas[data-depth-inv]")) colorized(D.depth.invMap, c);
    for (const c of body.querySelectorAll("canvas[data-depth-raw]")) colorized(D.depth.map, c);
    for (const c of body.querySelectorAll("canvas[data-depth-ov]")) overlay(c, D.depth.invMap, 0.65, 320);
  }
  if (D.sem) {
    for (const c of body.querySelectorAll("canvas[data-sem-mask]")) {
      loadImg(D.sem.maskImg).then(im => { c.width = c.height = 172; const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(im, 0, 0, 172, 172); });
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
    if (b) overlay(fpo, null, 0, 320).then(g => { drawBoxes(g, [b], D.names, 0.5, 2, false); drawPoseSkeletons(g, [b], D.pose, 0.5, 0.25, focusKpt); });
  }
  const fd = $("fig-dfl"), df = dflEntryFor(selStage);
  if (fd && df) drawDflFigure(fd, D.image, df);
}

async function fillValues() {
  const body = $("val-body"), sc = curScale(), cd = clsData(), fBoxes = filteredBoxes(), fCands = filteredCands();
  const focusKpt = IS_POSE ? selCls : null;
  const drawTarget = makeDrawTarget(fBoxes, cd, focusKpt);
  const isVecStage = selStage !== "out" && Boolean(sc.stages[selStage]?.isVec);

  const ic = $("in-canvas");
  if (ic) {
    if (showHeat && selStage !== "out" && !isVecStage) overlay(ic, activeMapSrc(), 0.72).then(g => drawTarget(g, 1, 2, false, !IS_SEG));
    else overlay(ic, null).then(g => drawTarget(g, 1, 4, true, true));
  }
  if (selStage !== "out" && selFn !== null) paintFnCanvases(body, activeFnResolved(), drawTarget);
  else if (selStage !== "out") paintStageCanvases(body, sc, cd, drawTarget);
  else paintOutCanvases(body, fCands, drawTarget);

  paintTaskCanvases(body, fBoxes, focusKpt, cd);
}
