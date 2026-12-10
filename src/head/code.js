/* ================= 右上ペイン: Head 順伝播コード表示 ================= */
const CODE_PAD1 = 54, CODE_PAD2 = 64;
const padCode = (s, n) => s.length >= n ? s + "  " : s + " ".repeat(n - s.length);
const shapeTxtHead = s => Array.isArray(s) && Array.isArray(s[0]) ? s.map(tup).join(", ") : tup(s);
const stageShapeStr = st => st.isVec ? (st.H === 1 ? `(1,${st.C})` : `(1,${st.H},${st.W})`) : `(1,${st.C},${st.H},${st.W})`;

function headReturnLine() {
  const shp = `(${OUT_SHAPE.join(", ")})`;
  if (D.headType === "classify") return ["return probs", `${shp} → ImageNet ${D.cls?.nc || NC} クラス Softmax 確率`];
  if (D.headType === "depth") return ["return depth", `${shp} → 単眼深度マップ (${D.depth?.min}〜${D.depth?.max}m)`];
  if (D.headType === "sem") return ["return seg_mask", `${shp} → Cityscapes ${D.sem?.nc || NC} クラス分類`];
  if (D.headType === "rtdetr") return ["return torch.cat([dec_bboxes, dec_scores], -1)", `${shp} → ${D.rtdetr?.numQueries || 300} クエリ直接検出 (NMS不要)`];
  if (IS_OBB) return ["return torch.cat([box, cls, angle], dim=1)", `${shp} → 3 スケール結合 → 回転 NMS (${D.boxes.length} 検出)`];
  if (IS_POSE) return ["return torch.cat([box, cls, kpts], dim=1)", `${shp} → 3 スケール結合 → NMS & 17 関節骨格`];
  if (IS_SEG) return ["return (torch.cat([box, cls, mc], dim=1), proto)", `${shp} + (1,32,160,160) → NMS & マスク合成`];
  return ["return torch.cat([box, cls], dim=1)", `${shp} → 3 スケール結合 → NMS (${D.boxes.length} 検出)`];
}

function headCodeLines() {
  const sc = curScale();
  const L = [], add = (text, o = {}) => L.push({ text, ...o });
  const clsName = (D.headCls || HEAD_NAME).replace(/[^A-Za-z0-9_]/g, "_");
  const inSt = sc.stages.in;
  const inArg = IS_MULTI_SCALE ? (sc.inName || "x") : (D.inNames || ["x"]).join(", ");
  const granDesc = gran === "onnx" ? `ONNX 原始演算 (${HEAD_ONNX.file})` : "PyTorch 関数ステップ (Conv+BN 融合済み)";

  add(`# ${D.title || HEAD_NAME} — ${sc.name} (${sc.role}) の順伝播コード`, { plain: 1 });
  add(`# パラメータ ${fmt(D.detectParams)} 個 · 行末の ⊞ か行のダブルクリックで ${granDesc} に展開`, { plain: 1 });
  add(`import torch, torch.nn.functional as F`, { plain: 1 });
  add(``, { plain: 1 });
  add(`class ${clsName}(nn.Module):`, { plain: 1 });
  add(padCode(`    def forward(self, ${inArg}):`, CODE_PAD1) + `# 入力 ${sc.name} → ${stageShapeStr(inSt)}`, { st: "in" });

  for (const br of headBranches(sc)) {
    add(`        # === ${br.colTitle} ===`, { plain: 1 });
    for (const sid of br.ids) {
      const st = sc.stages[sid];
      if (!st) continue;
      const fns = fnListOf(selScale, sid);
      const ex = expandedStages.has(sid) && fns.length > 0;
      const stmt = (st.code || `${sid} = self.${sid}(x)`).split("\n")[0];
      add(
        padCode(`        ${stmt}`, CODE_PAD1) + `# ${st.op} → ${stageShapeStr(st)}`,
        { st: sid, head: ex, tg: fns.length ? (ex ? "⊟" : "⊞") : "" }
      );
      if (ex) {
        const subHdr = gran === "onnx"
          ? `            # ── ${st.title} の ONNX 原始演算 (${fns.length} ops · ${HEAD_ONNX.file}) ──`
          : `            # ── ${st.title} の PyTorch 関数ステップ (${fns.length} ops · ${st.path}) ──`;
        add(subHdr, { st: sid, sub: 1 });
        if (gran === "onnx") {
          fns.forEach((u, k) => add(
            padCode(`            ${u.lhs} = ${u.rhs}`, CODE_PAD2) + `# ${u.cmt ? u.cmt + " " : ""}→ ${shapeTxtHead(u.out)}`,
            { st: sid, fn: k, sub: 1 }
          ));
        } else {
          fns.forEach((fn, k) => add(
            padCode(`            ${fn.code}`, CODE_PAD2) + `# ${fn.op} → ${tup(fn.outShape)}`,
            { st: sid, fn: k, sub: 1 }
          ));
        }
      }
    }
  }

  const outFns = fnListOf(selScale, "out");
  const outEx = expandedStages.has("out") && outFns.length > 0;
  const [retStmt, retCmt] = headReturnLine();
  add(`        # === 最終出力 ===`, { plain: 1 });
  add(
    padCode(`        ${retStmt}`, CODE_PAD1) + `# ${retCmt}`,
    { st: "out", head: outEx, tg: outFns.length ? (outEx ? "⊟" : "⊞") : "" }
  );
  if (outEx) {
    add(`            # ── 最終結合の ONNX 原始演算 (${outFns.length} ops · ${HEAD_ONNX.file}) ──`, { st: "out", sub: 1 });
    outFns.forEach((u, k) => add(
      padCode(`            ${u.lhs} = ${u.rhs}`, CODE_PAD2) + `# ${u.cmt ? u.cmt + " " : ""}→ ${shapeTxtHead(u.out)}`,
      { st: "out", fn: k, sub: 1 }
    ));
  }
  return L;
}

function renderCode(scroll = true) {
  const pre = $("code-pre");
  if (!pre) return;
  let n = 0, sn = 0, html = "";
  for (const l of headCodeLines()) {
    const no = l.sub ? `${n}.${++sn}` : (sn = 0, ++n);
    const isSel = !l.plain && selStage === l.st && (l.fn === undefined ? selFn === null && !l.sub : selFn === l.fn);
    const cls = [l.plain ? "plain" : "", l.sub ? "sub" : "", l.head ? "head" : "", isSel ? "sel" : ""].filter(Boolean).join(" ");
    const tgTitle = l.tg === "⊞" ? (gran === "onnx" ? "この層を ONNX 演算に展開" : "この層を PyTorch 関数に展開") : "折りたたむ";
    const tg = l.tg ? ` <span class="tg" data-exp-st="${l.st}" title="${tgTitle}">${l.tg}</span>` : "";
    html += `<div class="${cls}"${l.st !== undefined ? ` data-st="${l.st}"` : ""}${l.fn !== undefined ? ` data-fn="${l.fn}"` : ""}><span class="no">${no}</span><code>${hl(l.text)}</code>${tg}</div>`;
  }
  pre.innerHTML = html;
  if (scroll) {
    const s = pre.querySelector(".sel");
    if (s) s.scrollIntoView({ block: "nearest" });
  }
}
