/* ================= 右上ペイン: 順伝播コード表示 ================= */
const PAD1 = 40, PAD2 = 46;
const pad = (s, n) => s.length >= n ? s + "  " : s + " ".repeat(n - s.length);

function returnComment() {
  if (TASK === "seg") return "(1,116,8400), (1,32,160,160) → NMS & マスク合成";
  if (TASK === "pose") return "(1,56,8400) → NMS & 17 キーポイント骨格";
  if (TASK === "classify") return `${tup(D.out_shape)} → ImageNet ${NC} クラス Softmax 確率`;
  if (TASK === "depth") return `${tup(D.out_shape)} → ピクセルごとの推定深度マップ`;
  if (TASK === "sem") return `${tup(D.out_shape)} → Cityscapes ${NC} クラスピクセル分類`;
  if (TASK === "rtdetr") return `${tup(D.out_shape)} → 300 クエリ直接検出（NMS 不要）`;
  if (TASK === "obb") return `${tup(D.out_shape)} → 回転 NMS & 角度 θ`;
  return `${tup(D.out_shape)} → NMS（conf 0.25, IoU 0.7）で箱にする`;
}

function codeLines() {
  const L = [], add = (text, o = {}) => L.push({ text, ...o });
  const SEC = { [HEAD]: `Head (L${HEAD}): ${NAME[HEAD]}` };
  LAYER_GROUPS.forEach((g, gi) => { SEC[g.ids[0]] = `${COLS[gi]}`; });

  add(`# ${META.title} の計算モデル: ultralytics 順伝播を層ごとに書き下したもの`, { plain: 1 });
  add(`# パラメータ ${fmt(D.total_params)} 個 · 行末の ⊞ か行のダブルクリックで、その層を ${gran === "onnx" ? `ONNX 原始演算 (${ONNX_FILE})` : "PyTorch の演算"} に展開`, { plain: 1 });
  add(`import torch, torch.nn.functional as F`, { plain: 1 });
  add(``, { plain: 1 });
  add(`class ${META.title.replace(/[^A-Za-z0-9_]/g, "_")}(nn.Module):`, { plain: 1 });
  add(`    def forward(self, x):                   # x: (1,${IN_CH},${IMGSZ},${IMGSZ}) ${IN_CH === 1 ? "Gray 0〜1" : "RGB 0〜1"}, letterbox 済み`, { layer: -1 });

  for (let i = 0; i < N; i++) {
    if (SEC[i]) add(`        # === ${SEC[i]} ===`, { plain: 1 });
    const ins = inputsOf(i).map(vname), arg = ins.length > 1 ? `[${ins.join(", ")}]` : ins[0], ex = expanded.has(i);
    add(pad(`        x${i} = self.model[${i}](${arg})`, PAD1) + pad(`# L${i} ${spec(i)}`, PAD2) + `→ ${tup(outShape(i))}`, { layer: i, head: ex, tg: ex ? "⊟" : "⊞" });
    if (ex) {
      const us = unitsOf(i);
      const subHead = gran === "onnx"
        ? `            # ── L${i} の ONNX 演算グラフ（${us.length} ops · ${ONNX_FILE} 準拠）──`
        : `            # ── self.model[${i}] の中身（重みの名前は self.model[${i}] からの相対）──`;
      add(subHead, { layer: i, sub: 1 });
      us.forEach((u, k) => add(pad(`            ${u.lhs} = ${u.rhs}`, 64) + `# ${u.cmt ? u.cmt + " " : ""}→ ${shapeTxt(u.out)}`, { layer: i, unit: k, sub: 1 }));
    }
  }
  add(`        return x${HEAD}                          # ${returnComment()}`, { layer: HEAD });
  return L;
}

function renderCode(scroll = true) {
  let n = 0, sn = 0, html = "";
  for (const l of codeLines()) {
    const no = l.sub ? `${n}.${++sn}` : (sn = 0, ++n);
    const isSel = !l.plain && sel.layer === l.layer && (l.unit === undefined ? sel.unit === null && !l.sub : sel.unit === l.unit);
    const cls = [l.plain ? "plain" : "", l.sub ? "sub" : "", l.head ? "head" : "", isSel ? "sel" : ""].filter(Boolean).join(" ");
    const tg = l.tg ? ` <span class="tg" data-exp="${l.layer}" title="${l.tg === "⊞" ? (gran === "onnx" ? "この層を ONNX の演算に展開" : "この層を PyTorch の演算に展開") : "折りたたむ"}">${l.tg}</span>` : "";
    html += `<div class="${cls}"${l.layer !== undefined ? ` data-l="${l.layer}"` : ""}${l.unit !== undefined ? ` data-u="${l.unit}"` : ""}><span class="no">${no}</span><code>${hlCode(l.text)}</code>${tg}</div>`;
  }
  $("code-pre").innerHTML = html;
  if (scroll) { const s = $("code-pre").querySelector(".sel"); if (s) s.scrollIntoView({ block: "nearest" }); }
}
