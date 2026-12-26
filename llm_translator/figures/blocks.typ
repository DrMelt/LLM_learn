#import "@preview/fletcher:0.5.8": diagram, edge
#import "style.typ": *

#let flow = (
  edge-corner-radius: 2.4pt,
  edge-stroke: 0.56pt + ink,
  mark-scale: 62%,
  label-size: 5.1pt,
  label-wrapper: elabel,
)

#let res-stroke = 0.52pt + rgb("#8a929c")

#figure-page(width: 18cm, margin: (x: 0.34cm, y: 0.34cm))[
  #figure({
    // ======================= (a) BidirectionalAttentionBlock =======================
    subfig-head[(a) BidirectionalAttentionBlock]
    align(center, diagram(
      ..flow,
      // 块内子层底框
      frame(<aatt_f>, 4.51, 1.60, 4.14, 0.98, kind: "enc"),
      glabel(<aatt_g>, 4.51, 0.88, [双向自注意力（$4$ 头）], kind: "enc", size: 5.4pt),
      frame(<affn_f>, 9.76, 1.60, 3.72, 0.98, kind: "enc"),
      glabel(<affn_g>, 9.76, 0.88, [FFN], kind: "enc", size: 5.4pt),

      tensor(<ain>, 0.90, 1.60, 1.80, [$x$], shape: [$B times T times d$], kind: "data", h: 0.70, size: 6.0pt, shape-size: 4.3pt),
      op(<aqkv>, 3.15, 1.60, 1.10, 0.70, [QKV], sub: [$d -> 3d$], kind: "enc", title-size: 5.7pt, sub-size: 4.2pt),
      attn-box(<aatt>, 4.53, 1.60, 1.34, 0.70, kind: "enc", mask: "full", label: [Attn], mask-c: 0.072),
      op(<aproj>, 5.89, 1.60, 1.06, 0.70, [Proj], sub: [$d -> d$], kind: "enc", title-size: 5.7pt, sub-size: 4.2pt),
      plus(<aadd1>, 7.24, 1.60, d: 0.36),
      op(<alin1>, 8.62, 1.60, 1.12, 0.70, [Linear], sub: [$d -> 4d$], kind: "enc", title-size: 5.6pt, sub-size: 4.2pt),
      op(<asilu>, 9.76, 1.60, 0.84, 0.70, [SiLU], kind: "enc", title-size: 5.6pt),
      op(<alin2>, 10.90, 1.60, 1.12, 0.70, [Linear], sub: [$4d -> d$], kind: "enc", title-size: 5.6pt, sub-size: 4.2pt),
      plus(<aadd2>, 12.28, 1.60, d: 0.36),
      tensor(<aout>, 14.18, 1.60, 1.80, [$x'$], shape: [$B times T times d$], kind: "data", h: 0.70, size: 6.0pt, shape-size: 4.3pt),

      edge(<ain.east>, <aqkv.west>, "->"),
      edge(<aqkv.east>, <aatt.west>, "->"),
      edge(<aatt.east>, <aproj.west>, "->"),
      edge(<aproj.east>, <aadd1.west>, "->"),
      edge(<aadd1.east>, <alin1.west>, "->"),
      edge(<alin1.east>, <asilu.west>, "->"),
      edge(<asilu.east>, <alin2.west>, "->"),
      edge(<alin2.east>, <aadd2.west>, "->"),
      edge(<aadd2.east>, <aout.west>, "->"),

      // 残差 1：x 绕过注意力（下）
      edge(<ain.south>, p(0.90, 2.38), p(7.24, 2.38), <aadd1.south>, "->", stroke: res-stroke, mark-scale: 58%, label: [$x$], label-pos: 0.24),
      // 残差 2：原输入 x 绕过 FFN（上）——FFN 的残差基线为原 x
      edge(<ain.north>, p(0.90, 0.54), p(12.28, 0.54), <aadd2.north>, "->", stroke: res-stroke, mark-scale: 58%, label: [$x$], label-pos: 0.78),
    ))
    align(center, text(size: 5.95pt, fill: muted)[
      $x' = x + "FFN"(x + "Attn"(x))$（FFN 残差基线为原 $x$）
    ])
    v(0.22cm)

    // ======================= (b) DecoderBlock =======================
    subfig-head[(b) DecoderBlock #text(weight: "regular")[（$times 4$）]]
    align(center, diagram(
      ..flow,
      frame(<bcross_f>, 3.055, 1.60, 3.10, 0.98, kind: "dec"),
      glabel(<bcross_g>, 3.055, 0.88, [交叉注意力（$4$ 头）], kind: "dec", size: 5.4pt),
      frame(<bffnc_f>, 6.685, 1.60, 2.60, 0.98, kind: "dec"),
      glabel(<bffnc_g>, 6.685, 0.88, [前馈网络（交叉注意力）], kind: "dec", size: 5.4pt),
      frame(<bself_f>, 10.315, 1.60, 3.10, 0.98, kind: "dec"),
      glabel(<bself_g>, 10.315, 0.88, [因果自注意力（$4$ 头）], kind: "dec", size: 5.4pt),
      frame(<bffns_f>, 13.945, 1.60, 2.60, 0.98, kind: "dec"),
      glabel(<bffns_g>, 13.945, 0.88, [前馈网络（自注意力）], kind: "dec", size: 5.4pt),

      tensor(<bin>, 0.69, 1.60, 1.15, [$q$], shape: [$B times N times d$], kind: "data", h: 0.70, size: 5.9pt, shape-size: 4.2pt),
      op(<bqproj>, 2.055, 1.60, 0.82, 0.70, [Q Proj], sub: [$d -> d$], kind: "dec", title-size: 5.2pt, sub-size: 3.9pt),
      attn-box(<bcross>, 3.045, 1.60, 0.96, 0.70, kind: "dec", mask: "full", label: [Cross], mask-c: 0.060),
      op(<boproj>, 4.035, 1.60, 0.82, 0.70, [Proj], sub: [$d -> d$], kind: "dec", title-size: 5.4pt, sub-size: 4.0pt),
      plus(<badd1>, 4.995, 1.60, d: 0.30),
      op(<blin1>, 5.925, 1.60, 0.76, 0.70, [Linear], sub: [$d -> 4d$], kind: "dec", title-size: 5.2pt, sub-size: 3.9pt),
      op(<bsilu>, 6.685, 1.60, 0.52, 0.70, [SiLU], kind: "dec", title-size: 5.2pt),
      op(<blin2>, 7.445, 1.60, 0.76, 0.70, [Linear], sub: [$4d -> d$], kind: "dec", title-size: 5.2pt, sub-size: 3.9pt),
      plus(<badd2>, 8.375, 1.60, d: 0.30),
      op(<bqkv1>, 9.315, 1.60, 0.82, 0.70, [QKV], sub: [$d -> 3d$], kind: "dec", title-size: 5.4pt, sub-size: 4.0pt),
      attn-box(<bself>, 10.305, 1.60, 0.96, 0.70, kind: "dec", mask: "causal", label: [Attn], mask-c: 0.060),
      op(<bproj1>, 11.295, 1.60, 0.82, 0.70, [Proj], sub: [$d -> d$], kind: "dec", title-size: 5.4pt, sub-size: 4.0pt),
      plus(<badd3>, 12.255, 1.60, d: 0.30),
      op(<blin3>, 13.185, 1.60, 0.76, 0.70, [Linear], sub: [$d -> 4d$], kind: "dec", title-size: 5.2pt, sub-size: 3.9pt),
      op(<bsilu2>, 13.945, 1.60, 0.52, 0.70, [SiLU], kind: "dec", title-size: 5.2pt),
      op(<blin4>, 14.705, 1.60, 0.76, 0.70, [Linear], sub: [$4d -> d$], kind: "dec", title-size: 5.2pt, sub-size: 3.9pt),
      plus(<badd4>, 15.635, 1.60, d: 0.30),
      tensor(<bout>, 16.60, 1.60, 1.15, [$q'$], shape: [$B times N times d$], kind: "data", h: 0.70, size: 5.9pt, shape-size: 4.2pt),

      // memory 支路：人类解码读 z (d_z)，潜向量提取读 memory_x (d)，KV 投影输入宽度随记忆维度
      tensor(<bmem>, 1.105, 2.95, 1.88, [$"memory"$], shape: [$M_x \/ z$], kind: "lat", h: 0.64, size: 5.3pt, shape-size: 4.2pt),
      op(<bkv>, 3.045, 2.95, 1.02, 0.62, [KV Proj], sub: [$d_m -> 2d$], kind: "dec", title-size: 5.3pt, sub-size: 4.05pt),

      edge(<bin.east>, <bqproj.west>, "->"),
      edge(<bqproj.east>, <bcross.west>, "->"),
      edge(<bcross.east>, <boproj.west>, "->"),
      edge(<boproj.east>, <badd1.west>, "->"),
      edge(<badd1.east>, <blin1.west>, "->"),
      edge(<blin1.east>, <bsilu.west>, "->"),
      edge(<bsilu.east>, <blin2.west>, "->"),
      edge(<blin2.east>, <badd2.west>, "->"),
      edge(<badd2.east>, <bqkv1.west>, "->"),
      edge(<bqkv1.east>, <bself.west>, "->"),
      edge(<bself.east>, <bproj1.west>, "->"),
      edge(<bproj1.east>, <badd3.west>, "->"),
      edge(<badd3.east>, <blin3.west>, "->"),
      edge(<blin3.east>, <bsilu2.west>, "->"),
      edge(<bsilu2.east>, <blin4.west>, "->"),
      edge(<blin4.east>, <badd4.west>, "->"),
      edge(<badd4.east>, <bout.west>, "->"),
      edge(<bmem.east>, <bkv.west>, "->"),
      edge(<bkv.north>, <bcross.south>, "->", label: [$K, V$], label-pos: 0.50),

      // 残差 1：q 绕过交叉注意力（上）
      edge(<bin.north>, p(0.69, 0.62), p(4.995, 0.62), <badd1.north>, "->", stroke: res-stroke, mark-scale: 58%, label: [$q$], label-pos: 0.24),
      // 残差 2：q1 绕过交叉注意力后的 FFN（上，更高）
      edge(<badd1.north>, p(4.995, 0.36), p(8.375, 0.36), <badd2.north>, "->", stroke: res-stroke, mark-scale: 58%, label: [$q_1$], label-pos: 0.22),
      // 残差 3：q2 绕过自注意力（下）
      edge(<badd2.south>, p(8.375, 2.58), p(12.255, 2.58), <badd3.south>, "->", stroke: res-stroke, mark-scale: 58%, label: [$q_2$], label-pos: 0.50),
      // 与 memory 支路保持间距：memory 框位于左侧，q2 走线在其上方通过
      // 残差 4：q3 绕过自注意力后的 FFN（上）
      edge(<badd3.north>, p(12.255, 0.36), p(15.635, 0.36), <badd4.north>, "->", stroke: res-stroke, mark-scale: 58%, label: [$q_3$], label-pos: 0.50),
    ))
    align(center, text(size: 5.95pt, fill: muted)[
      $q_1 = q + "Cross"(q, "memory"), quad q_2 = q_1 + "FFN"_"cross"(q_1), quad q_3 = q_2 + "Self"(q_2), quad q' = q_3 + "FFN"_"self"(q_3)$ \
      潜向量提取：$d = d_z$、$d_m = d$（$"memory"_x$）；人类解码：$d = d$、$d_m = d_z$（$z$）
    ])
    v(0.22cm)

    // ======================= (c) CausalTransformerBlock (prior) =======================
    subfig-head[(c) CausalTransformerBlock #text(weight: "regular")[（先验 $times 4$）]]
    align(center, diagram(
      ..flow,
      frame(<catt_f>, 5.88, 1.60, 4.04, 0.98, kind: "pri"),
      glabel(<catt_g>, 5.88, 0.88, [因果自注意力（$4$ 头）], kind: "pri", size: 5.4pt),
      frame(<cffn_f>, 10.89, 1.60, 3.66, 0.98, kind: "pri"),
      glabel(<cffn_g>, 10.89, 0.88, [FFN], kind: "pri", size: 5.4pt),

      tensor(<cin>, 0.95, 1.60, 1.90, [$[e_p; z_(<t)]$], kind: "data", h: 0.70, size: 5.9pt),
      op(<cln>, 2.97, 1.60, 1.10, 0.70, [LN], sub: [$+ P_"pri"$], kind: "pri", title-size: 5.7pt, sub-size: 4.15pt),
      op(<cqkv>, 4.55, 1.60, 1.06, 0.70, [QKV], sub: [$d_z -> 3d_z$], kind: "pri", title-size: 5.7pt, sub-size: 4.05pt),
      attn-box(<catt>, 5.91, 1.60, 1.34, 0.70, kind: "pri", mask: "causal-soft-prefix", label: [Attn], mask-c: 0.072),
      op(<cproj>, 7.24, 1.60, 1.00, 0.70, [Proj], sub: [$d_z -> d_z$], kind: "pri", title-size: 5.6pt, sub-size: 4.05pt),
      plus(<cadd1>, 8.48, 1.60, d: 0.36),
      op(<clin1>, 9.77, 1.60, 1.10, 0.70, [Linear], sub: [$d_z -> 4d_z$], kind: "pri", title-size: 5.5pt, sub-size: 4.0pt),
      op(<csilu>, 10.89, 1.60, 0.82, 0.70, [SiLU], kind: "pri", title-size: 5.5pt),
      op(<clin2>, 12.01, 1.60, 1.10, 0.70, [Linear], sub: [$4d_z -> d_z$], kind: "pri", title-size: 5.5pt, sub-size: 4.0pt),
      plus(<cadd2>, 13.30, 1.60, d: 0.36),
      tensor(<cout>, 14.66, 1.60, 1.20, [$u'$], kind: "data", h: 0.70, size: 6.0pt),

      edge(<cin.east>, <cln.west>, "->"),
      edge(<cln.east>, <cqkv.west>, "->", label: [$u$]),
      edge(<cqkv.east>, <catt.west>, "->"),
      edge(<catt.east>, <cproj.west>, "->"),
      edge(<cproj.east>, <cadd1.west>, "->"),
      edge(<cadd1.east>, <clin1.west>, "->"),
      edge(<clin1.east>, <csilu.west>, "->"),
      edge(<csilu.east>, <clin2.west>, "->"),
      edge(<clin2.east>, <cadd2.west>, "->"),
      edge(<cadd2.east>, <cout.west>, "->"),

      edge(<cln.south>, p(2.97, 2.38), p(8.48, 2.38), <cadd1.south>, "->", stroke: res-stroke, mark-scale: 58%, label: [$u$], label-pos: 0.24),
      edge(<cadd1.north>, p(8.48, 0.54), p(13.30, 0.54), <cadd2.north>, "->", stroke: res-stroke, mark-scale: 58%, label: [$u_1$], label-pos: 0.48),
    ))
    align(center, text(size: 5.95pt, fill: muted)[
      $u = "LN"([e_p; z_(<t)]) + P_"pri"$（仅首层前一次）
    ])
  }, caption: [
    `llm_translator` 内部模块
  ], supplement: [图])
]
