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
    align(center, text(size: 6.0pt, fill: muted)[
      形状记号：$(B, N, d_q)$；$B$ 批量，$T$、$L$ 序列长，$N$ 查询长，$M$ 记忆长；$d$、$d_q$、$d_z$ 特征宽，$d_m$ 记忆宽
    ])
    v(0.03cm)
    align(center, text(size: 5.8pt, fill: muted)[
      #box(width: 0.15cm, height: 0.15cm, fill: rgb("#3d5568"), baseline: -0.02cm)#h(0.06cm)可见键 / 软权重
      #h(0.18cm)#box(width: 0.15cm, height: 0.15cm, fill: rgb("#eef1f4"), stroke: 0.28pt + rgb("#c9d1d9"), baseline: -0.02cm)#h(0.06cm)被屏蔽键
    ])
    v(0.08cm)

    // ======================= (a) BidirectionalAttentionBlock =======================
    subfig-head[(a) BidirectionalAttentionBlock]
    align(center, diagram(
      ..flow,
      // 块内子层底框
      frame(<aatt_f>, 4.51, 1.60, 4.14, 1.04, kind: "enc"),
      glabel(<aatt_g>, 4.51, 0.88, [双向自注意力（$4$ 头）], kind: "enc", size: 5.4pt),
      frame(<affn_f>, 9.76, 1.60, 3.72, 1.04, kind: "enc"),
      glabel(<affn_g>, 9.76, 0.88, [FFN], kind: "enc", size: 5.4pt),

      tensor(<ain>, 0.90, 1.60, 1.80, [$x$], shape: [$(B, T, d)$], kind: "data", h: 0.76, size: 6.0pt, shape-size: 3.2pt),
      op(<aqkv>, 3.15, 1.60, 1.10, 0.76, [QKV], sub: [$d -> 3d$], shape: [$(B, T, 3d)$], kind: "enc", title-size: 5.7pt, sub-size: 4.2pt, shape-size: 2.4pt),
      attn-box(<aatt>, 4.53, 1.60, 1.34, 0.76, kind: "enc", mask: "key", label: [Attn], shape: [$(B, T, d)$], mask-c: 0.062, shape-size: 2.2pt),
      op(<aproj>, 5.89, 1.60, 1.06, 0.76, [Proj], sub: [$d -> d$], shape: [$(B, T, d)$], kind: "enc", title-size: 5.7pt, sub-size: 4.2pt, shape-size: 2.4pt),
      plus(<aadd1>, 7.24, 1.60, d: 0.36),
      op(<alin1>, 8.62, 1.60, 1.12, 0.76, [Linear], sub: [$d -> 4d$], shape: [$(B, T, 4d)$], kind: "enc", title-size: 5.6pt, sub-size: 4.2pt, shape-size: 2.4pt),
      op(<asilu>, 9.76, 1.60, 0.84, 0.76, [SiLU], shape: [$(B, T, 4d)$], kind: "enc", title-size: 5.6pt, shape-size: 2.4pt),
      op(<alin2>, 10.90, 1.60, 1.12, 0.76, [Linear], sub: [$4d -> d$], shape: [$(B, T, d)$], kind: "enc", title-size: 5.6pt, sub-size: 4.2pt, shape-size: 2.4pt),
      plus(<aadd2>, 12.28, 1.60, d: 0.36),
      tensor(<aout>, 14.18, 1.60, 1.80, [$x'$], shape: [$(B, T, d)$], kind: "data", h: 0.76, size: 6.0pt, shape-size: 3.2pt),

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
    subfig-head[(b) DecoderBlock]
    align(center, diagram(
      ..flow,
      frame(<bcross_f>, 3.055, 1.60, 3.10, 1.04, kind: "dec"),
      glabel(<bcross_g>, 3.055, 0.88, [交叉注意力（$4$ 头）], kind: "dec", size: 5.4pt),
      frame(<bffnc_f>, 6.685, 1.60, 2.60, 1.04, kind: "dec"),
      glabel(<bffnc_g>, 6.685, 0.88, [前馈网络（交叉注意力）], kind: "dec", size: 5.4pt),
      frame(<bself_f>, 10.315, 1.60, 3.10, 1.04, kind: "dec"),
      glabel(<bself_g>, 10.315, 0.88, [因果自注意力（$4$ 头）], kind: "dec", size: 5.4pt),
      frame(<bffns_f>, 13.945, 1.60, 2.60, 1.04, kind: "dec"),
      glabel(<bffns_g>, 13.945, 0.88, [前馈网络（自注意力）], kind: "dec", size: 5.4pt),

      tensor(<bin>, 0.69, 1.60, 1.15, [$q$], shape: [$(B, N, d_q)$], kind: "data", h: 0.76, size: 5.9pt, shape-size: 2.9pt),
      op(<bqproj>, 2.055, 1.60, 0.82, 0.76, [Q Proj], sub: [$d_q -> d_q$], shape: [$(B, N, d_q)$], kind: "dec", title-size: 5.2pt, sub-size: 3.7pt, shape-size: 2.2pt),
      attn-box(<bcross>, 3.045, 1.60, 0.96, 0.76, kind: "dec", mask: "key", label: [Cross], shape: [$(B, N, d_q)$], mask-c: 0.056, shape-size: 2.1pt),
      op(<boproj>, 4.035, 1.60, 0.82, 0.76, [Proj], sub: [$d_q -> d_q$], shape: [$(B, N, d_q)$], kind: "dec", title-size: 5.4pt, sub-size: 3.7pt, shape-size: 2.2pt),
      plus(<badd1>, 4.995, 1.60, d: 0.30),
      op(<blin1>, 5.925, 1.60, 0.76, 0.76, [Linear], sub: [$d_q -> 4d_q$], shape: [$(B, N, 4d_q)$], kind: "dec", title-size: 5.2pt, sub-size: 3.7pt, shape-size: 2.2pt),
      op(<bsilu>, 6.685, 1.60, 0.56, 0.76, [SiLU], shape: [$(B, N, 4d_q)$], kind: "dec", title-size: 5.2pt, shape-size: 2.15pt),
      op(<blin2>, 7.445, 1.60, 0.76, 0.76, [Linear], sub: [$4d_q -> d_q$], shape: [$(B, N, d_q)$], kind: "dec", title-size: 5.2pt, sub-size: 3.7pt, shape-size: 2.2pt),
      plus(<badd2>, 8.375, 1.60, d: 0.30),
      op(<bqkv1>, 9.315, 1.60, 0.82, 0.76, [QKV], sub: [$d_q -> 3d_q$], shape: [$(B, N, 3d_q)$], kind: "dec", title-size: 5.4pt, sub-size: 3.7pt, shape-size: 2.2pt),
      attn-box(<bself>, 10.305, 1.60, 0.96, 0.76, kind: "dec", mask: "causal", label: [Attn], shape: [$(B, N, d_q)$], mask-c: 0.056, shape-size: 2.1pt),
      op(<bproj1>, 11.295, 1.60, 0.82, 0.76, [Proj], sub: [$d_q -> d_q$], shape: [$(B, N, d_q)$], kind: "dec", title-size: 5.4pt, sub-size: 3.7pt, shape-size: 2.2pt),
      plus(<badd3>, 12.255, 1.60, d: 0.30),
      op(<blin3>, 13.185, 1.60, 0.76, 0.76, [Linear], sub: [$d_q -> 4d_q$], shape: [$(B, N, 4d_q)$], kind: "dec", title-size: 5.2pt, sub-size: 3.7pt, shape-size: 2.2pt),
      op(<bsilu2>, 13.945, 1.60, 0.56, 0.76, [SiLU], shape: [$(B, N, 4d_q)$], kind: "dec", title-size: 5.2pt, shape-size: 2.15pt),
      op(<blin4>, 14.705, 1.60, 0.76, 0.76, [Linear], sub: [$4d_q -> d_q$], shape: [$(B, N, d_q)$], kind: "dec", title-size: 5.2pt, sub-size: 3.7pt, shape-size: 2.2pt),
      plus(<badd4>, 15.635, 1.60, d: 0.30),
      tensor(<bout>, 16.60, 1.60, 1.15, [$q'$], shape: [$(B, N, d_q)$], kind: "data", h: 0.76, size: 5.9pt, shape-size: 2.9pt),

      // memory 支路：以 d_m/M 表示记忆维度与长度
      tensor(<bmem>, 1.105, 2.95, 1.88, [$"memory"$], shape: [$(B, M, d_m)$], kind: "lat", h: 0.70, size: 5.3pt, shape-size: 2.7pt),
      op(<bkv>, 3.045, 2.95, 1.02, 0.76, [KV Proj], sub: [$d_m -> 2d_q$], shape: [$(B, M, 2d_q)$], kind: "dec", title-size: 5.3pt, sub-size: 3.85pt, shape-size: 2.2pt),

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
      edge(<bkv.north>, <bcross.south>, "->", label: tlabel([$K, V$], shape: [$(B, M, d_q)$], name-size: 4.3pt, shape-size: 2.6pt), label-pos: 0.50),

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
      $q_1 = q + "Cross"(q, "memory"), quad q_2 = q_1 + "FFN"_"cross"(q_1), quad q_3 = q_2 + "Self"(q_2), quad q' = q_3 + "FFN"_"self"(q_3)$
    ])
    v(0.22cm)

    // ======================= (c) CausalTransformerBlock =======================
    subfig-head[(c) CausalTransformerBlock]
    align(center, diagram(
      ..flow,
      frame(<catt_f>, 4.51, 1.60, 4.14, 1.04, kind: "pri"),
      glabel(<catt_g>, 4.51, 0.88, [因果自注意力（$4$ 头）], kind: "pri", size: 5.4pt),
      frame(<cffn_f>, 9.76, 1.60, 3.72, 1.04, kind: "pri"),
      glabel(<cffn_g>, 9.76, 0.88, [FFN], kind: "pri", size: 5.4pt),

      tensor(<cin>, 0.90, 1.60, 1.80, [$u$], shape: [$(B, L, d_z)$], kind: "data", h: 0.76, size: 6.0pt, shape-size: 3.2pt),
      op(<cqkv>, 3.15, 1.60, 1.10, 0.76, [QKV], sub: [$d_z -> 3d_z$], shape: [$(B, L, 3d_z)$], kind: "pri", title-size: 5.7pt, sub-size: 4.05pt, shape-size: 2.3pt),
      attn-box(<catt>, 4.53, 1.60, 1.34, 0.76, kind: "pri", mask: "causal-soft-prefix", label: [Attn], shape: [$(B, L, d_z)$], mask-c: 0.062, shape-size: 2.2pt),
      op(<cproj>, 5.89, 1.60, 1.06, 0.76, [Proj], sub: [$d_z -> d_z$], shape: [$(B, L, d_z)$], kind: "pri", title-size: 5.6pt, sub-size: 4.05pt, shape-size: 2.3pt),
      plus(<cadd1>, 7.24, 1.60, d: 0.36),
      op(<clin1>, 8.62, 1.60, 1.12, 0.76, [Linear], sub: [$d_z -> 4d_z$], shape: [$(B, L, 4d_z)$], kind: "pri", title-size: 5.5pt, sub-size: 4.0pt, shape-size: 2.3pt),
      op(<csilu>, 9.76, 1.60, 0.84, 0.76, [SiLU], shape: [$(B, L, 4d_z)$], kind: "pri", title-size: 5.5pt, shape-size: 2.3pt),
      op(<clin2>, 10.90, 1.60, 1.12, 0.76, [Linear], sub: [$4d_z -> d_z$], shape: [$(B, L, d_z)$], kind: "pri", title-size: 5.5pt, sub-size: 4.0pt, shape-size: 2.3pt),
      plus(<cadd2>, 12.28, 1.60, d: 0.36),
      tensor(<cout>, 14.18, 1.60, 1.80, [$u'$], shape: [$(B, L, d_z)$], kind: "data", h: 0.76, size: 6.0pt, shape-size: 3.2pt),

      edge(<cin.east>, <cqkv.west>, "->"),
      edge(<cqkv.east>, <catt.west>, "->"),
      edge(<catt.east>, <cproj.west>, "->"),
      edge(<cproj.east>, <cadd1.west>, "->"),
      edge(<cadd1.east>, <clin1.west>, "->"),
      edge(<clin1.east>, <csilu.west>, "->"),
      edge(<csilu.east>, <clin2.west>, "->"),
      edge(<clin2.east>, <cadd2.west>, "->"),
      edge(<cadd2.east>, <cout.west>, "->"),

      edge(<cin.south>, p(0.90, 2.38), p(7.24, 2.38), <cadd1.south>, "->", stroke: res-stroke, mark-scale: 58%, label: [$u$], label-pos: 0.24),
      edge(<cadd1.north>, p(7.24, 0.54), p(12.28, 0.54), <cadd2.north>, "->", stroke: res-stroke, mark-scale: 58%, label: [$u_1$], label-pos: 0.48),
    ))
    align(center, text(size: 5.95pt, fill: muted)[
      $u_1 = u + "Attn"(u), quad u' = u_1 + "FFN"(u_1)$
    ])
  }, caption: [
    `llm_translator` 内部模块
  ], supplement: [图])
]
