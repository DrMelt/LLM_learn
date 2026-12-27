#import "@preview/fletcher:0.5.8": diagram, edge
#import "style.typ": *

// 图 2：块内结构。形状标记与掩码规则集中到图注，块内只保留算子与关键张量名。
// 可读性：主标签 >= 5.6pt，副标签 >= 5.0pt，图注 9pt；残差线用灰色细实线。

#let flow = (
  edge-corner-radius: 3pt,
  edge-stroke: flow-stroke,
  mark-scale: 66%,
  label-size: 5.2pt,
  label-wrapper: elabel,
)

#let ffn-group(name, cx, cy, kind, proj) = {
  let lw = 1.12
  let sw = 0.60
  let off = 0.95
  let ch = 1.15
  (
    op(name + "-l1", cx - off, cy, lw, ch, [Linear], sub: proj, kind: kind, title-size: 5.7pt, sub-size: 5.0pt),
    op(name + "-silu", cx, cy, sw, ch, [SiLU], kind: kind, title-size: 5.5pt),
    op(name + "-l2", cx + off, cy, lw, ch, [Linear], kind: kind, title-size: 5.7pt),
  )
}

#figure-page(width: 18cm, margin: (x: 0.3cm, y: 0.25cm))[
  #figure({
    legend[
      #box(width: 0.21cm, height: 0.21cm, fill: rgb("#3d5568"), baseline: -0.02cm)#h(0.05cm)#box(width: 0.21cm, height: 0.21cm, fill: rgb("#eef1f4"), stroke: 0.28pt + rgb("#c3ccd6"), baseline: -0.02cm)#h(0.06cm)可见 / 屏蔽键
      #h(0.14cm)#box(maskgrid(kind: "causal", n: 4, c: 0.050, gap: 0.009))#h(0.05cm)因果掩码
      #h(0.06cm)$+$#h(0.06cm)#box(maskgrid(kind: "soft-prefix", n: 4, c: 0.050, gap: 0.009))#h(0.05cm)soft_prefix 衰减权重
      #h(0.10cm)$=>$#h(0.10cm)组合键掩码（(c) 的 `Attn`）
    ]
    v(0.04cm)
    legend[
      #line-sample(res-stroke, len: 0.46cm)#h(0.06cm)残差连接
      #h(0.16cm)#line-sample(flow-stroke, len: 0.46cm)#h(0.06cm)主数据流
      #h(0.16cm)形状 $(B, T, d)$：$B$ 批量，$T$、$L$、$N$、$M$ 序列/查询/记忆长，$d$、$d_q$、$d_z$ 特征宽
    ]
    v(0.10cm)

    // ======================= (a) BidirectionalAttentionBlock =======================
    subfig-head[(a) BidirectionalAttentionBlock]
    align(center, diagram(
      ..flow,
      frame(<af>, 8.75, 2.50, 12.55, 1.62, kind: "enc"),
      glabel(<ag1>, 5.90, 1.30, [双向自注意力（$4$ 头）], kind: "enc", size: 6.2pt),
      glabel(<ag2>, 12.20, 1.30, [前馈网络 FFN（$d -> 4d -> d$）], kind: "enc", size: 6.2pt),

      tensor(<ain>, 1.55, 2.50, 1.60, [$x$], shape: [$(B, T, d)$], kind: "data", size: 6.2pt, shape-size: 5.0pt, h: 1.15),
      op(<aqkv>, 3.738, 2.50, 1.15, 1.15, [QKV], sub: [$d -> 3d$], kind: "enc", title-size: 5.7pt, sub-size: 5.0pt),
      attn-box(<aatt>, 5.901, 2.50, 1.55, 1.15, kind: "enc", mask: "key", label: [Attn], mask-c: 0.062, label-size: 6.1pt),
      op(<aproj>, 8.064, 2.50, 1.15, 1.15, [Proj], sub: [$d -> d$], kind: "enc", title-size: 5.7pt, sub-size: 5.0pt),
      plus(<aadd1>, 9.691, 2.50, d: 0.48),
      ..ffn-group("affn", 11.894, 2.50, "enc", [$d -> 4d$]),
      plus(<aadd2>, 14.097, 2.50, d: 0.48),
      tensor(<aout>, 15.95, 2.50, 1.60, [$x'$], shape: [$(B, T, d)$], kind: "data", size: 6.2pt, shape-size: 5.0pt, h: 1.15),

      edge(<ain.east>, <aqkv.west>, "->"),
      edge(<aqkv.east>, <aatt.west>, "->"),
      edge(<aatt.east>, <aproj.west>, "->"),
      edge(<aproj.east>, <aadd1.west>, "->"),
      edge(<aadd1.east>, <affn-l1.west>, "->"),
      edge(<affn-l1.east>, <affn-silu.west>, "->"),
      edge(<affn-silu.east>, <affn-l2.west>, "->"),
      edge(<affn-l2.east>, <aadd2.west>, "->"),
      edge(<aadd2.east>, <aout.west>, "->"),

      // 残差 1：x 绕过注意力
      edge(<ain.south>, p(1.55, 3.62), p(9.691, 3.62), <aadd1.south>, "->", stroke: res-stroke, mark-scale: 58%),
      // 残差 2：FFN 残差基线为原 x（绕过注意力与 FFN）
      edge(<ain.north>, p(1.55, 0.95), p(14.097, 0.95), <aadd2.north>, "->", stroke: res-stroke, mark-scale: 58%),
      tag(<atag1>, 5.70, 3.62, [$x$], size: 5.0pt),
      tag(<atag2>, 7.90, 0.95, [$x$], size: 5.0pt),
    ))
    align(center, text(size: 6.8pt, fill: ink)[
      $x' = x + "FFN"(x + "Attn"(x))$　（FFN 的残差基线为原 $x$：$x$ 与注意力输出相加后再进入 FFN）
    ])
    v(0.30cm)

    // ======================= (b) DecoderBlock =======================
    subfig-head[(b) DecoderBlock]
    align(center, diagram(
      ..flow,
      // 分组底框：覆盖 Q Proj/Cross/Proj、两段 FFN 与 QKV/Attn/Proj
      frame(<bcross_f>, 3.109, 2.50, 3.33, 1.62, kind: "dec"),
      glabel(<bcross_g>, 3.109, 1.30, [交叉注意力（$4$ 头）], kind: "dec", size: 6.0pt),
      frame(<bffnc_f>, 6.813, 2.50, 3.04, 1.62, kind: "dec"),
      glabel(<bffnc_g>, 6.813, 1.30, [前馈网络（交叉注意力后）], kind: "dec", size: 6.0pt),
      frame(<bself_f>, 10.537, 2.50, 3.33, 1.62, kind: "dec"),
      glabel(<bself_g>, 10.537, 1.30, [因果自注意力（$4$ 头）], kind: "dec", size: 6.0pt),
      frame(<bffns_f>, 14.241, 2.50, 3.04, 1.62, kind: "dec"),
      glabel(<bffns_g>, 14.241, 1.30, [前馈网络（自注意力后）], kind: "dec", size: 6.0pt),

      tensor(<bin>, 0.850, 2.50, 1.00, [$q$], shape: [$(B, N, d_q)$], kind: "data", size: 6.0pt, shape-size: 5.0pt, h: 1.15),
      op(<bqproj>, 1.985, 2.50, 0.90, 1.15, [Q Proj], sub: [$d_q -> d_q$], kind: "dec", title-size: 5.2pt, sub-size: 5.0pt),
      attn-box(<bcross>, 3.109, 2.50, 0.98, 1.15, kind: "dec", mask: "key", label: [Cross], mask-c: 0.048, label-size: 5.2pt),
      op(<boproj>, 4.234, 2.50, 0.90, 1.15, [Proj], sub: [$d_q -> d_q$], kind: "dec", title-size: 5.7pt, sub-size: 5.0pt),
      plus(<badd1>, 5.038, 2.50, d: 0.34),
      op(<bffnc-l1>, 5.943, 2.50, 1.07, 1.15, [Linear], sub: [$d_q -> 4d_q$], kind: "dec", title-size: 5.2pt, sub-size: 5.0pt),
      op(<bffnc-silu>, 6.813, 2.50, 0.60, 1.15, [SiLU], kind: "dec", title-size: 5.5pt),
      op(<bffnc-l2>, 7.683, 2.50, 1.07, 1.15, [Linear], sub: [$4d_q -> d_q$], kind: "dec", title-size: 5.2pt, sub-size: 5.0pt),
      plus(<badd2>, 8.588, 2.50, d: 0.34),
      op(<bqkv1>, 9.402, 2.50, 0.92, 1.15, [QKV], sub: [$d_q -> 3d_q$], kind: "dec", title-size: 5.5pt, sub-size: 5.0pt),
      attn-box(<bself>, 10.537, 2.50, 0.98, 1.15, kind: "dec", mask: "causal", label: [Attn], mask-c: 0.048, label-size: 5.5pt),
      op(<bproj1>, 11.662, 2.50, 0.90, 1.15, [Proj], sub: [$d_q -> d_q$], kind: "dec", title-size: 5.7pt, sub-size: 5.0pt),
      plus(<badd3>, 12.466, 2.50, d: 0.34),
      op(<bffns-l1>, 13.371, 2.50, 1.07, 1.15, [Linear], sub: [$d_q -> 4d_q$], kind: "dec", title-size: 5.2pt, sub-size: 5.0pt),
      op(<bffns-silu>, 14.241, 2.50, 0.60, 1.15, [SiLU], kind: "dec", title-size: 5.5pt),
      op(<bffns-l2>, 15.111, 2.50, 1.07, 1.15, [Linear], sub: [$4d_q -> d_q$], kind: "dec", title-size: 5.2pt, sub-size: 5.0pt),
      plus(<badd4>, 16.015, 2.50, d: 0.34),
      tensor(<bout>, 16.870, 2.50, 1.00, [$q'$], shape: [$(B, N, d_q)$], kind: "data", size: 6.0pt, shape-size: 5.0pt, h: 1.15),

      // memory 支路
      tensor(<bmem>, 1.12, 4.55, 1.46, [memory], shape: [$(B, M, d_m)$], kind: "lat", size: 5.7pt, shape-size: 5.0pt, h: 1.10),
      op(<bkv>, 3.109, 4.55, 0.96, 1.10, [KV Proj], sub: [$d_m -> 2d_q$], kind: "dec", title-size: 5.6pt, sub-size: 5.0pt),

      edge(<bin.east>, <bqproj.west>, "->"),
      edge(<bqproj.east>, <bcross.west>, "->"),
      edge(<bcross.east>, <boproj.west>, "->"),
      edge(<boproj.east>, <badd1.west>, "->"),
      edge(<badd1.east>, <bffnc-l1.west>, "->"),
      edge(<bffnc-l1.east>, <bffnc-silu.west>, "->"),
      edge(<bffnc-silu.east>, <bffnc-l2.west>, "->"),
      edge(<bffnc-l2.east>, <badd2.west>, "->"),
      edge(<badd2.east>, <bqkv1.west>, "->"),
      edge(<bqkv1.east>, <bself.west>, "->"),
      edge(<bself.east>, <bproj1.west>, "->"),
      edge(<bproj1.east>, <badd3.west>, "->"),
      edge(<badd3.east>, <bffns-l1.west>, "->"),
      edge(<bffns-l1.east>, <bffns-silu.west>, "->"),
      edge(<bffns-silu.east>, <bffns-l2.west>, "->"),
      edge(<bffns-l2.east>, <badd4.west>, "->"),
      edge(<badd4.east>, <bout.west>, "->"),
      edge(<bmem.east>, <bkv.west>, "->"),
      edge(<bkv.north>, <bcross.south>, "->", label: tlabel([$K, V$], shape: [$(B, M, d_q)$], name-size: 5.2pt, shape-size: 5.0pt), label-pos: 0.40),

      // 残差线：交叉注意力（上 1）、交叉后 FFN（下 1）、自注意力（上 2）、自注意力后 FFN（下 2）
      edge(<bin.north>, p(0.850, 0.98), p(5.038, 0.98), <badd1.north>, "->", stroke: res-stroke, mark-scale: 58%),
      edge(<badd1.south>, p(5.038, 3.66), p(8.588, 3.66), <badd2.south>, "->", stroke: res-stroke, mark-scale: 58%),
      edge(<badd2.north>, p(8.588, 0.98), p(12.466, 0.98), <badd3.north>, "->", stroke: res-stroke, mark-scale: 58%),
      edge(<badd3.south>, p(12.466, 3.66), p(16.015, 3.66), <badd4.south>, "->", stroke: res-stroke, mark-scale: 58%),
    ))
    align(center, text(size: 6.8pt, fill: ink)[
      $q_1 = q + "Cross"(q, "memory"), ~ q_2 = q_1 + "FFN"_"cross"(q_1), ~ q_3 = q_2 + "Self"(q_2), ~ q' = q_3 + "FFN"_"self"(q_3)$
    ])
    v(0.30cm)

    // ======================= (c) CausalTransformerBlock =======================
    subfig-head[(c) CausalTransformerBlock]
    align(center, diagram(
      ..flow,
      frame(<cf>, 8.75, 2.50, 12.55, 1.62, kind: "pri"),
      glabel(<cg1>, 5.90, 1.30, [因果自注意力（$4$ 头）], kind: "pri", size: 6.2pt),
      glabel(<cg2>, 12.20, 1.30, [前馈网络 FFN（$d_z -> 4d_z -> d_z$）], kind: "pri", size: 6.2pt),

      tensor(<cin>, 1.55, 2.50, 1.60, [$u$], shape: [$(B, L, d_z)$], kind: "data", size: 6.2pt, shape-size: 5.0pt, h: 1.15),
      op(<cqkv>, 3.738, 2.50, 1.15, 1.15, [QKV], sub: [$d_z -> 3d_z$], kind: "pri", title-size: 5.7pt, sub-size: 5.0pt),
      attn-box(<catt>, 5.901, 2.50, 1.55, 1.15, kind: "pri", mask: "causal", cross-mask: "soft-prefix", label: [Attn], mask-c: 0.050, label-size: 6.1pt),
      op(<cproj>, 8.064, 2.50, 1.15, 1.15, [Proj], sub: [$d_z -> d_z$], kind: "pri", title-size: 5.7pt, sub-size: 5.0pt),
      plus(<cadd1>, 9.691, 2.50, d: 0.48),
      ..ffn-group("cffn", 11.894, 2.50, "pri", [$d_z -> 4d_z$]),
      plus(<cadd2>, 14.097, 2.50, d: 0.48),
      tensor(<cout>, 15.95, 2.50, 1.60, [$u'$], shape: [$(B, L, d_z)$], kind: "data", size: 6.2pt, shape-size: 5.0pt, h: 1.15),

      edge(<cin.east>, <cqkv.west>, "->"),
      edge(<cqkv.east>, <catt.west>, "->"),
      edge(<catt.east>, <cproj.west>, "->"),
      edge(<cproj.east>, <cadd1.west>, "->"),
      edge(<cadd1.east>, <cffn-l1.west>, "->"),
      edge(<cffn-l1.east>, <cffn-silu.west>, "->"),
      edge(<cffn-silu.east>, <cffn-l2.west>, "->"),
      edge(<cffn-l2.east>, <cadd2.west>, "->"),
      edge(<cadd2.east>, <cout.west>, "->"),

      // 残差 1：u 绕过注意力；残差 2：u1 绕过 FFN
      edge(<cin.south>, p(1.55, 3.62), p(9.691, 3.62), <cadd1.south>, "->", stroke: res-stroke, mark-scale: 58%),
      edge(<cadd1.north>, p(9.691, 0.95), p(14.097, 0.95), <cadd2.north>, "->", stroke: res-stroke, mark-scale: 58%),
      tag(<ctag1>, 5.70, 3.62, [$u$], size: 5.0pt),
      tag(<ctag2>, 11.89, 0.95, [$u_1$], size: 5.0pt),
    ))
    align(center, text(size: 6.8pt, fill: ink)[
      $u_1 = u + "Attn"(u), ~ u' = u_1 + "FFN"(u_1)$　（`Attn` 键掩码为因果 + 衰减 `soft_prefix`）
    ])
  }, caption: [
    结构总览图中三类重复模块的内部结构。(a) `BidirectionalAttentionBlock`；(b) `DecoderBlock`（交叉注意力→FFN→因果自注意力→FFN）；(c) `CausalTransformerBlock`。箭头为前向数据流，灰色细线为残差连接；模块内标注算子与维度映射。
  ], supplement: [图])
]
