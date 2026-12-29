#import "style.typ": *

// 图 2：块内结构。形状标记与掩码规则集中到图注，块内只保留算子与关键张量名。
// 排版：所有节点通过“右邻/下方”及锚点轨道定位，宽度由标签内容自动测量；
// 残差走线使用 lane-above/lane-below 锚点轨道与 via-lane 直角折线，避免手写坐标。
// 可读性：主标签 >= 5.6pt，副标签 >= 5.0pt，图注 9pt；残差线用灰色细实线。

// 前馈网络三件套：Linear → SiLU → Linear，整体从左邻接入。
#let ffn-group(prefix, from, kind, sub1, sub2: none) = {
  if sub2 == none { sub2 = sub1 }
  (
    op(prefix + "-l1", right-of(from, gap: 0.26cm), [Linear], sub: sub1, kind: kind, min-h: 0.74cm),
    op(prefix + "-silu", right-of(prefix + "-l1", gap: 0.22cm), [SiLU], kind: kind, min-h: 0.74cm),
    op(prefix + "-l2", right-of(prefix + "-silu", gap: 0.22cm), [Linear], sub: sub2, kind: kind, min-h: 0.74cm),
  )
}

#figure-page(width: 18cm, margin: (x: 0.3cm, y: 0.25cm))[
  #figure({
    legend[
      #box(width: 0.21cm, height: 0.21cm, fill: rgb("#3d5568"), baseline: -0.02cm)#h(0.05cm)#box(width: 0.21cm, height: 0.21cm, fill: rgb("#eef1f4"), stroke: 0.28pt + rgb("#c3ccd6"), baseline: -0.02cm)#h(0.06cm)可见 / 屏蔽键
      #h(0.14cm)#box(maskgrid(kind: "causal", n: 4, c: 0.050, gap: 0.009))#h(0.05cm)因果掩码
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
    align(center, flow-diagram(() => {
      let nodes = (
        tensor(<ain>, (0cm, 0cm), [$x$], shape: [$(B, T, d)$], size: 6.1pt, min-h: 0.78cm),
        op(<aqkv>, right-of(<ain>, gap: 0.36cm), [QKV], sub: [$d -> 3d$], kind: "enc", min-h: 0.74cm),
        attn-box(<aatt>, right-of(<aqkv>, gap: 0.34cm), kind: "enc", mask: "key", label: [Attn], mask-c: 0.062, label-size: 6.0pt, min-h: 0.74cm),
        op(<aproj>, right-of(<aatt>, gap: 0.34cm), [Proj], sub: [$d -> d$], kind: "enc", min-h: 0.74cm),
        plus(<aadd1>, right-of(<aproj>, gap: 0.34cm), d: 0.42cm),
        ..ffn-group("affn", <aadd1>, "enc", [$d -> 4d$]),
        plus(<aadd2>, right-of(<affn-l2>, gap: 0.30cm), d: 0.42cm),
        tensor(<aout>, right-of(<aadd2>, gap: 0.36cm), [$x'$], shape: [$(B, T, d)$], size: 6.1pt, min-h: 0.78cm),
      )
      let frames = (
        ..group-frame("agrp", (<aqkv>, <aatt>, <aproj>), title: [双向自注意力（$4$ 头）], title-ref: <aatt>, title-align: "center", kind: "enc"),
        ..group-frame("affnf", (<affn-l1>, <affn-silu>, <affn-l2>), title: [前馈网络 FFN（$d -> 4d -> d$）], title-ref: <affn-silu>, title-align: "center", kind: "enc"),
      )
      let edges = (
        edge(<ain.east>, <aqkv.west>, "->"),
        edge(<aqkv.east>, <aatt.west>, "->"),
        edge(<aatt.east>, <aproj.west>, "->"),
        edge(<aproj.east>, <aadd1.west>, "->"),
        edge(<aadd1.east>, <affn-l1.west>, "->"),
        edge(<affn-l1.east>, <affn-silu.west>, "->"),
        edge(<affn-silu.east>, <affn-l2.west>, "->"),
        edge(<affn-l2.east>, <aadd2.west>, "->"),
        edge(<aadd2.east>, <aout.west>, "->"),
      )
      // 残差 1：x 绕过注意力，走下方轨道
      let lane1 = lane-below(<ain>, offset: 0.34cm)
      let res1 = via-lane(anchor-of(<ain>, "south"), anchor-of(<aadd1>, "south"), lane1, stroke: res-stroke, mark-scale: 54%, label: [$x$], label-pos: (1, 48%), label-side: center)
      // 残差 2：FFN 的残差基线为原 x（绕过注意力与 FFN），走上方轨道
      let lane2 = lane-above("agrp", offset: 0.22cm)
      let res2 = via-lane(anchor-of(<ain>, "north"), anchor-of(<aadd2>, "north"), lane2, stroke: res-stroke, mark-scale: 54%, label: [$x$], label-pos: (1, 48%), label-side: center)
      nodes + frames + edges + (res1, res2)
    }))
    align(center, text(size: 6.6pt, fill: ink)[
      $x' = x + "FFN"(x + "Attn"(x))$　（FFN 的残差基线为原 $x$：$x$ 与注意力输出相加后再进入 FFN）
    ])
    v(0.26cm)

    // ======================= (b) DecoderBlock =======================
    subfig-head[(b) DecoderBlock]
    align(center, flow-diagram(() => {
      let nodes = (
        tensor(<bin>, (0cm, 0cm), [$q$], shape: [$(B, N, d_q)$], size: 6.0pt, min-h: 0.72cm),
        op(<bqproj>, right-of(<bin>, gap: 0.22cm), [Q Proj], sub: [$d_q -> d_q$], kind: "dec", title-size: 5.2pt, sub-size: 4.9pt, min-h: 0.66cm, min-w: 0.80cm),
        attn-box(<bcross>, right-of(<bqproj>, gap: 0.20cm), kind: "dec", mask: "key", label: [Cross], mask-c: 0.050, label-size: 5.2pt, min-h: 0.66cm, min-w: 0.78cm),
        op(<boproj>, right-of(<bcross>, gap: 0.20cm), [Proj], sub: [$d_q -> d_q$], kind: "dec", title-size: 5.2pt, sub-size: 4.9pt, min-h: 0.66cm, min-w: 0.78cm),
        plus(<badd1>, right-of(<boproj>, gap: 0.30cm), d: 0.34cm),
        op(<bffnc-l1>, right-of(<badd1>, gap: 0.28cm), [Linear], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.62cm),
        op(<bffnc-silu>, right-of(<bffnc-l1>, gap: 0.16cm), [SiLU], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.44cm),
        op(<bffnc-l2>, right-of(<bffnc-silu>, gap: 0.16cm), [Linear], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.62cm),
        plus(<badd2>, right-of(<bffnc-l2>, gap: 0.30cm), d: 0.34cm),
        op(<bqkv1>, right-of(<badd2>, gap: 0.28cm), [QKV], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.62cm),
        attn-box(<bself>, right-of(<bqkv1>, gap: 0.20cm), kind: "dec", mask: "causal", label: [Attn], mask-c: 0.050, label-size: 5.2pt, min-h: 0.66cm, min-w: 0.78cm),
        op(<bproj1>, right-of(<bself>, gap: 0.20cm), [Proj], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.62cm),
        plus(<badd3>, right-of(<bproj1>, gap: 0.30cm), d: 0.34cm),
        op(<bffns-l1>, right-of(<badd3>, gap: 0.28cm), [Linear], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.62cm),
        op(<bffns-silu>, right-of(<bffns-l1>, gap: 0.16cm), [SiLU], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.44cm),
        op(<bffns-l2>, right-of(<bffns-silu>, gap: 0.16cm), [Linear], kind: "dec", title-size: 5.2pt, min-h: 0.66cm, min-w: 0.62cm),
        plus(<badd4>, right-of(<bffns-l2>, gap: 0.30cm), d: 0.34cm),
        tensor(<bout>, right-of(<badd4>, gap: 0.26cm), [$q'$], shape: [$(B, N, d_q)$], size: 6.0pt, min-h: 0.72cm),
        // memory 支路：位于输入与交叉注意力下方
        tensor(<bmem>, below(<bin>, gap: 0.62cm, align: "west"), [memory], shape: [$(B, M, d_m)$], kind: "lat", size: 5.7pt, shape-size: 4.9pt, min-h: 0.68cm),
        op(<bkv>, below(<bcross>, gap: 0.56cm), [KV Proj], sub: [$d_m -> 2d_q$], kind: "dec", title-size: 5.4pt, sub-size: 4.9pt, min-h: 0.64cm),
      )
      let frames = (
        ..group-frame("bcross-f", (<bqproj>, <bcross>, <boproj>), title: [交叉注意力（$4$ 头）], title-ref: <bcross>, kind: "dec", title-size: 5.8pt),
        ..group-frame("bffnc-f", (<bffnc-l1>, <bffnc-silu>, <bffnc-l2>), title: [前馈网络（交叉注意力后）], title-ref: <bffnc-silu>, kind: "dec", title-size: 5.8pt),
        ..group-frame("bself-f", (<bqkv1>, <bself>, <bproj1>), title: [因果自注意力（$4$ 头）], title-ref: <bself>, kind: "dec", title-size: 5.8pt),
        ..group-frame("bffns-f", (<bffns-l1>, <bffns-silu>, <bffns-l2>), title: [前馈网络（自注意力后）], title-ref: <bffns-silu>, kind: "dec", title-size: 5.8pt),
      )
      let edges = (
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
        edge(<bkv.north>, <bcross.south>, "->", label: tlabel([$K, V$], shape: [$(B, M, d_q)$], name-size: 5.0pt, shape-size: 4.8pt), label-pos: 0.42),
      )
      // 残差线：上下交替，避免与支路交叉
      let res = (
        via-lane(anchor-of(<bin>, "north"), anchor-of(<badd1>, "north"), lane-above("bcross-f", offset: 0.20cm), stroke: res-stroke, mark-scale: 54%),
        via-lane(anchor-of(<badd1>, "south"), anchor-of(<badd2>, "south"), lane-below(<badd1>, offset: 0.26cm), stroke: res-stroke, mark-scale: 54%),
        via-lane(anchor-of(<badd2>, "north"), anchor-of(<badd3>, "north"), lane-above("bself-f", offset: 0.20cm), stroke: res-stroke, mark-scale: 54%),
        via-lane(anchor-of(<badd3>, "south"), anchor-of(<badd4>, "south"), lane-below(<badd3>, offset: 0.26cm), stroke: res-stroke, mark-scale: 54%),
      )
      nodes + frames + edges + res
    }))
    align(center, text(size: 6.6pt, fill: ink)[
      $q_1 = q + "Cross"(q, "memory"), ~ q_2 = q_1 + "FFN"_"cross"(q_1), ~ q_3 = q_2 + "Self"(q_2), ~ q' = q_3 + "FFN"_"self"(q_3)$
    ])
    v(0.26cm)

    // ======================= (c) CausalTransformerBlock =======================
    subfig-head[(c) CausalTransformerBlock]
    align(center, flow-diagram(() => {
      let nodes = (
        tensor(<cin>, (0cm, 0cm), [$u$], shape: [$(B, L, d_z)$], size: 6.1pt, min-h: 0.78cm),
        op(<cqkv>, right-of(<cin>, gap: 0.36cm), [QKV], sub: [$d_z -> 3d_z$], kind: "pri", min-h: 0.74cm),
        attn-box(<catt>, right-of(<cqkv>, gap: 0.34cm), kind: "pri", mask: "causal", label: [Attn], mask-c: 0.050, label-size: 6.0pt, min-h: 0.74cm),
        op(<cproj>, right-of(<catt>, gap: 0.34cm), [Proj], sub: [$d_z -> d_z$], kind: "pri", min-h: 0.74cm),
        plus(<cadd1>, right-of(<cproj>, gap: 0.34cm), d: 0.42cm),
        ..ffn-group("cffn", <cadd1>, "pri", [$d_z -> 4d_z$]),
        plus(<cadd2>, right-of(<cffn-l2>, gap: 0.30cm), d: 0.42cm),
        tensor(<cout>, right-of(<cadd2>, gap: 0.36cm), [$u'$], shape: [$(B, L, d_z)$], size: 6.1pt, min-h: 0.78cm),
      )
      let frames = (
        ..group-frame("cgrp", (<cqkv>, <catt>, <cproj>), title: [因果自注意力（$4$ 头）], title-ref: <catt>, kind: "pri"),
        ..group-frame("cffnf", (<cffn-l1>, <cffn-silu>, <cffn-l2>), title: [前馈网络 FFN（$d_z -> 4d_z -> d_z$）], title-ref: <cffn-silu>, kind: "pri"),
      )
      let edges = (
        edge(<cin.east>, <cqkv.west>, "->"),
        edge(<cqkv.east>, <catt.west>, "->"),
        edge(<catt.east>, <cproj.west>, "->"),
        edge(<cproj.east>, <cadd1.west>, "->"),
        edge(<cadd1.east>, <cffn-l1.west>, "->"),
        edge(<cffn-l1.east>, <cffn-silu.west>, "->"),
        edge(<cffn-silu.east>, <cffn-l2.west>, "->"),
        edge(<cffn-l2.east>, <cadd2.west>, "->"),
        edge(<cadd2.east>, <cout.west>, "->"),
      )
      // 残差 1：u 绕过注意力；残差 2：u1 绕过 FFN
      let res = (
        via-lane(anchor-of(<cin>, "south"), anchor-of(<cadd1>, "south"), lane-below(<cin>, offset: 0.34cm), stroke: res-stroke, mark-scale: 54%, label: [$u$], label-pos: (1, 48%), label-side: center),
        via-lane(anchor-of(<cadd1>, "north"), anchor-of(<cadd2>, "north"), lane-above("cffnf", offset: 0.22cm), stroke: res-stroke, mark-scale: 54%, label: [$u_1$], label-pos: (1, 48%), label-side: center),
      )
      nodes + frames + edges + res
    }))
    align(center, text(size: 6.6pt, fill: ink)[
      $u_1 = u + "Attn"(u), ~ u' = u_1 + "FFN"(u_1)$　（`Attn` 使用因果掩码）
    ])
  }, caption: [
    结构总览图中三类重复模块的内部结构。(a) `BidirectionalAttentionBlock`；(b) `DecoderBlock`（交叉注意力→FFN→因果自注意力→FFN）；(c) `CausalTransformerBlock`。箭头为前向数据流，灰色细线为残差连接；模块内标注算子与维度映射。
  ], supplement: [图])
]
