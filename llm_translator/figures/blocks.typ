#import "style.typ": *

// 图 2：块内结构。信息职责划分：
// - 图内承载拓扑与模块粒度：注意力模块（QKV/Attn/Proj 或 Q Proj/Cross/Proj）与 FFN 单节点，
//   残差基线、memory 支路；维度映射只保留在有信息量的投影上（QKV、KV Proj、FFN）。
// - FFN 内部（Linear → SiLU → Linear）为标准件，图内单节点 + 图例说明；残差公式以行下公式给出，
//   与 shared/module/transformer_blocks.py 的实现一致；图注只做标识。
// 排版：三个子图纵向排列、各自居中；(b) 残差线上下交替，避免与 memory 支路交叉。
// 图例中 Cross 采用“硬前缀前向 + 软 log 反向”混合掩码图标。

#figure-page(width: 18cm, margin: (x: 0.3cm, y: 0.25cm))[
  #figure({
    legend[
      #chip-swatch("enc")#h(0.05cm)编码器块 #h(0.20cm)
      #chip-swatch("dec")#h(0.05cm)解码器块 #h(0.20cm)
      #chip-swatch("pri")#h(0.05cm)先验块 #h(0.20cm)
      #chip-swatch("lat")#h(0.05cm)记忆 / 潜变量 #h(0.20cm)
      #box(maskgrid(kind: "key", n: 4, c: 0.052, gap: 0.009))#h(0.05cm)键屏蔽掩码
      #h(0.14cm)#box(maskgrid(kind: "causal", n: 4, c: 0.052, gap: 0.009))#h(0.05cm)因果掩码
      #h(0.14cm)#box(maskgrid(kind: "dual-prefix", n: 4, c: 0.052, gap: 0.009))#h(0.05cm)前缀硬掩码 $+$ 软反向
    ]
    v(0.05cm)
    legend[
      #line-sample(res-stroke, len: 0.46cm)#h(0.06cm)残差连接
      #h(0.16cm)#line-sample(flow-stroke, len: 0.46cm)#h(0.06cm)主数据流
      #h(0.18cm)形状 $(B, T, d)$：$T$、$N$、$M$、$L$ 为序列 / 查询 / 记忆 / 潜长，$d$、$d_q$、$d_z$ 为特征宽
    ]
    v(0.05cm)
    legend[
      FFN 均为 Linear → SiLU → Linear 标准前馈；注意力均为 $4$ 头；Cross 训练时硬前缀前向、软 log 反向（推理仅硬前缀）
    ]
    v(0.12cm)

    // ======================= (a) BidirectionalAttentionBlock =======================
    subfig-head[(a) BidirectionalAttentionBlock]
    align(center, flow-diagram(() => {
      let nodes = (
        tensor(<ain>, (0cm, 0cm), [$x$], shape: [$(B, T, d)$], size: 6.4pt, shape-size: 5.2pt, min-h: 0.78cm),
        op(<aqkv>, right-of(<ain>, gap: 0.34cm), [QKV], sub: [$d -> 3d$], kind: "enc", title-size: 6.0pt, sub-size: 5.2pt, min-h: 0.74cm),
        attn-box(<aatt>, right-of(<aqkv>, gap: 0.30cm), kind: "enc", mask: "key", label: [Attn], mask-c: 0.062, label-size: 6.2pt, min-h: 0.74cm),
        op(<aproj>, right-of(<aatt>, gap: 0.30cm), [Proj], sub: [$d -> d$], kind: "enc", title-size: 6.0pt, sub-size: 5.2pt, min-h: 0.74cm),
        plus(<aadd1>, right-of(<aproj>, gap: 0.32cm), d: 0.40cm),
        ffn-node(<affn>, right-of(<aadd1>, gap: 0.30cm), "enc", [$d -> 4d -> d$], title-size: 6.2pt, sub-size: 5.2pt, min-h: 0.74cm),
        plus(<aadd2>, right-of(<affn>, gap: 0.32cm), d: 0.40cm),
        tensor(<aout>, right-of(<aadd2>, gap: 0.34cm), [$x'$], shape: [$(B, T, d)$], size: 6.4pt, shape-size: 5.2pt, min-h: 0.78cm),
      )
      let frames = (
        ..group-frame("agrp", (<aqkv>, <aatt>, <aproj>), title: [双向自注意力（$4$ 头）], title-ref: <aatt>, title-align: "center", kind: "enc", title-size: 6.0pt),
      )
      let edges = (
        edge(<ain.east>, <aqkv.west>, "->"),
        edge(<aqkv.east>, <aatt.west>, "->"),
        edge(<aatt.east>, <aproj.west>, "->"),
        edge(<aproj.east>, <aadd1.west>, "->"),
        edge(<aadd1.east>, <affn.west>, "->"),
        edge(<affn.east>, <aadd2.west>, "->"),
        edge(<aadd2.east>, <aout.west>, "->"),
      )
      // 残差 1：x 绕过注意力；残差 2：FFN 的残差基线仍为原 x（本块特性）
      let lane1 = lane-below(<ain>, offset: 0.34cm)
      let res1 = via-lane(anchor-of(<ain>, "south"), anchor-of(<aadd1>, "south"), lane1, stroke: res-stroke, mark-scale: 54%, label: [$x$], label-pos: (1, 48%), label-side: center)
      let lane2 = lane-above("agrp", offset: 0.24cm)
      let res2 = via-lane(anchor-of(<ain>, "north"), anchor-of(<aadd2>, "north"), lane2, stroke: res-stroke, mark-scale: 54%, label: [$x$], label-pos: (1, 48%), label-side: center)
      nodes + frames + edges + (res1, res2)
    }))
    align(center, text(size: 7.4pt, fill: ink)[
      $x' = x + "FFN"(x + "Attn"(x))$　（FFN 的残差基线为原 $x$，而非注意力输出）
    ])
    v(0.30cm)

    // ======================= (b) DecoderBlock =======================
    subfig-head[(b) DecoderBlock]
    align(center, flow-diagram(() => {
      let nodes = (
        tensor(<bin>, (0cm, 0cm), [$q$], shape: [$(B, N, d_q)$], size: 6.2pt, shape-size: 5.2pt, min-h: 0.76cm),
        op(<bqproj>, right-of(<bin>, gap: 0.24cm), [Q Proj], kind: "dec", title-size: 5.8pt, min-h: 0.68cm),
        attn-box(<bcross>, right-of(<bqproj>, gap: 0.20cm), kind: "dec", mask: "dual-prefix", label: [Cross], mask-c: 0.052, label-size: 5.8pt, min-h: 0.68cm),
        op(<boproj>, right-of(<bcross>, gap: 0.20cm), [Proj], kind: "dec", title-size: 5.8pt, min-h: 0.68cm),
        plus(<badd1>, right-of(<boproj>, gap: 0.28cm), d: 0.36cm),
        ffn-node(<bffnc>, right-of(<badd1>, gap: 0.28cm), "dec", [$d_q -> 4d_q -> d_q$], title-size: 6.0pt, sub-size: 5.0pt, min-h: 0.68cm),
        plus(<badd2>, right-of(<bffnc>, gap: 0.28cm), d: 0.36cm),
        op(<bqkv1>, right-of(<badd2>, gap: 0.28cm), [QKV], kind: "dec", title-size: 5.8pt, min-h: 0.68cm),
        attn-box(<bself>, right-of(<bqkv1>, gap: 0.20cm), kind: "dec", mask: "causal", label: [Attn], mask-c: 0.052, label-size: 5.8pt, min-h: 0.68cm),
        op(<bproj1>, right-of(<bself>, gap: 0.20cm), [Proj], kind: "dec", title-size: 5.8pt, min-h: 0.68cm),
        plus(<badd3>, right-of(<bproj1>, gap: 0.28cm), d: 0.36cm),
        ffn-node(<bffns>, right-of(<badd3>, gap: 0.28cm), "dec", [$d_q -> 4d_q -> d_q$], title-size: 6.0pt, sub-size: 5.0pt, min-h: 0.68cm),
        plus(<badd4>, right-of(<bffns>, gap: 0.28cm), d: 0.36cm),
        tensor(<bout>, right-of(<badd4>, gap: 0.26cm), [$q'$], shape: [$(B, N, d_q)$], size: 6.2pt, shape-size: 5.2pt, min-h: 0.76cm),
        // memory 支路：交叉注意力的键值来源
        tensor(<bmem>, below(<bin>, gap: 0.60cm, align: "west"), [memory], shape: [$(B, M, d_m)$], kind: "lat", size: 6.0pt, shape-size: 5.0pt, min-h: 0.70cm),
        op(<bkv>, below(<bcross>, gap: 0.54cm), [KV Proj], sub: [$d_m -> 2d_q$], kind: "dec", title-size: 5.8pt, sub-size: 5.0pt, min-h: 0.66cm),
      )
      let frames = (
        ..group-frame("bcross-f", (<bqproj>, <bcross>, <boproj>), title: [交叉注意力（$4$ 头）], title-ref: <bcross>, kind: "dec", title-size: 6.0pt),
        ..group-frame("bself-f", (<bqkv1>, <bself>, <bproj1>), title: [因果自注意力（$4$ 头）], title-ref: <bself>, kind: "dec", title-size: 6.0pt),
      )
      let edges = (
        edge(<bin.east>, <bqproj.west>, "->"),
        edge(<bqproj.east>, <bcross.west>, "->"),
        edge(<bcross.east>, <boproj.west>, "->"),
        edge(<boproj.east>, <badd1.west>, "->"),
        edge(<badd1.east>, <bffnc.west>, "->"),
        edge(<bffnc.east>, <badd2.west>, "->"),
        edge(<badd2.east>, <bqkv1.west>, "->"),
        edge(<bqkv1.east>, <bself.west>, "->"),
        edge(<bself.east>, <bproj1.west>, "->"),
        edge(<bproj1.east>, <badd3.west>, "->"),
        edge(<badd3.east>, <bffns.west>, "->"),
        edge(<bffns.east>, <badd4.west>, "->"),
        edge(<badd4.east>, <bout.west>, "->"),
        edge(<bmem.east>, <bkv.west>, "->"),
        edge(<bkv.north>, <bcross.south>, "->", label: tlabel([$K, V$], name-size: 5.2pt), label-pos: 0.42),
      )
      // 残差线：上下交替，避免与 memory 支路交叉
      let res = (
        via-lane(anchor-of(<bin>, "north"), anchor-of(<badd1>, "north"), lane-above("bcross-f", offset: 0.22cm), stroke: res-stroke, mark-scale: 54%),
        via-lane(anchor-of(<badd1>, "south"), anchor-of(<badd2>, "south"), lane-below(<badd1>, offset: 0.26cm), stroke: res-stroke, mark-scale: 54%),
        via-lane(anchor-of(<badd2>, "north"), anchor-of(<badd3>, "north"), lane-above("bself-f", offset: 0.22cm), stroke: res-stroke, mark-scale: 54%),
        via-lane(anchor-of(<badd3>, "south"), anchor-of(<badd4>, "south"), lane-below(<badd3>, offset: 0.26cm), stroke: res-stroke, mark-scale: 54%),
      )
      nodes + frames + edges + res
    }))
    align(center, text(size: 7.4pt, fill: ink)[
      $q_1 = q + "Cross"(q, "memory")$，$q_2 = q_1 + "FFN"_"cross"(q_1)$，$q_3 = q_2 + "Self"(q_2)$，$q' = q_3 + "FFN"_"self"(q_3)$
    ])
    v(0.30cm)

    // ======================= (c) CausalTransformerBlock =======================
    subfig-head[(c) CausalTransformerBlock]
    align(center, flow-diagram(() => {
      let nodes = (
        tensor(<cin>, (0cm, 0cm), [$u$], shape: [$(B, L, d_z)$], size: 6.4pt, shape-size: 5.2pt, min-h: 0.78cm),
        op(<cqkv>, right-of(<cin>, gap: 0.34cm), [QKV], sub: [$d_z -> 3d_z$], kind: "pri", title-size: 6.0pt, sub-size: 5.2pt, min-h: 0.74cm),
        attn-box(<catt>, right-of(<cqkv>, gap: 0.30cm), kind: "pri", mask: "causal", label: [Attn], mask-c: 0.052, label-size: 6.2pt, min-h: 0.74cm),
        op(<cproj>, right-of(<catt>, gap: 0.30cm), [Proj], sub: [$d_z -> d_z$], kind: "pri", title-size: 6.0pt, sub-size: 5.2pt, min-h: 0.74cm),
        plus(<cadd1>, right-of(<cproj>, gap: 0.32cm), d: 0.40cm),
        ffn-node(<cffn>, right-of(<cadd1>, gap: 0.30cm), "pri", [$d_z -> 4d_z -> d_z$], title-size: 6.2pt, sub-size: 5.2pt, min-h: 0.74cm),
        plus(<cadd2>, right-of(<cffn>, gap: 0.32cm), d: 0.40cm),
        tensor(<cout>, right-of(<cadd2>, gap: 0.34cm), [$u'$], shape: [$(B, L, d_z)$], size: 6.4pt, shape-size: 5.2pt, min-h: 0.78cm),
      )
      let frames = (
        ..group-frame("cgrp", (<cqkv>, <catt>, <cproj>), title: [因果自注意力（$4$ 头）], title-ref: <catt>, kind: "pri", title-size: 6.0pt),
      )
      let edges = (
        edge(<cin.east>, <cqkv.west>, "->"),
        edge(<cqkv.east>, <catt.west>, "->"),
        edge(<catt.east>, <cproj.west>, "->"),
        edge(<cproj.east>, <cadd1.west>, "->"),
        edge(<cadd1.east>, <cffn.west>, "->"),
        edge(<cffn.east>, <cadd2.west>, "->"),
        edge(<cadd2.east>, <cout.west>, "->"),
      )
      let res = (
        via-lane(anchor-of(<cin>, "south"), anchor-of(<cadd1>, "south"), lane-below(<cin>, offset: 0.34cm), stroke: res-stroke, mark-scale: 54%, label: [$u$], label-pos: (1, 48%), label-side: center),
        via-lane(anchor-of(<cadd1>, "north"), anchor-of(<cadd2>, "north"), lane-above("cgrp", offset: 0.24cm), stroke: res-stroke, mark-scale: 54%, label: [$u_1$], label-pos: (1, 48%), label-side: center),
      )
      nodes + frames + edges + res
    }))
    align(center, text(size: 7.4pt, fill: ink)[
      $u_1 = u + "Attn"(u)$，$u' = u_1 + "FFN"(u_1)$　（`Attn` 使用因果掩码）
    ])
  }, caption: [
    图 1 中三类重复模块的内部结构：(a) `BidirectionalAttentionBlock`；(b) `DecoderBlock`；(c) `CausalTransformerBlock`。行下公式与各块实现一致。
  ], supplement: [图])
]
