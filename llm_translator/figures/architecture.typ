#import "style.typ": *

#let sub-band-gap = 2.45cm

#figure-page(width: 18cm, margin: (x: 0.3cm, y: 0.25cm))[
  #figure({
    legend[
      #chip("enc", [BidirectionalAttentionBlock]) #h(0.12cm)
      #chip("dec", [DecoderBlock]) #h(0.12cm)
      #chip("tok", [human_embedding / human_unembed]) #h(0.12cm)
      #chip("lat", [z / soft_prefix]) #h(0.12cm)
      #chip("pri", [EfficientPrior]) #h(0.12cm)
      #chip("loss", [损失])
    ]
    v(0.03cm)
    legend[
      #box(width: 0.21cm, height: 0.21cm, fill: rgb("#3d5568"), baseline: -0.02cm)#h(0.05cm)#box(width: 0.21cm, height: 0.21cm, fill: rgb("#eef1f4"), stroke: 0.28pt + rgb("#c3ccd6"), baseline: -0.02cm)#h(0.06cm)可见 / 屏蔽键
      #h(0.12cm)#box(maskgrid(kind: "causal", n: 4, c: 0.050, gap: 0.009))#h(0.05cm)因果掩码
      #h(0.10cm)#box(maskgrid(kind: "soft-prefix", n: 4, c: 0.050, gap: 0.009))#h(0.05cm)soft_prefix 概率权重
      #h(0.12cm)#text(fill: muted)[$dagger$] 权重绑定
    ]
    v(0.03cm)
    legend[
      #line-sample(flow-stroke, len: 0.44cm)#h(0.06cm)主数据流
      #h(0.10cm)#line-sample(aux-stroke, len: 0.44cm)#h(0.06cm)detach 权重
      #h(0.10cm)#tensor-chip#h(0.04cm)张量
      #h(0.05cm)#op-chip#h(0.04cm)算子
      #h(0.10cm)形状 $(B, T, d)$：$B$ 批量，$T$ 源长，$L$ 潜长，$d$ 嵌入宽，$d_z$ 潜宽
    ]
    v(0.10cm)

    align(center, flow-diagram(() => {
      // ============ 顶层：源编码 + 潜后验 q(z|x) ============
      let top = (
        tensor(<x>, (0.35cm, 0cm), [$x$], shape: [$(B, T)$], kind: "data", size: 6.2pt, shape-size: 4.9pt, min-h: 0.70cm),
        op(<embed>, right-of(<x>, gap: 0.26cm), [human\_embedding †], sub: [$V -> d$], kind: "tok", title-size: 5.4pt, sub-size: 4.9pt, min-h: 0.70cm),
        plus(<add>, right-of(<embed>, gap: 0.24cm), d: 0.42cm),
        ..stack-block(<enc>, right-of(<add>, gap: 0.28cm), [Bidirectional #linebreak() AttentionBlock], kind: "enc", count: 4, mask: "key", badge: [encoder $times 4$], title-size: 5.5pt, badge-size: 4.8pt, min-h: 0.98cm),
        ..stack-block(<ext>, right-of(<enc>, gap: 1.10cm), [DecoderBlock], kind: "dec", count: 2, mask: "causal", cross-mask: "key", badge: [latent decoder $times 2$], title-size: 5.5pt, badge-size: 4.8pt, min-h: 0.98cm),
        op(<lout>, right-of(<ext>, gap: 0.36cm), [latent\_output\_ #linebreak() projection], sub: [$d_z -> d_z$], kind: "lat", title-size: 5.1pt, sub-size: 4.9pt, min-h: 0.74cm),
        op(<lnorm>, right-of(<lout>, gap: 0.22cm), [latent\_norm], sub: [LayerNorm], kind: "lat", title-size: 5.2pt, sub-size: 4.9pt, min-h: 0.74cm),
        tensor(<mu>, right-of(<lnorm>, gap: 0.22cm), [$mu$], shape: [$(B, L, d_z)$], kind: "lat", size: 6.3pt, shape-size: 4.9pt, min-h: 0.66cm),
        tensor(<z>, right-of(<mu>, gap: 0.26cm), [$z$], shape: [$(B, L, d_z)$], note: [训练采样 / 评估 $mu$], kind: "lat", size: 6.3pt, shape-size: 5.0pt, note-size: 4.5pt, min-h: 0.86cm),
        op(<hspos>, above(<embed>, gap: 0.26cm), [human\_source\_position], sub: [Embedding $T -> d$], kind: "tok", title-size: 5.1pt, sub-size: 4.8pt, min-h: 0.62cm),
        op(<effpos>, above(<ext>, gap: 0.36cm), [efficient\_position], sub: [Embedding $L -> d_z$], kind: "lat", title-size: 5.2pt, sub-size: 4.8pt, min-h: 0.62cm),
        op(<lvar>, below(<lout>, gap: 0.52cm, align: "west"), [latent\_logvar\_ #linebreak() projection], sub: [$d_z -> d_z$], kind: "lat", title-size: 4.8pt, sub-size: 4.9pt, min-h: 0.62cm),
        bounds("top-band", (<x>, <embed>, <add>, <enc>, <ext>, <lout>, <lnorm>, <mu>, <z>, <hspos>, <effpos>, <lvar>)),
      )
      let top-edges = (
        edge(<hspos.south>, <embed.north>, "->"),
        edge(<x.east>, <embed.west>, "->"),
        edge(<embed.east>, <add.west>, "->"),
        edge(<add.east>, <enc.west>, "->"),
        edge(<enc.east>, <ext.west>, "->", label: tlabel([memory\_x], shape: [$(B, T, d)$], name-size: 4.4pt, shape-size: 4.3pt), label-pos: 0.5, label-side: left),
        edge(<effpos.south>, <ext.north>, "->", label: [latent\_queries], label-pos: 0.45, label-side: right),
        edge(<ext.east>, <lout.west>, "->"),
        edge(<lout.east>, <lnorm.west>, "->"),
        edge(<lnorm.east>, <mu.west>, "->"),
        edge(<mu.east>, <z.west>, "->"),
        edge(
          <ext.south>,
          (anchor-of(<ext>, "south"), "|-", anchor-of(<lvar>, "center")),
          <lvar.west>,
          "->",
          label: [latent\_hidden],
          label-pos: (1, 50%),
          label-side: right,
        ),
        edge(
          <lvar.east>,
          (anchor-of(<z>, "center"), "|-", anchor-of(<lvar>, "east")),
          <z.south>,
          "->",
        ),
      )

      // ============ 第二层：停止头与 hazard_prefix ============
      let hazard-nodes = (
        op(<shead>, below-clearing(<lvar>, <mu>, side: "center", gap: 1.35cm), [stop\_head], sub: [$(d_z -> 1)$], kind: "lat", title-size: 5.6pt, sub-size: 4.9pt, min-h: 0.62cm),
        op(<haz>, right-of(<shead>, gap: 0.46cm), [hazard\_prefix], sub: [$"soft_prefix" = exp("cumsum"(log sigma(-x)))$ #linebreak() $"stop_prob" = "shift"(sigma(x))$], shape: [$(B, L)$], kind: "lat", title-size: 5.5pt, sub-size: 4.8pt, shape-size: 4.8pt, min-h: 0.86cm),
        tensor(<sp>, below(<shead>, gap: 0.64cm, align: "center"), [soft\_prefix], shape: [$(B, L)$], kind: "lat", size: 5.6pt, shape-size: 4.8pt, min-h: 0.62cm),
        tensor(<sprob>, below(<haz>, gap: 0.64cm, align: "center"), [stop\_prob], shape: [$(B, L)$], kind: "lat", size: 5.6pt, shape-size: 4.8pt, min-h: 0.62cm),
        ..group-frame("hazard-panel", (<shead>, <haz>, <sp>, <sprob>), title: [停止头与 hazard\_prefix（log 空间）], title-ref: <haz>, kind: "lat", title-align: "west", title-size: 5.2pt, inset: 0.085cm),
      )
      let fork-y = lane-below(<haz>, offset: 0.22cm)
      let fork = (anchor-of(<haz>, "center"), "|-", fork-y)
      let sp-on-fork = (anchor-of(<sp>, "center"), "|-", fork-y)
      let sprob-on-fork = (anchor-of(<sprob>, "center"), "|-", fork-y)
      let hazard-edges = (
        edge(<mu.south>, <shead.north>, "->", label: [$mu$], label-pos: 0.5, label-side: right),
        edge(<shead.east>, <haz.west>, "->"),
        dot("jhaz", fork, d: 0.07cm),
        edge(<haz.south>, fork),
        edge(fork, sp-on-fork),
        edge(sp-on-fork, <sp.north>, "->"),
        edge(fork, sprob-on-fork),
        edge(sprob-on-fork, <sprob.north>, "->"),
      )

      // ============ 第三层左：人类解码器 ============
      let dec-row = (
        op(<queries>, below-clearing(<sp>, <x>, side: "west", gap: sub-band-gap), [queries], sub: [start\_embedding #linebreak() $+ P_0$ #linebreak() embed(prefix) #linebreak() $+ P_(1..T)$], shape: [$(B, T+1, d)$], kind: "tok", title-size: 5.6pt, sub-size: 4.6pt, shape-size: 4.6pt, min-h: 1.16cm),
        ..stack-block(<dec>, right-of(<queries>, gap: 0.34cm), [DecoderBlock], kind: "dec", count: 2, mask: "causal-key", cross-mask: "soft-prefix", badge: [decoder $times 2$], title-size: 5.4pt, badge-size: 4.7pt, min-h: 1.0cm),
        op(<kvproj>, above(<dec>, gap: 0.62cm, align: "west"), [KV Proj（每块）], sub: [$d_z -> 2d times 2$], kind: "dec", title-size: 4.9pt, sub-size: 4.8pt, min-h: 0.56cm),
        op(<hout>, right-of(<dec>, gap: 0.56cm), [human\_output\_ #linebreak() projection], sub: [$d -> d$], kind: "tok", title-size: 5.0pt, sub-size: 4.9pt, min-h: 0.74cm),
        op(<hnorm>, right-of(<hout>, gap: 0.22cm), [human\_norm], sub: [LayerNorm], kind: "tok", title-size: 5.0pt, sub-size: 4.8pt, min-h: 0.74cm),
        op(<unembed>, right-of(<hnorm>, gap: 0.22cm), [human\_unembed †], sub: [$d -> V$], kind: "tok", title-size: 5.0pt, sub-size: 4.9pt, min-h: 0.74cm),
        tensor(<logits>, right-of(<unembed>, gap: 0.24cm), [logits], shape: [$(B, T+1, V)$], kind: "data", size: 5.8pt, shape-size: 4.7pt, min-h: 0.72cm),
        bounds("human-band", (<queries>, <kvproj>, <dec>, <hout>, <hnorm>, <unembed>, <logits>)),
      )
      let human-edges = (
        edge(<kvproj.south>, <dec.north>, "->", label: tlabel([$K, V$], shape: [$(B, M, d_q)$], name-size: 4.5pt, shape-size: 4.4pt), label-pos: 0.5, label-side: right),
        edge(<queries.east>, <dec.west>, "->"),
        edge(<dec.east>, <hout.west>, "->"),
        edge(<hout.east>, <hnorm.west>, "->"),
        edge(<hnorm.east>, <unembed.west>, "->"),
        edge(<unembed.east>, <logits.west>, "->"),
      )

      // ============ 第三层右：EfficientPrior（辅助分支） ============
      let prior-nodes = (
        tensor(<pinputs>, right-of(<logits>, gap: 1.05cm), [inputs], shape: [$(B, L, d_z)$], note: [$["start"; z_(<t)]$], kind: "pri", size: 5.3pt, shape-size: 4.9pt, note-size: 4.8pt, min-h: 0.86cm),
        op(<pinorm>, right-of(<pinputs>, gap: 0.24cm), [input\_norm], sub: [$+ P_"pri"$], kind: "pri", title-size: 5.2pt, sub-size: 4.9pt, min-h: 0.70cm),
        ..stack-block(<pblk>, right-of(<pinorm>, gap: 0.26cm), [Causal #linebreak() TransformerBlock], kind: "pri", count: 4, mask: "causal", badge: [blocks $times 4$], title-size: 5.5pt, badge-size: 4.8pt, min-h: 0.98cm),
        op(<pout>, below(<pblk>, gap: 0.44cm, align: "west"), [output / #text(size: 5.3pt)[logvar]], sub: [$-> mu_phi, "logvar"_phi$], kind: "pri", title-size: 5.3pt, sub-size: 4.9pt, min-h: 0.68cm),
        ..group-frame("prior-panel", (<pinputs>, <pinorm>, <pblk>, <pout>), title: [EfficientPrior（辅助分支）], kind: "pri", dashed: true, title-align: "west", title-ref: <pblk>, title-size: 5.2pt, title-gap: 0.24cm, inset: 0.085cm),
      )
      let pblk-lane = lane-below(<pblk>, offset: 0.18cm)
      let prior-edges = (
        edge(<pinputs.east>, <pinorm.west>, "->"),
        edge(<pinorm.east>, <pblk.west>, "->"),
        edge(
          <pblk.south>,
          (anchor-of(<pblk>, "south"), "|-", pblk-lane),
          (anchor-of(<pout>, "center"), "|-", pblk-lane),
          <pout.north>,
          "->",
        ),
      )


      // ============ 第四层：损失项（四列按页宽均分，整体居中） ============
      // 先以一个居中的占位节点作为 band 中心，再由其向左右展开四个损失项
      let loss-nodes = (
        lossrow(<l1>, below-clearing(<pout>, <logits>, side: "center", gap: 1.10cm), 1, [token\_loss], [masked CE (+EOS)], title-size: 5.3pt, desc-size: 4.8pt, min-h: 0.72cm),
        lossrow(<l4>, right-of(<l1>, gap: 0.60cm), 4, [prior\_loss], [加权 KL$(q || p)$], title-size: 5.3pt, desc-size: 4.8pt, min-h: 0.72cm),
        lossrow(<l3>, left-of(<l1>, gap: 0.60cm), 3, [reg\_loss], [z 的方差 / 协方差 / 均值], title-size: 5.3pt, desc-size: 4.8pt, min-h: 0.72cm),
        lossrow(<l2>, left-of(<l3>, gap: 0.60cm), 2, [length\_loss], [$lambda dot "soft_len" \/ L_"max"$], title-size: 5.3pt, desc-size: 4.8pt, min-h: 0.72cm),
      )
      let loss-bounds = bounds("loss-row", (<l2>, <l3>, <l1>, <l4>))
      let total-node = lossbox(<ltot>, below-point(point-between(<l2>, <l4>), gap: 0.86cm), [total\_loss], sub: [① $+$ ② $+$ ③ $+$ ④], title-size: 5.6pt, sub-size: 4.9pt, min-w: 3.2cm, min-h: 0.68cm)
      let losses = loss-nodes + (loss-bounds, total-node)

      // ============ 总线：z 总线（顶部走廊 → 人/先验间走廊 → z-lane） ============
      let rail-z = at-anchor(<z>, side: "east", dx: 0.30cm)
      let upper-lane = lane-below(<lvar>, offset: 0.30cm)
      let corridor-x = at-anchor(<logits>, side: "east", dx: 0.30cm)
      let z-lane = lane-above(<kvproj>, offset: 0.26cm)
      let jz1 = (rail-z, "|-", anchor-of(<z>, "east"))
      let jz2 = (rail-z, "|-", upper-lane)
      let jz3 = (corridor-x, "|-", upper-lane)
      let jz4 = (corridor-x, "|-", z-lane)
      let jkv = (anchor-of(<kvproj>, "center"), "|-", z-lane)
      let feed-turn = (corridor-x, "|-", anchor-of(<pinputs>, "center"))
      let z-edges = (
        dot("jz1", jz1, d: 0.075cm),
        dot("jz2", jz2, d: 0.075cm),
        dot("jz3", jz3, d: 0.075cm),
        dot("jz4", jz4, d: 0.075cm),
        edge(<z.east>, jz1),
        edge(jz1, jz2),
        edge(jz2, jz3, label: [$z$], label-pos: 0.5, label-side: right),
        edge(jz3, jz4),
        edge(jz4, jkv),
        edge(jkv, <kvproj.north>, "->"),
        edge(jz4, feed-turn),
        edge(feed-turn, <pinputs.west>, "->"),
      )

      // ============ 总线：soft_prefix 三条去向 ============
      let sp-out = anchor-of(<sp>, "south")
      let fan-lane = lane-below(<sprob>, offset: 0.42cm)
      let sp-drop = (sp-out, "|-", fan-lane)

      // (1) cross_key_mask → 人类解码器东北角（在 fan-lane 上向西，经 mask-lane 折入）
      let mask-drop-x = at-anchor(<dec>, side: "east", dx: 0.21cm)
      let mask-target = at-anchor(<dec>, side: "east", dy: 0.30cm)
      let mask-x = (mask-drop-x, "|-", fan-lane)
      let mask-low = (mask-drop-x, "|-", mask-target)
      // (2) 左外侧走廊 → 损失 ② ③
      let left-rail = at-anchor(<queries>, side: "west", dx: -0.22cm)
      let loss-lane = lane-above(<l2>, offset: 0.30cm)
      let left-fan = (left-rail, "|-", fan-lane)
      let left-down = (left-rail, "|-", loss-lane)
      let l2-x = (anchor-of(<l2>, "center"), "|-", loss-lane)
      let l3-x = (anchor-of(<l3>, "center"), "|-", loss-lane)
      // (3) detach 权重 → 右外侧走廊 → prior_loss ④
      let right-rail = at-anchor(<pblk>, side: "east", dx: 0.62cm)
      let right-fan = (right-rail, "|-", fan-lane)
      let det-down = (right-rail, "|-", anchor-of(<l4>, "east"))
      let soft-edges = (
        dot("jsp", sp-drop, d: 0.07cm),
        edge(<sp.south>, sp-drop),
        // cross_key_mask（fan-lane 西行到 dec 东侧上方，再下行折入）
        edge(sp-drop, mask-x, label: [cross\_key\_mask $=$ soft\_prefix], label-pos: 0.42, label-side: right),
        edge(mask-x, mask-low),
        edge(mask-low, mask-target, "->"),
        // soft_len → ②③（左外走廊，标注放在竖直段）
        edge(sp-drop, left-fan, label: [$"soft_len" = sum_t "soft_prefix"_t$], label-pos: 0.90, label-side: right),
        edge(left-fan, left-down),
        edge(left-down, l3-x, label: [soft\_prefix #linebreak() 逐位置权重], label-pos: 0.16, label-side: right),
        edge(l3-x, l2-x),
        edge(l3-x, <l3.north>, "->"),
        edge(l2-x, <l2.north>, "->"),
        // detach → ④（右侧虚线辅助流）
        edge(sp-drop, right-fan, stroke: aux-stroke, label: [soft\_prefix.detach() $=$ weights], label-pos: 0.50, label-side: right),
        edge(right-fan, det-down, stroke: aux-stroke),
        edge(det-down, anchor-of(<l4>, "east"), "->", stroke: aux-stroke),
      )

      // logits → token_loss；pout → prior_loss ④（经 loss 上方通道绕到 ④ 顶部）
      let pout-lane = lane-below(<pout>, offset: 0.46cm)
      let l4-on-lane = (anchor-of(<l4>, "center"), "|-", pout-lane)
      let loss-edges = (
        edge(<logits.south>, <l1.north>, "->"),
        edge(<pout.south>, pout-lane),
        edge(pout-lane, l4-on-lane, label: [$mu_phi, "logvar"_phi$], label-pos: 0.5, label-side: right),
        edge(l4-on-lane, <l4.north>, "->"),
      )

      // 四项损失 → total_loss
      let sum-lane = lane-below(<l2>, offset: 0.28cm)
      let s2 = (anchor-of(<l2>, "center"), "|-", sum-lane)
      let s3 = (anchor-of(<l3>, "center"), "|-", sum-lane)
      let s1 = (anchor-of(<l1>, "center"), "|-", sum-lane)
      let s4 = (anchor-of(<l4>, "center"), "|-", sum-lane)
      let st = (anchor-of(<ltot>, "center"), "|-", sum-lane)
      let sum-edges = (
        edge(<l2.south>, s2),
        edge(<l3.south>, s3),
        edge(<l1.south>, s1),
        edge(<l4.south>, s4),
        edge(s2, s4),
        edge(st, <ltot.north>, "->"),
      )

      top + top-edges + hazard-nodes + hazard-edges + dec-row + human-edges + prior-nodes + prior-edges + losses + z-edges + soft-edges + loss-edges + sum-edges
    }))
  }, caption: [
    `llm_translator` 训练前向结构。源序列经 $4$ 层双向块编码后，由 $2$ 层潜解码块得到 `latent_hidden`，分别经 `latent_output_projection` 与 `latent_norm` 得后验均值 $mu$、经 `latent_logvar_projection` 得对数方差；$z$ 训练时由后验重参数化采样、评估时取 $mu$。`stop_head` 读取 $mu$ 并由 `hazard_prefix` 给出 `soft_prefix` 与 `stop_prob`。`EfficientPrior` 以 $z$ 前缀预测下一位置高斯分布，`prior_loss` 为以 `soft_prefix.detach()` 加权的 KL；人类解码器（$2$ 层）交叉注意力使用 `soft_prefix` 作为概率键掩码。† 表示共享权重，紫色虚线为 detach 权重路径。$d = 64$，$d_z = 128$，$4$ 头。
  ], supplement: [图])
]
