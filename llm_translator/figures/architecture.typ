#import "style.typ": *

// 图 1：训练前向结构（主体竖向三列排版）。信息职责划分：
// - 必要信息一律图内表达：拓扑、掩码与权重语义（图标/线型）、hazard 公式（定义面板）、
//   投影维度（节点副标签）、超参（图例行）、损失定义（损失行描述）、训练/评估差异（z 注记）。
// - 图注只做标识与交叉引用。
// 三列竖向主脊：左列=源编码→潜后验→停止面板（stop_norm→stop_head→hazard_prefix 纵向链）；
// 中列=人类解码；右列=EfficientPrior（input_norm⊕position→因果块）。
// 定义面板置于顶部空带；损失垂挂底部（②③ 左下纵列、① 中下、④ 右下），total 居左下汇总。
// 走线全正交且互不交叉：latent_hidden 分叉（lvar 北口、stop_norm 左缘竖轨、z 西侧）；
// z 扇出横轨（pri 竖轨 6.2 经顶部横轨入右列北口、mem 竖轨 7.0 折入 dec 西下口）；
// valid_hard 自面板底经 8.6 竖轨折入 dec 西下口（硬前缀前向）；
// soft_prefix 自面板底扇出横轨（② 直挂、③ 左缘竖轨 0.9、detach 竖轨 0.2 经 total 下方横轨绕右缘入 ④ 东侧）；
// 汇总流形走损失行下方横轨。

#figure-page(width: 18cm, margin: (x: 0.3cm, y: 0.25cm))[
  #figure({
    legend[
      #chip-swatch("enc")#h(0.05cm)编码器 #h(0.22cm)
      #chip-swatch("dec")#h(0.05cm)解码器 #h(0.22cm)
      #chip-swatch("tok")#h(0.05cm)词表嵌入 / 反嵌入 #h(0.22cm)
      #chip-swatch("lat")#h(0.05cm)潜变量 #h(0.22cm)
      #chip-swatch("pri")#h(0.05cm)EfficientPrior #h(0.22cm)
      #chip-swatch("loss")#h(0.05cm)损失
    ]
    v(0.06cm)
    legend[
      #box(maskgrid(kind: "causal", n: 4, c: 0.052, gap: 0.009))#h(0.05cm)因果掩码
      #h(0.18cm)#box(maskgrid(kind: "dual-prefix", n: 4, c: 0.052, gap: 0.009))#h(0.05cm)硬前缀前向 $+$ 软 log 掩码反向（$log(p)^s$）
      #h(0.20cm)#line-sample(flow-stroke, len: 0.44cm)#h(0.06cm)主数据流
      #h(0.16cm)#line-sample(aux-stroke, len: 0.44cm)#h(0.06cm)detach 权重（梯度截断）
      #h(0.18cm)#text(fill: muted)[$dagger$] 权重绑定
    ]
    v(0.05cm)
    legend[
      $d = 64$，$d_z = 128$，注意力 $4$ 头
    ]
    v(0.14cm)

    align(center, flow-diagram(() => {
      // ============ 左列：源编码 → 潜后验（竖向主脊） ============
      let col1 = (
        tensor(<x>, (3.6cm, 0cm), [$x$], shape: [$(B, T)$], kind: "data", size: 6.6pt, shape-size: 5.2pt, min-h: 0.72cm),
        op(<embed>, below(<x>, gap: 0.30cm, align: "center"), [human\_embedding †], kind: "tok", title-size: 5.9pt, min-h: 0.66cm),
        op(<hspos>, left-of(<embed>, gap: 0.40cm), [human\_source\_ #linebreak() position], kind: "tok", title-size: 5.5pt, min-h: 0.66cm),
        plus(<add>, below(<embed>, gap: 0.26cm, align: "center"), d: 0.40cm),
        ..stack-block(<enc>, below(<add>, gap: 0.26cm, align: "center"), [Bidirectional #linebreak() AttentionBlock], kind: "enc", count: 4, mask: "key", badge: [$times 4$], title-size: 5.9pt, badge-size: 5.2pt, min-h: 1.0cm),
        ..stack-block(<ext>, below(<enc>, gap: 0.30cm, align: "center"), [DecoderBlock], kind: "dec", count: 2, mask: "causal", cross-mask: "key", badge: [$times 2$], title-size: 5.9pt, badge-size: 5.2pt, min-h: 1.0cm),
        op(<effpos>, left-of(<ext>, gap: 0.40cm), [efficient\_ #linebreak() position], kind: "lat", title-size: 5.5pt, min-h: 0.66cm),
        op(<lout>, below(<ext>, gap: 0.30cm, align: "center"), [latent\_output\_ #linebreak() projection], sub: [$d_z -> d_z$], kind: "lat", title-size: 5.6pt, sub-size: 5.0pt, min-h: 0.72cm),
        op(<lvar>, left-of(<lout>, gap: 0.40cm), [latent\_logvar\_ #linebreak() projection], sub: [$d_z -> d_z$], kind: "lat", title-size: 5.5pt, sub-size: 5.0pt, min-h: 0.72cm),
        op(<lnorm>, below(<lout>, gap: 0.26cm, align: "center"), [latent\_norm], kind: "lat", title-size: 5.7pt, min-h: 0.66cm),
        tensor(<mu>, below(<lnorm>, gap: 0.26cm, align: "center"), [$mu$], kind: "lat", size: 6.6pt, min-h: 0.66cm),
        tensor(<z>, below(<mu>, gap: 0.26cm, align: "center"), [$z$], shape: [$(B, L, d_z)$], note: [训练采样 / 评估 $mu$], kind: "lat", size: 6.6pt, shape-size: 5.2pt, note-size: 5.0pt, min-h: 0.86cm),
      )
      let col1-edges = (
        edge(<x.south>, <embed.north>, "->"),
        edge(<hspos.east>, <embed.west>, "->"),
        edge(<embed.south>, <add.north>, "->"),
        edge(<add.south>, <enc.north>, "->"),
        edge(<enc.south>, <ext.north>, "->"),
        edge(<effpos.east>, <ext.west>, "->"),
        edge(<ext.south>, <lout.north>, "->"),
        dot("jext", anchor-of(<ext>, "south"), d: 0.07cm),
        edge(<ext.south>, lane-below(<ext>, offset: 0.15cm), (anchor-of(<lvar>, "center"), "|-", lane-below(<ext>, offset: 0.15cm)), <lvar.north>, "->", label: tlabel([latent\_hidden], name-size: 5.0pt), label-pos: 0.5, label-side: center),
        edge(<lvar.south>, (anchor-of(<lvar>, "south"), "|-", anchor-of(<z>, "west")), <z.west>, "->"),
        edge(<lout.south>, <lnorm.north>, "->"),
        edge(<lnorm.south>, <mu.north>, "->"),
        edge(<mu.south>, <z.north>, "->"),
      )

      // ============ 定义面板（顶部空带：左列与中列顶端之间） ============
      let def-nodes = (
        note(<haznote>, (10.5cm, -0.25cm), [
          #set par(leading: 0.50em)
          $"soft_prefix" = exp("cumsum"(log sigma(-x)))$ #linebreak()
          $"stop_prob" = "shift"(sigma(x))$ #linebreak()
          $"soft_len" = sum_t "soft_prefix"_t$ #linebreak()
          $"valid_hard" = 1 ["log_prefix" > log tau]$
        ], size: 5.2pt),
        ..group-frame("haznote-f", (<haznote>), title: [定义（log 空间）], title-ref: <haznote>, kind: "lat", title-align: "west", title-size: 5.4pt, inset: 0.10cm),
      )

      // ============ 停止头面板（左列底部纵向链）+ hazard 分叉 ============
      let hazard-nodes = (
        op(<shead>, below(<z>, gap: 0.36cm, align: "center"), [stop\_head], kind: "lat", title-size: 5.9pt, min-h: 0.66cm),
        op(<snorm>, left-of(<shead>, gap: 0.55cm), [stop\_norm], kind: "lat", title-size: 5.9pt, min-h: 0.66cm),
        op(<haz>, below(<shead>, gap: 0.32cm, align: "center"), [hazard\_prefix], kind: "lat", title-size: 5.9pt, min-h: 0.66cm),
        tensor(<sp>, (2.6cm, -11.28cm), [soft\_prefix], shape: [$(B, L)$], kind: "lat", size: 5.9pt, shape-size: 5.0pt, min-h: 0.66cm),
        tensor(<sprob>, (4.6cm, -11.28cm), [stop\_prob], shape: [$(B, L)$], kind: "lat", size: 5.9pt, shape-size: 5.0pt, min-h: 0.66cm),
        tensor(<vhard>, (6.9cm, -11.28cm), [valid\_hard], shape: [$(B, L)$], note: [$log p > log tau$], kind: "lat", size: 5.9pt, shape-size: 5.0pt, note-size: 4.8pt, min-h: 0.66cm),
        ..group-frame("hazard-panel", (<sp>, <sprob>, <vhard>, <snorm>, <shead>, <haz>), title: [停止头与 hazard\_prefix], title-ref: <shead>, kind: "lat", title-align: "west", title-size: 5.4pt, inset: 0.09cm),
      )
      let fork-y = lane-below(<haz>, offset: 0.16cm)
      let fork = (anchor-of(<haz>, "center"), "|-", fork-y)
      let sp-on-fork = (anchor-of(<sp>, "center"), "|-", fork-y)
      let sprob-on-fork = (anchor-of(<sprob>, "center"), "|-", fork-y)
      let vhard-on-fork = (anchor-of(<vhard>, "center"), "|-", fork-y)
      let hazard-edges = (
        dot("jsn", (anchor-of(<lvar>, "center"), "|-", lane-below(<ext>, offset: 0.15cm)), d: 0.07cm),
        edge((anchor-of(<lvar>, "center"), "|-", lane-below(<ext>, offset: 0.15cm)), ((0.3cm, 0cm), "|-", lane-below(<ext>, offset: 0.15cm))),
        edge(((0.3cm, 0cm), "|-", lane-below(<ext>, offset: 0.15cm)), ((0.3cm, 0cm), "|-", anchor-of(<snorm>, "center")), <snorm.west>, "->"),
        edge(<snorm.east>, <shead.west>, "->"),
        edge(<shead.south>, <haz.north>, "->"),
        dot("jhaz", fork, d: 0.07cm),
        edge(<haz.south>, fork),
        edge(fork, sp-on-fork),
        edge(sp-on-fork, <sp.north>, "->"),
        edge(fork, sprob-on-fork),
        edge(sprob-on-fork, <sprob.north>, "->"),
        edge(fork, vhard-on-fork),
        edge(vhard-on-fork, <vhard.north>, "->"),
      )

      // ============ 中列：人类解码（竖向） ============
      let col2 = (
        tensor(<queries>, (10.8cm, -2.2cm), [queries], shape: [$(B, T+1, d)$], note: [start + prefix 嵌入], kind: "tok", size: 5.9pt, shape-size: 5.0pt, note-size: 5.0pt, min-h: 0.86cm),
        ..stack-block(<dec>, below(<queries>, gap: 0.34cm, align: "center"), [DecoderBlock], kind: "dec", count: 2, mask: "causal", cross-mask: "dual-prefix", badge: [$times 2$], title-size: 5.9pt, badge-size: 5.2pt, min-h: 1.0cm),
        op(<hout>, below(<dec>, gap: 0.30cm, align: "center"), [human\_output\_ #linebreak() projection], kind: "tok", title-size: 5.7pt, min-h: 0.72cm),
        op(<hnorm>, below(<hout>, gap: 0.26cm, align: "center"), [human\_norm], kind: "tok", title-size: 5.7pt, min-h: 0.66cm),
        op(<unembed>, below(<hnorm>, gap: 0.26cm, align: "center"), [human\_unembed †], kind: "tok", title-size: 5.7pt, min-h: 0.66cm),
        tensor(<logits>, below(<unembed>, gap: 0.26cm, align: "center"), [logits], shape: [$(B, T+1, V)$], kind: "data", size: 6.2pt, shape-size: 5.0pt, min-h: 0.72cm),
      )
      let col2-edges = (
        edge(<queries.south>, <dec.north>, "->"),
        edge(<dec.south>, <hout.north>, "->"),
        edge(<hout.south>, <hnorm.north>, "->"),
        edge(<hnorm.south>, <unembed.north>, "->"),
        edge(<unembed.south>, <logits.north>, "->"),
      )

      // ============ 右列：EfficientPrior（竖向，辅助分支） ============
      let col3 = (
        tensor(<pinputs>, (15.0cm, -2.2cm), [inputs], shape: [$(B, L, d_z)$], note: [$["start"; z_(<t)]$], kind: "pri", size: 5.7pt, shape-size: 5.0pt, note-size: 5.0pt, min-h: 0.80cm),
        op(<pnorm>, below(<pinputs>, gap: 0.26cm, align: "center"), [input\_norm], kind: "pri", title-size: 5.7pt, min-h: 0.66cm),
        plus(<padd>, below(<pnorm>, gap: 0.22cm, align: "center"), d: 0.36cm),
        op(<ppos>, left-of(<padd>, gap: 0.35cm), [position], kind: "pri", title-size: 5.7pt, min-h: 0.66cm),
        ..stack-block(<pblk>, below(<padd>, gap: 0.26cm, align: "center"), [Causal #linebreak() TransformerBlock], kind: "pri", count: 4, mask: "causal", badge: [$times 4$], title-size: 5.9pt, badge-size: 5.2pt, min-h: 1.0cm),
        op(<pout>, below(<pblk>, gap: 0.28cm, align: "center"), [output / logvar], sub: [$-> mu_phi, "logvar"_phi$], kind: "pri", title-size: 5.7pt, sub-size: 5.0pt, min-h: 0.68cm),
        ..group-frame("prior-panel", (<pinputs>, <pnorm>, <ppos>, <padd>, <pblk>, <pout>), title: [EfficientPrior], kind: "pri", dashed: true, title-align: "west", title-ref: <pinputs>, title-size: 5.6pt, inset: 0.09cm),
      )
      let col3-edges = (
        edge(<pinputs.south>, <pnorm.north>, "->"),
        edge(<ppos.east>, <padd.west>, "->"),
        edge(<pnorm.south>, <padd.north>, "->"),
        edge(<padd.south>, <pblk.north>, "->"),
        edge(<pblk.south>, <pout.north>, "->"),
      )

      // ============ 底部：损失（②③ 左下纵列、① 中下、④ 右下）+ 汇总 ============
      let loss-nodes = (
        lossrow(<l2>, (3.6cm, -13.5cm), 2, [length\_loss], [$lambda dot "E"_B["valid_len" + ("soft_len" - "detach"("soft_len"))] \/ L_"max"$ #linebreak() 硬前缀长度前向，soft\_len 反向（STE）], title-size: 5.7pt, desc-size: 4.9pt, min-h: 0.76cm),
        lossrow(<l3>, below(<l2>, gap: 0.34cm, align: "center"), 3, [reg\_loss], [方差 hinge $+$ 非对角 $rho^2$ #linebreak() soft\_prefix 加权、按位置中心化], title-size: 5.7pt, desc-size: 4.9pt, min-h: 0.76cm),
        lossrow(<l1>, (10.8cm, -13.5cm), 1, [token\_loss], [masked CE（含 EOS） #linebreak() $("CE"_"ct" + w_"eos" "CE"_"eos") \/ N_"valid"$], title-size: 5.7pt, desc-size: 4.9pt, min-h: 0.76cm),
        lossrow(<l4>, (15.0cm, -13.5cm), 4, [prior\_loss], [$w_t = "soft_prefix"_t$.detach() #linebreak() $sum_t w_t "KL"_t \/ sum_t w_t$], title-size: 5.7pt, desc-size: 4.9pt, min-h: 0.76cm),
      )
      let total-node = lossbox(<ltot>, (6.5cm, -16.2cm), [total\_loss], sub: [① $+$ ② $+$ ③ $+$ ④], title-size: 5.9pt, sub-size: 5.1pt, min-w: 3.2cm, min-h: 0.70cm)
      let losses = loss-nodes + (total-node,)

      // ============ z 馈线：扇出横轨；pri 竖轨 5.0 经顶部横轨入右列北口；mem 竖轨 7.0 折入 dec 西上口 ============
      let z-h-y = anchor-of(<z>, "center")
      let pri-x = (6.2cm, 0cm)
      let mem-x = (7.0cm, 0cm)
      let pri-top-y = lane-above(<queries>, offset: 0.16cm)
      let mem-entry = (rel: (0cm, 0.21cm), to: anchor-of(<dec>, "west"))
      let z-edges = (
        edge(<z.east>, (mem-x, "|-", z-h-y)),
        dot("jpri", (pri-x, "|-", z-h-y), d: 0.07cm),
        edge((pri-x, "|-", z-h-y), (pri-x, "|-", pri-top-y)),
        edge((pri-x, "|-", pri-top-y), (anchor-of(<pinputs>, "center"), "|-", pri-top-y), <pinputs.north>, "->", label: tlabel([$z$ 先验入料], name-size: 5.0pt), label-pos: 0.12, label-side: right),
        edge((mem-x, "|-", z-h-y), (mem-x, "|-", mem-entry), mem-entry, "->", label: tlabel([记忆 #linebreak() （KV Proj）], name-size: 5.0pt), label-pos: 0.5, label-side: right),
      )

      // ============ soft_prefix 分发：扇出横轨；② 直挂、③ 左缘竖轨 0.9、detach 左缘 0.2 ============
      let spfan-y = lane-below(<sprob>, offset: 0.32cm)
      let w3 = (0.9cm, 0cm)
      let det-x = (0.2cm, 0cm)
      let det-lane = lane-below(<ltot>, offset: 0.35cm)
      let det-right = (17.45cm, 0cm)
      let soft-edges = (
        dot("jsp", (anchor-of(<sp>, "south"), "|-", spfan-y), d: 0.07cm),
        edge(<sp.south>, (anchor-of(<sp>, "south"), "|-", spfan-y)),
        edge((anchor-of(<sp>, "south"), "|-", spfan-y), (det-x, "|-", spfan-y)),
        dot("jl2", (anchor-of(<l2>, "center"), "|-", spfan-y), d: 0.07cm),
        edge((anchor-of(<l2>, "center"), "|-", spfan-y), <l2.north>, "->", label: [$"soft_len"$], label-pos: 0.5, label-side: right),
        dot("jl3", (w3, "|-", spfan-y), d: 0.07cm),
        edge((det-x, "|-", spfan-y), (w3, "|-", spfan-y)),
        edge((w3, "|-", spfan-y), (w3, "|-", anchor-of(<l3>, "center")), <l3.west>, "->"),
        edge((det-x, "|-", spfan-y), (det-x, "|-", det-lane), stroke: aux-stroke),
        edge((det-x, "|-", det-lane), (det-right, "|-", det-lane), stroke: aux-stroke),
        edge((det-right, "|-", det-lane), (det-right, "|-", anchor-of(<l4>, "center")), <l4.east>, "->", stroke: aux-stroke),
      )

      // ============ valid_hard → DecoderBlock 硬前缀 key mask（8.6 竖轨） ============
      let vh-lane = (anchor-of(<vhard>, "center"), "|-", lane-below(<vhard>, offset: 0.45cm))
      let vh-ckm-x = (8.6cm, 0cm)
      let vh-entry = (rel: (0cm, -0.21cm), to: anchor-of(<dec>, "west"))
      let hard-edges = (
        edge(<vhard.south>, vh-lane),
        edge(vh-lane, (vh-ckm-x, "|-", vh-lane), label: [valid\_hard 硬掩码], label-pos: 0.48, label-side: right),
        edge((vh-ckm-x, "|-", vh-lane), (vh-ckm-x, "|-", vh-entry), vh-entry, "->"),
      )

      // ============ 损失输入与汇总流形 ============
      let loss-edges = (
        edge(<logits.south>, <l1.north>, "->"),
        edge(<pout.south>, <l4.north>, "->", label: [$mu_phi, "logvar"_phi$], label-pos: 0.5, label-side: right),
      )
      let sum-lane = lane-below(<l3>, offset: 0.42cm)
      let r23 = (6.3cm, 0cm)
      let sum-edges = (
        edge(<l2.east>, (r23, "|-", anchor-of(<l2>, "center")), (r23, "|-", sum-lane)),
        dot("jl3m", (r23, "|-", anchor-of(<l3>, "center")), d: 0.07cm),
        edge(<l3.east>, (r23, "|-", anchor-of(<l3>, "center"))),
        edge(<l1.south>, (anchor-of(<l1>, "center"), "|-", sum-lane)),
        edge(<l4.south>, (anchor-of(<l4>, "center"), "|-", sum-lane)),
        edge((r23, "|-", sum-lane), (anchor-of(<l4>, "center"), "|-", sum-lane)),
        edge((anchor-of(<ltot>, "center"), "|-", sum-lane), <ltot.north>, "->"),
      )

      col1 + col1-edges + def-nodes + hazard-nodes + hazard-edges + col2 + col2-edges + col3 + col3-edges + losses + z-edges + soft-edges + hard-edges + loss-edges + sum-edges
    }))
  }, caption: [
    `llm_translator` 训练前向结构：编码、潜后验、停止头、双解码与先验分支的数据流及四项损失的组成；模块内部结构见图 2。
  ], supplement: [图])
]
