#import "@preview/fletcher:0.5.8": diagram, edge
#import "style.typ": *

// 单页完整结构图：训练前向。主链自上而下为
//   源编码 → 潜向量提取（含输出线性映射与 LayerNorm）→ z → stop_head / hazard_prefix
//   → 人类解码器（含输出线性映射与 LayerNorm）→ 损失汇总；
// 右下 EfficientPrior 为虚线辅助分支（键掩码、MSE 权重与停止目标均 detach）。
// 可读性：节点主标签 >= 5.4pt，副标签/边标签 >= 5.0pt，图注 9pt；形状与符号写入图注。

#let flow = (
  edge-corner-radius: 3pt,
  edge-stroke: flow-stroke,
  mark-scale: 68%,
  label-size: 5.4pt,
  label-wrapper: elabel,
)

#figure-page(width: 18cm, margin: (x: 0.3cm, y: 0.25cm))[
  #figure({
    legend[
      #chip("enc", [BidirectionalAttentionBlock]) #h(0.14cm)
      #chip("dec", [DecoderBlock]) #h(0.14cm)
      #chip("tok", [human_embedding / human_unembed]) #h(0.14cm)
      #chip("lat", [z / soft_prefix]) #h(0.14cm)
      #chip("pri", [EfficientPrior]) #h(0.14cm)
      #chip("loss", [损失])
    ]
    v(0.03cm)
    legend[
      #box(width: 0.21cm, height: 0.21cm, fill: rgb("#3d5568"), baseline: -0.02cm)#h(0.05cm)#box(width: 0.21cm, height: 0.21cm, fill: rgb("#eef1f4"), stroke: 0.28pt + rgb("#c3ccd6"), baseline: -0.02cm)#h(0.06cm)可见 / 屏蔽键
      #h(0.12cm)#box(maskgrid(kind: "causal", n: 4, c: 0.050, gap: 0.009))#h(0.05cm)因果掩码
      #h(0.04cm)$+$#h(0.04cm)#box(maskgrid(kind: "soft-prefix", n: 4, c: 0.050, gap: 0.009))#h(0.05cm)soft_prefix 衰减权重
      #h(0.08cm)$=>$#h(0.08cm)组合键掩码（先验块）
      #h(0.12cm)#text(fill: muted)[$dagger$] 权重绑定
    ]
    v(0.03cm)
    legend[
      #line-sample(flow-stroke, len: 0.44cm)#h(0.06cm)主数据流
      #h(0.10cm)#line-sample(aux-stroke, len: 0.44cm)#h(0.06cm)detach / 停止目标
      #h(0.10cm)#tensor-chip#h(0.04cm)张量
      #h(0.05cm)#op-chip#h(0.04cm)算子
      #h(0.10cm)形状 $(B, T, d)$：$B$ 批量，$T$ 源长，$L$ 潜长，$d$ 嵌入宽，$d_z$ 潜宽
    ]
    v(0.10cm)
    align(center, diagram(
      ..flow,

      // ======================= 分组底框 =======================
      frame(<fstop>, 11.55, 6.25, 8.00, 4.30, kind: "lat"),
      frame(<fprior>, 13.75, 11.30, 5.90, 3.85, kind: "pri", dashed: true),

      // ======================= 顶行：源编码与潜向量提取 =======================
      op(<hspos>, 2.65, 0.42, 2.55, 0.74, [human_source_position], sub: [Embedding $T -> d$], kind: "tok", title-size: 5.3pt, sub-size: 5.0pt),
      op(<effpos>, 9.05, 0.42, 2.15, 0.74, [efficient_position], sub: [Embedding $L -> d_z$], kind: "lat", title-size: 5.5pt, sub-size: 5.0pt),
      tensor(<x>, 0.80, 2.05, 0.95, [$x$], shape: [$(B, T)$], kind: "data", size: 6.3pt, shape-size: 5.2pt, h: 0.95),
      op(<embed>, 2.72, 2.05, 2.30, 1.20, [human_embedding †], sub: [$V -> d$], kind: "tok", title-size: 5.5pt, sub-size: 5.0pt),
      plus(<add>, 4.12, 2.05, d: 0.44),
      ..stack-block(<enc>, 5.65, 2.05, 2.30, 1.64, [Bidirectional #linebreak() AttentionBlock], kind: "enc", count: 4, mask: "key", badge: [encoder $times 4$], title-size: 5.7pt, badge-size: 5.0pt, stack-offset: 0.05),
      ..stack-block(<ext>, 9.05, 2.05, 2.15, 1.74, [DecoderBlock], kind: "dec", count: 2, mask: "causal", cross-mask: "key", badge: [latent decoder $times 2$], title-size: 5.6pt, badge-size: 4.9pt, stack-offset: 0.05),
      op(<loutproj>, 11.55, 2.05, 1.70, 1.15, [latent\_output\_ #linebreak() projection], sub: [$d_z -> d_z$], kind: "lat", title-size: 5.3pt, sub-size: 5.0pt),
      op(<lnorm>, 13.45, 2.05, 1.50, 1.15, [latent_norm], sub: [LayerNorm], kind: "lat", title-size: 5.4pt, sub-size: 5.0pt),
      tensor(<z>, 15.85, 2.05, 1.55, [$z$], shape: [$(B, L, d_z)$], kind: "lat", size: 6.6pt, shape-size: 5.2pt, h: 1.02),

      edge(<hspos.south>, <embed.north>, "->"),
      edge(<x.east>, <embed.west>, "->"),
      edge(<embed.east>, <add.west>, "->"),
      edge(<add.east>, <enc.west>, "->"),
      edge(<enc.east>, <ext.west>, "->", label: tlabel([memory_x], shape: [$(B, T, d)$], name-size: 5.0pt, shape-size: 4.9pt), label-pos: 0.5),
      edge(<effpos.south>, <ext.north>, "->"),
      tag(<tlatq>, 9.05, 0.985, [latent_queries], size: 5.0pt),
      edge(<ext.east>, <loutproj.west>, "->"),
      edge(<loutproj.east>, <lnorm.west>, "->"),
      edge(<lnorm.east>, <z.west>, "->"),

      // ======================= z 总线 =======================
      dot(<jz>, 15.85, 3.42, d: 0.09),
      edge(<z.south>, <jz>),
      edge(<jz>, p(2.95, 3.42)),
      dot(<jzkv>, 2.95, 8.85, d: 0.085),
      edge(p(2.95, 3.42), p(2.95, 8.85)),
      // z → stop_head：从 x=7.00 下行后进入 stop_head 左侧
      dot(<jzs>, 7.00, 3.42, d: 0.085),
      edge(p(7.00, 3.42), p(7.00, 5.45), <shead.west>, "->"),
      // z → EfficientPrior inputs：在 y=8.70 右折，从 inputs 顶部进入
      dot(<jzpr>, 2.95, 8.70, d: 0.075),
      edge(p(2.95, 8.70), p(11.20, 8.70), p(11.20, 9.95), "->", crossing: true),
      tag(<tzprior>, 8.00, 8.70, [$z$], size: 5.0pt),

      // ======================= 右上：stop_head / hazard_prefix =======================
      glabel(<glstop>, 11.55, 4.42, [停止头与 hazard_prefix（log 空间）], kind: "lat", size: 6.2pt),
      op(<shead>, 8.80, 5.45, 1.75, 1.05, [stop_head], sub: [$(d_z -> 1)$], kind: "lat", title-size: 5.8pt, sub-size: 5.1pt),
      op(<hazard>, 12.60, 5.45, 4.85, 1.55, [hazard_prefix], sub: [$"soft_prefix" = exp("cumsum"(log sigma(-x)))$ #linebreak() $"stop_prob" = "shift"(sigma(x))$], shape: [$(B, L)$], kind: "lat", title-size: 6.0pt, sub-size: 5.0pt, shape-size: 5.0pt),
      tensor(<sp>, 10.60, 7.30, 1.95, [soft_prefix], shape: [$(B, L)$], kind: "lat", size: 5.9pt, shape-size: 5.0pt, h: 1.00),
      tensor(<sprob>, 14.30, 7.30, 1.75, [stop_prob], shape: [$(B, L)$], kind: "lat", size: 5.9pt, shape-size: 5.0pt, h: 1.00),

      edge(<shead.east>, <hazard.west>, "->"),
      dot(<jhaz>, 12.60, 6.55, d: 0.085),
      edge(<hazard.south>, <jhaz>),
      edge(<jhaz>, p(10.60, 6.55), <sp.north>, "->"),
      edge(<jhaz>, p(14.30, 6.55), <sprob.north>, "->"),

      // ======================= 左下：KV Proj 与人类解码器 =======================
      op(<kvproj>, 2.95, 9.85, 1.65, 0.86, [KV Proj（每块）], sub: [$d_z -> 2d times 2$], kind: "dec", title-size: 5.0pt, sub-size: 5.0pt),
      ..stack-block(<dec>, 3.15, 11.72, 1.75, 1.90, [DecoderBlock], kind: "dec", count: 2, mask: "causal-key", cross-mask: "soft-prefix", badge: [decoder $times 2$], title-size: 5.4pt, badge-size: 4.9pt, stack-offset: 0.05),
      op(<houtproj>, 4.95, 11.72, 1.72, 1.25, [human\_output\_ #linebreak() projection], sub: [$d -> d$], kind: "tok", title-size: 5.0pt, sub-size: 5.0pt),
      op(<hnorm>, 6.58, 11.72, 1.32, 1.15, [human_norm], sub: [LayerNorm], kind: "tok", title-size: 5.0pt, sub-size: 4.8pt),
      op(<unembed>, 8.35, 11.72, 2.00, 1.25, [human_unembed †], sub: [$d -> V$], kind: "tok", title-size: 5.0pt, sub-size: 5.0pt),
      tensor(<logits>, 10.05, 11.72, 1.20, [logits], shape: [$(B, T+1, V)$], kind: "data", size: 5.9pt, shape-size: 4.8pt, h: 1.20),
      op(<queries>, 1.15, 11.72, 1.55, 1.70, [queries], sub: [start_embedding #linebreak() $+ P_0$ #linebreak() embed(prefix) #linebreak() $+ P_(1..T)$], shape: [$(B, T+1, d)$], kind: "tok", title-size: 5.8pt, sub-size: 4.9pt, shape-size: 4.8pt),

      edge(<jzkv>, <kvproj.north>, "->"),
      edge(<kvproj.south>, p(2.95, 10.58), p(3.15, 10.58), <dec.north>, "->"),
      tag(<tkv>, 4.35, 10.58, [$K, V$], size: 5.0pt),
      edge(<queries.east>, <dec.west>, "->"),
      edge(<dec.east>, <houtproj.west>, "->"),
      edge(<houtproj.east>, <hnorm.west>, "->"),
      edge(<hnorm.east>, <unembed.west>, "->"),
      edge(<unembed.east>, <logits.west>, "->"),

      // ======================= 右下：EfficientPrior（虚线辅助分支） =======================
      glabel(<glprior>, 12.35, 9.62, [EfficientPrior（辅助分支）], kind: "pri", size: 6.2pt),
      tensor(<pinputs>, 11.55, 10.60, 1.15, [inputs], shape: [$(B, L, d_z)$], note: [$["start"; z_(<t)]$], kind: "pri", size: 5.4pt, shape-size: 5.0pt, note-size: 5.0pt, h: 1.30),
      op(<pinorm>, 13.05, 10.60, 1.30, 1.15, [input_norm], sub: [$+ P_"pri"$], kind: "pri", title-size: 5.4pt, sub-size: 5.0pt),
      ..stack-block(<pblk>, 15.15, 10.60, 1.95, 1.70, [Causal #linebreak() TransformerBlock], kind: "pri", count: 4, mask: "causal", cross-mask: "soft-prefix", badge: [blocks $times 4$], title-size: 5.8pt, badge-size: 5.1pt, stack-offset: 0.045),
      op(<pout>, 13.15, 12.47, 1.80, 0.95, [output], sub: [$->$ pred_z], kind: "pri", title-size: 5.6pt, sub-size: 5.0pt),
      op(<pstop>, 15.40, 12.47, 1.80, 0.95, [stop_head], sub: [$->$ prior_stop_logits], kind: "pri", title-size: 5.4pt, sub-size: 5.0pt),

      edge(<pinputs.east>, <pinorm.west>, "->"),
      edge(<pinorm.east>, <pblk.west>, "->"),
      edge(<pblk.south>, p(15.15, 11.80), p(13.15, 11.80), <pout.north>, "->"),
      edge(p(15.15, 11.80), p(15.40, 11.80), <pstop.north>, "->"),

      // ======================= soft_prefix 总线与分支 =======================
      edge(<sp.south>, p(10.60, 9.15)),
      dot(<dsp1>, 10.60, 9.15, d: 0.07),
      // soft_prefix.detach() → EfficientPrior 键掩码
      edge(p(10.60, 9.15), p(15.15, 9.15), <pblk.north>, "->", stroke: aux-stroke, crossing: true),
      tag(<tweights>, 13.35, 9.15, [soft_prefix.detach() $= $ weights], size: 5.0pt),
      // soft_prefix → 人类解码器 cross_key_mask 与损失项（沿左侧走廊下行）
      dot(<dcross>, 3.92, 9.15, d: 0.07),
      edge(p(3.92, 9.15), p(3.92, 10.77), "->"),
      tag(<tcross>, 6.50, 9.15, [cross_key_mask $=$ soft_prefix], size: 5.0pt),
      edge(p(10.60, 9.15), p(0.15, 9.15), p(0.15, 14.30), p(8.10, 14.30), p(8.10, 15.35), <l3.east>, "->"),
      dot(<dsp2>, 2.20, 14.30, d: 0.07),
      edge(p(2.20, 14.30), <l2.north>, "->"),
      tag(<tsoftlen>, 4.85, 14.30, [$"soft_len" = sum_t "soft_prefix"_t$], size: 5.0pt),
      tag(<tvalid>, 7.02, 14.62, box(stack(dir: ttb, spacing: 0.01cm, text(size: 5.0pt, weight: "bold", fill: ink)[soft_prefix], text(size: 5.0pt, fill: ink)[逐位置权重])), size: 5.0pt),

      // stop_prob.detach() → prior_loss ④ 软停止目标（沿右侧走廊）
      edge(<sprob.south>, p(14.30, 8.70), p(16.92, 8.70), p(16.92, 15.35), <l4.east>, "->", stroke: aux-stroke),
      tag(<tstoptgt>, 15.45, 8.70, [stop_prob.detach()], size: 5.0pt),

      // ======================= 损失项 =======================
      lossrow(<l1>, 9.55, 13.95, 2.30, 0.95, 1, [token_loss], [masked CE (+EOS)]),
      lossrow(<l2>, 2.20, 15.35, 3.25, 0.95, 2, [length_loss], [$lambda dot "soft_len" \/ L_"max"$]),
      lossrow(<l3>, 6.35, 15.35, 3.20, 0.95, 3, [reg_loss], [z 的方差 / 协方差 / 均值]),
      lossrow(<l4>, 13.70, 15.35, 3.70, 0.95, 4, [prior_loss], [加权 MSE(pred_z, z) $+$ stop BCE]),
      lossbox(<ltot>, 8.60, 17.20, 5.00, 0.90, [total_loss], sub: [① $+$ ② $+$ ③ $+$ ④], title-size: 5.9pt, sub-size: 5.1pt),

      // logits → token_loss ①
      edge(<logits.south>, <l1.north>, "->"),
      // prior 输出 → prior_loss ④
      edge(<pout.south>, p(13.15, 14.875), "->"),
      tag(<tpredz>, 12.55, 13.80, [pred_z], size: 5.0pt),
      edge(<pstop.south>, p(15.40, 14.875), "->"),
      tag(<tplogits>, 14.32, 13.80, [prior_stop_logits], size: 5.0pt),
      // 四项损失 → total_loss（求和总线）
      edge(<l3.south>, p(6.35, 16.35)),
      edge(<l2.south>, p(2.20, 16.35)),
      edge(<l1.south>, p(9.55, 16.35)),
      edge(<l4.south>, p(13.70, 16.35)),
      edge(p(2.20, 16.35), p(13.70, 16.35)),
      edge(p(8.60, 16.35), p(8.60, 16.75), "->"),
    ))
  }, caption: [
    `llm_translator` 训练前向的完整结构。源序列经 $4$ 层双向块编码后，由 $2$ 层潜向量提取解码块、同维线性映射 `latent_output_projection` 与 `latent_norm` 得到潜向量 $z$；`stop_head` 与 `hazard_prefix` 给出 `soft_prefix`、`stop_prob` 和 `soft_len`。$z$ 同时作为人类解码器（$2$ 层）的交叉注意力记忆，解码器输出经 `human_output_projection`、`human_norm` 与 `human_unembed` 得到 `logits` 并计算四项损失。右侧虚线框为辅助分支 `EfficientPrior`；紫色虚线表示 detach 路径，† 表示共享权重。$d = 64$，$d_z = 128$，$4$ 头。
  ], supplement: [图])
]
