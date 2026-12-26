#import "@preview/fletcher:0.5.8": diagram, edge
#import "style.typ": *

#let flow = (
  edge-corner-radius: 2.4pt,
  edge-stroke: 0.56pt + ink,
  mark-scale: 62%,
  label-size: 4.8pt,
  label-wrapper: elabel,
)

#figure-page(width: 18cm, margin: (x: 0.34cm, y: 0.34cm))[
  #figure({
    legend[
      #chip("enc", [BidirectionalAttentionBlock]) #h(0.12cm)
      #chip("dec", [DecoderBlock]) #h(0.12cm)
      #chip("tok", [human_embedding / human_unembed]) #h(0.12cm)
      #chip("lat", [z / soft_prefix]) #h(0.12cm)
      #chip("pri", [EfficientPrior（虚线）])
    ]
    v(0.04cm)
    legend[
      #box(width: 0.15cm, height: 0.15cm, fill: rgb("#3d5568"), baseline: -0.02cm)#h(0.06cm)可见键 / 软权重
      #h(0.18cm)#box(width: 0.15cm, height: 0.15cm, fill: rgb("#eef1f4"), stroke: 0.28pt + rgb("#c9d1d9"), baseline: -0.02cm)#h(0.06cm)被屏蔽键
      #h(0.18cm)#text(fill: muted)[$+$] 自 / 交叉掩码（左 / 右） #h(0.18cm)
      #text(fill: muted)[– –] 辅助 #h(0.14cm)
      #text(fill: muted)[†] 权重绑定
    ]
    v(0.05cm)
    legend[
      形状记号：$(B, T, d)$；$B$ 批量，$T$ 源长，$L$ 潜长，$d$ 嵌入宽，$d_z$ 潜宽
    ]
    v(0.06cm)
    align(center, diagram(
      ..flow,
      // ================= 分组底框 =================
      frame(<fprior>, 4.27, 5.72, 6.64, 2.76, kind: "pri", dashed: true),
      frame(<fstop>, 12.55, 5.72, 9.20, 2.76, kind: "lat"),

      // ================= 顶部：位置嵌入与潜查询 =================
      op(<hspos>, 4.04, 1.02, 1.98, 0.66, [human_source_position], sub: [Embedding $T -> d$], shape: [$(T, d)$], kind: "tok", title-size: 4.2pt, sub-size: 3.1pt, shape-size: 2.5pt),
      op(<effpos>, 8.55, 1.02, 1.56, 0.66, [efficient_position], sub: [Embedding $L -> d_z$], shape: [$(L, d_z)$], kind: "lat", title-size: 3.9pt, sub-size: 3.1pt, shape-size: 2.5pt),

      // ================= 第一行：源编码 → 潜向量提取（d_z）→ 归一化 =================
      tensor(<x>, 0.92, 2.44, 1.04, [$x$], shape: [$(B, T)$], note: [token id], kind: "data", h: 0.72, shape-size: 2.7pt, note-size: 2.5pt),
      op(<embed>, 2.66, 2.44, 1.74, 0.84, [human_embedding †], sub: [$V -> d$], shape: [$(B, T, d)$], kind: "tok", title-size: 4.5pt, sub-size: 3.1pt, shape-size: 2.7pt),
      plus(<add>, 3.96, 2.44, d: 0.34),
      ..stack-block(<enc>, 5.56, 2.44, 1.84, 1.40, [Bidirectional #linebreak() AttentionBlock], kind: "enc", count: 2, mask: "key", title-size: 4.8pt, badge-size: 4.0pt, badge: [encoder_blocks × 2], shape: [$(B, T, d)$], shape-size: 2.7pt),
      ..stack-block(<ext>, 8.55, 2.44, 2.00, 1.40, [DecoderBlock], kind: "dec", count: 4, mask: "causal", cross-mask: "key", title-size: 5.4pt, badge-size: 3.5pt, badge: [latent_decoder_blocks × 4], shape: [$(B, L, d_z)$], shape-size: 2.7pt),
      op(<lnorm>, 12.85, 2.44, 1.10, 0.84, [latent_norm], sub: [LayerNorm], shape: [$(B, L, d_z)$], kind: "lat", title-size: 4.2pt, sub-size: 3.1pt, shape-size: 2.7pt),
      tensor(<z>, 14.95, 2.44, 1.48, [$z$], shape: [$(B, L, d_z)$], kind: "lat", h: 0.66, size: 5.7pt, shape-size: 3.3pt),

      edge(<hspos.south>, <add.north>, "->"),
      edge(<x.east>, <embed.west>, "->"),
      edge(<embed.east>, <add.west>, "->"),
      edge(<add.east>, <enc.west>, "->"),
      edge(<enc.east>, <ext.west>, "->", label: tlabel([memory_x], shape: [$(B, T, d)$], name-size: 3.4pt, shape-size: 2.5pt), label-pos: 0.52),
      edge(<ext.east>, <lnorm.west>, "->", label: tlabel([latent_hidden], shape: [$(B, L, d_z)$], name-size: 3.8pt, shape-size: 2.7pt), label-pos: 0.55),
      edge(<lnorm.east>, <z.west>, "->"),
      edge(<effpos.south>, <ext.north>, "->"),
      sym(<lq_lbl>, 9.90, 1.52, tlabel([latent_queries], shape: [$(B, L, d_z)$], name-size: 3.3pt, shape-size: 2.4pt)),

      // ================= 第二行右：stop_head / hazard_prefix =================
      glabel(<gl_stop>, 11.60, 4.58, [stop_head / hazard_prefix], kind: "lat", size: 5.0pt),
      op(<shead>, 8.56, 5.55, 0.88, 0.82, [stop_head], sub: [$d_z -> 1$], shape: [$(B, L)$], kind: "lat", title-size: 3.7pt, sub-size: 2.8pt, shape-size: 2.3pt),
      sigma-node(<sig>, 9.22, 5.55, d: 0.28),
      op(<shift>, 9.92, 5.55, 0.96, 0.82, [shift], sub: [stop_prob], shape: [$(B, L)$], kind: "lat", title-size: 4.1pt, sub-size: 2.9pt, shape-size: 2.3pt),
      dot(<jsp>, 10.60, 5.55, d: 0.062),

      // 软前缀（唯一门控）：soft_prefix = exp(log_prefix) = cumprod(1 - stop_prob)
      op(<kp>, 11.40, 5.55, 1.04, 0.72, [keep_prob], sub: [$1 -$ stop_prob], shape: [$(B, L)$], kind: "lat", title-size: 3.8pt, sub-size: 2.7pt, shape-size: 2.3pt),
      op(<cm>, 12.52, 5.55, 0.82, 0.66, [cumsum], sub: [logsigmoid], shape: [$(B, L)$], kind: "lat", title-size: 3.8pt, sub-size: 2.5pt, shape-size: 2.2pt),
      tensor(<sp>, 13.62, 5.55, 0.98, [soft_prefix], shape: [$(B, L)$], kind: "lat", h: 0.64, size: 3.5pt, shape-size: 2.4pt),
      // soft_len
      op(<sl>, 13.62, 6.70, 1.08, 0.72, [soft_len], sub: [$sum_t "soft_prefix"_t$], shape: [$(B,)$], kind: "lat", title-size: 3.8pt, sub-size: 2.7pt, shape-size: 2.2pt),
      // valid_hard 仅用于正则化与评估统计
      dot(<jm>, 14.36, 5.55, d: 0.062),
      tensor(<vh>, 15.61, 5.55, 1.50, [valid_hard], shape: [$(B, L)$], note: [$"soft_prefix" > tau$], kind: "lat", h: 0.74, size: 3.5pt, shape-size: 2.4pt, note-size: 2.3pt),
      sym(<vhu>, 15.61, 6.22, [reg_loss / valid_len], size: 2.9pt, fill: muted, weight: "regular"),
      sym(<vtau>, 16.52, 5.00, [$tau =$ stop_threshold], size: 2.8pt, fill: muted, weight: "regular"),

      edge(<shead.east>, <sig.west>, "->"),
      edge(<sig.east>, <shift.west>, "->"),
      edge(<shift.east>, <jsp>, "->"),
      edge(<jsp>, <kp.west>, "->"),
      edge(<kp.east>, <cm.west>, "->"),
      edge(<cm.east>, <sp.west>, "->"),
      edge(<sp.east>, <jm>, "->"),
      edge(<jm>, <vh.west>, "->"),
      edge(<sp.south>, <sl.north>, "->"),

      // ================= 第二行左：EfficientPrior =================
      glabel(<gl_prior>, 2.55, 4.58, [EfficientPrior], kind: "pri", size: 5.4pt),
      tensor(<inputs>, 1.80, 5.55, 1.44, [inputs], shape: [$(B, L, d_z)$], note: [$["start"; z_(<t)]$], kind: "pri", h: 0.80, size: 3.9pt, shape-size: 2.6pt, note-size: 2.4pt),
      op(<inorm>, 3.13, 5.55, 1.06, 0.78, [input_norm], sub: [$+ P_"pri"$], shape: [$(B, L, d_z)$], kind: "pri", title-size: 3.8pt, sub-size: 2.8pt, shape-size: 2.4pt),
      ..stack-block(<pblk>, 4.60, 5.55, 1.60, 1.22, [Causal #linebreak() TransformerBlock], kind: "pri", count: 4, mask: "causal-soft-prefix", title-size: 4.2pt, badge-size: 3.4pt, badge: [prior.blocks × 4], shape: [$(B, L, d_z)$], shape-size: 2.4pt),
      op(<pout>, 6.06, 5.10, 0.86, 0.68, [output], sub: [$d_z -> d_z$], shape: [$(B, L, d_z)$], kind: "pri", title-size: 3.8pt, sub-size: 2.7pt, shape-size: 2.1pt),
      op(<pstop>, 6.06, 6.00, 0.86, 0.68, [stop_head], sub: [$d_z -> 1$], shape: [$(B, L)$], kind: "pri", title-size: 3.5pt, sub-size: 2.8pt, shape-size: 2.2pt),
      tensor(<pz>, 7.02, 5.10, 0.78, [pred_z], shape: [$(B, L, d_z)$], kind: "pri", h: 0.56, size: 3.9pt, shape-size: 2.2pt),
      tensor(<ps>, 7.02, 6.00, 0.84, [stop_logits], shape: [$(B, L)$], kind: "pri", h: 0.56, size: 3.4pt, shape-size: 2.2pt),
      sym(<ploss>, 4.20, 6.78, [prior_loss = 0.1 prior_mse + 0.1 prior_stop], size: 3.6pt, fill: palette.pri.stroke, weight: "regular"),

      edge(<inputs.east>, <inorm.west>, "->"),
      edge(<inorm.east>, <pblk.west>, "->"),
      edge(<pblk.east>, p(5.54, 5.55), p(5.54, 5.12), <pout.west>, "->"),
      edge(<pblk.east>, p(5.54, 5.55), p(5.54, 6.00), <pstop.west>, "->"),
      edge(<pout.east>, <pz.west>, "->"),
      edge(<pstop.east>, <ps.west>, "->"),

      // ================= z 主干与分支 =================
      dot(<jz1>, 14.95, 3.30),
      dot(<jz2>, 14.95, 3.54),
      edge(<z.south>, <jz1>),
      edge(<jz1>, <jz2>),
      // 停止头输入：经两组面板之间下行
      edge(<jz1>, p(7.77, 3.30), p(7.77, 5.55), <shead.west>, "->", crossing: true),
      // 先验辅助输入（虚线）
      edge(<jz2>, p(1.80, 3.54), <inputs.north>, "->", dash: "dashed", stroke: 0.52pt + palette.pri.stroke, crossing: true),
      sym(<lz_prior>, 4.20, 3.88, tlabel([$z$], shape: [$(B, L, d_z)$], name-size: 3.6pt, shape-size: 2.4pt), fill: palette.pri.stroke),
      // 停止头 z 支路标签（不压在连线上）
      sym(<lz_stop>, 8.55, 4.80, tlabel([$z$], shape: [$(B, L, d_z)$], name-size: 4.0pt, shape-size: 2.4pt), fill: palette.lat.stroke),
      // 主潜向量干线：右缘绕行到重建阶段，z 直接作为交叉注意力记忆
      edge(<jz2>, p(17.30, 3.54), p(17.30, 8.50), <kvproj.east>, "->", label: tlabel([$z$], shape: [$(B, L, d_z)$], name-size: 3.8pt, shape-size: 2.4pt), label-pos: (2, 50%)),

      // ================= 软前缀总线 =================
      edge(<jm>, p(14.36, 7.74), p(7.95, 7.74), <dec.north>, "->", crossing: true),
      sym(<lsp3>, 6.65, 7.58, tlabel([$"cross_key_mask"$], shape: [$= "soft_prefix"$ #h(0.06cm) $(B, L)$], name-size: 3.3pt, shape-size: 2.5pt)),

      // ================= 第三行：z 直接 KV 投影 → 解码 → 输出 =================
      op(<kvproj>, 10.10, 8.50, 1.40, 0.84, [KV Proj], sub: [$d_z -> 2d$], shape: [$(B, L, 2d)$], kind: "dec", title-size: 4.4pt, sub-size: 3.1pt, shape-size: 2.5pt),
      ..stack-block(<dec>, 7.95, 8.50, 2.00, 1.24, [DecoderBlock], kind: "dec", count: 4, mask: "causal", cross-mask: "soft-prefix", title-size: 5.4pt, badge-size: 4.0pt, badge: [decoder_blocks × 4], shape: [$(B, T+1, d)$], shape-size: 2.7pt),
      op(<unembed>, 5.25, 8.50, 1.72, 0.84, [human_unembed †], sub: [$d -> V$], shape: [$(B, T+1, V)$], kind: "tok", title-size: 4.4pt, sub-size: 3.1pt, shape-size: 2.5pt),
      tensor(<logits>, 2.65, 8.50, 2.00, [logits], shape: [$(B, T+1, V)$], kind: "data", h: 0.72, size: 4.8pt, shape-size: 3.3pt),

      edge(<kvproj.west>, <dec.east>, "->"),
      edge(<dec.west>, <unembed.east>, "->", label: tlabel([hidden], shape: [$(B, T+1, d)$], name-size: 3.6pt, shape-size: 2.4pt), label-pos: 0.50),
      edge(<unembed.west>, <logits.east>, "->"),

      // queries
      op(<queries>, 7.45, 10.12, 5.40, 1.02, [queries], sub: [start_embedding + human_target_position.weight[0] #linebreak() human_embedding(prefix_tokens) + human_target_position(1..T)], shape: [$(B, T+1, d)$], kind: "tok", title-size: 4.8pt, sub-size: 2.9pt, shape-size: 2.6pt),
      edge(<queries.north>, <dec.south>, "->"),
    ))
  }, caption: [
    `llm_translator` 总体架构。$d = 64$，$d_z = 128$，$4$ 头；$L_"max" = 64$，$T_"max" = 256$，$V = 5038$，$tau = 0.5$；$"source_mask"$ 为源序列 PAD 掩码，$"soft_prefix"$ 为潜向量软前缀权重。
  ], supplement: [图])
]
