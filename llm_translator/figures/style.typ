// 论文风格绘图规范：llm_translator/figures 各图共享的字体、配色、图元与图注样式。
// 依赖 @preview/fletcher:0.5.8。
// 可读性约定：算子/张量主标签 >= 6pt，副标签与边标签 >= 5pt，图注 9pt；
// 除关键张量外不在 op 内堆叠 shape 行，形状规则集中写进图注。

#import "@preview/fletcher:0.5.8": node

#let ink = rgb("#1b2430")
#let muted = rgb("#4f5d6c")

// 统一中英文字体：英文优先、中文回退，数学公式与代码块分别保持数学与等宽字体。
#let latin-font = "New Computer Modern"
#let cjk-font = "Noto Serif CJK SC"
#let mono-font = "Liberation Mono"
#let mono-cjk-font = "Noto Sans Mono CJK SC"
#let body-font = ((name: latin-font, covers: "latin-in-cjk"), cjk-font)
#let raw-font = ((name: mono-font, covers: "latin-in-cjk"), mono-cjk-font)

// 语义配色：颜色同时编码模块类型与权重是否共享（编码器绿、解码器蓝、潜向量琥珀、先验紫）。
#let palette = (
  data: (fill: rgb("#ffffff"), stroke: rgb("#5f6b78")),
  tok: (fill: rgb("#e9edf3"), stroke: rgb("#4f5d6c")),
  enc: (fill: rgb("#e3efe8"), stroke: rgb("#1f5a43")),
  dec: (fill: rgb("#dfeaf7"), stroke: rgb("#1d4f80")),
  lat: (fill: rgb("#fbf0da"), stroke: rgb("#8a5208")),
  pri: (fill: rgb("#efe7f8"), stroke: rgb("#573185")),
  loss: (fill: rgb("#f1f3f6"), stroke: rgb("#3f4c5c")),
)

// 线型约定：主数据流黑色实线，辅助/先验流紫色虚线，残差灰色实线。
#let flow-stroke = 0.7pt + ink
#let aux-stroke = (paint: palette.pri.stroke, thickness: 0.68pt, dash: "dashed")
#let res-stroke = 0.66pt + rgb("#6f7b88")

// 画布坐标（x 向右、y 向下，单位 cm），供 fletcher 物理坐标使用。
#let p(x, y) = (x * 1cm, -y * 1cm)

// 页面与图注样式；在内容块内调用，可与 #include 组合以共享图计数器。
#let figure-page(width: 18cm, margin: (x: 0.3cm, y: 0.3cm), body) = {
  set page(width: width, height: auto, margin: margin, fill: white)
  set text(
    font: body-font,
    lang: "zh",
    region: "cn",
    size: 7.2pt,
    fill: ink,
  )
  set par(justify: false, leading: 0.62em)
  set figure.caption(separator: [])
  show figure.caption: it => block(width: 100%, above: 0.72em, below: 0em)[
    #set align(left)
    #set par(justify: true, leading: 0.68em)
    #set text(size: 9pt, fill: ink)
    // 图注中的代码名保持正文墨色，避免被全局 raw 样式灰化后像次要注释。
    #show raw: it => text(font: raw-font, size: 0.92em, fill: ink, it)
    #context text(weight: "bold")[#it.supplement #counter(figure).display(it.numbering)]#h(0.6em)#it.body
  ]
  show raw: it => text(font: raw-font, size: 0.9em, fill: ink, it)
  body
}


// 操作级方块：主标签为算子名/符号，副标签为维度映射；shape 为可选第三行。
#let op(
  name,
  x,
  y,
  w,
  h,
  title,
  sub: none,
  shape: none,
  kind: "data",
  fill: white,
  title-size: 6.0pt,
  sub-size: 5.2pt,
  shape-size: 5.0pt,
  dashed: false,
) = {
  let st = palette.at(kind)
  let stroke-val = if dashed {
    (paint: st.stroke, thickness: 0.65pt, dash: "dashed")
  } else {
    0.68pt + st.stroke
  }
  node(
    p(x, y),
    align(center + horizon)[
      #set par(leading: 0.42em)
      #text(size: title-size, weight: "bold", fill: ink)[#title]
      #if sub != none {
        linebreak()
        text(size: sub-size, fill: muted)[#sub]
      }
      #if shape != none {
        linebreak()
        text(size: shape-size, fill: muted)[#shape]
      }
    ],
    name: name,
    shape: rect,
    corner-radius: 2.0pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: fill,
    stroke: stroke-val,
    inset: 1.1pt,
  )
}

// 数据张量胶囊：主标签为符号（粗体），副标签为形状，note 为补充公式/来源。
#let tensor(
  name,
  x,
  y,
  w,
  symbol,
  shape: none,
  note: none,
  h: 0.88,
  kind: "data",
  size: 6.1pt,
  shape-size: 5.2pt,
  note-size: 5.0pt,
) = {
  let st = palette.at(kind)
  node(
    p(x, y),
    align(center + horizon)[
      #set par(leading: 0.40em)
      #text(size: size, weight: "bold", fill: ink)[#symbol]
      #if shape != none {
        linebreak()
        text(size: shape-size, fill: muted)[#shape]
      }
      #if note != none {
        linebreak()
        text(size: note-size, fill: muted)[#note]
      }
    ],
    name: name,
    shape: rect,
    corner-radius: 5pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: st.fill,
    stroke: 0.68pt + st.stroke,
    inset: 1.4pt,
  )
}


// 4×4 注意力掩码图标：深色格表示可见的键位置，soft-prefix 列方向深浅表示存活概率权重。
// full = 双向全可见；causal = 下三角因果；key = 逐键掩码（末列被屏蔽）；
// causal-key = 因果 + 逐键掩码（末列被屏蔽，用于人类解码器前缀 PAD）；
// soft-prefix = 绝对存活概率软掩码（按列衰减）；
// causal-soft-prefix = 因果 + soft-prefix 软掩码。
#let maskgrid(kind: "full", n: 4, c: 0.060, gap: 0.010) = {
  let soft-fills = (
    rgb("#3d5568"),
    rgb("#6d8497"),
    rgb("#9fb1c0"),
    rgb("#cfd9e1"),
  )
  let cells = ()
  for r in range(n) {
    for col in range(n) {
      let active = if kind == "full" { true }
        else if kind == "causal" { r >= col }
        else if kind == "key" { col < n - 1 }
        else if kind == "causal-key" { r >= col and col < n - 1 }
        else if kind == "soft-prefix" { true }
        else if kind == "causal-soft-prefix" { r >= col }
        else { false }
      let fill = if not active {
        rgb("#eef1f4")
      } else if kind in ("soft-prefix", "causal-soft-prefix") {
        soft-fills.at(col)
      } else {
        rgb("#3d5568")
      }
      cells.push(box(
        width: c * 1cm,
        height: c * 1cm,
        fill: fill,
        stroke: if active { none } else { 0.3pt + rgb("#c3ccd6") },
      ))
    }
  }
  grid(
    columns: (c * 1cm,) * n,
    rows: (c * 1cm,) * n,
    column-gutter: gap * 1cm,
    row-gutter: gap * 1cm,
    ..cells,
  )
}

#let mask-icon(kind: "full", n: 4, c: 0.058, gap: 0.010) = align(
  center + horizon,
  maskgrid(kind: kind, n: n, c: c, gap: gap),
)

#let attn-box(
  name,
  x,
  y,
  w,
  h,
  kind: "enc",
  mask: "full",
  cross-mask: none,
  label: [Attn],
  sub: none,
  shape: none,
  mask-c: 0.056,
  label-size: 6.0pt,
  shape-size: 5.0pt,
) = {
  let st = palette.at(kind)
  let items = ()
  if mask != none {
    if cross-mask != none {
      items.push(box(stack(
        dir: ltr,
        spacing: 0.05cm,
        align(center + horizon, mask-icon(kind: mask, n: 4, c: mask-c, gap: 0.009)),
        align(center + horizon, text(size: 5.2pt, fill: muted)[$+$]),
        align(center + horizon, mask-icon(kind: cross-mask, n: 4, c: mask-c, gap: 0.009)),
      )))
    } else {
      items.push(mask-icon(kind: mask, c: mask-c))
    }
  }
  items.push(text(size: label-size, weight: "bold", fill: st.stroke)[#label])
  if sub != none {
    items.push(text(size: 5.0pt, fill: muted)[#sub])
  }
  if shape != none {
    items.push(text(size: shape-size, fill: muted, shape))
  }
  node(
    p(x, y),
    align(center + horizon, stack(
      dir: ttb,
      spacing: 0.06cm,
      ..items,
    )),
    name: name,
    shape: rect,
    corner-radius: 2.0pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: white,
    stroke: 0.68pt + st.stroke,
    inset: 0.6pt,
  )
}

// 层叠卡片表示 N 层 Transformer 块：阴影提示重复，共享关系由颜色与图例表达。
// 返回节点数组，调用处使用 `..stack-block(...)` 展开。
#let stack-block(
  name,
  x,
  y,
  w,
  h,
  title,
  kind: "enc",
  count: 2,
  mask: "full",
  cross-mask: none,
  title-size: 6.2pt,
  badge-size: 5.2pt,
  badge: none,
  shape: none,
  shape-size: 5.0pt,
  stack-offset: 0.055,
) = {
  let st = palette.at(kind)
  let nodes = ()
  for i in range(count - 1, 0, step: -1) {
    nodes.push(node(
      p(x + i * stack-offset, y + i * stack-offset),
      [],
      shape: rect,
      corner-radius: 2.5pt,
      width: w * 1cm,
      height: h * 1cm,
      fill: white,
      stroke: 0.5pt + st.stroke,
      inset: 0pt,
    ))
  }
  let badge-body = if badge != none {
    text(size: badge-size, weight: "bold", fill: st.stroke, badge)
  } else {
    text(size: badge-size, weight: "bold", fill: st.stroke)[$times #count$]
  }
  let extra = ()
  if shape != none {
    extra.push(text(size: shape-size, fill: muted, shape))
  }
  let mask-body = if cross-mask != none {
    box(stack(
      dir: ltr,
      spacing: 0.08cm,
      align(center + horizon, mask-icon(kind: mask, n: 4, c: 0.050, gap: 0.009)),
      align(center + horizon, text(size: 5.2pt, fill: muted)[$+$]),
      align(center + horizon, mask-icon(kind: cross-mask, n: 4, c: 0.050, gap: 0.009)),
    ))
  } else {
    mask-icon(kind: mask, c: 0.056, gap: 0.010)
  }
  let body = if mask != none {
    align(center + horizon, stack(
      dir: ttb,
      spacing: 0.055cm,
      mask-body,
      text(size: title-size, weight: "bold", fill: ink, title),
      badge-body,
      ..extra,
    ))
  } else {
    align(center + horizon, stack(
      dir: ttb,
      spacing: 0.05cm,
      text(size: title-size, weight: "bold", fill: ink, title),
      badge-body,
      ..extra,
    ))
  }
  nodes.push(node(
    p(x, y),
    body,
    name: name,
    shape: rect,
    corner-radius: 2.5pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: st.fill,
    stroke: 0.7pt + st.stroke,
    inset: 0.8pt,
  ))
  nodes
}

// 分组底框：浅色背景与细边框，置底图层避免遮挡组内图元。
#let frame(name, x, y, w, h, kind: "enc", dashed: false) = {
  let st = palette.at(kind)
  node(
    p(x, y),
    [],
    name: name,
    shape: rect,
    corner-radius: 4pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: st.fill,
    stroke: if dashed {
      (paint: st.stroke, thickness: 0.68pt, dash: "dashed")
    } else {
      0.62pt + st.stroke
    },
    inset: 0pt,
    layer: -1,
  )
}

// 分组标题（自动宽度，无边框）。
#let glabel(name, x, y, body, kind: "enc", size: 6.8pt) = node(
  p(x, y),
  text(size: size, weight: "bold", fill: palette.at(kind).stroke, body),
  name: name,
)

// 无边框符号标签（数据名、边注）。
#let sym(name, x, y, body, size: 5.4pt, fill: ink, weight: "bold") = node(
  p(x, y),
  text(size: size, fill: fill, weight: weight, body),
  name: name,
)

// 无边框公式小框：用于损失项等需要明确归属的短公式。
#let fbox(name, x, y, w, h, body, kind: "lat", size: 5.2pt) = {
  let st = palette.at(kind)
  node(
    p(x, y),
    text(size: size, fill: ink, body),
    name: name,
    shape: rect,
    corner-radius: 1.6pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: white,
    stroke: 0.5pt + st.stroke,
    inset: 0.5pt,
  )
}

#let plus(name, x, y, d: 0.50) = node(
  p(x, y),
  text(size: 8.2pt, fill: ink)[$+$],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  inset: 0pt,
  fill: white,
  stroke: 0.68pt + ink,
)

#let mul(name, x, y, d: 0.46) = node(
  p(x, y),
  text(size: 7.6pt, fill: ink)[$times$],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  inset: 0pt,
  fill: white,
  stroke: 0.68pt + palette.lat.stroke,
)

#let sigma-node(name, x, y, d: 0.46) = node(
  p(x, y),
  text(size: 7.6pt, fill: ink)[$sigma$],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  inset: 0pt,
  fill: white,
  stroke: 0.68pt + palette.lat.stroke,
)

#let dot(name, x, y, d: 0.08) = node(
  p(x, y),
  [],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  inset: 0pt,
  fill: ink,
  stroke: none,
)

// 边标签统一加白底，避免压在连线或卡片边框上。
#let elabel(e) = box([#e.label], inset: 0.1em, radius: 0.1em, fill: white)

// 两行边标签：主行为数据名，副行为张量形状；shape 为 none 时退化为单行。
#let tlabel(name, shape: none, name-size: 5.2pt, shape-size: 5.0pt) = align(center, stack(
  dir: ttb,
  spacing: 0.05cm,
  text(size: name-size, weight: "bold", fill: ink, name),
  ..if shape != none { (text(size: shape-size, fill: muted, shape),) } else { () },
))

// 无边框小注记，用于维度记号或损失项说明。
#let note(x, y, body, size: 5.2pt, fill: muted) = node(
  p(x, y),
  text(size: size, fill: fill, body),
)

#let subfig-head(body) = block(
  above: 0.36cm,
  below: 0.18cm,
  align(center, text(size: 9.0pt, weight: "bold", fill: ink)[#body]),
)

#let lossbox(
  name,
  x,
  y,
  w,
  h,
  title,
  sub: none,
  title-size: 5.8pt,
  sub-size: 5.0pt,
) = op(
  name, x, y, w, h, title,
  sub: sub,
  kind: "loss",
  fill: white,
  title-size: title-size,
  sub-size: sub-size,
)

// 损失输入编号徽标：损失汇总面板与来源输出共用同一编号。
#let cbadge(n, d: 0.29cm, size: 5.4pt) = box(
  width: d,
  height: d,
  radius: 50%,
  fill: ink,
  inset: 0pt,
  baseline: -0.045cm,
  align(center + horizon, text(size: size, fill: white, weight: "bold")[#n]),
)

#let lossrow(
  name,
  x,
  y,
  w,
  h,
  n,
  title,
  desc,
  title-size: 5.5pt,
  desc-size: 5.0pt,
) = {
  let st = palette.at("loss")
  node(
    p(x, y),
    align(left + horizon, stack(
      dir: ltr,
      spacing: 0.07cm,
      cbadge(n, d: 0.27cm, size: 5.0pt),
      stack(
        dir: ttb,
        spacing: 0.02cm,
        text(size: title-size, weight: "bold", fill: ink)[#title],
        text(size: desc-size, fill: muted)[#desc],
      ),
    )),
    name: name,
    shape: rect,
    corner-radius: 2pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: white,
    stroke: 0.55pt + st.stroke,
    inset: 1.6pt,
  )
}

#let line-sample(stroke-val, len: 0.42cm) = box(
  baseline: 0.04cm,
  line(length: len, stroke: stroke-val),
)

// 白底标签：压在连线上的信号名/跨面板总线上，保证文字不被线穿过。
#let tag(name, x, y, body, size: 5.2pt) = node(
  p(x, y),
  box([#text(size: size, fill: ink, body)], inset: 0.2em, radius: 1pt, fill: white),
  name: name,
  layer: 2,
)

#let chip(kind, label, text-size: 6.4pt) = box(
  width: 0.30cm,
  height: 0.20cm,
  fill: palette.at(kind).fill,
  stroke: 0.55pt + palette.at(kind).stroke,
  radius: 1pt,
) + h(0.12cm) + text(size: text-size, fill: ink)[#label]

#let tensor-chip = box(
  width: 0.42cm,
  height: 0.22cm,
  radius: 2.5pt,
  fill: palette.data.fill,
  stroke: 0.55pt + palette.data.stroke,
)

#let op-chip = box(
  width: 0.42cm,
  height: 0.22cm,
  radius: 0.8pt,
  fill: palette.data.fill,
  stroke: 0.55pt + palette.data.stroke,
)

#let mask-cell(fill, stroke: none) = box(width: 0.21cm, height: 0.21cm, fill: fill, stroke: stroke)

#let callout(name, x, y, n, d: 0.36) = node(
  p(x, y),
  text(size: 5.8pt, fill: white, weight: "bold")[#n],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  fill: ink,
  stroke: none,
  inset: 0pt,
)

#let leg-soft-prefix = box(
  box(width: 0.21cm, height: 0.21cm, fill: rgb("#3d5568"))
  + h(0.02cm)
  + box(width: 0.21cm, height: 0.21cm, fill: rgb("#6d8497"))
  + h(0.02cm)
  + box(width: 0.21cm, height: 0.21cm, fill: rgb("#9fb1c0"))
  + h(0.02cm)
  + box(width: 0.21cm, height: 0.21cm, fill: rgb("#cfd9e1")),
)

#let legend(body) = align(center, text(size: 6.4pt)[#body])

