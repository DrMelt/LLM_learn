// 论文风格绘图规范：llm_translator/figures 各图共享的字体、配色、图元与图注样式。
// 依赖 @preview/fletcher:0.5.8。

#import "@preview/fletcher:0.5.8": node

#let ink = rgb("#1c2430")
#let muted = rgb("#566270")

// 统一中英文字体：英文优先、中文回退，数学公式与代码块分别保持数学与等宽字体。
#let latin-font = "New Computer Modern"
#let cjk-font = "Noto Serif CJK SC"
#let mono-font = "Liberation Mono"
#let mono-cjk-font = "Noto Sans Mono CJK SC"
#let body-font = ((name: latin-font, covers: "latin-in-cjk"), cjk-font)
#let raw-font = ((name: mono-font, covers: "latin-in-cjk"), mono-cjk-font)

// 语义配色：颜色同时编码模块类型与权重是否共享（编码器绿、解码器蓝、潜向量琥珀、先验紫）。
#let palette = (
  data: (fill: rgb("#f7f8fa"), stroke: rgb("#67727f")),
  tok: (fill: rgb("#f5f6f8"), stroke: rgb("#7a8694")),
  enc: (fill: rgb("#e9f2ec"), stroke: rgb("#2b6650")),
  dec: (fill: rgb("#e8eff8"), stroke: rgb("#2b5a87")),
  lat: (fill: rgb("#fcf4e5"), stroke: rgb("#8a5c12")),
  pri: (fill: rgb("#f3eef9"), stroke: rgb("#5c3d86")),
)

// 画布坐标（x 向右、y 向下，单位 cm），供 fletcher 物理坐标使用。
#let p(x, y) = (x * 1cm, -y * 1cm)

// 页面与图注样式；在内容块内调用，可与 #include 组合以共享图计数器。
#let figure-page(width: 18cm, margin: (x: 0.34cm, y: 0.34cm), body) = {
  set page(width: width, height: auto, margin: margin, fill: white)
  set text(
    font: body-font,
    lang: "zh",
    region: "cn",
    size: 7.2pt,
    fill: ink,
  )
  set par(justify: false, leading: 0.58em)
  set figure.caption(separator: [])
  show figure.caption: it => block(width: 100%, above: 0.66em, below: 0em)[
    #set align(left)
    #set par(justify: true, leading: 0.64em)
    #set text(size: 8.3pt, fill: ink)
    #context text(weight: "bold")[#it.supplement #counter(figure).display(it.numbering)]#h(0.55em)#it.body
  ]
  show raw: it => text(font: raw-font, size: 0.9em, fill: muted, it)
  body
}


// 操作级小方块：主标签为算子名/符号，副标签为维度映射，shape 为输出张量形状。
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
  sub-size: 4.6pt,
  shape-size: 2.9pt,
  dashed: false,
) = {
  let st = palette.at(kind)
  let stroke-val = if dashed {
    (paint: st.stroke, thickness: 0.55pt, dash: "dashed")
  } else {
    0.55pt + st.stroke
  }
  node(
    p(x, y),
    align(center + horizon)[
      #set par(leading: 0.34em)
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
    corner-radius: 1.8pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: fill,
    stroke: stroke-val,
    inset: 0.7pt,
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
  h: 0.58,
  kind: "data",
  size: 5.7pt,
  shape-size: 4.35pt,
  note-size: 2.8pt,
) = {
  let st = palette.at(kind)
  node(
    p(x, y),
    align(center + horizon)[
      #set par(leading: 0.34em)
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
    stroke: 0.55pt + st.stroke,
    inset: 1.2pt,
  )
}


// 4×4 注意力掩码图标：深色格表示可见的键位置，列方向深浅表示 soft_prefix 软权重。
// full = 双向全可见；causal = 下三角因果；key = 逐键掩码（末列被屏蔽）；
// soft-prefix = 按列衰减的软掩码；
// causal-soft-prefix = 因果掩码叠加按列衰减的 soft_prefix 软权重。
#let maskgrid(kind: "full", n: 4, c: 0.052, gap: 0.010) = {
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
        stroke: if active { none } else { 0.28pt + rgb("#c9d1d9") },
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

#let mask-icon(kind: "full", n: 4, c: 0.060, gap: 0.012) = align(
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
  label: [Attn],
  sub: none,
  shape: none,
  mask-c: 0.060,
  shape-size: 2.7pt,
) = {
  let st = palette.at(kind)
  let items = ()
  if mask != none {
    items.push(mask-icon(kind: mask, c: mask-c))
  }
  items.push(text(size: 4.95pt, weight: "bold", fill: st.stroke)[#label])
  if sub != none {
    items.push(text(size: 4.0pt, fill: muted)[#sub])
  }
  if shape != none {
    items.push(text(size: shape-size, fill: muted, shape))
  }
  node(
    p(x, y),
    align(center + horizon, stack(
      dir: ttb,
      spacing: 0.04cm,
      ..items,
    )),
    name: name,
    shape: rect,
    corner-radius: 1.8pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: white,
    stroke: 0.55pt + st.stroke,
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
  title-size: 6.0pt,
  badge-size: 4.9pt,
  badge: none,
  shape: none,
  shape-size: 3.2pt,
) = {
  let st = palette.at(kind)
  let nodes = ()
  for i in range(count - 1, 0, step: -1) {
    nodes.push(node(
      p(x + i * 0.045, y + i * 0.045),
      [],
      shape: rect,
      corner-radius: 2.0pt,
      width: w * 1cm,
      height: h * 1cm,
      fill: white,
      stroke: 0.42pt + st.stroke,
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
      spacing: 0.035cm,
      align(center + horizon, mask-icon(kind: mask, n: 4, c: 0.050, gap: 0.009)),
      align(center + horizon, text(size: 4.4pt, fill: muted)[$+$]),
      align(center + horizon, mask-icon(kind: cross-mask, n: 4, c: 0.050, gap: 0.009)),
    ))
  } else {
    mask-icon(kind: mask, c: 0.058, gap: 0.010)
  }
  let body = if mask != none {
    align(center + horizon, stack(
      dir: ttb,
      spacing: 0.030cm,
      mask-body,
      text(size: title-size, weight: "bold", fill: ink, title),
      badge-body,
      ..extra,
    ))
  } else {
    align(center + horizon, stack(
      dir: ttb,
      spacing: 0.025cm,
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
    corner-radius: 2.0pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: st.fill,
    stroke: 0.58pt + st.stroke,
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
    corner-radius: 3pt,
    width: w * 1cm,
    height: h * 1cm,
    fill: st.fill,
    stroke: if dashed {
      (paint: st.stroke, thickness: 0.55pt, dash: "dashed")
    } else {
      0.5pt + st.stroke
    },
    inset: 0pt,
    layer: -1,
  )
}

// 分组标题（自动宽度，无边框）。
#let glabel(name, x, y, body, kind: "enc", size: 6.2pt) = node(
  p(x, y),
  text(size: size, weight: "bold", fill: palette.at(kind).stroke, body),
  name: name,
)

// 无边框符号标签（数据名、边注）。
#let sym(name, x, y, body, size: 5.2pt, fill: ink, weight: "bold") = node(
  p(x, y),
  text(size: size, fill: fill, weight: weight, body),
  name: name,
)

#let plus(name, x, y, d: 0.34) = node(
  p(x, y),
  text(size: 7.0pt, fill: ink)[$+$],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  inset: 0pt,
  fill: white,
  stroke: 0.58pt + ink,
)

#let mul(name, x, y, d: 0.34) = node(
  p(x, y),
  text(size: 6.6pt, fill: ink)[$times$],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  inset: 0pt,
  fill: white,
  stroke: 0.58pt + palette.lat.stroke,
)

#let sigma-node(name, x, y, d: 0.34) = node(
  p(x, y),
  text(size: 6.6pt, fill: ink)[$sigma$],
  name: name,
  shape: circle,
  width: d * 1cm,
  height: d * 1cm,
  inset: 0pt,
  fill: white,
  stroke: 0.58pt + palette.lat.stroke,
)


#let dot(name, x, y, d: 0.075) = node(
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
#let tlabel(name, shape: none, name-size: 4.3pt, shape-size: 3.3pt) = align(center, stack(
  dir: ttb,
  spacing: 0.015cm,
  text(size: name-size, weight: "bold", fill: ink, name),
  ..if shape != none { (text(size: shape-size, fill: muted, shape),) } else { () },
))

// 无边框小注记，用于维度记号或损失项说明。
#let note(x, y, body, size: 2.9pt, fill: muted) = node(
  p(x, y),
  text(size: size, fill: fill, body),
)

#let subfig-head(body) = block(
  above: 0.3cm,
  below: 0.1cm,
  align(center, text(size: 7.9pt, weight: "bold", fill: ink)[#body]),
)

#let chip(kind, label) = box(
  width: 0.26cm,
  height: 0.17cm,
  fill: palette.at(kind).fill,
  stroke: 0.45pt + palette.at(kind).stroke,
  radius: 0.8pt,
) + h(0.14cm) + text(size: 6.05pt, fill: ink)[#label]

#let legend(body) = align(center, text(size: 6.05pt)[#body])

