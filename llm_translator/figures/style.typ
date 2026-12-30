// 论文风格绘图规范：llm_translator/figures 各图共享的字体、配色、图元与图注样式。
// 依赖 @preview/fletcher:0.5.8。
// 排版约定：节点尺寸由内容测量决定，位置通过锚点相对关系（右邻/下方/留白参考）表达，
// 分组框用 enclose 自动包裹子节点，尽量不写绝对坐标。可读性约定：算子/张量主标签 >= 5.6pt，
// 副标签与边标签 >= 5pt，图注 9pt。

#import "@preview/fletcher:0.5.8": diagram, node
#import "@preview/fletcher:0.5.8": edge as fletcher-edge

// 显式锚点连接时关闭 fletcher 的自动吸附，避免折线拐点被就近节点吸走导致退化。
#let edge(..args) = {
  let named = args.named()
  let pos = args.pos()
  fletcher-edge(..pos, ..((snap-to: (none, none)) + named))
}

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

// ============================================================
// 排版原语：锚点相对定位
// ============================================================
// 以节点锚点为基准的相对放置描述，由 resolve-pos 结合实际尺寸换算为 fletcher 坐标。
// 规则：节点位置只引用普通节点（label）的锚点；enclose/bounds 节点只在连线与分组框中使用，
// 以免 fletcher 在 enclose 节点解析前返回零锚点导致位置漂移。
#let anchor-of(ref, side) = (name: str(ref), anchor: side)

#let right-of(ref, gap: 0.30cm) = (kind: "east", ref: ref, gap: gap)
#let left-of(ref, gap: 0.30cm) = (kind: "west", ref: ref, gap: gap)
#let below(ref, gap: 0.26cm, align: "center") = (kind: "south", ref: ref, gap: gap, align: align)
#let above(ref, gap: 0.26cm, align: "center") = (kind: "north", ref: ref, gap: gap, align: align)

// 从某节点锚点出发的微调位置（用于轨道、拐点、分组标题等）。
// 返回可直接作为 fletcher 坐标使用的 (rel: ..., to: ...) 字典。
#let at-anchor(ref, side: "center", dx: 0cm, dy: 0cm) = (
  rel: (dx, dy),
  to: anchor-of(ref, side),
)

// 位于 clear-ref 下方 gap，同时水平方向与 align-ref 的 side 对齐。
// 注意：fletcher 的 enclose 节点锚点在其解析前不可用，因此 clear-ref 与 align-ref
// 均应指向普通节点（label），不要传 bounds/group-frame 节点名。
#let below-clearing(clear-ref, align-ref, side: "west", gap: 0.40cm) = (
  kind: "below-clearing",
  clear: clear-ref,
  align: align-ref,
  side: side,
  gap: gap,
)

// 两锚点之间按比例取点（cetz lerp 坐标），用于求一行节点的水平中点。
#let point-between(a, b, ratio: 50%) = (
  anchor-of(a, "center"),
  ratio,
  anchor-of(b, "center"),
)

// 位于任意点下方 gap 的放置描述。
#let below-point(point, gap: 0.30cm) = (kind: "below-point", point: point, gap: gap)

#let resolve-pos(spec, w, h) = {
  if type(spec) == dictionary and spec.at("kind", default: none) == "below-point" {
    return (rel: (0cm, -(spec.gap + h / 2)), to: spec.point)
  }
  if type(spec) != dictionary or "kind" not in spec { return spec }
  let kind = spec.kind
  if kind == "raw" { return spec.pos }
  if kind == "below-clearing" {
    let x-part = if spec.side == "west" { anchor-of(spec.align, "west") }
      else if spec.side == "east" { anchor-of(spec.align, "east") }
      else { anchor-of(spec.align, "center") }
    let base = (x-part, "|-", anchor-of(spec.clear, "south"))
    let dx = if spec.side == "west" { w / 2 }
      else if spec.side == "east" { -w / 2 }
      else { 0cm }
    return (rel: (dx, -(spec.gap + h / 2)), to: base)
  }
  let ref = spec.ref
  let gap = spec.gap
  if kind == "east" { return (rel: (gap + w / 2, 0cm), to: anchor-of(ref, "east")) }
  if kind == "west" { return (rel: (-(gap + w / 2), 0cm), to: anchor-of(ref, "west")) }
  if kind == "south" {
    let al = spec.at("align", default: "center")
    if al == "west" { return (rel: (w / 2, -(gap + h / 2)), to: anchor-of(ref, "south-west")) }
    if al == "east" { return (rel: (-w / 2, -(gap + h / 2)), to: anchor-of(ref, "south-east")) }
    return (rel: (0cm, -(gap + h / 2)), to: anchor-of(ref, "south"))
  }
  if kind == "north" {
    let al = spec.at("align", default: "center")
    if al == "west" { return (rel: (w / 2, gap + h / 2), to: anchor-of(ref, "north-west")) }
    if al == "east" { return (rel: (-w / 2, gap + h / 2), to: anchor-of(ref, "north-east")) }
    return (rel: (0cm, gap + h / 2), to: anchor-of(ref, "north"))
  }
  panic("unknown placement kind: " + str(kind))
}

#let _measured(body, inset, min-w: 0cm, min-h: 0cm) = {
  let m = measure(box(body))
  (
    w: calc.max(min-w, m.width + 2 * inset),
    h: calc.max(min-h, m.height + 2 * inset),
  )
}

// ============================================================
// 页面与图注
// ============================================================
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

// ============================================================
// 节点图元（内容测量，自动尺寸）
// ============================================================
// 操作级方块：主标签为算子名/符号，副标签为维度映射；shape 为可选第三行。
#let op(
  name,
  pos,
  title,
  sub: none,
  shape: none,
  kind: "data",
  fill: white,
  title-size: 5.8pt,
  sub-size: 5.0pt,
  shape-size: 4.9pt,
  inset: 2.6pt,
  min-w: 0cm,
  min-h: 0.76cm,
  corner-radius: 2pt,
  dashed: false,
) = {
  let st = palette.at(kind)
  let body = {
    set par(leading: 0.42em)
    text(size: title-size, weight: "bold", fill: ink)[#title]
    if sub != none {
      linebreak()
      text(size: sub-size, fill: muted)[#sub]
    }
    if shape != none {
      linebreak()
      text(size: shape-size, fill: muted)[#shape]
    }
  }
  let sz = _measured(body, inset, min-w: min-w, min-h: min-h)
  node(
    resolve-pos(pos, sz.w, sz.h),
    align(center + horizon, body),
    name: name,
    shape: rect,
    corner-radius: corner-radius,
    width: sz.w,
    height: sz.h,
    fill: fill,
    stroke: if dashed {
      (paint: st.stroke, thickness: 0.65pt, dash: "dashed")
    } else {
      0.68pt + st.stroke
    },
    inset: 0pt,
  )
}

// 数据张量胶囊：主标签为符号（粗体），副标签为形状，note 为补充公式/来源。
#let tensor(
  name,
  pos,
  symbol,
  shape: none,
  note: none,
  kind: "data",
  size: 6.2pt,
  shape-size: 5.0pt,
  note-size: 4.8pt,
  inset: 3pt,
  min-w: 0cm,
  min-h: 0.72cm,
) = {
  let st = palette.at(kind)
  let body = {
    set par(leading: 0.40em)
    text(size: size, weight: "bold", fill: ink)[#symbol]
    if shape != none {
      linebreak()
      text(size: shape-size, fill: muted)[#shape]
    }
    if note != none {
      linebreak()
      text(size: note-size, fill: muted)[#note]
    }
  }
  let sz = _measured(body, inset, min-w: min-w, min-h: min-h)
  node(
    resolve-pos(pos, sz.w, sz.h),
    align(center + horizon, body),
    name: name,
    shape: rect,
    corner-radius: 5pt,
    width: sz.w,
    height: sz.h,
    fill: st.fill,
    stroke: 0.68pt + st.stroke,
    inset: 0pt,
  )
}

// 4×4 注意力掩码图标：深色格表示可见的键位置，soft-prefix 列方向深浅表示存活概率权重。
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
        else if kind == "hard-prefix" { col < n / 2 }
        else if kind == "dual-prefix" { true }
        else { false }
      let fill = if kind == "hard-prefix" {
        if col < n / 2 { rgb("#3d5568") } else { rgb("#eef1f4") }
      } else if not active {
        rgb("#eef1f4")
      } else if kind == "dual-prefix" {
        // 硬前缀 + 软反向：左半硬前缀（实心），右半软权重（渐变）
        if col < n / 2 { rgb("#3d5568") } else { soft-fills.at(col) }
      } else if kind in ("soft-prefix", "causal-soft-prefix") {
        soft-fills.at(col)
      } else {
        rgb("#3d5568")
      }
      cells.push(box(
        width: c * 1cm,
        height: c * 1cm,
        fill: fill,
        stroke: if active or kind == "hard-prefix" { none } else { 0.3pt + rgb("#c3ccd6") },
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

// 注意力方块：掩码图标 + 算子名 + 可选副标签/形状。
#let attn-box(
  name,
  pos,
  kind: "enc",
  mask: "full",
  cross-mask: none,
  label: [Attn],
  sub: none,
  shape: none,
  mask-c: 0.056,
  label-size: 5.9pt,
  shape-size: 4.9pt,
  inset: 3pt,
  min-w: 0cm,
  min-h: 0.76cm,
) = {
  let st = palette.at(kind)
  let items = ()
  if mask != none {
    if cross-mask != none {
      items.push(box(stack(
        dir: ltr,
        spacing: 0.05cm,
        align(center + horizon, mask-icon(kind: mask, n: 4, c: mask-c, gap: 0.009)),
        align(center + horizon, text(size: 5.0pt, fill: muted)[$+$]),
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
  let body = stack(dir: ttb, spacing: 0.055cm, ..items)
  let sz = _measured(body, inset, min-w: min-w, min-h: min-h)
  node(
    resolve-pos(pos, sz.w, sz.h),
    align(center + horizon, body),
    name: name,
    shape: rect,
    corner-radius: 2pt,
    width: sz.w,
    height: sz.h,
    fill: white,
    stroke: 0.68pt + st.stroke,
    inset: 0pt,
  )
}

// 单卡片表示 N 层 Transformer 块：重复次数仅由 × N 徽标表达，不绘制层叠阴影卡片。
// 返回节点数组，调用处使用 `..stack-block(...)` 展开。
#let stack-block(
  name,
  pos,
  title,
  kind: "enc",
  count: 2,
  mask: "full",
  cross-mask: none,
  title-size: 5.8pt,
  badge-size: 5.0pt,
  badge: none,
  shape: none,
  shape-size: 4.9pt,
  inset: 3pt,
  min-w: 0cm,
  min-h: 0cm,
  corner-radius: 2.5pt,
) = {
  let st = palette.at(kind)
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
      align(center + horizon, text(size: 5.0pt, fill: muted)[$+$]),
      align(center + horizon, mask-icon(kind: cross-mask, n: 4, c: 0.050, gap: 0.009)),
    ))
  } else {
    mask-icon(kind: mask, c: 0.056, gap: 0.010)
  }
  let body = if mask != none {
    stack(
      dir: ttb,
      spacing: 0.050cm,
      mask-body,
      text(size: title-size, weight: "bold", fill: ink, title),
      badge-body,
      ..extra,
    )
  } else {
    stack(
      dir: ttb,
      spacing: 0.045cm,
      text(size: title-size, weight: "bold", fill: ink, title),
      badge-body,
      ..extra,
    )
  }
  let sz = _measured(body, inset, min-w: min-w, min-h: min-h)
  let main-node = node(
    resolve-pos(pos, sz.w, sz.h),
    align(center + horizon, body),
    name: name,
    shape: rect,
    corner-radius: corner-radius,
    width: sz.w,
    height: sz.h,
    fill: st.fill,
    stroke: 0.7pt + st.stroke,
    inset: 0pt,
    layer: 0,
  )
  (main-node,)
}

// 不可见边界节点：仅用于为区块提供统一的锚点（不绘制）。
#let bounds(name, children) = node(
  enclose: children,
  inset: 0pt,
  shape: rect,
  fill: none,
  stroke: none,
  name: name,
)

// 分组底框：用 enclose 自动包裹子节点与标题，不依赖绝对坐标。
// 标题默认按 title-ref（子节点 label，缺省为首个子节点）的锚点定位；
// 返回节点数组，调用处使用 `..group-frame(...)` 展开。
#let group-frame(
  name,
  children,
  title: none,
  title-ref: none,
  title-align: "center",
  title-gap: 0.050cm,
  title-size: 6.0pt,
  kind: "enc",
  dashed: false,
  inset: 0.085cm,
  fill: none,
  layer: -2,
) = {
  let st = palette.at(kind)
  let res = ()
  let enclosed = children
  if title != none {
    let ref = if title-ref == none { children.at(0) } else { title-ref }
    // 标题骑在分组框上边线（白底断线），框外上方保持净空供走线。
    let tbody = box(
      inset: (x: 0.08cm, y: 0.01cm),
      fill: white,
      text(size: title-size, weight: "bold", fill: st.stroke)[#title],
    )
    let tm = measure(tbody)
    let tname = name + "-title"
    let tpos = if title-align == "west" {
      (rel: (tm.width / 2 + 0.10cm, inset), to: anchor-of(ref, "north-west"))
    } else {
      (rel: (0cm, inset), to: anchor-of(ref, "north"))
    }
    res.push(node(
      tpos,
      align(center + horizon, tbody),
      name: tname,
      shape: rect,
      width: tm.width,
      height: tm.height,
      inset: 0pt,
      fill: none,
      stroke: none,
      layer: 1,
    ))
  }
  res.push(node(
    enclose: enclosed,
    inset: inset,
    shape: rect,
    corner-radius: 3pt,
    fill: if fill == none { st.fill } else { fill },
    stroke: if dashed {
      (paint: st.stroke, thickness: 0.65pt, dash: "dashed")
    } else {
      0.62pt + st.stroke
    },
    layer: layer,
    name: name,
  ))
  res
}

// 无边框符号/注记节点，位置可相对锚点。
#let note(name, pos, body, size: 5.0pt, fill: muted, weight: "regular") = {
  let b = text(size: size, fill: fill, weight: weight, body)
  let m = measure(box(b))
  node(resolve-pos(pos, m.width, m.height), b, name: name, width: m.width, height: m.height, inset: 0pt, stroke: none, fill: none)
}

#let plus(name, pos, d: 0.44cm) = node(
  resolve-pos(pos, d, d),
  text(size: 8.0pt, fill: ink)[$+$],
  name: name,
  shape: circle,
  width: d,
  height: d,
  inset: 0pt,
  fill: white,
  stroke: 0.68pt + ink,
)

#let mul(name, pos, d: 0.42cm) = node(
  resolve-pos(pos, d, d),
  text(size: 7.4pt, fill: ink)[$times$],
  name: name,
  shape: circle,
  width: d,
  height: d,
  inset: 0pt,
  fill: white,
  stroke: 0.68pt + palette.lat.stroke,
)

#let sigma-node(name, pos, d: 0.42cm) = node(
  resolve-pos(pos, d, d),
  text(size: 7.4pt, fill: ink)[$sigma$],
  name: name,
  shape: circle,
  width: d,
  height: d,
  inset: 0pt,
  fill: white,
  stroke: 0.68pt + palette.lat.stroke,
)

#let dot(name, pos, d: 0.08cm) = node(
  pos,
  [],
  name: name,
  shape: circle,
  width: d,
  height: d,
  inset: 0pt,
  fill: ink,
  stroke: none,
)

// 边标签统一加白底，避免压在连线或卡片边框上。
#let elabel(e) = box([#e.label], inset: 0.1em, radius: 0.1em, fill: white)

// 两行边标签：主行为数据名，副行为张量形状；shape 为 none 时退化为单行。
#let tlabel(name, shape: none, name-size: 5.0pt, shape-size: 4.8pt) = align(center, stack(
  dir: ttb,
  spacing: 0.04cm,
  text(size: name-size, weight: "bold", fill: ink, name),
  ..if shape != none { (text(size: shape-size, fill: muted, shape),) } else { () },
))

#let subfig-head(body) = block(
  above: 0.32cm,
  below: 0.16cm,
  align(center, text(size: 9.0pt, weight: "bold", fill: ink)[#body]),
)

#let lossbox(
  name,
  pos,
  title,
  sub: none,
  title-size: 5.8pt,
  sub-size: 5.0pt,
  min-w: 0cm,
  min-h: 0.76cm,
) = op(
  name, pos, title,
  sub: sub,
  kind: "loss",
  fill: white,
  title-size: title-size,
  sub-size: sub-size,
  min-w: min-w,
  min-h: min-h,
)

// 损失输入编号徽标：损失汇总面板与来源输出共用同一编号。
#let cbadge(n, d: 0.27cm, size: 5.0pt) = box(
  width: d,
  height: d,
  radius: 50%,
  fill: ink,
  inset: 0pt,
  baseline: -0.04cm,
  align(center + horizon, text(size: size, fill: white, weight: "bold")[#n]),
)

#let lossrow(
  name,
  pos,
  n,
  title,
  desc,
  title-size: 5.5pt,
  desc-size: 5.0pt,
  inset: 2.6pt,
  min-w: 0cm,
  min-h: 0.74cm,
) = {
  let st = palette.at("loss")
  let body = align(left + horizon, stack(
    dir: ltr,
    spacing: 0.07cm,
    cbadge(n),
    stack(
      dir: ttb,
      spacing: 0.02cm,
      text(size: title-size, weight: "bold", fill: ink)[#title],
      text(size: desc-size, fill: muted)[#desc],
    ),
  ))
  let sz = _measured(body, inset, min-w: min-w, min-h: min-h)
  node(
    resolve-pos(pos, sz.w, sz.h),
    body,
    name: name,
    shape: rect,
    corner-radius: 2pt,
    width: sz.w,
    height: sz.h,
    fill: white,
    stroke: 0.55pt + st.stroke,
    inset: inset,
  )
}

#let line-sample(stroke-val, len: 0.42cm) = box(
  baseline: 0.04cm,
  line(length: len, stroke: stroke-val),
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

#let leg-soft-prefix = box(
  box(width: 0.21cm, height: 0.21cm, fill: rgb("#3d5568"))
  + h(0.02cm)
  + box(width: 0.21cm, height: 0.21cm, fill: rgb("#6d8497"))
  + h(0.02cm)
  + box(width: 0.21cm, height: 0.21cm, fill: rgb("#9fb1c0"))
  + h(0.02cm)
  + box(width: 0.21cm, height: 0.21cm, fill: rgb("#cfd9e1")),
)

#let legend(body) = align(center, text(size: 6.8pt)[#body])

// 图例色片：仅色块，无描边，避免与节点描边语义混淆。
#let chip-swatch(kind) = box(
  width: 0.30cm,
  height: 0.20cm,
  fill: palette.at(kind).fill,
  radius: 1pt,
  baseline: -0.045cm,
)

// 单节点 FFN：内部 Linear→SiLU→Linear 为标准件，交由图注说明，图内只保留拓扑。
#let ffn-node(name, pos, kind, sub, title-size: 6.0pt, sub-size: 5.2pt, min-h: 0.74cm) = op(
  name, pos, [FFN],
  sub: sub,
  kind: kind,
  title-size: title-size,
  sub-size: sub-size,
  min-h: min-h,
)

// 统一的流程图画布：包裹 context 让节点函数可用 measure 做内容测量，
// 并集中设定正交连线、箭头、边标签的默认样式。
#let flow-diagram(make-body, mark-scale: 62%, label-size: 5.0pt, render: none) = context diagram(
  edge-corner-radius: 2.5pt,
  edge-stroke: flow-stroke,
  mark-scale: mark-scale,
  label-size: label-size,
  label-wrapper: elabel,
  ..if render != none { (render: render,) } else { () },
  ..make-body(),
)

// 轨道辅助：以参考节点边缘为基准的横向走线坐标，配合直角折线使用。
#let lane-below(ref, offset: 0.32cm) = (rel: (0cm, -offset), to: anchor-of(ref, "south"))
#let lane-above(ref, offset: 0.32cm) = (rel: (0cm, offset), to: anchor-of(ref, "north"))

// 锚点 -> 水平轨道 -> 锚点的直角折线（轨道 y 由 lane 指定）。
#let via-lane(from, to, lane, mark: "->", ..style) = {
  let c1 = (from, "|-", lane)
  let c2 = (lane, "-|", to)
  edge(from, c1, c2, to, mark, ..style)
}
