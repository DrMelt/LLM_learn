// 将 llm_translator 的结构图汇总为一个 PDF 文件（论文风格：18cm 统一页宽、图号连续）
// 编译产物输出到 output 子目录（已加入 .gitignore），首次编译前先创建目录：
// mkdir -p llm_translator/figures/output
// typst compile --package-cache-path <可写缓存目录> llm_translator/figures/figures.typ llm_translator/figures/output/figures.pdf

#set document(title: "llm_translator 结构图")
#include "architecture.typ"
#pagebreak()
#include "blocks.typ"
