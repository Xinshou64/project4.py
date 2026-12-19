# Project 4 · NumPy 图文编码与检索

用 NumPy 实现 OpenCLIP ViT-B-32 的前向计算。在同一个候选库里，输入英文描述可以检索图片，输入图片可以找出最匹配的英文图注和新闻标题。项目使用课程提供的微调权重，在 CPU 上即可运行，无需训练。

| 检索方向 | 输入 | 排名第一的结果 | 余弦相似度 |
| --- | --- | --- | ---: |
| 文搜图 | `ice cream in a bowl` | <img src="demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg" width="180" alt="检索到的碗装冰淇淋"> | 0.7572 |
| 图搜文 | <img src="demo_data/images/n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg" width="180" alt="查询图片中的 1948 年 Tucker 48 汽车"> | *Weekend Auto Calendar: Pebble, Pebble Everywhere* | 0.7899 |

## 快速开始

需要 Python 3.9 或更高版本、NumPy 和 Pillow。以下命令在项目根目录运行。

**1. 安装依赖**

```bash
python -m pip install -r requirements.txt
```

**2. 放置模型权重**

从课程发放的 **Project 4 学生包** 中取出 `openclip.npz`（约 613 MB），放到与 `test.py` 同级的目录。该文件未纳入 Git，包含图像参数、文本参数和分词所需的 BPE 合并规则。Project 1 的权重仅包含图像参数，无法用于本项目。

**3. 准备参考数据并运行检查**

从同一份课程包中复制 `demo_data/reference.npz` 和 `demo_data/restore_sources/reference.npz`，保留相对路径。前者供 `--check` 对照测试使用，后者供 `demo_data/rebuild.py` 恢复数据使用。仅做图文检索时可跳过这一步。

```bash
python -B test.py --check
```

准备好权重、依赖和 `demo_data/` 后，检索与检查均可离线运行。

## 使用方法

### 文本检索图片

```bash
python -B test.py --text "ice cream in a bowl" --output results
```

终端输出最佳匹配图片的路径。加上 `--output results` 后，程序会在 `results/text/` 中保存图片 `01.jpg`、图注与标题 `01.txt`，以及包含相似度、文章编号和来源链接的 `results.json`。

### 图片检索文本

```bash
python -B test.py --image "demo_data/images/n24_013f8125-c120-525a-89c1-e12d6ae07bc6.jpg"
```

终端输出匹配记录的 `caption` 和 `headline`。可将示例路径替换为自己的图片路径。加上 `--output results` 后，匹配记录会保存到 `results/image/`。

### 连续查询

```bash
python -B test.py --interactive
```

模型和候选库只需加载一次。直接输入文本或粘贴本地图片路径即可查询，也可用 `text:` 或 `image:` 指定输入类型。输入 `q` 退出。

## 实现思路

| 模块 | 主要计算 | 输入与输出 |
| --- | --- | --- |
| 图像编码 | 复用 Project 1 的图像编码器。将图片分为 49 个图块，加入 CLS 和位置编码，经过 12 层 Transformer 后提取 CLS 特征 | `[N, 3, 224, 224] → [N, 512]` |
| 文本编码 | 经过 12 层因果 Transformer，提取每段文字第一个 EOT（编号 49407）所在位置的特征并投影 | `[M, 77] → [M, 512]` |
| 图文相似度 | 两侧向量均已归一化，直接计算 `images @ texts.T` | `[N, 512] @ [512, M] → [N, M]` |
| 对称对比损失 | 对按顺序配对的图文计算缩放分数，分别计算图搜文与文搜图的交叉熵，取两个方向的平均值 | `[B, B] → 标量` |

其中 `N` 是图片数，`M` 是文本数，`B` 是成对样本数。相似度矩阵的每一行对应一张图片，每一列对应一段文字。图搜文在指定行中找最大值，文搜图在指定列中找最大值。

## 测试结果

在 Windows、Python 3.14.0、NumPy 2.5.4 和 Pillow 13.0.0 环境下运行 `python -B test.py --check`，结果如下。

| 检查项 | 实测结果 |
| --- | --- |
| 文本分词 | 与参考 token 编号逐项一致 |
| 图像与文本向量 | 均通过 FP32 参考值对比，`rtol=5e-4`，`atol=5e-5` |
| 对称 CLIP 损失 | `1.29219425e-05`，有限且非负 |
| 文搜图 | 5/5 首位命中 |
| 图搜文 | 5/5 首位命中 |

**10/10 仅表示通过课程提供的十个精选案例。** 演示库只有 10 个候选，无法据此推断完整数据集的准确率。程序始终返回当前候选中得分最高的一项。例如，查询 `a basketball player` 时，得分最高的是汽车图片（0.5480），与查询内容不符。

## 文件说明

| 路径 | 用途 |
| --- | --- |
| `test.py` | 命令行入口、检索结果导出与参考检查 |
| `image_encoder.py`、`text_encoder.py` | 图像与文本编码器 |
| `clip.py` | 加载模型、计算相似度和对称损失、排序 |
| `preprocess_image.py`、`preprocess_text.py` | 图片缩放与标准化、文本分词与补齐 |
| `helpers.py` | 归一化、激活函数和注意力计算辅助函数 |
| `requirements.txt` | Python 依赖版本要求 |
| [`demo_data/`](demo_data/README.md) | 演示图片、案例和恢复说明，参考向量需从课程包补齐 |
| `openclip.npz` | 本地模型权重，需从课程包单独获取 |

演示图片、图注及参考数据来自课程发放包。各条记录的原文链接和图片来源见 [演示数据表](demo_data/data.csv)。根目录下包含 20,000 条记录的原始 `data.csv` 不参与演示检索与检查。
