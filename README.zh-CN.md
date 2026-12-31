# 通信神经假体动态时间线 (`communication-neuroprostheses-timeline`)

[English (`README.md`)](README.md) | **简体中文**

面向瘫痪患者的皮层内（Intracortical）与皮层脑电（ECoG）**通信神经假体开放动态基准与时间线**（涵盖**语音解码 Speech**、**打字 Typing** 与**手写 Handwriting** 三大模态，收录 2021 年至今的代表性研究与临床进展，每周自动巡检更新）。

> **本项目为 we-linking 公司成果。** 本仓库全部内容采用 **CC BY-NC 4.0**（知识共享 署名-非商业性使用 4.0 国际）协议授权：注明 we-linking 署名后可用于**学术研究及其他非商业用途**；未经 we-linking 事先书面许可，禁止任何商业使用（详见[许可与署名](#4-许可与署名)）。

![Living Timeline of Communication Neuroprostheses](communication_neuroprostheses_timeline.png)

- **矢量 PDF（内嵌 TrueType Type-42 字体）**：[`communication_neuroprostheses_timeline.pdf`](communication_neuroprostheses_timeline.pdf)
- **交互式 HTML 版（单文件、零依赖、界面为全英文）**：[`communication_neuroprostheses_timeline.html`](communication_neuroprostheses_timeline.html) — **在线地址 <https://physics-lee.github.io/communication-neuroprostheses-timeline/>**（GitHub Pages）。点击图内图例或筛选 chips 即可按任意维度切换研究显示（数据可用性含预印本/再分析、证据层级、B2V 语音 vs. B2T 文本、实时 vs. 离线、电极类型、言语能力、任务范式、模态轨道、跨被试 vs. 逐被试模型，另支持自由文本搜索）。其中 **解码输出与任务范式各只提供两个选项**；记录为 `both`（两者兼具）的研究在任一选项开启时保持可见。提供三种排版模式（默认 **Reflow 紧凑重排**、**Dim 淡出**、**Hide 原位隐藏**）；首次加载以及进入时间轴全屏（按钮或 `F` 键）时，各研究的标记、引线与卡片会按年份从左到右依次生成播放一次入场动画（系统开启"减少动态效果"时自动跳过）；队列计数（`n = … unique participants`）实时联动。在时间轴下方依次内嵌交互式 Table 1 受试者总表（全队列 21 名受试者，按四个证据层级分组——**同行评审论文 / 预印本 / 会议摘要 / 新闻报道**，支持点击按受试者筛选）与交互式基准概览 SVG（图 2 Panels a–g：36 项通信神经假体研究词表规模漏斗、8 项开源研究的公开句子数、在线词错率与在线通信速度，以及 6 篇脑转文本论文的原始论文预 LM PER/CER 与后 LM WER 相图），其下方依次为选中研究详情卡（`SELECTED STUDY`）、研究卡片列表（`Study cards`），以及页面底部的开源数据汇总表（**Open Data**，同一张表分三组：图 1 各项开源研究的模态、n、病因、wpm（cpm 按 5 cpm = 1 wpm 换算）、WER、词表、数据集 GB 体量与链接（该组行可点击，与时间线卡片联动：点击即选中该研究并联动高亮，被筛选器隐藏时行自动变淡）；图 1 之外的 BrainGate 伴随开源数据集；以及姊妹论文 Table 4 的开源多被试打字语料——Brain2Qwerty（HF）与 emg2qwerty（S3））；点击时间轴卡片或基准柱状图任一柱体即可联动高亮并展开该研究的独立详情卡，完整汇报 6 个图例维度、证据层级、模型范围、受试者信息与四项结构化指标（`vocab_size` 词库大小、`sentences` 数据量、`wer` 词错率、`speed` 速度），并附论文 / 数据集 DOI 直达链接。研究计数按**论文篇数**计（40；Levin et al., 2026 在 speech 与 handwriting 各保留一卡，故渲染 41 张卡片）。时间线默认使用 **Reflow 紧凑重排**，关闭 `reanalysis`（再分析）和 `company news`（公司新闻），显示 40 篇中的 25 篇。点击 Reset 可恢复此视图，开启两项即可显示全部 40 篇。
- **结构化数据集（YAML 主数据源 + 自动同步 JSON）**：[`studies.yaml`](studies.yaml) · [`studies.json`](studies.json)（研究卡片，含 `data_gb` 数据集体量；及 `open_datasets` 开源数据表条目）；[`participants.yaml`](participants.yaml) · [`participants.json`](participants.json)（受试者队列，Table 1）
- **独立排版与校验引擎**：[`render_timeline.py`](render_timeline.py)
- **每周文献与预印本自动巡检脚本**：[`weekly_patrol.py`](weekly_patrol.py)
- **自动化 CI/CD 工作流**：[`.github/workflows/weekly_update.yml`](.github/workflows/weekly_update.yml)
- **AI 协作者与维护者指南**：[`AGENTS.md`](AGENTS.md)

---

## 1. 视觉编码规范（6 个正交维度 + 4 项结构化指标）

[`studies.yaml`](studies.yaml) 中的每个条目均在**六个正交视觉维度**及**四项结构化 `metrics` 指标**（`vocab_size`、`sentences`、`wer`、`speed`）上进行编码，并在渲染前通过程序化校验：

| 维度 | `studies.yaml` 字段 | 视觉编码方式 | 允许取值 |
|---|---|---|---|
| **1. 数据可用性** | `data_availability` | 标记点颜色 + 轨道垂直位置（`open` 直接落在时间轨道线上；其余类别向各自标签侧悬挂 `0.52` 单位） | `open`（`#00A087` 青绿）· `on_request`（`#c07f00` 琥珀黄）· `closed`（`#cc3324` 红）· `preprint`（`#7F7F7F` 灰）· `reanalysis`（`#7B3294` 紫） |
| **2. 解码模式** | `decoding_mode` | 标记点填充样式 | `online`（实心填充 = 实时闭环受试者演示）· `offline`（空心白底配粗彩环 = 离线分析 / 重分析） |
| **3. 电极类型** | `electrode` | 标记点几何形状 | `ecog`（`o` 圆形）· `utah`（`s` 正方形）· `thin_film`（`h` 六边形，柔性聚合物皮层内探针，如 Neuralink N1、阶梯医疗超柔性电极）· `microwire`（`v` 倒三角形，如 Paradromics Connexus） |
| **4. 言语能力** | `participants` 后缀 | 受试者编号后的三角形后缀 | `▲` = 具备自然发声能力的受试者 · `△` = 言语瘫痪受试者（构音障碍 / 失语 / 闭锁综合征） |
| **5. 任务范式** | `task_instruction` | 第 1 行（文献引用行）末尾菱形后缀 | `inner`（`◆` 内部言语 / 默念）· `intended`（`◇` 尝试发声 / 口型 / 意图运动）· `both`（`◆/◇` 两种范式均进行了验证） |
| **6. 解码输出** | `decoded_output` | 第 2 行（方法简述后）末尾五边形后缀 | `voice`（`⬟` 直接神经到语音合成）· `text`（`⬠` 脑到文本解码，含可选的解码文本 TTS 朗读）· `both`（`⬟/⬠` 两种输出均进行了演示） |

### 证据层级（`evidence_tier`，2026-11-30）
除六个视觉维度外，每项研究还携带一个经程序化校验的（非视觉）分类字段 `evidence_tier`，标注其发表载体的可引用性——与姊妹论文仓库 Table 1 的分组规则同步：

| 层级 | 允许取值 | 含义 |
|---|---|---|
| **同行评审论文** | `peer` | 同行评审期刊论文，**或同行评审会议论文集**（NeurIPS、Interspeech、ICLR、UAI） |
| **预印本** | `preprint` | bioRxiv / medRxiv / arXiv 预印本 |
| **会议摘要** | `abstract` | 仅为会议摘要（如 Pouratian et al., 2026，*Muscle Nerve* S101） |
| **新闻报道** | `news` | 公司 / 机构官方公告（尚无论文；用 `url:` 而非 `doi:`） |

在交互式 HTML 中，该字段驱动 `Evidence tier` 筛选 chips 与各研究卡片的元信息行；Table 1 则按**报道该受试者的最强层级**（peer > preprint > abstract > news）将 21 名受试者分为四组。开启 `reanalysis` 并保持 `company news` 关闭，即可查看与姊妹论文仓库 Figure 1 一致的视图（38 张卡片、18 名入图受试者）。

### 星标研究（`★`）
满足全部四项星标判据——**在线（闭环）解码**、**词表 > 71.4k** 词形、**解码速度 > 10 wpm**、**WER < 12.8%**——的研究，其引用名前缀 `★`（2026-12-18 调整；2026-12-16 曾短暂使用 10% 门槛，更早还要求开源数据与言语瘫痪受试者）。当前共六篇：**Fan et al., 2023**（T5）、**Card et al., 2024**（T15）、**Jude et al., 2026a**（T17/T18）、**Card et al., 2026**（T15）、**Pouratian et al., 2026**（V1/V2/V3）、**Fogg et al., 2026**（T12–T22；其卡片现已带上 48–64 wpm 的速度，按预印本 Table S1 闭环会话逐受试者聚合）。论文中的各项指标均按受试者给出，因此入选集合按此直接应用（如 Jude et al., 2026a 依 T18 的 WER 3.4% 入选——T17 的 12.5% 同样达标）。判据以带框的 *above eye-typing benchmark* 图例框呈现在两个版本图的第二行图例中（`★ Online, Vocab > 71.4k, Speed > 10 wpm, WER < 12.8%`；2026-12-17 起取代左下角脚注）；星标集合定义于 [`render_timeline.py`](render_timeline.py) 的 `STAR_IDS`（渲染层标注，非 `studies.yaml` 数据字段）。

### 跨被试模型范围（`cross_subject`，2026-12-16）
可选字段 `cross_subject: true` 表示同一解码模型覆盖卡片上的至少两位受试者。HTML 筛选器将这类模型分为两组。

- **少样本连续解码**（`few_shot_cross_subject: true`）要求研究证明，仅用新用户的少量数据进行校准后，即可完成连续解码。只有这组卡片的受试者信息带下划线，点击第七个图例可切换其显示状态。包括 Levin 等（2026）的语音与书写两张卡片，以及 Fogg 等（2026）的语音卡片。
- **其他跨被试模型**包括 Boccato 等（2026a）和 Boccato 等（2026b）。前者在新用户上仅测试了孤立词解码，后者报告了联合训练，未验证新用户少样本适配。

两个字段均默认为 false。少样本标记要求 `cross_subject: true`。逐被试模型包括 BIT、Yoon 等的集成模型和 ALIGN。

### 四项结构化指标（`metrics` Schema）
每项研究在 `metrics:` 下统一记录四项定量指标：
1. **`vocab_size`**（词表规模）：如 `"vocab 125k"`、`"open vocab"`、`"vocab 1,024"`、`"vocab 50"`、`"vocab n/r"`。
2. **`sentences`**（句子/试次数量与数据量）：训练与评测语料规模，如 `"10,880 sentences (24 sessions: 9,680 labeled train/val + 1,200 competition test)"`。
3. **`wer`**（错误率）：核心词错误率（WER）、字符错误率（CER）、音素错误率（PER）或听力测试错误率，如 `"WER 23.9%"`、`"listener WER 20%"`、`"CER 8.9% (WER n/r)"`。
4. **`speed`**（通信速率）：每分钟词数（wpm）或每分钟字符数（cpm），如 `"62 wpm"`、`"110 cpm"`、`"n/r"`。

### 日期规则（`date` 字段）
`date` 字段采用与 `evidence_tier` 对齐的统一规则（正式发表日期始终优先于更早的预印本日期）：

1. **同行评审论文（`peer`：期刊与会议）**：期刊论文统一用官方正式刊期日（**Issue Date**；若为纯电子刊无纸质期号，如 *Nat. Commun.* / *Adv. Sci.*，则用唯一的文章发表日 **Article Publication Date**）；同行评审会议论文统一用**会议论文集出版日**（若论文集尚未上线，则用**主会开幕日**）。
2. **预印本（`preprint`）与会议摘要（`abstract`）**：用预印本上线日（bioRxiv / medRxiv / arXiv）或摘要发表日。
3. **公司 / 机构发布（`news`）**：用官方公告发布日（且卡片标题直接印出 `Name, yyyy.mm.dd`）。

---

## 2. 快速开始（本地重新渲染）

```bash
pip install -r requirements.txt
python render_timeline.py --yaml studies.yaml --out communication_neuroprostheses_timeline --check-overlaps
```

`render_timeline.py` 会自动执行以下步骤：
1. **Schema 与不变量门禁校验**：检查全部 6 个视觉编码维度、`evidence_tier` 取值枚举、`cross_subject` 规则、4 个 `metrics` 键（`vocab_size`、`sentences`、`wer`、`speed`）、开源绿色标记压线规则、同层标记点最小间距（`>= 0.045 yr`），并自动导出同步 [`studies.json`](studies.json)。
2. **受试者队列自动去重统计**：按模态泳道及全图范围对受试者编号自动去重计数（自动合并重植入别名，如 `B1r -> B1`）。
3. **两阶段排版求解器**：第一阶段估算文本宽度，第二阶段从渲染器读取精确像素包围盒，自动排布交错垂直引线与水平导轨（最新的卡片先排；所在行右侧放得下就挂在标记右边，否则挂左边，因此时间轴在最新一篇论文后不久即结束），并将图例间距均分控制在 `<= 0.5 px` 以内。
4. **零重叠门禁（Zero-overlap gate）**：两两检查所有文本卡片与图例的像素包围盒，若存在任何 `> 1 px` 的重叠则直接报错退出。

---

## 3. 每周更新工作流

### 自动化每周文献巡检（`weekly_patrol.py`）
每周一（`0 9 * * 1`），巡检脚本会自动运行两项检查：
1. **预印本转正检查**：针对 `studies.yaml` 中所有 `preprint` 条目查询 Crossref API（`is-preprint-of` 关系），自动检测 bioRxiv/medRxiv 预印本是否已在同行评审期刊正式发表。
2. **新文献发现**：查询过去 7 天内 Europe PMC（覆盖 PubMed、bioRxiv、medRxiv）与 arXiv API 中新发表的皮层内/ECoG 语音、打字与手写神经假体研究，并生成可直接粘贴至 `studies.yaml` 的条目模板。

```bash
python weekly_patrol.py --days 7 --output weekly_candidates.md
```

### 添加新研究（欢迎提交 Pull Request）
在 [`studies.yaml`](studies.yaml) 末尾追加条目并运行 `python render_timeline.py`：

```yaml
  - id: author2026
    citation: "Author et al., 2026"
    date: "2026-11-06"
    lane: speech                  # speech | typing | handwriting
    electrode: utah               # utah | ecog | thin_film | microwire
    data_availability: open       # open | on_request | closed | preprint | reanalysis
    decoding_mode: online         # online | offline
    task_instruction: intended    # inner | intended | both
    decoded_output: text          # voice | text | both
    descriptor: "large-vocab decoding"
    metrics:
      vocab_size: "vocab 125k"
      sentences: "10,000 sentences (20 sessions)"
      wer: "WER 5.0%"
      speed: "62 wpm"
    participants: ["T15△"]
    doi: "10.1038/..."
```

---

## 4. 许可与署名

本项目为 **we-linking** 公司成果，仓库全部内容采用 **CC BY-NC 4.0**（[知识共享 署名-非商业性使用 4.0 国际](LICENSE)，英文原文为准）协议授权：

- ✅ **允许（署名 BY）**：在**学术研究及其他非商业用途**中使用、修改与再分发，并注明 we-linking 署名。
- ❌ **禁止（非商业 NC）**：任何**商业使用**（包括出售、有偿授权、并入商业产品或服务等），如需商业授权请联系 we-linking。

数据集中聚合的文献元数据与指标来自第三方论文及公开数据存储库，该部分内容仍遵循其各自的许可与使用条款。
