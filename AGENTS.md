# AGENTS.md — PrivShield

给 AI 编码代理的持久指令。**放在仓库根目录**，Codex 从任何工作目录启动都会加载。

PrivShield 是隐私脱敏平台，三层递进识别：正则/规则 → BERT NER → 大模型核验。

> 分阶段流程与每个决策的"为什么"在 `finetune/docs/操作手册.md`。
> **那份是给人看的，不需要读进上下文**；需要某阶段细节时按章节号定位。

---

## 目录归属

| 目录 | 负责人 | 代理权限 |
|---|---|---|
| `backend/` | 后端组 | **只读**。需要改动时停下来问人类 |
| `frontend/` `browser-extension/` | 前端组 | **只读** |
| `finetune/` | 大模型层 | 可读写 |

---

# 以下规则适用于 `finetune/` 目录的工作

## 这一层做什么

微调 Qwen3-14B，对前两层的候选做复核，并补充前两层漏掉的隐性隐私。

**模型只做检测，不做脱敏。** 输出结构化 JSON，替换由 `backend/app/anonymizer.py` 执行。

**本层的交付边界：模型 + 数据。** 路由规则、NER 调优、后端机制改进不属于本层，
由队友负责。本层成绩用**模型层评测**衡量（给定文本和候选，实体找对没），
该评测不依赖路由，见下面「自主评测」。

## 接口事实（以代码为准，不要按名字猜）

基准 commit `171263b`，以下每条都实测确认过。

```python
from app.pipeline import run_pipeline           # async
from app.llm_adapter import routed_context      # 注意：不是 routed_sentences
```

**`routed_context(text) -> str`** 返回**字符串**，不是列表。
每行形如 `[start:end] 句子内容`，最多 8 行。解析回区间：

```python
import re

def parse_routed(routed: str) -> list[tuple[int, int, str]]:
    out = []
    for line in routed.splitlines():
        m = re.match(r"\[(\d+):(\d+)\] (.*)", line, re.S)
        assert m, f"routed_context 输出格式变了: {line!r}"
        out.append((int(m.group(1)), int(m.group(2)), m.group(3)))
    return out
```

> ⚠️ **`routed_context` 的实测实体级召回率只有 20.4%**，且送进模型的句子里
> 94% 是靠"句中含拉丁字母"这个分支意外入选的，与隐私风险无关。
> 详见 `finetune/docs/路由召回率实测.md`。
> **本层的评测和训练数据构造都不应该依赖它**——context 长度由派生脚本自己控制。

**候选筛选规则**（`llm_adapter.py:111`）：只有 `status == "pending"` 或
`conflict == True` 的 span 进入模型视野。规则层 0.99 分的结构化 PII
直接 `accepted`，模型看不到。

**`Addition` 当前仍要求 `start` / `end`**（`llm_adapter.py:25-36`）。
任一条偏移对不上会抛异常、整次调用降级，**连正确的 decisions 一起丢**。
这是阶段 5 的 20 行补丁要修的东西；**训练和自主评测都不需要它**。

## 硬约束（违反即错，不要用"看起来能跑"来判断）

**① 构造训练数据必须开启真实 NER 模型**（`Davlan/xlm-roberta-base-ner-hrl`，
装 `backend/requirements-server.txt`），不能用降级的 NER-LITE 正则版。
两者候选分布完全不同，用错的分布训出的模型上线即废。
**这个错误不会报错**，只会让指标悄悄失真。

`ner_enabled` 默认 `False`，必须显式开启并断言。代码里**没有 `ready` 这个状态**，
实际是 TraceStep 的 `done` / `skipped` / `degraded`：

```python
# 环境变量：PRIVSHIELD_NER_ENABLED=true
from app.ner_adapter import ner_adapter
from app.schemas import Strategy

spans, trace = await ner_adapter.detect("张三在清华大学读书", Strategy.MASK)
assert trace.status == "done", f"NER 未就绪: status={trace.status} detail={trace.detail}"
assert any("NER" in s.sources for s in spans), "没有产生 NER 来源的 span"
print(f"NER 就绪: {trace.detail}")   # 应打印模型名
```

**每个数据构造脚本开头都跑这个断言，并把 `trace.detail` 打进日志。**

**② gold 数据与训练样本必须分开存，不得合并成一条流水线。**

| | 内容 | 什么时候变 |
|---|---|---|
| `data/interim/gold_*.jsonl` | 文本 + 实体 + 偏移 + ignore/decoy，**完整原文不截断** | 只有标注口径改了才变 |
| `data/processed/sft_*.jsonl` | gold × pipeline 行为 × 输出格式 的**派生产物** | 上游一动就重跑派生 |

gold 里**不许出现 `context` 和 `candidates`**——那是 pipeline 的产物。
派生脚本必须是确定性的、可重跑的、带参数的（`--scheme` / `--context-mode`）。
**队友改了路由或 NER 之后，只重跑派生，不重新调 API 生成。**

**③ 训练标签的可见范围由派生脚本的 `--context-mode` 决定，不再硬绑 `routed_context`。**
规则不变：**写进 addition 的实体必须落在该样本实际给出的 context 之内**，
否则是在教模型幻觉它看不见的东西。派生时用给定的 context 区间比对，
不要按句子文本做子串匹配（同样的句子可能在文中出现多次）。

为了让模型对路由变化鲁棒，训练数据的 context 长度要**混合采样**：
短（2-3 句）/ 中（8 句）/ 整篇。这样队友怎么改路由都不用重训。

**④ 训练集与测试集绝对不能有交集。** 每次生成数据后断言检查，不要靠肉眼。
跨来源也要去重——合成文本可能与公开数据高度相似。

**⑤ 所有 span 偏移必须满足 `text[start:end] == span_text`。** 每一步之后断言。
公开数据集的偏移约定可能不同（**CLUENER 是闭区间**），转换处必须写断言。

**⑥ 模型输出格式：additions 只含 `text` / `label` / `certainty`，不含字符偏移。**（已定）

模型看到的是 token 而不是字符，输出偏移是跨表示的算术；而 `text` 有确定性的
补救路径（字符串搜索），偏移错了无法修复。
**gold 层仍然存偏移**（评测要用它做精确边界匹配），只是不写进训练标签。
后端适配是阶段 5 的补丁，**不要为此改 `backend/`**。

**⑦ 测试集一经冻结不得修改，也不得用于调提示词。** 迭代用 dev 集。

**⑧ API key 只从 `finetune/.env` 读取。** 不写进代码、不写进命令行参数、不打印到日志。

## 自主评测（不依赖路由）

模型层评测的输入自己就能造齐，**不要调 `verify_with_llm`，不要经过 `routed_context`**：

| 输入字段 | 从哪来 |
|---|---|
| `context` | gold 原文，长度由 `--context-mode` 控制 |
| `candidates` | `detect_rule_spans` + 真实 NER（这两层是好的） |
| 其余 | 固定常量，照 `llm_adapter.py` 里 payload 的结构 |

评分对 gold 做精确边界匹配。**端到端评测是另一件事**，需要固定 `risk_level`
（`strict` 与 `standard` 下 `pending` 的处理不同，同一份输出会给出两种结果）。

## 环境

```bash
.venv\Scripts\Activate.ps1          # 开发机是 Windows
cd backend && python -m pytest -q   # 基线：32 passed
```

三份 requirements：`requirements.txt`（基础）、`requirements-dev.txt`（+pytest）、
`requirements-server.txt`（+transformers/torch，开真实 NER 用）。
后两份第一行都是 `-r requirements.txt`。

**队友的 `pipeline` / `llm_adapter` / `recognizers` 行为如果变了，必须重跑派生。**
注意 **git 不会报冲突**——你改 `finetune/`、他改 `recognizers.py`，
文本上毫无交集，但候选分布已经变了。

每次 `git merge upstream/main` 之后：

```bash
python finetune/scripts/repro_known_issues.py       # 对照 docs/已知问题实测.md
python finetune/scripts/measure_routing_recall.py   # 对照 docs/路由召回率实测.md
python finetune/scripts/check_pipeline_compat.py    # 对照 manifests/pipeline_baseline.json
```

## 目录约定

```
finetune/
├── data/raw/         下载或生成的原样，只读，永不修改
├── data/interim/     gold 数据、中间产物
├── data/processed/   派生出的训练/评测样本
├── scripts/          所有脚本
├── configs/          训练配置（YAML）
├── runs/             实验记录，一次实验一个目录，跑完不可变
└── docs/             操作手册、标注规范、实测记录
```

脚本写文件前先 `path.parent.mkdir(parents=True, exist_ok=True)`——
空目录不进 git，在别的机器上 clone 后这些目录不存在。

## 代码规范

脚本模板照 `finetune/scripts/measure_routing_recall.py` 的结构写。要点：

- 参数走 `argparse`，**不硬编码路径**
- 路径用 `Path(__file__).resolve()`，**不用相对路径**（脚本会从不同目录被调用）
- 断言信息**必须带实际值**：`assert x > 0, f"x={x}"`
- 复刻了上游逻辑的地方，**要加一条与上游真实输出的交叉断言**
  （见 `measure_routing_recall.py` 里 `expected == visible` 那条）
- 每个脚本结尾**打印分布统计**——最便宜的正确性检查
- 注释写"为什么"，不复述代码
- 文件名英文小写下划线，动词开头（`build_test_set.py`）
- **不要命名成 `test_*.py`**，pytest 会当测试文件自动收集
- 数据文件名带版本和条数（`sft_train_v2_5847.jsonl`），
  **禁止 `final` / `new` / `latest` / `backup`**

## 数据文件必须配 manifest

每个生成的数据文件同时写 `<文件名>.manifest.json`：

```json
{"file": "sft_train.jsonl", "sha256": "...", "n_samples": 5847,
 "created_at": "...", "generator_commit": "...", "derive_args": "--scheme no-offset ...",
 "source_distribution": {"cluener": 2100, "synth": 2547}}
```

原因：**"我明明用的同一份数据啊" 是 ML 调试里最常见的自我欺骗。**

## 提交规范

```
<类型>: <做了什么，为什么>
```

类型：`feat` / `fix` / `docs` / `refactor` / `test` / `chore`

- **写"为什么"，不写"改了什么"**——改了什么 `git diff` 能看出来
- 一个逻辑变更一次提交
- **不要用 `git add .`**，逐个 add 具体文件
- **不要自动 commit**，等人类看过 diff

## 任务完成前必须做的

1. 脚本能跑通，且用小样本先验证过（不要直接跑全量）
2. 断言全部通过；涉及 NER 的任务要贴出 trace.status
3. 分布统计打印出来且数值合理
4. 按下面的格式汇报

**可以 commit 到当前功能分支，绝不 push。** 提交前 `git add` 具体文件，
不要用 `git add .`。提交信息只描述系统行为，不提及任何人。

## 汇报格式（固定，不要自由发挥）

    ## 完成情况
    - [x] 步骤一
    - [ ] 步骤三 —— 没做，原因：

    ## 关键数字
    （各脚本结尾打印的分布统计，原样粘贴，不要总结、不要省略）

    ## 环境断言
    pytest:      N passed
    NER 状态:    trace.status=... detail=...
    数据文件:    路径 / 行数 / sha256

    ## 改动的文件
    path —— 一句话说明为什么改

    ## 我不确定的地方
    （没有就写"无"。不要自己选一个看起来合理的往下走）

## 需要人类决定的事（停下来问，不要选一个看起来合理的往下走）

- 标注口径与争议判例 —— 见 `finetune/docs/标注规范.md`，
  **该文档里标 ⬜ 的条目未定稿，遇到就停下来问，不要按 ✅ 的推荐值猜**
- `certainty` 与 `implicit` 的判定标准
- 数据配比、测试集规模
- 任何需要改 `backend/` 的事
- 止损判断（是否继续加数据、调参）

## 已知问题

| 文档 | 内容 |
|---|---|
| `finetune/docs/已知问题实测.md` | 三个已知问题的实测数字 + 手册与代码不符的五处 |
| `finetune/docs/路由召回率实测.md` | 路由召回率 20.4%、分支归因、替代规则对照 |

两个复现脚本都是几十秒跑完。**不要凭手册转述做判断，跑一遍脚本。**

处理原则：**先量化，再改。** 另外注意有些"缺陷"是三层架构里正确的分工
（例如 `EN_ORG_PATTERN` 窄），修了反而削弱本层的价值——判断标准见手册 §5.0。

## 判断标准

这是大创项目不是学术项目。**时间成本远高于金钱成本，效果提升几个点没有意义。**
在"够用"和"完美"之间选够用。目标是**先出一个能跑通、指标可辩护的 v1**，
队友改完机制之后重训一次是可接受的成本。
