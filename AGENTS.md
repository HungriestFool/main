# AGENTS.md — PrivShield

给 AI 编码代理的持久指令。**放在仓库根目录**，Codex 从任何工作目录启动都会加载。

PrivShield 是隐私脱敏平台，三层递进识别：正则/规则 → BERT NER → 大模型核验。

> 分阶段流程、每个决策的"为什么"在 `finetune/docs/操作手册.md`。
> **那份是给人看的，不需要读进上下文**；需要某个阶段的细节时按章节号定位。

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

**候选筛选规则**（`llm_adapter.py:111`）：只有 `status == "pending"` 或
`conflict == True` 的 span 进入模型视野。规则层 0.99 分的结构化 PII
直接 `accepted`，模型看不到。

**`Addition` 当前仍要求 `start` / `end`**（`llm_adapter.py:25-36`）。
任一条偏移对不上会抛异常、整次调用降级，**连正确的 decisions 一起丢**。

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

**② 训练集与测试集绝对不能有交集。** 每次生成数据后断言检查，不要靠肉眼。
跨来源也要去重——合成文本可能与公开数据高度相似。

**③ gold 中位于路由可见范围外的实体，不得作为 addition 写入训练标签。**
模型只看得到 `routed_context()` 选出的句子。把看不见的实体当作正确答案，
等于在训练模型产生幻觉。
判定可见范围用上面的 `parse_routed` 拿到区间再比对，**不要按句子文本做子串匹配**
（同样的句子可能在文中出现多次）。

**④ 所有 span 偏移必须满足 `text[start:end] == span_text`。** 每一步之后断言。
公开数据集的偏移约定可能不同（**CLUENER 是闭区间**），转换处必须写断言。

**⑤ 训练标签要不要含字符偏移 —— 未决，由人类决定，不要自己拍板。**
操作手册 §1.4/§1.6 写的"只输出 text"是**打完阶段 5 补丁之后**的目标状态；
当前后端仍强制要求 start/end。两种做法各有代价（见手册 §3.5），
遇到这个岔路口停下来问。

**⑥ 测试集一经冻结不得修改，也不得用于调提示词。** 迭代用 dev 集。

**⑦ API key 只从 `finetune/.env` 读取。** 不写进代码、不写进命令行参数、不打印到日志。

## 环境

```bash
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
cd backend && python -m pytest -q  # 基线：32 passed
```

三份 requirements：`requirements.txt`（基础）、`requirements-dev.txt`（+pytest）、
`requirements-server.txt`（+transformers/torch，开真实 NER 用）。
后两份第一行都是 `-r requirements.txt`。

**队友的 `pipeline` / `llm_adapter` / `recognizers` 行为如果变了，
必须重跑数据构造。** 注意 **git 不会报冲突**——你改 `finetune/`、他改 `recognizers.py`，
文本上毫无交集，但训练数据分布已经废了。

每次 `git merge upstream/main` 之后：

```bash
python finetune/scripts/repro_known_issues.py    # 对照 docs/已知问题实测.md
```

> TODO：`finetune/scripts/check_pipeline_compat.py` 尚未编写（阶段 1 产出）。
> **不要因为文档提到了它就假设它存在。**

## 目录约定

```
finetune/
├── data/raw/         下载或生成的原样，只读，永不修改
├── data/interim/     中间产物，可随意删除重建
├── data/processed/   最终用于训练的
├── scripts/          所有脚本
├── configs/          训练配置（YAML）
├── runs/             实验记录，一次实验一个目录，跑完不可变
└── docs/             操作手册、标注规范、实测记录
```

## 代码规范

脚本模板照 `finetune/scripts/repro_known_issues.py` 的结构写。要点：

- 参数走 `argparse`，**不硬编码路径**
- 路径用 `Path(__file__).resolve()`，**不用相对路径**（脚本会从不同目录被调用）
- 断言信息**必须带实际值**：`assert x > 0, f"x={x}"`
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
 "created_at": "...", "generator_commit": "...",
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

1. 脚本能跑通，且**用小样本先验证过**（不要直接跑全量）
2. 断言全部通过，NER 状态断言的输出贴出来
3. 分布统计打印出来且数值合理
4. 说清楚改了哪些文件、为什么这么设计、有什么不确定的地方
5. 不要自动 commit

## 需要人类决定的事（停下来问，不要选一个看起来合理的往下走）

- 标注口径与争议判例（"王主任"标不标"主任"、职位算不算隐私等）
- `certainty` 的判定标准
- 训练标签是否包含字符偏移（硬约束⑤）
- 数据配比、测试集规模
- 任何需要改 `backend/` 的事
- 止损判断（是否继续加数据、调参）

## 已知问题

三个已知问题的实测数字、复现方法，以及**手册描述与代码不符的五处**，
全部记在 `finetune/docs/已知问题实测.md`。

**不要凭手册转述做判断，跑一遍 `finetune/scripts/repro_known_issues.py`。**

处理原则：**先量化，再改。** 没有数字之前不要动手修这些。
另外注意有些"缺陷"是三层架构里正确的分工，修了反而削弱本层的价值——
判断标准见手册 §5.0。

## 判断标准

这是大创项目不是学术项目。**时间成本远高于金钱成本，效果提升几个点没有意义。**
在"够用"和"完美"之间选够用，把时间留给能产生明显差异的地方。
