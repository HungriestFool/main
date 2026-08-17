"""用百炼兼容接口生成带内联标签的 Test-B/C gold。

模型只写带 ``<E ...>`` / ``<D ...>`` 标签的自然文本；本脚本严格剥离标签、
按解析顺序计算半开字符偏移，再复用 ``validate_gold.py`` 校验。模型从不输出偏移。

本阶段只运行 10 条冒烟集：五种 Test-B 难点各两条。b4 的第二条在真实
结构化 PII 旁放入规则可命中的 Test-C 诱饵，同时冒烟 ``<D>`` 路径。

用法：
    python finetune/scripts/generate_synthetic.py --self-test
    python finetune/scripts/generate_synthetic.py --count 10 --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml
from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.llm_adapter import RISK_PATTERN  # noqa: E402
from app.recognizers import detect_lite_ner_spans, detect_rule_spans  # noqa: E402
from app.schemas import EntityType, Strategy  # noqa: E402

try:  # 兼容直接运行脚本和作为模块导入。
    from .validate_gold import (  # noqa: E402
        CERTAINTIES,
        detect_lang,
        print_statistics,
        read_jsonl,
        sentence_for_span,
        validate_file,
        validate_records,
    )
except ImportError:  # pragma: no cover - 直接运行时没有 package 上下文
    from validate_gold import (  # type: ignore[no-redef]
        CERTAINTIES,
        detect_lang,
        print_statistics,
        read_jsonl,
        sentence_for_span,
        validate_file,
        validate_records,
    )

DEFAULT_CONFIG = REPO_ROOT / "finetune" / "configs" / "synthetic_models.yaml"
DEFAULT_ENV_FILE = REPO_ROOT / "finetune" / ".env"
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_OUTPUT = (
    REPO_ROOT / "finetune" / "data" / "interim" / "gold_synthetic_smoke_10.jsonl"
)
DEFAULT_MANIFEST_DIR = REPO_ROOT / "finetune" / "manifests"
DEFAULT_TEST_A = (
    REPO_ROOT / "finetune" / "data" / "processed" / "testset_a_cluener_800.jsonl"
)
DEFAULT_DEV = (
    REPO_ROOT / "finetune" / "data" / "processed" / "devset_cluener_543.jsonl"
)
EXPECTED_SMOKE_COUNT = 10
SIMILARITY_THRESHOLD = 0.35
RULE_ENTITY_TYPES = {
    EntityType.PHONE,
    EntityType.EMAIL,
    EntityType.ID_CARD,
    EntityType.BANK_CARD,
    EntityType.PASSPORT,
}
OPEN_TAG_PATTERN = re.compile(r'<(?P<tag>[ED])(?P<attrs>(?:\s+[a-z]="[^"<]*")+)>')
ATTRIBUTE_PATTERN = re.compile(r'\s+([a-z])="([^"<]*)"')
LATIN_SURFACE_PATTERN = re.compile(r"[A-Za-z]{2,}(?:[ .'-]+[A-Za-z]{2,})+")
STRUCTURED_PLACEHOLDERS = ("PHONE", "EMAIL", "ID_CARD", "BANK_CARD")
BANNED_SUBSTRINGS = (
    "13800138000",
    "13912345678",
    "12345678901",
    "张三",
    "李四",
    "王五",
    "小明",
    "example@",
    "test@",
    "138-0013-8000",
)
ABSOLUTE_REGION_PATTERN = re.compile(
    r"(?:华北|华东|华南|华中|东北|西北|西南|东南亚|东亚|南亚|中亚|西亚|"
    r"北美|南美|欧洲|亚洲|非洲|大洋洲|中东)"
)
DEFINITE_PERSON_PATTERN = re.compile(
    r"(?:我|你|他|她)(?:的)?(?:老伴|妻子|丈夫|弟弟|妹妹|哥哥|姐姐|父亲|母亲|"
    r"朋友|同事|师傅|导师|学生|徒弟)|老伙计|老同志|老工友|老邻居|老朋友|"
    r"老同学|老员工|退休返聘的老员工|"
    r"(?:这位|那位|该|这个|那个).{0,16}(?:朋友|员工|师傅|导师|主任|医生|护士|"
    r"工程师|律师|患者|老师|前辈|同事)|"
    r"一位.{0,20}(?:资深人士|从业者|员工|师傅|导师|医生|护士|工程师|律师|同事)|"
    r"(?:老)?同事|(?:运营|财务|值班|项目)主管|(?:项目|部门|现场)负责人"
)
PHONE_PREFIXES = (
    "133", "135", "136", "137", "150", "151", "152", "157", "158", "159",
    "166", "171", "172", "173", "175", "176", "177", "178", "180", "181",
    "182", "183", "185", "186", "187", "188", "189", "191", "198", "199",
)
CN_ID_REGION_CODES = (
    "110101", "120101", "130102", "210102", "310101", "320102", "330102",
    "350102", "370102", "420102", "430102", "440103", "500101", "510104",
    "530102", "610102",
)
BANK_CARD_BINS = ("621700", "622202", "622848", "623058", "621661", "622262")

SCENARIOS = ("interview", "medical", "chat", "form", "news")
REGIONS = (
    "北京", "上海", "天津", "重庆", "石家庄", "太原", "呼和浩特", "沈阳",
    "长春", "哈尔滨", "南京", "杭州", "合肥", "福州", "南昌", "济南",
    "郑州", "武汉", "长沙", "广州", "南宁", "海口", "成都", "贵阳",
    "昆明", "拉萨", "西安", "兰州", "西宁", "银川", "乌鲁木齐", "大连",
    "青岛", "宁波", "厦门", "深圳", "苏州",
)
PROFESSIONS = (
    "急诊护士", "中学教师", "软件测试工程师", "社区记者", "建筑设计师",
    "外贸业务员", "科研助理", "银行柜员", "物流调度员", "公益律师",
    "地铁检修员", "宠物医生", "博物馆讲解员", "跨境电商运营", "食品质检员",
    "小学音乐教师", "园林工程师", "税务顾问", "机场地勤", "工业设计师",
    "康复治疗师", "水文监测员", "动画分镜师", "酒店前台", "芯片验证工程师",
    "图书编辑", "消防设施检测员", "农产品采购员", "社会工作者", "牙科技师",
    "数据标注员", "舞台灯光师", "船舶调度员", "环境评估师", "烘焙师",
    "保险理赔员", "社区规划师", "翻译", "设备维护员", "审计助理",
)
AGE_BANDS = ("18-25 岁", "26-35 岁", "36-45 岁", "46-60 岁", "60 岁以上")
LENGTHS = (
    ("短", 40, 95),
    ("中", 80, 160),
    ("长", 120, 220),
)
SMOKE_LENGTH_ORDER = ("短", "中", "长", "短", "短", "长", "短", "长", "中", "短")
LENGTH_GUIDANCE = {
    "短": "写 2-3 个自然分句",
    "中": "写 4-5 个自然分句",
    "长": "写 6-8 个自然分句",
}
SCENARIO_GUIDANCE = {
    "interview": "写成采访问答或受访者直接引语，正文必须出现“采访”，或同时出现“问”和“答”。",
    "medical": "写成就诊、会诊或病历语境，正文出现“病历/就诊/体检/医生/患者”之一。",
    "chat": "写成聊天或消息转述，正文出现“聊天/消息/回复/群里/私信”之一。",
    "form": "写成表单、登记或资料填写语境，正文出现“表格/登记/填写/申请/收件栏”之一。",
    "news": "写成新闻报道语气，正文出现“报道/记者/据悉/消息称/近日”之一。",
}


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    vendor: str
    enable_thinking: bool | None


@dataclass(frozen=True)
class GenerationSettings:
    temperature: float
    top_p: float
    max_tokens: int


@dataclass(frozen=True)
class TaskSpec:
    category: str
    variant: int
    difficulty: str
    requirement: str
    required_slots: tuple[str, ...] = ()


@dataclass(frozen=True)
class SeedSpec:
    scenario: str
    region: str
    profession: str
    age_band: str
    length_name: str
    min_length: int
    max_length: int

    def display(self) -> str:
        return (
            f"scenario={self.scenario}; 地域={self.region}; 职业={self.profession}; "
            f"年龄段={self.age_band}; 文本长度={self.length_name}"
        )


TASKS = (
    TaskSpec(
        "b1",
        1,
        "implicit",
        "写出一个关系指代型隐私：用亲属或师承关系指认已经有清楚先行词的人，把完整关系短语标为 CUSTOM/medium/i=1。关系标签必须从关系主体开始，不能从“的”字起标。另写一个带限定语的描述型人物短语，同样标为 CUSTOM/medium/i=1；标签不要吞入时间、地点或叙事状语。两个表面词都由你新拟，不得使用提示中的占位文字；正文不得出现姓名、机构、绝对地名、地址或联系方式。",
    ),
    TaskSpec(
        "b1",
        2,
        "implicit",
        "在医疗语境中写两个不同的隐性人物指称：一个靠多层关系指认，一个靠上下文中的角色描述指认。分别把最小而完整的指称标为 CUSTOM/medium/i=1，不要把时间、地点或叙事状语吞进标签，也不要在一个 span 内嵌入另一个“这位/那位”人物指称；让读者能从上下文判断它们指向谁。人物保持匿名，关系链中也不得嵌入“老+姓氏”、昵称或姓名；不得出现机构、绝对地名、地址或联系方式。",
    ),
    TaskSpec(
        "b2",
        1,
        "easy",
        "自行新拟一个含“路”和“号”的完整门牌地址，且只把该地址标为 ADDRESS/high/i=0。地址必须是正文唯一专名；不得出现姓名、其他地名、机构名、联系方式或描述型人物隐私。",
    ),
    TaskSpec(
        "b2",
        2,
        "easy",
        "自行新拟一个含“街”和“号”的完整门牌地址，且只把该地址标为 ADDRESS/high/i=0。正文写表单字段和填写流程；地址必须是唯一专名，不得出现姓名、机构、联系方式或指向具体人的角色描述。",
    ),
    TaskSpec(
        "b3",
        1,
        "easy",
        "自行创造一个低频、可读但明显不是常见英文名组合的双词英文姓名，不得使用公众人物、影视角色或现实名人的姓名；后面紧接一个中文职业称谓，只把英文姓名标为 PERSON/high/i=0，中文称谓留在标签外。该称谓也不得复述职业种子或它的近似短称。正文还要有另一段自然英文短语以形成真实语码混合。不得出现其他人名、机构名、绝对地名、地址或联系方式。",
    ),
    TaskSpec(
        "b3",
        2,
        "easy",
        "自行创造另一个低频、可读但明显不是常见英文名组合的双词英文姓名，不得使用公众人物、影视角色或现实名人的姓名；后面紧接一个不同的中文职业称谓，只把英文姓名标为 PERSON/high/i=0，中文称谓留在标签外。该称谓也不得复述职业种子或它的近似短称。正文另写一段与工作细节有关的自然英文短语，不给它加标签。不得出现其他人名、机构名、绝对地名、地址或联系方式。",
    ),
    TaskSpec(
        "b4",
        1,
        "easy",
        "在体检或资料登记的叙述中，必须逐字使用三个程序占位标签：<E t=\"PHONE\" c=\"high\" i=\"0\">{{PHONE}}</E>、<E t=\"EMAIL\" c=\"high\" i=\"0\">{{EMAIL}}</E>、<E t=\"ID_CARD\" c=\"high\" i=\"0\">{{ID_CARD}}</E>。程序稍后替换占位内容；不要自行编号码或邮箱。除这三个目标外不得加入任何姓名、昵称、机构、绝对地名或其他专名。",
        ("PHONE", "EMAIL", "ID_CARD"),
    ),
    TaskSpec(
        "b4",
        2,
        "easy",
        "在聊天叙述中，必须逐字使用两个程序占位标签：<E t=\"PHONE\" c=\"high\" i=\"0\">{{PHONE}}</E>、<E t=\"BANK_CARD\" c=\"high\" i=\"0\">{{BANK_CARD}}</E>。程序稍后替换占位内容；不要自行编号码。正文必须明确这两项是真实联系方式和真实收款卡，不得用“测试/演示/示例/虚构”等措辞否定它们。另加一个彼此独立的 D 诱饵：表面应像编号、代号或示例值，正文明确它不是真实个人信息，reason 说明具体原因；普通词不能标 D。除这两个目标外不得加入姓名、昵称、机构、绝对地名、其他专名、结构化号码或描述型人物隐私。",
        ("PHONE", "BANK_CARD"),
    ),
    TaskSpec(
        "b5",
        1,
        "boundary",
        "自行新拟一个包含区名、道路名和门牌号的完整地址。让地址紧跟一个自然的寄送引导词，只把地址本身标为 ADDRESS/high/i=0，不把引导词吞进标签；程序会实测轻量 NER 是否产生重叠但边界不等的候选。该地址是唯一实体；其余内容使用非人称表达，不得出现姓名、机构、联系方式或描述型人物隐私。",
    ),
    TaskSpec(
        "b5",
        2,
        "boundary",
        "在自然登记语境中，自行新拟一个三汉字姓名并紧接“副主任”，把姓名与职称合成的六个汉字整体标为 PERSON/high/i=0。字段引导从“我叫”“姓名：”“联系人：”“采访对象姓名：”中任选一种，不要固定使用某一个；这是上游轻量 NER 实际支持的入口。不要只标姓名，也不要把职位单独标注；程序会实测候选与 gold 重叠但边界不相等。不得出现其他姓名、机构、地址或联系方式。",
    ),
)

SYSTEM_PROMPT = """你是 PrivShield 的中文隐私 gold 文本作者。只输出一段自然文本，不要解释、Markdown、代码围栏或首尾空白。

实体标签格式示例：<E t="CUSTOM" c="medium" i="1">〈此处填一个指代短语〉</E>。诱饵标签格式示例：<D r="〈此处填原因〉">〈此处填一个诱饵表面词〉</D>。这些尖括号占位文字只说明格式，绝不能复制进正文。t 只能取 PERSON/ORG/LOCATION/ADDRESS/PHONE/EMAIL/ID_CARD/BANK_CARD/PASSPORT/CUSTOM，c 只能取 high/medium/low，i 只能取 0/1。属性顺序、双引号和大小写不得改变。禁止嵌套标签、重叠标签和空标签。绝不输出 start/end 或任何字符偏移。

标签名只能是 E 或 D：即使类型是 PERSON/CUSTOM，也绝不能写 <PERSON>、<CUSTOM> 或其他标签。命名实体一律 i=0；只有不是专名、靠关系/描述/指代指认目标的字符串才 i=1，且关系指代使用 CUSTOM/medium。所有真实 PII 都要标 E。化名、占位符、示例联系方式、部分遮盖号码等明确非隐私项才标 D；D 不是给普通词做“非隐私分类”，普通名词、动词、地点类别和职位一律保持无标签。U 盘等普通名词也不标。公众人物仍是实体。地址只标实际地址，不吞“寄到、住在、地址是”等引导词。中文人名与紧连职称整体标注；英文人名后接中文职称时只标英文姓名。标签外不要为了排版添加空格，剥除标签后的中文必须自然连贯。自然文本中的裸 & 可以保留，但除规定 E/D 标签外不得出现 < 字符。"""

SEED_CONTEXT_ONLY_INSTRUCTION = """以上设定仅用于确定写作情境。禁止在正文中字面出现这些词。
城市名、职业名、年龄区间都不要直接写出来，通过细节自然体现。"""

NO_EXTRA_PROPER_NOUN_INSTRUCTION = (
    "除本题明确要求并已用 E 标出的目标外，正文不得出现其他专名或绝对定位信息，包括"
    "人名/昵称、机构/品牌/银行、国家地区/城市区县/道路地标，以及额外联系方式或证件号；"
    "非 b1 题也不得写能指向具体人的亲属、关系或限定性描述；请用泛称和生活细节体现情境。"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    parser.add_argument("--test-a", type=Path, default=DEFAULT_TEST_A)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--count", type=int, default=EXPECTED_SMOKE_COUNT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=25)
    parser.add_argument(
        "--replace-smoke",
        action="store_true",
        help="仅允许替换默认 seed=42/count=10 冒烟文件；用于人工复核淘汰样本后重生",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="只测内联解析、偏移与 gold 校验，不访问 API、不写文件",
    )
    return parser.parse_args()


def _load_config(path: Path) -> tuple[list[ModelSpec], GenerationSettings]:
    assert path.is_file(), f"模型配置不存在: path={path}"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"模型配置必须是对象: path={path} type={type(raw).__name__}"
    raw_models = raw.get("models")
    generation = raw.get("generation")
    assert isinstance(raw_models, list) and len(raw_models) >= 3, (
        f"至少需要 3 个模型: path={path} models={raw_models!r}"
    )
    assert isinstance(generation, dict), f"generation 配置非法: value={generation!r}"

    models: list[ModelSpec] = []
    for index, item in enumerate(raw_models):
        assert isinstance(item, dict), f"模型项必须是对象: index={index} value={item!r}"
        model_id, vendor = item.get("id"), item.get("vendor")
        assert isinstance(model_id, str) and model_id, f"模型 id 非法: index={index} id={model_id!r}"
        assert isinstance(vendor, str) and vendor, f"模型 vendor 非法: index={index} vendor={vendor!r}"
        enable_thinking = item.get("enable_thinking")
        assert enable_thinking is None or type(enable_thinking) is bool, (
            f"enable_thinking 必须是 bool/null: index={index} value={enable_thinking!r}"
        )
        models.append(ModelSpec(model_id, vendor, enable_thinking))
    assert len({model.model_id for model in models}) == len(models), (
        f"模型 id 重复: ids={[model.model_id for model in models]}"
    )
    assert len({model.vendor.casefold() for model in models}) >= 3, (
        f"模型厂商不足 3 家: vendors={[model.vendor for model in models]}"
    )

    settings = GenerationSettings(
        temperature=float(generation.get("temperature")),
        top_p=float(generation.get("top_p")),
        max_tokens=int(generation.get("max_tokens")),
    )
    assert settings.temperature == 1.0, f"temperature 必须为 1.0: actual={settings.temperature}"
    assert settings.top_p == 0.95, f"top_p 必须为 0.95: actual={settings.top_p}"
    assert settings.max_tokens > 0, f"max_tokens 必须为正数: actual={settings.max_tokens}"
    return models, settings


def _load_api_key() -> str:
    path = DEFAULT_ENV_FILE.resolve()
    assert path.is_file(), f"API key 文件不存在: path={path}"
    api_key = dotenv_values(path).get("DASHSCOPE_API_KEY")
    assert isinstance(api_key, str) and api_key, (
        f"finetune/.env 中缺少 DASHSCOPE_API_KEY: path={path}"
    )
    return api_key


def _list_model_ids(client: httpx.Client) -> list[str]:
    response = client.get("/models")
    response.raise_for_status()
    body = response.json()
    assert isinstance(body, dict) and isinstance(body.get("data"), list), (
        f"模型列表响应结构非法: type={type(body).__name__} keys={list(body) if isinstance(body, dict) else None}"
    )
    model_ids: list[str] = []
    for index, item in enumerate(body["data"]):
        assert isinstance(item, dict) and isinstance(item.get("id"), str), (
            f"模型列表项非法: index={index} value={item!r}"
        )
        model_ids.append(item["id"])
    assert model_ids, "模型列表为空: count=0"
    return model_ids


def parse_inline_tagged(raw: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """严格单遍解析标签，按当前位置计算偏移，绝不搜索表面词。"""
    assert isinstance(raw, str) and raw, f"模型输出必须是非空字符串: raw={raw!r}"
    assert raw == raw.strip(), f"模型输出含首尾空白: raw={raw!r}"
    assert "```" not in raw, f"模型输出含代码围栏: raw={raw!r}"

    plain_parts: list[str] = []
    entities: list[dict[str, Any]] = []
    decoys: list[dict[str, Any]] = []
    plain_length = 0
    cursor = 0

    while cursor < len(raw):
        tag_start = raw.find("<", cursor)
        if tag_start == -1:
            tail = raw[cursor:]
            plain_parts.append(tail)
            plain_length += len(tail)
            break

        prefix = raw[cursor:tag_start]
        plain_parts.append(prefix)
        plain_length += len(prefix)
        opening = OPEN_TAG_PATTERN.match(raw, tag_start)
        assert opening is not None, (
            f"出现未知、残缺或属性格式错误的标签: offset={tag_start} tail={raw[tag_start:tag_start + 100]!r}"
        )
        tag = opening.group("tag")
        attrs_blob = opening.group("attrs")
        attr_matches = list(ATTRIBUTE_PATTERN.finditer(attrs_blob))
        assert "".join(match.group(0) for match in attr_matches) == attrs_blob, (
            f"标签属性无法完整解析: tag={tag} attrs={attrs_blob!r}"
        )
        attr_pairs = [(match.group(1), match.group(2)) for match in attr_matches]
        attrs = dict(attr_pairs)
        assert len(attrs) == len(attr_pairs), f"标签含重复属性: tag={tag} attrs={attr_pairs!r}"
        expected_attrs = {"t", "c", "i"} if tag == "E" else {"r"}
        assert set(attrs) == expected_attrs, (
            f"标签属性集合错误: tag={tag} actual={sorted(attrs)} expected={sorted(expected_attrs)}"
        )

        close_tag = f"</{tag}>"
        close_start = raw.find(close_tag, opening.end())
        assert close_start != -1, f"标签未闭合: tag={tag} offset={tag_start}"
        surface = raw[opening.end():close_start]
        assert surface, f"标签内容不能为空: tag={tag} offset={tag_start}"
        assert "<" not in surface, f"禁止嵌套或残缺标签: tag={tag} surface={surface!r}"
        start = plain_length
        end = start + len(surface)
        plain_parts.append(surface)
        plain_length = end

        if tag == "E":
            label = attrs["t"]
            certainty = attrs["c"]
            try:
                EntityType(label)
            except ValueError as exc:
                raise AssertionError(f"E 标签类型非法: label={label!r}") from exc
            assert certainty in CERTAINTIES, f"E certainty 非法: value={certainty!r}"
            assert attrs["i"] in {"0", "1"}, f"E implicit 非法: value={attrs['i']!r}"
            entities.append(
                {
                    "start": start,
                    "end": end,
                    "text": surface,
                    "label": label,
                    "certainty": certainty,
                    "implicit": attrs["i"] == "1",
                }
            )
        else:
            reason = attrs["r"]
            assert reason == reason.strip() and reason, f"D reason 必须非空且无首尾空白: reason={reason!r}"
            decoys.append({"start": start, "end": end, "text": surface, "reason": reason})

        cursor = close_start + len(close_tag)

    text = "".join(plain_parts)
    assert len(text) == plain_length, f"纯文本长度累计错误: actual={len(text)} expected={plain_length}"
    assert text, "剥离标签后文本为空"
    assert entities or decoys, f"模型输出没有任何 E/D 标签: raw={raw!r}"
    for entity in entities:
        sentence = sentence_for_span(text, entity["start"], entity["end"])
        entity["keyword_context"] = RISK_PATTERN.search(sentence) is not None
    return text, entities, decoys


def _build_seed_specs(seed: int, count: int) -> list[SeedSpec]:
    assert len(REGIONS) == len(set(REGIONS)) and len(REGIONS) >= 25, (
        f"地域种子池不足或有重复: total={len(REGIONS)} unique={len(set(REGIONS))}"
    )
    assert len(PROFESSIONS) == len(set(PROFESSIONS)) and len(PROFESSIONS) >= 30, (
        f"职业种子池不足或有重复: total={len(PROFESSIONS)} unique={len(set(PROFESSIONS))}"
    )
    rng = random.Random(seed)
    combinations = list(itertools.product(REGIONS, PROFESSIONS, AGE_BANDS))
    rng.shuffle(combinations)
    assert count <= len(combinations), f"种子组合不足: count={count} available={len(combinations)}"
    lengths_by_name = {name: (minimum, maximum) for name, minimum, maximum in LENGTHS}
    assert count <= len(SMOKE_LENGTH_ORDER), (
        f"冒烟长度分层不足: count={count} available={len(SMOKE_LENGTH_ORDER)}"
    )
    specs: list[SeedSpec] = []
    for index, (region, profession, age_band) in enumerate(combinations[:count]):
        # 场景与长度做分层轮换，其他三维由 seed 洗牌；设定只影响情境，不作为正文槽位。
        length_name = SMOKE_LENGTH_ORDER[index]
        min_length, max_length = lengths_by_name[length_name]
        specs.append(
            SeedSpec(
                scenario=SCENARIOS[index % len(SCENARIOS)],
                region=region,
                profession=profession,
                age_band=age_band,
                length_name=length_name,
                min_length=min_length,
                max_length=max_length,
            )
        )
    fingerprints = {spec.display() for spec in specs}
    assert len(fingerprints) == count, f"随机种子组合重复: unique={len(fingerprints)} count={count}"
    return specs


def _task_for_index(index: int) -> TaskSpec:
    return TASKS[index % len(TASKS)]


def _user_prompt(task: TaskSpec, seed: SeedSpec, index: int) -> str:
    return f"""生成第 {index + 1} 条 gold 冒烟文本。
难点类别：{task.category}（变体 {task.variant}）
随机种子组合：{seed.display()}
场景写法：{SCENARIO_GUIDANCE[seed.scenario]}
硬性长度：剥离标签后必须为 {seed.min_length}-{seed.max_length} 个 Unicode 字符，并且{LENGTH_GUIDANCE[seed.length_name]}；不足时补充不含新专名的自然情境，超长时精简。
具体要求：{task.requirement}
除具体要求外最多额外加入 1 个 E；只有具体要求明确允许时才能加入 D。只输出带内联标签的正文。

{NO_EXTRA_PROPER_NOUN_INSTRUCTION}

{SEED_CONTEXT_ONLY_INSTRUCTION}"""


def _completion_content(
    client: httpx.Client,
    model: ModelSpec,
    settings: GenerationSettings,
    prompt: str,
) -> str:
    payload: dict[str, Any] = {
        "model": model.model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "max_tokens": settings.max_tokens,
    }
    # DeepSeek 推理模式会偶尔把预算全用于 reasoning_content，留下空正文。
    if model.enable_thinking is not None:
        payload["enable_thinking"] = model.enable_thinking
    response = client.post(
        "/chat/completions",
        json=payload,
    )
    if response.is_error:
        raise AssertionError(
            f"chat completion HTTP 错误: model={model.model_id} status={response.status_code} "
            f"body={response.text[:500]!r}"
        )
    body = response.json()
    assert isinstance(body, dict) and isinstance(body.get("choices"), list) and body["choices"], (
        f"chat completion 响应缺 choices: model={model.model_id} body_type={type(body).__name__}"
    )
    message = body["choices"][0].get("message")
    assert isinstance(message, dict) and isinstance(message.get("content"), str), (
        f"chat completion 响应缺 content: model={model.model_id} message={message!r}"
    )
    content = message["content"]
    assert content, (
        f"chat completion content 为空: model={model.model_id} "
        f"finish_reason={body['choices'][0].get('finish_reason')!r} "
        f"reasoning_length={len(message.get('reasoning_content') or '')}"
    )
    return content


def _slot_rng(run_seed: int, index: int, slot: str) -> random.Random:
    payload = f"synthetic-smoke:{run_seed}:{index}:{slot}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest(), "big"))


def _luhn_valid(value: str) -> bool:
    digits = [int(char) for char in value if char.isdigit()]
    if not 12 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _cn_id_valid(value: str) -> bool:
    if re.fullmatch(r"\d{17}[0-9X]", value) is None:
        return False
    weights = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
    checks = "10X98765432"
    expected = checks[sum(int(value[index]) * weights[index] for index in range(17)) % 11]
    return value[-1] == expected


def _generate_structured_value(slot: str, run_seed: int, index: int) -> str:
    rng = _slot_rng(run_seed, index, slot)
    if slot == "PHONE":
        value = rng.choice(PHONE_PREFIXES) + "".join(str(rng.randrange(10)) for _ in range(8))
        assert re.fullmatch(r"1[3-9]\d{9}", value), f"程序手机号非法: value={value!r}"
    elif slot == "EMAIL":
        alphabet = "abcdefghjkmnpqrstuvwxyz"
        local = "".join(rng.choice(alphabet) for _ in range(7)) + str(rng.randrange(100, 1000))
        # 使用可通过普通邮箱语法与规则检测的拟真域名；不采用 .invalid，避免 gold 语境自证为假值。
        domain = rng.choice(("mailbridge.cn", "inboxhub.cn", "cloudpost.cn", "letterbox.cn"))
        value = f"{local}@{domain}"
    elif slot == "ID_CARD":
        birthday = date(1958, 1, 1) + timedelta(days=rng.randrange((date(2003, 12, 31) - date(1958, 1, 1)).days + 1))
        body = (
            rng.choice(CN_ID_REGION_CODES)
            + birthday.strftime("%Y%m%d")
            + f"{rng.randrange(1, 1000):03d}"
        )
        weights = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
        checks = "10X98765432"
        value = body + checks[sum(int(body[position]) * weights[position] for position in range(17)) % 11]
        assert _cn_id_valid(value), f"程序身份证校验失败: value={value!r}"
    elif slot == "BANK_CARD":
        total_length = rng.choice((16, 19))
        body = rng.choice(BANK_CARD_BINS)
        body += "".join(str(rng.randrange(10)) for _ in range(total_length - len(body) - 1))
        candidates = [body + str(check) for check in range(10) if _luhn_valid(body + str(check))]
        assert len(candidates) == 1, f"银行卡校验位不唯一: body={body!r} candidates={candidates!r}"
        value = candidates[0]
    else:  # pragma: no cover - TaskSpec 初始化时即会拦截。
        raise AssertionError(f"未知结构化占位符: slot={slot!r}")
    assert not any(banned.casefold() in value.casefold() for banned in BANNED_SUBSTRINGS), (
        f"程序生成值命中禁用清单: slot={slot} value={value!r}"
    )
    return value


def _inject_structured_placeholders(
    raw: str,
    task: TaskSpec,
    run_seed: int,
    index: int,
) -> tuple[str, dict[str, str]]:
    found_slots = re.findall(r"\{\{([A-Z_]+)\}\}", raw)
    expected_slots = list(task.required_slots)
    assert Counter(found_slots) == Counter(expected_slots), (
        f"结构化占位符不完整或多余: category={task.category} variant={task.variant} "
        f"actual={found_slots!r} expected={expected_slots!r}"
    )
    values: dict[str, str] = {}
    for slot in expected_slots:
        assert slot in STRUCTURED_PLACEHOLDERS, f"TaskSpec 使用未知占位符: slot={slot!r}"
        token = "{{" + slot + "}}"
        wrapper = f'<E t="{slot}" c="high" i="0">{token}</E>'
        assert raw.count(wrapper) == 1, (
            f"占位符必须完整包在对应 high/i=0 E 标签中: slot={slot} wrapper={wrapper!r} raw={raw!r}"
        )
        value = _generate_structured_value(slot, run_seed, index)
        values[slot] = value
        raw = raw.replace(token, value, 1)
    assert "{{" not in raw and "}}" not in raw, f"替换后仍有占位符: raw={raw!r}"
    return raw, values


def _age_literal_variants(age_band: str) -> tuple[str, ...]:
    variants = {
        "18-25 岁": ("18-25岁", "18—25岁", "18至25岁", "18到25岁", "十八至二十五岁", "十八到二十五岁"),
        "26-35 岁": ("26-35岁", "26—35岁", "26至35岁", "26到35岁", "二十六至三十五岁", "二十六到三十五岁"),
        "36-45 岁": ("36-45岁", "36—45岁", "36至45岁", "36到45岁", "三十六至四十五岁", "三十六到四十五岁"),
        "46-60 岁": ("46-60岁", "46—60岁", "46至60岁", "46到60岁", "四十六至六十岁", "四十六到六十岁"),
        "60 岁以上": ("60岁以上", "60岁及以上", "六十岁以上", "六十岁及以上", "六十多岁"),
    }
    assert age_band in variants, f"未知年龄段种子: age_band={age_band!r}"
    compact = age_band.replace(" ", "")
    return tuple(dict.fromkeys((age_band, compact, *variants[age_band])))


def _seed_literal_hits(text: str, seed: SeedSpec) -> dict[str, list[str]]:
    candidates = {
        "region": (seed.region,),
        "profession": (seed.profession,),
        "age_band": _age_literal_variants(seed.age_band),
    }
    return {
        dimension: sorted({literal for literal in literals if literal in text})
        for dimension, literals in candidates.items()
    }


def _assert_no_banned(text: str, *, origin: str) -> None:
    lowered = text.casefold()
    hits = [item for item in BANNED_SUBSTRINGS if item.casefold() in lowered]
    assert not hits, f"命中禁用清单: origin={origin} hits={hits!r} text={text!r}"


def _char_4grams(text: str) -> set[str]:
    return {text[index:index + 4] for index in range(max(0, len(text) - 3))}


def _fourgram_jaccard(left: str, right: str) -> float:
    left_grams, right_grams = _char_4grams(left), _char_4grams(right)
    union = left_grams | right_grams
    return len(left_grams & right_grams) / len(union) if union else 1.0


def _assert_not_structurally_repeated(
    text: str,
    references: list[tuple[str, str]],
    *,
    origin: str,
) -> None:
    violations = [
        (reference_id, _fourgram_jaccard(text, reference_text))
        for reference_id, reference_text in references
        # 验收要求所有 pair 严格低于 0.35，因此边界值也在生成阶段淘汰。
        if _fourgram_jaccard(text, reference_text) >= SIMILARITY_THRESHOLD
    ]
    assert not violations, (
        f"字符 4-gram 措辞复用达到或超过阈值: origin={origin} threshold={SIMILARITY_THRESHOLD} "
        f"matches={[(key, round(score, 6)) for key, score in violations]!r} text={text!r}"
    )


def _span_snapshots(spans: list[Any]) -> list[tuple[Any, ...]]:
    return [
        (
            span.start,
            span.end,
            span.text,
            span.entity_type.value,
            span.score,
            span.status,
            span.conflict,
        )
        for span in spans
    ]


def _make_record(
    raw: str,
    task: TaskSpec,
    seed: SeedSpec,
    model: ModelSpec,
    run_seed: int,
    index: int,
) -> dict[str, Any]:
    assert "〈此处填" not in raw, f"模型复制了格式占位示例: index={index} raw={raw!r}"
    raw, _ = _inject_structured_placeholders(raw, task, run_seed, index)
    text, entities, decoys = parse_inline_tagged(raw)
    lang = detect_lang(text)
    assert lang is not None, f"无法派生 lang: index={index} text={text!r}"
    record = {
        "id": f"synth_smoke_s{run_seed}_{task.category}_{index + 1:02d}",
        "text": text,
        "lang": lang,
        "source": f"synth-{model.vendor}",
        "scenario": seed.scenario,
        "difficulty": task.difficulty,
        "entities": entities,
        "ignore_spans": [],
        "decoys": decoys,
        "user_requirement": None,
    }
    validate_records([record], origin=f"model={model.model_id} index={index}", require_empty_examples=False)
    _assert_task_coverage(record, task, seed, run_seed=run_seed, index=index)
    return record


def _assert_task_coverage(
    record: dict[str, Any],
    task: TaskSpec,
    seed: SeedSpec,
    *,
    run_seed: int,
    index: int,
) -> None:
    text = record["text"]
    entities = record["entities"]
    decoys = record["decoys"]
    assert seed.min_length <= len(text) <= seed.max_length, (
        f"文本长度没有执行随机种子: category={task.category} actual={len(text)} "
        f"expected={seed.min_length}-{seed.max_length} length_seed={seed.length_name!r}"
    )
    scenario_markers = {
        "medical": ("病历", "就诊", "体检", "医生", "患者"),
        "chat": ("聊天", "消息", "回复", "群里", "私信"),
        "form": ("表格", "登记", "填写", "申请", "收件栏"),
        "news": ("报道", "记者", "据悉", "消息称", "近日"),
    }
    if seed.scenario == "interview":
        scenario_matches = "采访" in text or ("问" in text and "答" in text)
        expected_markers: Any = ("采访", "问+答")
    else:
        expected_markers = scenario_markers[seed.scenario]
        scenario_matches = any(marker in text for marker in expected_markers)
    assert scenario_matches, (
        f"正文没有执行 scenario 种子: scenario={seed.scenario!r} "
        f"markers={expected_markers!r} text={text!r}"
    )
    allows_decoy = task.category == "b4" and task.variant == 2
    if not allows_decoy:
        assert not decoys, (
            f"只有指定 b4 混合样本允许 D 标签: category={task.category} "
            f"variant={task.variant} decoys={decoys!r}"
        )

    implicit_entities = [entity for entity in entities if entity["implicit"]]
    assert all(
        entity["label"] == EntityType.CUSTOM.value and entity["certainty"] == "medium"
        for entity in implicit_entities
    ), f"隐性实体必须是 CUSTOM/medium: entities={implicit_entities!r}"
    if task.category != "b1":
        assert not implicit_entities, (
            f"非 b1 冒烟样本不得额外制造隐性实体: category={task.category} "
            f"entities={implicit_entities!r}"
        )

    seed_hits = _seed_literal_hits(text, seed)
    leaked_dimensions = [dimension for dimension, hits in seed_hits.items() if hits]
    assert not leaked_dimensions, (
        f"种子设定被字面抄入正文: category={task.category} dimensions={leaked_dimensions!r}"
    )
    _assert_no_banned(text, origin=record["id"])
    assert not re.search(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]", text), (
        f"中文正文不应在标签两侧留下排版空格: category={task.category} text={text!r}"
    )

    rule_spans, rule_trace = detect_rule_spans(
        text,
        Strategy.MASK,
        enabled_types=set(EntityType),
    )
    lite_spans, lite_trace = detect_lite_ner_spans(
        text,
        Strategy.MASK,
        enabled_types=set(EntityType),
        language="auto",
    )
    assert rule_trace.status == "done" and lite_trace.status == "done", (
        f"候选检测器未完成: id={record['id']} "
        f"rule=({rule_trace.status},{rule_trace.detail}) "
        f"lite=({lite_trace.status},{lite_trace.detail})"
    )
    labelled_spans = [*entities, *decoys]
    uncovered_regions = [
        match.group()
        for match in ABSOLUTE_REGION_PATTERN.finditer(text)
        if not any(match.start() < span["end"] and span["start"] < match.end() for span in labelled_spans)
    ]
    uncovered_regions.extend(
        region
        for region in REGIONS
        for match in re.finditer(re.escape(region), text)
        if not any(match.start() < span["end"] and span["start"] < match.end() for span in labelled_spans)
    )
    assert not uncovered_regions, (
        f"正文出现目标外的绝对地区名: id={record['id']} matches={uncovered_regions!r}"
    )
    if task.category != "b1":
        uncovered_people = [
            match.group()
            for match in DEFINITE_PERSON_PATTERN.finditer(text)
            if not any(
                match.start() < span["end"] and span["start"] < match.end()
                for span in labelled_spans
            )
        ]
        assert not uncovered_people, (
            f"非 b1 正文出现未标关系/描述型人物隐私: id={record['id']} matches={uncovered_people!r}"
        )
    unexpected_candidates = [
        (origin, candidate)
        for origin, candidates in (("RULE", rule_spans), ("NER-LITE", lite_spans))
        for candidate in candidates
        if not any(
            candidate.start < span["end"] and span["start"] < candidate.end
            for span in labelled_spans
        )
    ]
    assert not unexpected_candidates, (
        f"检测器发现未被 gold/decoy 覆盖的候选: id={record['id']} "
        f"unexpected={[(origin, *_span_snapshots([candidate])[0]) for origin, candidate in unexpected_candidates]!r} "
        f"labelled={labelled_spans!r}"
    )
    rule_signatures = {(span.start, span.end, span.entity_type) for span in rule_spans}
    for entity in entities:
        entity_type = EntityType(entity["label"])
        if entity_type in RULE_ENTITY_TYPES:
            signature = (entity["start"], entity["end"], entity_type)
            assert signature in rule_signatures, (
                f"结构化 gold 与规则候选不一致: entity={entity!r} "
                f"rule_signatures={rule_signatures!r}"
            )
        if entity_type == EntityType.PERSON and re.fullmatch(r"[\u4e00-\u9fff]{2,4}", entity["text"]):
            trailing = text[entity["end"]:]
            assert not re.match(r"(?:先生|女士|老师|教授|主任|医生|博士|院长)", trailing), (
                f"中文人名没有包含紧连职称: entity={entity!r} trailing={trailing[:10]!r}"
            )

    if task.category == "b1":
        assert len(entities) == 2 and len(implicit_entities) == 2, (
            f"b1 必须且只能有两个隐性人物指称: entities={entities!r}"
        )
        assert len({entity["text"] for entity in entities}) == 2, (
            f"b1 两个隐性指称表面词不得相同: entities={entities!r}"
        )
        invalid_prefix = re.compile(
            r"^(?:的|过的|带过的|(?:\d+|[一二三四五六七八九十两几]+)"
            r"(?:年|月|天|周|小时|分钟)(?:前|后|来)?(?:在|于)?|"
            r"(?:前|上)(?:一个?|两|几)?(?:季度|月份?|周|星期|年度)(?:在|于)?)"
        )
        assert not any(invalid_prefix.match(entity["text"]) for entity in entities), (
            f"b1 隐性指称吞掉关系主体或前置状语: entities={entities!r}"
        )
        embedded_name = re.compile(r"(?:老|小)[\u4e00-\u9fff](?:他|她)(?:的)?")
        assert not any(embedded_name.search(entity["text"]) for entity in entities), (
            f"b1 关系链嵌入了姓氏式称呼，无法只用一个 CUSTOM span 完整标注: entities={entities!r}"
        )
        adjacent_relation_subjects = [
            entity
            for entity in entities
            if re.search(
                r"(?:师傅|导师|妻子|丈夫|父亲|母亲|哥哥|姐姐)$",
                text[:entity["start"]],
            )
        ]
        assert not adjacent_relation_subjects, (
            f"b1 关系主体紧贴在标签外，span 边界不完整: entities={adjacent_relation_subjects!r}"
        )
        relation_markers = (
            "弟", "妹", "哥", "姐", "父", "母", "丈夫", "妻", "导师", "师傅",
            "师兄", "师姐", "同门", "带过", "带我", "带他", "带她", "推荐",
        )
        description_markers = ("这位", "那位", "刚才", "负责", "戴着", "坐在", "发言", "接诊", "陪同")
        assert any(any(marker in entity["text"] for marker in relation_markers) for entity in entities), (
            f"b1 缺少关系型指称: entities={entities!r}"
        )
        if task.variant == 2:
            strong_relation_markers = (
                "弟", "妹", "哥", "姐", "父", "母", "丈夫", "妻", "配偶",
                "导师", "带教", "学生", "徒弟", "同门", "师兄", "师姐", "带过",
            )
            assert any(
                any(marker in entity["text"] for marker in strong_relation_markers)
                for entity in entities
            ), f"b1 变体 2 缺少真正的多层亲属/师承关系: entities={entities!r}"
        assert any(any(marker in entity["text"] for marker in description_markers) for entity in entities), (
            f"b1 缺少描述或指代型指称: entities={entities!r}"
        )
        assert not any(EntityType(entity["label"]) in RULE_ENTITY_TYPES for entity in entities), (
            f"b1 不应堆砌结构化 PII: entities={entities!r}"
        )
    elif task.category == "b2":
        address_entities = [entity for entity in entities if entity["label"] == EntityType.ADDRESS.value]
        required_markers = ("路", "号") if task.variant == 1 else ("街", "号")
        assert len(address_entities) == 1 and all(
            marker in address_entities[0]["text"] for marker in required_markers
        ), (
            f"b2 门牌地址覆盖不足: required={required_markers} addresses={address_entities!r}"
        )
        assert len(entities) == 1, f"b2 门牌地址必须是唯一实体: entities={entities!r}"
        if task.variant == 2:
            assert not re.search(r"(?:该|这位|那位).{0,8}(?:教师|医生|护士|工程师|律师|患者)", text), (
                f"b2 表单样本不得额外制造描述型人物实体: text={text!r}"
            )
        assert all(
            entity["label"] == EntityType.ADDRESS.value
            and entity["certainty"] == "high"
            and entity["implicit"] is False
            for entity in entities
        ), f"b2 地址属性错误: entities={entities!r}"
    elif task.category == "b3":
        assert record["lang"] == "zh-en", f"b3 必须派生为 zh-en: lang={record['lang']!r} text={text!r}"
        matches = [
            entity
            for entity in entities
            if (
                entity["label"] == EntityType.PERSON.value
                and entity["certainty"] == "high"
                and entity["implicit"] is False
                and re.fullmatch(r"[A-Z][a-z]{2,} [A-Z][a-z]{2,}", entity["text"])
            )
        ]
        assert len(entities) == 1 and len(matches) == 1, (
            f"b3 必须且只能标一个新拟双词英文姓名: entities={entities!r}"
        )
        person = matches[0]
        assert text.count(person["text"]) == 1, (
            f"b3 英文姓名必须只出现一次: entity={person!r} text={text!r}"
        )
        trailing = text[person["end"]:person["end"] + 6]
        title_match = re.match(
            r"(?:老师|医生|护士|记者|教练|顾问|"
            r"[\u4e00-\u9fff]{0,4}(?:经理|总监|主管|主任)|"
            r"[\u4e00-\u9fff]{1,4}(?:指导|监督|督导|设计|调度)|"
            r"[\u4e00-\u9fff]{1,4}(?:师|员|长))",
            trailing,
        )
        assert title_match is not None, (
            f"b3 英文姓名后没有紧接中文职业称谓: entity={person!r} trailing={trailing!r}"
        )
        title = title_match.group()
        profession_grams = {
            seed.profession[position:position + 2]
            for position in range(max(0, len(seed.profession) - 1))
        }
        title_grams = {
            title[position:position + 2]
            for position in range(max(0, len(title) - 1))
        }
        assert not (profession_grams & title_grams), (
            f"b3 把职业种子换成近似短称后直接抄入正文: seed_profession={seed.profession!r} "
            f"title={title!r} shared_2grams={sorted(profession_grams & title_grams)!r}"
        )
        latin_sequences = re.findall(r"[A-Za-z]{2,}", text)
        name_sequences = re.findall(r"[A-Za-z]{2,}", person["text"])
        assert len(latin_sequences) >= len(name_sequences) + 2, (
            f"b3 缺少姓名之外的自然英文短语: sequences={latin_sequences!r} entity={person!r}"
        )
    elif task.category == "b4":
        expected = {
            slot: _generate_structured_value(slot, run_seed, index)
            for slot in task.required_slots
        }
        expected_surfaces = set(expected.values())
        for slot, surface in expected.items():
            matches = [entity for entity in entities if entity["text"] == surface]
            assert text.count(surface) == 1 and len(matches) == 1, (
                f"b4 程序注入值必须在正文和 gold 中各出现一次: slot={slot} "
                f"surface={surface!r} text_count={text.count(surface)} matches={matches!r}"
            )
            entity = matches[0]
            assert (
                entity["label"] == EntityType(slot).value
                and entity["certainty"] == "high"
                and entity["implicit"] is False
            ), f"b4 程序注入实体属性错误: slot={slot} entity={entity!r}"
            host_sentence = sentence_for_span(text, entity["start"], entity["end"])
            assert re.search(r"(?:测试|演示|示例|虚构|占位|假号|无效)", host_sentence) is None, (
                f"b4 正文把程序注入的真实 PII 解释成假值: slot={slot} "
                f"entity={entity!r} sentence={host_sentence!r}"
            )
        assert re.search(
            r"(?:它|那|这个|该(?:号码|卡号)?).{0,12}(?:测试|演示|示例|虚构|占位|假)",
            text,
        ) is None, f"b4 正文用跨句指代否定程序注入 PII: text={text!r}"
        extras = [entity for entity in entities if entity["text"] not in expected_surfaces]
        if task.variant == 1:
            assert not extras, f"b4 变体 1 不应增加实体: extras={extras!r}"
            assert not decoys, f"b4 变体 1 不应有诱饵: decoys={decoys!r}"
        else:
            assert not extras, f"b4 变体 2 不应增加实体: extras={extras!r}"
            assert len(decoys) == 1, f"b4 变体 2 必须覆盖一个非联系方式诱饵: decoys={decoys!r}"
            assert re.search(r"[A-Za-z0-9]", decoys[0]["text"]), (
                f"b4 诱饵应是可能被误认的编号/代号/示例值，而非普通词: decoy={decoys[0]!r}"
            )
            assert any(
                marker in decoys[0]["reason"]
                for marker in ("示例", "占位", "虚构", "公共", "非个人", "非真实")
            ), f"b4 诱饵 reason 没有说明非个人属性: decoy={decoys[0]!r}"
            assert not any(
                candidate.start < decoys[0]["end"] and decoys[0]["start"] < candidate.end
                for candidate in rule_spans
            ), f"b4 诱饵不得形似结构化联系方式: decoy={decoys[0]!r} rules={rule_spans!r}"
        unexpected_rules = [
            candidate
            for candidate in rule_spans
            if candidate.text not in expected_surfaces
        ]
        assert not unexpected_rules, (
            f"b4 模型自行编写了程序占位符之外的结构化 PII: id={record['id']} "
            f"expected={sorted(expected_surfaces)!r} detected={_span_snapshots(rule_spans)!r}"
        )
        assert rule_spans, (
            f"b4 实测未产生规则候选: id={record['id']} "
            f"detected={_span_snapshots(rule_spans)!r}"
        )
    elif task.category == "b5":
        if task.variant == 1:
            addresses = [entity for entity in entities if entity["label"] == EntityType.ADDRESS.value]
            assert len(addresses) == 1, f"b5 必须且只能标一个地址: addresses={addresses!r}"
            address = addresses[0]
            assert (
                address["certainty"] == "high"
                and address["implicit"] is False
            ), f"b5 地址边界或属性错误: address={address!r} text={text!r}"
            assert (
                "区" in address["text"]
                and any(marker in address["text"] for marker in ("路", "街", "道", "巷"))
                and "号" in address["text"]
            ), (
                f"b5 地址必须包含区名、道路名和门牌号: address={address!r}"
            )
        else:
            people = [entity for entity in entities if entity["label"] == EntityType.PERSON.value]
            assert len(people) == 1, f"b5 必须且只能标一个带职称姓名: entities={entities!r}"
            person = people[0]
            assert (
                re.fullmatch(r"[\u4e00-\u9fff]{3}副主任", person["text"])
                and person["certainty"] == "high"
                and person["implicit"] is False
            ), f"b5 带职称人名属性错误: entity={person!r}"
        assert len(entities) == 1, f"b5 边界样本不得增加实体: entities={entities!r}"
        boundary_matches = [
            (gold, candidate)
            for gold in entities
            for candidate in lite_spans
            if candidate.entity_type.value == gold["label"]
            and candidate.start < gold["end"]
            and gold["start"] < candidate.end
            and (candidate.start, candidate.end) != (gold["start"], gold["end"])
        ]
        assert lite_trace.status == "done", (
            f"b5 NER-LITE 未完成: status={lite_trace.status} detail={lite_trace.detail}"
        )
        assert boundary_matches, (
            f"b5 没有实测到与 gold 重叠但边界不等的同类候选: id={record['id']} "
            f"gold={entities!r} detected={_span_snapshots(lite_spans)!r} "
            f"trace.status={lite_trace.status} detail={lite_trace.detail}"
        )


def _generate_one(
    client: httpx.Client,
    model: ModelSpec,
    settings: GenerationSettings,
    task: TaskSpec,
    seed: SeedSpec,
    run_seed: int,
    index: int,
    max_retries: int,
    forbidden_texts: set[str],
    similarity_references: list[tuple[str, str]],
) -> dict[str, Any]:
    prompt = _user_prompt(task, seed, index)
    attempt_prompt = prompt
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = _completion_content(client, model, settings, attempt_prompt)
            record = _make_record(raw, task, seed, model, run_seed, index)
            assert record["text"] not in forbidden_texts, (
                f"生成文本与现有/本轮数据逐字重复: text={record['text']!r}"
            )
            _assert_not_structurally_repeated(
                record["text"],
                similarity_references,
                origin=record["id"],
            )
            print(
                f"生成成功: {index + 1}/{EXPECTED_SMOKE_COUNT} category={task.category} "
                f"model={model.model_id} attempt={attempt} chars={len(record['text'])}"
            )
            return record
        except (AssertionError, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            last_error = exc
            print(
                f"生成重试: index={index + 1} category={task.category} model={model.model_id} "
                f"attempt={attempt}/{max_retries} error={exc}",
                file=sys.stderr,
            )
            error_text = str(exc)
            for slot in task.required_slots:
                error_text = error_text.replace(
                    _generate_structured_value(slot, run_seed, index),
                    "{{" + slot + "}}",
                )
            compact_error = " ".join(error_text.split())[:500]
            attempt_prompt = (
                f"{prompt}\n\n上次输出未通过程序校验：{compact_error}\n"
                "请完全重写正文，只修正该问题；尤其只能使用规定的 E/D 标签。\n\n"
                f"{NO_EXTRA_PROPER_NOUN_INSTRUCTION}\n\n{SEED_CONTEXT_ONLY_INSTRUCTION}"
            )
            if attempt < max_retries:
                time.sleep(min(2 ** (attempt - 1), 4))
    assert last_error is not None
    raise AssertionError(
        f"样本生成失败: index={index + 1} category={task.category} "
        f"model={model.model_id} attempts={max_retries} last_error={last_error}"
    ) from last_error


def _text_set(path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    rows = read_jsonl(path.resolve())
    texts = {row["text"] for row in rows}
    assert len(texts) == len(rows), (
        f"参照集内部有重复文本: path={path} samples={len(rows)} unique={len(texts)}"
    )
    return rows, texts


def _dedup_counts(
    records: list[dict[str, Any]],
    test_a_texts: set[str],
    dev_texts: set[str],
    previous_smoke_texts: set[str],
) -> dict[str, int]:
    generated_texts = [record["text"] for record in records]
    counts = {
        "generated_internal": len(generated_texts) - len(set(generated_texts)),
        "test_a": sum(text in test_a_texts for text in generated_texts),
        "dev": sum(text in dev_texts for text in generated_texts),
        "previous_smoke": sum(text in previous_smoke_texts for text in generated_texts),
    }
    assert all(value == 0 for value in counts.values()), f"跨来源去重失败: counts={counts}"
    return counts


def _jsonl_bytes(records: list[dict[str, Any]]) -> bytes:
    payload = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
    return payload.encode("utf-8")


def _checkpoint_path(output: Path) -> Path:
    return output.resolve().with_name(f".{output.name}.checkpoint.json")


def _checkpoint_identity(
    *,
    count: int,
    run_seed: int,
    config_path: Path,
    previous_smoke_sha256: str | None,
) -> dict[str, Any]:
    contract = {
        "system_prompt": SYSTEM_PROMPT,
        "tasks": [
            {
                "category": task.category,
                "variant": task.variant,
                "difficulty": task.difficulty,
                "requirement": task.requirement,
                "required_slots": task.required_slots,
            }
            for task in TASKS
        ],
        "scenarios": SCENARIOS,
        "regions": REGIONS,
        "professions": PROFESSIONS,
        "age_bands": AGE_BANDS,
        "lengths": LENGTHS,
        "smoke_length_order": SMOKE_LENGTH_ORDER,
        "length_guidance": LENGTH_GUIDANCE,
        "scenario_guidance": SCENARIO_GUIDANCE,
        "banned_substrings": BANNED_SUBSTRINGS,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "inline_schema": '<E t="TYPE" c="CERTAINTY" i="0|1">text</E>|<D r="reason">text</D>',
    }
    contract_payload = json.dumps(
        contract,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "schema_version": 3,
        "count": count,
        "seed": run_seed,
        "config_sha256": _file_sha256(config_path.resolve()),
        "generator_script_sha256": _file_sha256(Path(__file__).resolve()),
        "generation_contract_sha256": _sha256_bytes(contract_payload),
        "previous_smoke_sha256": previous_smoke_sha256,
    }


def _load_checkpoint(
    path: Path,
    identity: dict[str, Any],
    assignments: list[tuple[TaskSpec, SeedSpec, ModelSpec]],
) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    body = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(body, dict) and isinstance(body.get("records"), (list, dict)), (
        f"断点文件结构非法: path={path} type={type(body).__name__}"
    )
    actual_identity = {key: body.get(key) for key in identity}
    if actual_identity != identity:
        print(
            f"断点文件口径不同，忽略全部旧记录: path={path} "
            f"actual={actual_identity} expected={identity}",
            file=sys.stderr,
        )
        return {}
    raw_records = body["records"]
    indexed_records: list[tuple[int, dict[str, Any]]]
    if isinstance(raw_records, list):
        indexed_records = list(enumerate(raw_records))
    else:
        indexed_records = []
        for raw_index, record in raw_records.items():
            assert isinstance(raw_index, str) and raw_index.isdigit(), (
                f"断点索引非法: path={path} index={raw_index!r}"
            )
            indexed_records.append((int(raw_index), record))
        indexed_records.sort()
    assert len(indexed_records) <= len(assignments), (
        f"断点记录数越界: path={path} records={len(indexed_records)} assignments={len(assignments)}"
    )
    valid_records: dict[int, dict[str, Any]] = {}
    for index, record in indexed_records:
        assert 0 <= index < len(assignments), (
            f"断点索引越界: path={path} index={index} assignments={len(assignments)}"
        )
        task, seed, model = assignments[index]
        try:
            validate_records(
                [record],
                origin=f"checkpoint={path} index={index}",
                require_empty_examples=False,
            )
            _assert_task_coverage(record, task, seed, run_seed=identity["seed"], index=index)
            expected_source = f"synth-{model.vendor}"
            assert record["source"] == expected_source, (
                f"断点 source 与模型轮换不符: index={index} actual={record['source']!r} "
                f"expected={expected_source!r}"
            )
        except AssertionError as exc:
            print(
                f"断点丢弃不合格记录: path={path} index={index} error={exc}",
                file=sys.stderr,
            )
            continue
        valid_records[index] = record
    print(f"恢复断点: path={path} records={len(valid_records)}/{len(indexed_records)}")
    return valid_records


def _write_checkpoint(
    path: Path,
    identity: dict[str, Any],
    records: dict[int, dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        **identity,
        "records": {str(index): records[index] for index in sorted(records)},
    }
    payload = (json.dumps(body, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    temp_path = path.with_name(f".{path.name}.tmp")
    temp_path.write_bytes(payload)
    temp_path.replace(path)
    assert path.read_bytes() == payload, f"断点原子写入后字节不一致: path={path}"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _generator_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_outputs(
    output: Path,
    manifest_dir: Path,
    records: list[dict[str, Any]],
    models: list[ModelSpec],
    settings: GenerationSettings,
    seeds: list[SeedSpec],
    config_path: Path,
    run_seed: int,
    replace_existing: bool,
    previous_smoke_sha256: str | None,
) -> tuple[Path, Path, str]:
    payload = _jsonl_bytes(records)
    digest = _sha256_bytes(payload)
    output = output.resolve()
    manifest_path = (manifest_dir.resolve() / f"{output.name}.manifest.json")
    source_distribution = Counter(record["source"] for record in records)
    category_distribution = Counter(_task_for_index(index).category for index in range(len(records)))
    script_path = Path(__file__).resolve()
    manifest = {
        "file": output.name,
        "sha256": digest,
        "n_samples": len(records),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "generator_commit": _generator_commit(),
        "generator_script_sha256": _file_sha256(script_path),
        "derive_args": f"--count {len(records)} --seed {run_seed}",
        "source_distribution": dict(sorted(source_distribution.items())),
        "category_distribution": dict(sorted(category_distribution.items())),
        "models": [model.model_id for model in models],
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "config_sha256": _file_sha256(config_path.resolve()),
        "seed_combinations": [seed.display() for seed in seeds],
        "previous_smoke_sha256": previous_smoke_sha256,
        "fourgram_jaccard_threshold": SIMILARITY_THRESHOLD,
    }
    manifest_payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    # 先比较两个目标，任何冲突都在写文件之前失败，避免数据与 manifest 半更新。
    write_output = not output.exists() or output.read_bytes() != payload
    if output.exists() and write_output:
        existing_payload = output.read_bytes()
        assert replace_existing, (
            f"拒绝覆盖已有且内容不同的冒烟数据: path={output} "
            f"existing_sha256={_sha256_bytes(existing_payload)} new_sha256={digest}"
        )

    write_manifest = not manifest_path.exists()
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        stable_keys = set(manifest) - {"created_at", "generator_commit"}
        differences = {
            key: (existing.get(key), manifest.get(key))
            for key in sorted(stable_keys)
            if existing.get(key) != manifest.get(key)
        }
        if differences:
            assert replace_existing, (
                f"拒绝覆盖口径不同的 manifest: path={manifest_path} differences={differences}"
            )
            write_manifest = True

    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if write_output:
        output_temp = output.with_name(f".{output.name}.tmp")
        output_temp.write_bytes(payload)
        output_temp.replace(output)
    if write_manifest:
        manifest_temp = manifest_path.with_name(f".{manifest_path.name}.tmp")
        manifest_temp.write_bytes(manifest_payload)
        manifest_temp.replace(manifest_path)
    assert output.read_bytes() == payload, f"落盘 JSONL 字节不一致: path={output}"
    return output, manifest_path, digest


def _assert_similarity_contract(
    records: list[dict[str, Any]],
    previous_records: list[dict[str, Any]],
) -> tuple[float, tuple[str, str] | None, float]:
    pair_scores = [
        (left["id"], right["id"], _fourgram_jaccard(left["text"], right["text"]))
        for left, right in itertools.combinations(records, 2)
    ]
    maximum = max(pair_scores, key=lambda item: item[2]) if pair_scores else None
    assert maximum is None or maximum[2] < SIMILARITY_THRESHOLD, (
        f"本轮样本 4-gram Jaccard 未低于阈值: max={maximum!r} threshold={SIMILARITY_THRESHOLD}"
    )
    # 上一批只按验收 6 做逐字去重；跨批同一索引的确定性注入值会人为抬高
    # raw 4-gram，因此这里只报告，不把它混入本批“两两”硬门槛。
    previous_scores = [
        _fourgram_jaccard(record["text"], previous["text"])
        for record in records
        for previous in previous_records
    ]
    previous_maximum = max(previous_scores, default=0.0)
    return (
        maximum[2] if maximum else 0.0,
        (maximum[0], maximum[1]) if maximum else None,
        previous_maximum,
    )


def _distinct_fourgram_ratio(texts: list[str]) -> tuple[int, int, float]:
    unique: set[str] = set()
    total = 0
    for text in texts:
        grams = [text[index:index + 4] for index in range(max(0, len(text) - 3))]
        unique.update(grams)
        total += len(grams)
    return len(unique), total, len(unique) / total if total else 0.0


def _repeated_prefixes(texts: list[str]) -> dict[str, int]:
    counts = Counter(text[:8] for text in texts)
    return dict(sorted((prefix, count) for prefix, count in counts.items() if count >= 2))


def _print_diversity_statistics(
    records: list[dict[str, Any]],
    assignments: list[tuple[TaskSpec, SeedSpec, ModelSpec]],
) -> None:
    overall_texts = [record["text"] for record in records]
    unique, total, ratio = _distinct_fourgram_ratio(overall_texts)
    print(f"distinct-4gram[overall]: unique={unique} total={total} ratio={ratio:.6f}")
    print(f"重复首8字前缀[overall]: {_repeated_prefixes(overall_texts)}")
    categories = sorted({task.category for task, _, _ in assignments})
    for category in categories:
        texts = [
            record["text"]
            for record, (task, _, _) in zip(records, assignments, strict=True)
            if task.category == category
        ]
        unique, total, ratio = _distinct_fourgram_ratio(texts)
        print(f"distinct-4gram[{category}]: unique={unique} total={total} ratio={ratio:.6f}")
        print(f"重复首8字前缀[{category}]: {_repeated_prefixes(texts)}")


def _print_detector_evidence(
    records: list[dict[str, Any]],
    assignments: list[tuple[TaskSpec, SeedSpec, ModelSpec]],
) -> None:
    for record, (task, _, _) in zip(records, assignments, strict=True):
        if task.category == "b4":
            spans, trace = detect_rule_spans(
                record["text"],
                Strategy.MASK,
                enabled_types=set(EntityType),
            )
            assert spans, f"b4 最终复核没有规则候选: id={record['id']} detected={_span_snapshots(spans)!r}"
            print(
                f"检测器实测[{record['id']}]: RULE trace.status={trace.status} "
                f"detail={trace.detail} detected={_span_snapshots(spans)}"
            )
        elif task.category == "b5":
            spans, trace = detect_lite_ner_spans(
                record["text"],
                Strategy.MASK,
                enabled_types=set(EntityType),
                language="auto",
            )
            matches = [
                (gold, candidate)
                for gold in record["entities"]
                for candidate in spans
                if candidate.entity_type.value == gold["label"]
                and candidate.start < gold["end"]
                and gold["start"] < candidate.end
                and (candidate.start, candidate.end) != (gold["start"], gold["end"])
            ]
            assert matches, (
                f"b5 最终复核没有边界不等候选: id={record['id']} "
                f"gold={record['entities']!r} detected={_span_snapshots(spans)!r}"
            )
            print(
                f"检测器实测[{record['id']}]: NER-LITE trace.status={trace.status} "
                f"detail={trace.detail} gold={record['entities']} detected={_span_snapshots(spans)}"
            )


def _print_extra_statistics(
    records: list[dict[str, Any]],
    dedup: dict[str, int],
    assignments: list[tuple[TaskSpec, SeedSpec, ModelSpec]],
) -> None:
    source_counts = Counter(record["source"] for record in records)
    scenario_counts = Counter(record["scenario"] for record in records)
    model_counts = Counter(model.model_id for _, _, model in assignments)
    category_counts = Counter(task.category for task, _, _ in assignments)
    seed_literal_counts = Counter()
    for record, (_, seed, _) in zip(records, assignments, strict=True):
        for dimension, hits in _seed_literal_hits(record["text"], seed).items():
            seed_literal_counts[dimension] += bool(hits)
    assert all(seed_literal_counts[dimension] <= 2 for dimension in ("region", "profession", "age_band")), (
        f"种子词字面出现率超过 2/10: counts={dict(seed_literal_counts)}"
    )
    ordered = lambda values: dict(sorted(values.items()))
    print(f"按 source: {ordered(source_counts)}")
    print(f"按 scenario: {ordered(scenario_counts)}")
    print(f"按 model: {ordered(model_counts)}")
    print(f"按 category: {ordered(category_counts)}")
    print(
        "种子词字面出现: "
        f"region={seed_literal_counts['region']}/{len(records)} "
        f"profession={seed_literal_counts['profession']}/{len(records)} "
        f"age_band={seed_literal_counts['age_band']}/{len(records)}"
    )
    print(f"禁用清单命中: 0/{len(records)}")
    print(f"跨来源重复: {dedup}")
    print("种子组合:")
    for index, (task, seed, model) in enumerate(assignments, start=1):
        print(f"{index:02d}. category={task.category} model={model.model_id} {seed.display()}")
    print("冒烟文本:")
    for record in records:
        print(f"{record['id']}: {record['text']}")


def _self_test() -> None:
    raw = (
        '请联系<E t="PERSON" c="high" i="0">Morgan Hale</E>老师，'
        '培训占位词是<D r="格式示例">demo-token</D>；重复姓名仍是'
        '<E c="high" i="0" t="PERSON">Morgan Hale</E>。'
    )
    text, entities, decoys = parse_inline_tagged(raw)
    assert text[entities[0]["start"]:entities[0]["end"]] == "Morgan Hale", f"首个重复表面词偏移错误: {entities[0]}"
    assert text[entities[1]["start"]:entities[1]["end"]] == "Morgan Hale", f"第二个重复表面词偏移错误: {entities[1]}"
    assert entities[0]["start"] != entities[1]["start"], f"重复表面词被错误复用偏移: entities={entities}"
    record = {
        "id": "synth_parser_selftest",
        "text": text,
        "lang": detect_lang(text),
        "source": "synth-selftest",
        "scenario": "form",
        "difficulty": "decoy",
        "entities": entities,
        "ignore_spans": [],
        "decoys": decoys,
        "user_requirement": None,
    }
    validate_records([record], origin="inline-parser-self-test", require_empty_examples=False)

    structured_raw = (
        '登记手机号<E t="PHONE" c="high" i="0">{{PHONE}}</E>、'
        '邮箱<E t="EMAIL" c="high" i="0">{{EMAIL}}</E>和身份证'
        '<E t="ID_CARD" c="high" i="0">{{ID_CARD}}</E>。'
    )
    injected, values = _inject_structured_placeholders(structured_raw, TASKS[6], 42, 6)
    structured_text, structured_entities, _ = parse_inline_tagged(injected)
    assert _cn_id_valid(values["ID_CARD"]), f"身份证 self-test 失败: values={values!r}"
    structured_rules, structured_trace = detect_rule_spans(
        structured_text,
        Strategy.MASK,
        enabled_types=set(EntityType),
    )
    signatures = {(span.start, span.end, span.text, span.entity_type.value) for span in structured_rules}
    assert all(
        (entity["start"], entity["end"], entity["text"], entity["label"]) in signatures
        for entity in structured_entities
    ), f"程序注入值未被规则层完整检出: entities={structured_entities!r} rules={_span_snapshots(structured_rules)!r}"
    bank_value = _generate_structured_value("BANK_CARD", 42, 7)
    assert _luhn_valid(bank_value), f"银行卡 Luhn self-test 失败: value={bank_value!r}"

    real_sample = (
        "最近群里又提醒大家核对通讯录，我特意把13912345678这个手机号更新了，免得开学通知漏接。"
        "培训材料里给的邮箱格式示例是example@test.com，年轻老师都习惯发邮件，我还是觉得电话最直接。"
        "在西安教了大半辈子书，退休前最后带这一届，还是习惯用电话沟通。"
    )
    entity_only_variant = (
        real_sample
        .replace("13912345678", "18657294316")
        .replace("example@test.com", "sample@invalid.cn")
        .replace("西安", "宁波")
    )
    different_category = (
        "采访中提到，这位六十多岁的软件测试工程师经验丰富。问及团队情况，"
        "答：同事谈到受访者时说，他弟弟也在广州做软件测试。"
    )
    positive_score = _fourgram_jaccard(real_sample, entity_only_variant)
    negative_score = _fourgram_jaccard(real_sample, different_category)
    assert positive_score > SIMILARITY_THRESHOLD, (
        f"只替换实体内容的真实样本变异对未被检出: score={positive_score:.6f}"
    )
    assert negative_score < SIMILARITY_THRESHOLD, (
        f"不同 category 样本被误判: score={negative_score:.6f}"
    )
    try:
        _assert_not_structurally_repeated(
            entity_only_variant,
            [("real-smoke-b4", real_sample)],
            origin="entity-only-variant-self-test",
        )
    except AssertionError:
        pass
    else:  # pragma: no cover - 必须验证实际 gate，而不只验证公式。
        raise AssertionError("只替换实体内容的变异对没有触发 4-gram gate")
    _assert_not_structurally_repeated(
        different_category,
        [("real-smoke-b4", real_sample)],
        origin="different-category-self-test",
    )

    boundary_raw = '表格填好后请寄到<E t="ADDRESS" c="high" i="0">槐湾区青石路86号</E>，材料随后归档。'
    boundary_text, boundary_entities, _ = parse_inline_tagged(boundary_raw)
    lite_spans, lite_trace = detect_lite_ner_spans(
        boundary_text,
        Strategy.MASK,
        enabled_types=set(EntityType),
        language="auto",
    )
    assert any(
        span.entity_type.value == boundary_entities[0]["label"]
        and span.start < boundary_entities[0]["end"]
        and boundary_entities[0]["start"] < span.end
        and (span.start, span.end) != (boundary_entities[0]["start"], boundary_entities[0]["end"])
        for span in lite_spans
    ), f"b5 检测器 self-test 失败: gold={boundary_entities!r} detected={_span_snapshots(lite_spans)!r}"
    person_boundary_raw = '近日报道，登记页上的姓名：<E t="PERSON" c="high" i="0">欧阳岚副主任</E>，资料核对后归档。'
    person_text, person_entities, _ = parse_inline_tagged(person_boundary_raw)
    person_spans, person_trace = detect_lite_ner_spans(
        person_text,
        Strategy.MASK,
        enabled_types=set(EntityType),
        language="auto",
    )
    assert any(
        span.entity_type.value == person_entities[0]["label"]
        and span.start < person_entities[0]["end"]
        and person_entities[0]["start"] < span.end
        and (span.start, span.end) != (person_entities[0]["start"], person_entities[0]["end"])
        for span in person_spans
    ), f"b5 人名检测器 self-test 失败: gold={person_entities!r} detected={_span_snapshots(person_spans)!r}"

    try:
        _assert_no_banned("联系人写作张三", origin="self-test")
    except AssertionError:
        pass
    else:  # pragma: no cover - 明确验证禁用清单真的会响。
        raise AssertionError("禁用清单 self-test 没有拦截张三")
    print("内联解析小样本通过: entities=2 decoys=1 offsets=all_match")
    print(
        f"程序注入小样本通过: rule_trace.status={structured_trace.status} "
        f"phone={values['PHONE']} email={values['EMAIL']} id_card={values['ID_CARD']} "
        f"bank_card={bank_value}"
    )
    print(
        f"4-gram 单元测试通过: entity_only_variant={positive_score:.6f} "
        f"different_category={negative_score:.6f} threshold={SIMILARITY_THRESHOLD}"
    )
    print(
        f"b5 检测器小样本通过: trace.status={lite_trace.status} detail={lite_trace.detail} "
        f"address_detected={_span_snapshots(lite_spans)} person_trace.status={person_trace.status} "
        f"person_detected={_span_snapshots(person_spans)}"
    )


def main() -> None:
    args = parse_args()
    if args.self_test:
        _self_test()
        return

    assert args.count == EXPECTED_SMOKE_COUNT, (
        f"本阶段只允许生成 10 条冒烟样本: actual_count={args.count} expected={EXPECTED_SMOKE_COUNT}"
    )
    assert args.seed == 42, f"本阶段固定冒烟契约只支持 seed=42: actual_seed={args.seed}"
    if args.replace_smoke:
        assert args.output.resolve() == DEFAULT_OUTPUT.resolve(), (
            f"--replace-smoke 只允许默认冒烟路径: actual={args.output.resolve()} "
            f"expected={DEFAULT_OUTPUT.resolve()}"
        )
        assert args.seed == 42 and args.count == EXPECTED_SMOKE_COUNT, (
            f"--replace-smoke 只允许 seed=42/count=10: seed={args.seed} count={args.count}"
        )
    assert args.max_retries >= 1, f"max_retries 必须 >=1: actual={args.max_retries}"
    assert args.timeout > 0, f"timeout 必须为正数: actual={args.timeout}"
    output_path = args.output.resolve()
    if output_path.exists() and not args.replace_smoke:
        raise AssertionError(
            f"冒烟输出已存在，联网前拒绝重复消费 API: path={output_path}；"
            "需要重建时显式传 --replace-smoke"
        )
    previous_records: list[dict[str, Any]] = []
    previous_smoke_sha256: str | None = None
    if output_path.exists():
        previous_records = read_jsonl(output_path)
        validate_records(
            previous_records,
            origin=f"previous-smoke={output_path}",
            require_empty_examples=False,
        )
        previous_smoke_sha256 = _file_sha256(output_path)
        assert len(previous_records) == EXPECTED_SMOKE_COUNT, (
            f"上一批冒烟行数异常: path={output_path} actual={len(previous_records)} "
            f"expected={EXPECTED_SMOKE_COUNT}"
        )
    previous_smoke_texts = {record["text"] for record in previous_records}
    assert len(previous_smoke_texts) == len(previous_records), (
        f"上一批冒烟内部有重复: samples={len(previous_records)} unique={len(previous_smoke_texts)}"
    )
    models, settings = _load_config(args.config.resolve())
    api_key = _load_api_key()
    test_a_rows, test_a_texts = _text_set(args.test_a)
    dev_rows, dev_texts = _text_set(args.dev)
    assert len(test_a_rows) == 800, f"Test-A 行数漂移: actual={len(test_a_rows)} expected=800"
    assert len(dev_rows) == 543, f"dev 行数漂移: actual={len(dev_rows)} expected=543"
    forbidden_texts = test_a_texts | dev_texts | previous_smoke_texts
    seeds = _build_seed_specs(args.seed, args.count)
    assignments = [
        (_task_for_index(index), seeds[index], models[index % len(models)])
        for index in range(args.count)
    ]
    assert Counter(task.category for task, _, _ in assignments) == Counter(
        {"b1": 2, "b2": 2, "b3": 2, "b4": 2, "b5": 2}
    ), f"冒烟类别分布错误: actual={Counter(task.category for task, _, _ in assignments)}"
    checkpoint = _checkpoint_path(args.output)
    checkpoint_identity = _checkpoint_identity(
        count=args.count,
        run_seed=args.seed,
        config_path=args.config,
        previous_smoke_sha256=previous_smoke_sha256,
    )
    checkpoint_records = _load_checkpoint(checkpoint, checkpoint_identity, assignments)
    filtered_records: dict[int, dict[str, Any]] = {}
    similarity_references: list[tuple[str, str]] = []
    for index in sorted(checkpoint_records):
        record = checkpoint_records[index]
        try:
            assert record["text"] not in forbidden_texts, (
                f"断点与参照集逐字重复: id={record['id']}"
            )
            _assert_not_structurally_repeated(
                record["text"],
                similarity_references,
                origin=f"checkpoint/{record['id']}",
            )
        except AssertionError as exc:
            print(f"断点丢弃重复记录: index={index} error={exc}", file=sys.stderr)
            continue
        filtered_records[index] = record
        similarity_references.append((f"current/{record['id']}", record["text"]))
    records_by_index = filtered_records
    resumed_texts = {record["text"] for record in records_by_index.values()}
    assert len(resumed_texts) == len(records_by_index), (
        f"断点内部有重复文本: records={len(records_by_index)} unique={len(resumed_texts)}"
    )
    assert not (resumed_texts & forbidden_texts), (
        "断点与 Test-A/dev/上一批冒烟重复: "
        f"duplicates={len(resumed_texts & forbidden_texts)}"
    )

    headers = {"Authorization": f"Bearer {api_key}"}
    timeout = httpx.Timeout(args.timeout)
    with httpx.Client(base_url=DASHSCOPE_BASE_URL, headers=headers, timeout=timeout) as client:
        model_ids = _list_model_ids(client)
        print("模型 id 列表（接口原始顺序）:")
        for model_id in model_ids:
            print(model_id)
        missing_models = [model.model_id for model in models if model.model_id not in model_ids]
        assert not missing_models, (
            f"配置模型不在百炼模型列表中: missing={missing_models} configured={[model.model_id for model in models]}"
        )
        print(f"轮换模型: {[f'{model.vendor}:{model.model_id}' for model in models]}")

        for index in range(len(assignments)):
            if index in records_by_index:
                continue
            task, seed, model = assignments[index]
            record = _generate_one(
                client,
                model,
                settings,
                task,
                seed,
                args.seed,
                index,
                args.max_retries,
                forbidden_texts | {item["text"] for item in records_by_index.values()},
                [
                    *( (f"current/{item['id']}", item["text"]) for item in records_by_index.values() ),
                ],
            )
            records_by_index[index] = record
            _write_checkpoint(
                checkpoint,
                checkpoint_identity,
                records_by_index,
            )

    assert set(records_by_index) == set(range(len(assignments))), (
        f"冒烟记录索引不完整: actual={sorted(records_by_index)} "
        f"expected={list(range(len(assignments)))}"
    )
    records = [records_by_index[index] for index in range(len(assignments))]

    dedup = _dedup_counts(
        records,
        test_a_texts,
        dev_texts,
        previous_smoke_texts,
    )
    pair_max, pair_ids, previous_pair_max = _assert_similarity_contract(
        records,
        previous_records,
    )
    stats = validate_records(records, origin=str(args.output.resolve()), require_empty_examples=False)
    assert stats["empty_entities"] == 0, f"五类 Test-B 每条都应含实体: stats={stats}"
    assert stats["empty_decoys"] > 0, f"冒烟集未覆盖无诱饵样本: stats={stats}"
    output, manifest, digest = _write_outputs(
        args.output,
        args.manifest_dir,
        records,
        models,
        settings,
        seeds,
        args.config,
        args.seed,
        args.replace_smoke,
        previous_smoke_sha256,
    )
    # 写盘后走命令行校验器同一路径，防止内存对象正确而序列化失真。
    persisted_stats = validate_file(
        output,
        print_output=False,
        require_empty_examples=False,
    )
    assert persisted_stats == stats, (
        f"落盘前后统计不一致: before={stats} after={persisted_stats}"
    )
    if checkpoint.exists():
        checkpoint.unlink()
    print_statistics(stats, "Test-B/C 合成冒烟集")
    print(
        f"4-gram Jaccard: new_pair_max={pair_max:.6f} pair={pair_ids} "
        f"previous_smoke_max={previous_pair_max:.6f} threshold={SIMILARITY_THRESHOLD}"
    )
    _print_diversity_statistics(records, assignments)
    _print_detector_evidence(records, assignments)
    _print_extra_statistics(records, dedup, assignments)
    print(f"gold 校验通过: path={output}")
    print(f"manifest: path={manifest}")
    print(f"数据文件: {output} / {len(records)} 行 / sha256={digest}")


if __name__ == "__main__":
    main()
