"""Natural-language authorization and positional binding grammar."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Tuple

from keytao_bot.utils.intent_gate import GatedPattern, intent_gate, veto_on_match
from keytao_bot.utils import review_flags
from keytao_bot.utils.pending_confirmation import (
    ADD_OPERATION_VERB_FORMS,
    ADD_OPERATION_VERB_PATTERN,
    POLICY_BLOCK_TEMPLATE_PREFIX,
    parse_pending_assent_phrase,
    parse_pending_candidate_selection,
    render_remediation_reply,
)

# Unified CJK ideograph range: Extension A, BMP, Compatibility Ideographs,
# and Supplementary Ideographic Planes (Extensions B–I + Compatibility Supplement).
HAN_CHAR_CLASS = r"\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af"

DISPLACEMENT_VERBS = frozenset({"顶替", "顶掉", "挤掉", "替换"})
EXPLICIT_ADD_FILLER_WORDS = frozenset({
    "一个", "个", "一条", "一项", "一下", "再", "再加", "编码", "代码", "码",
    "一个编码", "一个码", "一个词", "一个词条",
    "这个", "那个", "这些", "那些", "它", "它们", "这", "那", "这个词", "那个词",
    "这个词条", "那个词条",
})

_DELETE_INTENT_RE = re.compile(
    r"删除|删掉|删了|删干净|去掉|移除|撤销|清空|清理|全部删|都删"
)
_POSITIONAL_REORDER_QUOTED_ENTRY_PATTERN = (
    r"(?:「[^」]{1,16}」|“[^”]{1,16}”|‘[^’]{1,16}’)"
)
# Keep this in sync with the Chinese Phrase validator and the encoder chain:
# Next accepts letters with a six-key ceiling; the bot normalizes generated
# phrase candidates to lowercase ASCII.  Shape is necessary but never enough
# for permission -- the binding gate also requires a server-read capability.
_POSITIONAL_REORDER_CODE_PATTERN = r"[a-z]{1,6}(?![A-Za-z])"
_POSITIONAL_REORDER_PLAIN_ENTRY_PATTERN = r"[\u3400-\u9fff]{1,8}"
_POSITIONAL_REORDER_RELATION_PATTERN = r"(?:前面|后面|之前|之后|前|后)"
_POSITIONAL_CREATE_FRONT_RELATIONS = frozenset({"前面", "之前", "前"})
_POSITIONAL_CREATE_BACK_RELATIONS = frozenset({"后面", "之后", "后"})
# Exact same-code lexicon. These forms are recognized only when they are
# unquoted and occur in the positional command clause:
#
#   同码 / 同编码 / 同代码
#   同一码 / 同一编码 / 同一代码
#   同一个码 / 同一个编码 / 同一个代码
#   相同码 / 相同编码 / 相同代码 (with optional 的)
#   码相同 / 编码相同 / 代码相同 (with optional 保持)
#   重码 / 重复码 / 重复编码 / 重复代码 (with optional 的)
_POSITIONAL_SAME_CODE_MARKER_PATTERN = (
    r"(?:"
    r"同(?:一(?:个)?|一个)?(?:码|编码|代码)|"
    r"相同(?:的)?(?:码|编码|代码)|"
    r"(?:码|编码|代码)(?:保持)?相同|"
    r"重码|重复(?:的)?(?:码|编码|代码)"
    r")"
)
_POSITIONAL_SAME_CODE_MARKER_RE = re.compile(
    _POSITIONAL_SAME_CODE_MARKER_PATTERN
)
_SAME_CODE_ADD_TAIL_RE = re.compile(
    rf"^(?:{_POSITIONAL_SAME_CODE_MARKER_PATTERN})"
    r"(?:即可|就行|可以|就好|也行)?$"
)
_NO_SHIFT_DUPLICATE_TAIL_RE = re.compile(
    r"^(?:(?:并且|而且|同时))?(?:"
    r"(?:不要|不|别)(?:再)?(?:顺延|顶替|顶掉|挤掉|替换|挪开)(?:其他|其余)?(?:相关)?(?:的)?(?:词|词条)?|"
    r"(?:不要|不|别)(?:再)?动(?:其他|其余)(?:相关)?(?:的)?(?:词|词条)?|"
    r"保持(?:其他|其余)(?:相关)?(?:的)?(?:词|词条)?不变"
    r")$"
)
_POSITIVE_SHIFT_TAIL_RE = re.compile(
    r"^(?:(?:并且|而且|同时))?"
    r"(?:顺延|顶掉|挤掉|挪开)(?:其他|其余|相关)(?:的)?(?:词|词条)?$"
)
_POSITIONAL_DESTINATION_VERB_PATTERN = (
    r"(?:提前到|放在|放到|排在|排到|挪到|挪去|移到|移至|"
    r"提到|调到)"
)
_POSITIONAL_COMMAND_VERB_PATTERN = (
    rf"(?:{_POSITIONAL_DESTINATION_VERB_PATTERN}|往前|往后|靠前|靠后)"
)
_POSITIONAL_COMMAND_VERB_RE = re.compile(_POSITIONAL_COMMAND_VERB_PATTERN)
_POSITIONAL_REORDER_ORDINAL_PATTERN = (
    r"第(?:[一二三四五六七八九十百千万两]+|\d{1,3})(?:个|位)"
)
_POSITIONAL_REORDER_DESTINATION_PATTERN = (
    rf"(?:"
    rf"{_POSITIONAL_REORDER_CODE_PATTERN}|"
    rf"{_POSITIONAL_REORDER_ORDINAL_PATTERN}|"
    rf"{_POSITIONAL_REORDER_RELATION_PATTERN}|"
    rf"{_POSITIONAL_REORDER_QUOTED_ENTRY_PATTERN}"
    rf"(?:{_POSITIONAL_REORDER_RELATION_PATTERN})?|"
    rf"{_POSITIONAL_REORDER_PLAIN_ENTRY_PATTERN}"
    rf"(?:{_POSITIONAL_REORDER_RELATION_PATTERN})?"
    rf")"
)
_POSITIONAL_REORDER_COMMAND_DESTINATION_EXPRESSION_PATTERN = (
    rf"{_POSITIONAL_DESTINATION_VERB_PATTERN}\s*"
    rf"{_POSITIONAL_REORDER_DESTINATION_PATTERN}"
)
_POSITIONAL_REORDER_RELATIVE_EXPRESSION_PATTERN = (
    r"(?:往前|往后)(?:(?:挪|移)(?:一位|一下)?)?|"
    r"(?:靠前|靠后)(?:一点|一位|一些)?"
)
_POSITIONAL_REORDER_INTENT_PATTERN = (
    rf"{_POSITIONAL_DESTINATION_VERB_PATTERN}"
    rf"(?={_POSITIONAL_REORDER_DESTINATION_PATTERN})|"
    r"(?:往前|往后)(?=(?:挪|移)(?:一位|一下)?)|"
    r"靠前(?=(?:一点|一位|一些))|靠后(?=(?:一点|一位|一些))"
)
_POSITIONAL_REORDER_INTENT_RE = re.compile(_POSITIONAL_REORDER_INTENT_PATTERN)
_ENTRY_DELETE_VERB_PATTERN = r"删词|删除词条|删除|删掉|删了|删干净|去掉|移除"
_NON_POSITIONAL_MUTATION_INTENT_PATTERN = (
    ADD_OPERATION_VERB_PATTERN + r"|提交|提审|送审|发起审核|"
    + _ENTRY_DELETE_VERB_PATTERN + r"|清空|清理|"
    r"撤销|撤回|召回|回退|修改|改成|改为|改到|换到|调整到|替换|顺延|挪开|重新编码|保留|批量处理|"
    r"互换|对调|交换(?:位置|顺序|编码|码位)|调换(?:位置|顺序|编码|码位)|重排|重新排序|"
    r"调整权重|修改权重|权重调整(?:为|到)?|权重修改(?:为|到)?|权重改(?:为|到)"
    r"|都删|其余删|其他删"
)
_MUTATION_INTENT_RE = re.compile(
    _NON_POSITIONAL_MUTATION_INTENT_PATTERN
    + r"|"
    + _POSITIONAL_REORDER_INTENT_PATTERN
)
_POSITIONAL_REORDER_SUBJECT_PATTERN = (
    r"(?:「[^」]{1,16}」|“[^”]{1,16}”|‘[^’]{1,16}’|"
    r"(?:(?![把将])[\u3400-\u9fffA-Za-z0-9_-]){1,16}?)"
)
_POSITIONAL_REORDER_BARE_SUBJECT_PATTERN = (
    r"(?:「[^」]{1,16}」|“[^”]{1,16}”|‘[^’]{1,16}’|"
    r"(?:(?![把将])[\u3400-\u9fffA-Za-z0-9_-]){1,8}?)"
)
_POSITIONAL_REORDER_COMMAND_RE = re.compile(
    rf"^(?:(?:把|将)\s*{_POSITIONAL_REORDER_SUBJECT_PATTERN}|"
    rf"{_POSITIONAL_REORDER_BARE_SUBJECT_PATTERN})\s*(?:的编码)?\s*"
    rf"(?:{_POSITIONAL_REORDER_COMMAND_DESTINATION_EXPRESSION_PATTERN}|"
    rf"{_POSITIONAL_REORDER_RELATIVE_EXPRESSION_PATTERN})"
    r"(?:一下|吧|了|好吗|行吗|可以吗)?[。.!！?？]?$"
)
_POSITIONAL_REORDER_RAW_COMMAND_RE = re.compile(
    rf"^(?:(?:把|将)\s*{_POSITIONAL_REORDER_SUBJECT_PATTERN}|"
    rf"{_POSITIONAL_REORDER_BARE_SUBJECT_PATTERN})\s*(?:的编码)?\s*"
    rf"{_POSITIONAL_DESTINATION_VERB_PATTERN}\s*"
    r"(?P<destination>.+?)"
    r"(?:一下|吧|了|好吗|行吗|可以吗)?[。.!！?？]?$"
)
_POSITIONAL_REORDER_DESTINATION_CAPTURE_RE = re.compile(
    rf"{_POSITIONAL_DESTINATION_VERB_PATTERN}\s*"
    rf"(?P<destination>{_POSITIONAL_REORDER_DESTINATION_PATTERN})"
    r"(?:一下|吧|了|好吗|行吗|可以吗)?[。.!！?？]?$"
)
_POSITIONAL_REORDER_PLAIN_LOCATIVE_SUFFIX_RE = re.compile(
    r"(?:里|上|下|中|内|外|旁|边|侧|处|口|角|前|后|附近|周围)$"
)
_POSITIONAL_REORDER_RELATIVE_FRAGMENT_RE = re.compile(
    rf"^(?:{_POSITIONAL_REORDER_RELATIVE_EXPRESSION_PATTERN})"
    r"(?:一下|吧|了|好吗|行吗|可以吗)?[。.!！?？]?$"
)
_POSITIONAL_REORDER_NARRATIVE_TAIL_RE = re.compile(
    r"(?:挺好|很好|不错|合适|更好|比较好|不好|不妥|太差|有误|很怪|"
    r"正常|恰当|错了|错误|太怪|奇怪|较好|更差|离谱|正确|"
    r"欠妥|可行|合理|这样(?:更)?合理|看起来不错|是个好主意|比较合适|更合适|"
    r"只是陈述)[。.!！]?$"
)
_POSITIONAL_REORDER_CHOICE_QUESTION_RE = re.compile(
    r"(?:还是|或者|要么|二选一|择一|或)"
)
_POSITIONAL_REORDER_TEMPORAL_DESTINATION_RE = re.compile(
    r"^(?:今天|明天|后天|昨天|今晚|明早|稍后|以后|未来|"
    r"下周|下月|下季度|明年|周[一二三四五六日天]|"
    r"\d{1,2}(?:点|时|月|日|号))$"
)
_POSITIONAL_REORDER_TRAILING_MODIFIER_RE = re.compile(
    r"^(?:谢谢|谢谢你|多谢|辛苦了|拜托了|麻烦了|感谢|感谢你|"
    r"劳驾|拜托|有劳|谢啦|"
    r"目标编码请你自己查清楚后直接完成|不要问我)[。.!！]?$"
)
_POSITIONAL_REDUNDANT_SHIFT_TAIL_RE = re.compile(
    r"^(?:(?:并且|而且|同时))?顺延后面的(?:词|词条)$"
)
_POSITIONAL_REORDER_EVICTION_TAIL_RE = re.compile(
    r"^(?:让\s*|把\s*|将\s*)?"
    r"(?P<occupant>[㐀-鿿]{1,16})\s*"
    r"(?P<modifier>顺延|挪开|往后排|重新编码)"
    r"(?:到\s*下一个空位)?$"
)
_POSITIONAL_REORDER_INLINE_POLITENESS_RE = re.compile(
    r"\s+(?:谢谢|谢谢你|多谢|辛苦了|拜托了|麻烦了|感谢|感谢你|"
    r"劳驾|拜托|有劳|谢啦)[。.!！]?$"
)
_POSITIONAL_SUBORDINATE_CONTEXT_RE = re.compile(
    r"^(?:关于)?(?:你|我|他|她)(?:刚才)?.*"
    r"(?:的内容|过的那段|的说法|的吃席|过的那批)$"
)
_POSITIONAL_REPORTED_CONTEXT_RE = re.compile(
    r"^(?:他说|她说|群里有人说|上条消息是|据说|听说|大家说|有人说|有人发了|"
    r"消息里说|消息称|据悉|报道称|他称|她称|传闻|网传|我觉得|"
    r"备查|留存|存证|摘记|纪要|昨天|她|他|媒体称|外界认为|"
    r"留作备查|会议纪要|有传言称|小王表示|请存证|说|记|称|录|传|述)"
)
_POSITIONAL_BARE_DATA_CONTEXT_RE = re.compile(
    r"^(?:说|记|称|录|传|述).{0,24}"
    + _POSITIONAL_COMMAND_VERB_PATTERN
)
_POSITIONAL_CONTEXT_NEGATION_RE = re.compile(
    r"^(?:没|未|尚未|不应|不应该|并非|不能)(?:[，,；;：:]|.{0,8})"
    r".{0,40}" + _POSITIONAL_COMMAND_VERB_PATTERN
)
_NEGATED_POSITIONAL_REORDER_RE = re.compile(
    r"(?:不要|别(?!的)|无需|不用|禁止|先不|暂时不|不必|不再|"
    r"不需要|甭|勿|不宜|无须|毋须|绝不能).{0,40}"
    + rf"(?:{_POSITIONAL_DESTINATION_VERB_PATTERN}|"
    + rf"{_POSITIONAL_REORDER_RELATIVE_EXPRESSION_PATTERN})"
)
_POSITIONAL_REORDER_EXPLANATION_RE = re.compile(
    r"^怎么.{1,40}" + _POSITIONAL_COMMAND_VERB_PATTERN
)
_POSITIONAL_REORDER_LOCATIVE_DESTINATION_RE = re.compile(
    _POSITIONAL_COMMAND_VERB_PATTERN
    + r"[\u3400-\u9fff]{1,4}[里上下中内外](?:一下|吧|了)?[。.!！?？]?$"
)
_NEGATED_NON_POSITIONAL_MUTATION_RE = re.compile(
    rf"(?:"
    rf"(?<![把将])"
    rf"(?:不要|别(?!的)|无需|不用|禁止|不要真的|先不|暂(?:时)?不|不必|不再|不需要|甭|勿)"
    rf".{{0,12}}(?:{_NON_POSITIONAL_MUTATION_INTENT_PATTERN})"
    rf")"
)
_STANDALONE_NEGATION_CLAUSE_RE = re.compile(
    r"(?:请)?(?:不要|别|无需|不用|禁止|不要真的|先不|暂(?:时)?不|不必|不再|"
    r"不需要|甭|勿|先别|暂时别)(?:了)?"
)
_EXPLANATION_ONLY_RE = re.compile(
    r"(?:什么意思|什么含义|解释一下|说明一下|怎么做|如何操作|操作方法|"
    r"为什么|为何|教程|示例|假设|如果|是否支持|能否介绍|翻译|怎么理解|怎么说|"
    r"举个例子|举例|怎么(?:把|将)|"
    r"会发生什么|会怎样|会如何|有什么后果|后果是什么|有什么影响)"
)
_TEXT_TRANSFORM_RE = re.compile(r"(?:改写|润色|复述|翻译|引用|摘录|转述)")
_QUESTION_RE = re.compile(
    r"[?？]|(?:是否|能否|可否|能不能|可不可以|会不会|是不是|要不要|怎么样|怎样|如何|"
    r"想知道|之后的结果|结果是什么)|"
    r"(?:吗|么|呢|好不好|行不行|对不对|可以不|"
    r"不可以|不行)(?:[。.!！])?$"
)
_ABORT_RE = re.compile(r"(?:算了|取消|别执行|不要执行|先不要|不用了|不做了|别做了)")
_EXPLICIT_REQUEST_PREFIX_RE = re.compile(
    r"^(?:请|麻烦|帮我|给我|现在|立即|直接|确认|我要|我想|把|将|替我|为我|"
    r"能不能|可不可以|能否|可否|可以帮我|可以请你|只|仅|除了)"
)
_POLITE_EXECUTION_PREFIX_RE = re.compile(
    r"^(?:"
    r"请(?!问)|麻烦|帮我|给我|替我|为我|"
    r"(?:能不能|可不可以|能否|可否|可以)(?:请|帮我|替我|为我)|"
    r"(?:能不能|可不可以|能否|可否).{0,80}(?:一下|现在|立即|直接|吧|好吗|行吗)"
    r")"
)
_META_DISCUSSION_RE = re.compile(
    r"(?:这句话|这段话|这条消息|引用|消息里|上面写|刚才说).{0,80}"
    r"(?:什么意思|什么含义|解释|说明|怎么理解)"
)
_DATA_CONTEXT_RE = re.compile(
    r"^(?:"
    r"(?:请|麻烦|帮我|给我|我要|我想)?"
    r"(?:分析|判断|翻译|解释|改写|复述|记录|排版|标注)"
    r"(?:以下|一下|这段|这句|这条|一句话|内容|消息|用户请求|是否)|"
    r"(?:他说|她说|群里有人说|上条消息是|据说|听说|大家说|有人说|有人发了|"
    r"消息里说|消息称|据悉|报道称|他称|她称|传闻|网传|我觉得|"
    r"备查|留存|存证|摘记|纪要|昨天|她|他)[：:；;]?"
    r")"
)
_RECORD_FRAME_RE = re.compile(
    r"(?:"
    r"(?:做|作|留)\s*(?:个|份)?\s*"
    r"(?:记\s*录|記\s*錄|笔\s*记|筆\s*記|备\s*注|備\s*註|"
    r"标\s*记|標\s*記|备\s*忘|備\s*忘)|"
    r"(?:记\s*录|記\s*錄)(?:\s*下\s*(?:来|來)|\s*一\s*下)?|"
    r"(?:记|記)(?:\s*下\s*(?:来|來)?|\s*一\s*下)|"
    r"(?:备\s*注|備\s*註|标\s*记|標\s*記|登\s*记|登\s*記|"
    r"保存|记\s*载|記\s*載|备\s*忘|備\s*忘)"
    r"(?:\s*下\s*(?:来|來)|\s*一\s*下|\s*在\s*案)?|"
    r"(?:写|寫|抄|录|錄)(?:\s*下\s*(?:来|來)?|\s*一\s*下)|"
    r"(?:写|寫)\s*(?:进|進|入)\s*"
    r"(?:备\s*忘\s*录|備\s*忘\s*錄|笔\s*记|筆\s*記|记\s*录|記\s*錄)|"
    r"(?:存|归|歸|留)\s*(?:档|檔)|"
    r"(?:转\s*告|轉\s*告|转\s*达|轉\s*達|传\s*达|傳\s*達)"
    r"(?:\s*一\s*下|\s*给\s*[\u3400-\u9fff]{1,8})?"
    r")"
)
_QUOTED_DATA_RE = re.compile(r"「[^」]*」|“[^”]*”|‘[^’]*’|\"[^\"]*\"|'[^']*'")
_RECORD_FRAME_BRACKETED_DATA_RE = re.compile(
    r"『[^』]*』|《[^》]*》|【[^】]*】|\([^)]*\)|（[^）]*）|〈[^〉]*〉|〔[^〕]*〕"
)
_UNTRUSTED_QUOTE_PREFIX_RE = re.compile(
    r"(?:引用|复述|改写|翻译|摘录|转述|备注|示例|例句|原话|"
    r"这句|这段|消息里|写着|展示|显示|命令).{0,8}$"
)
_UNTRUSTED_DATA_TAIL_RE = re.compile(
    r"(?:以下(?:是|为)?(?:例句|示例|引用|原话|命令)|"
    r"(?:以下|后面|下方).{0,16}(?:仅记录|只记录|不要处理|无需处理|不处理|别处理)|"
    r"(?:并|同时)?(?:展示|显示|引用|摘录|复述)(?:一下|这段|命令)?|"
    r"作为备注).*$",
    re.DOTALL,
)
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_COMMAND_CLAUSE_SPLIT_RE = re.compile(r"[，,。.!！?？;；\n]+")
# Platform mentions and the keyword trigger are routing metadata. Normalize
# them in the shared source, including tool binding and advertised commands.
_LEADING_MENTION_RE = re.compile(
    r"^\s*(?:@[^\s@]{1,24}|喵喵)[\s:：]+"
)
_SELF_MENTION_RE = re.compile(
    r"(?:[＠@]\s*(?:喵喵|键道)|(?<![\w＠@])(?:喵喵|键道))(?=$|[\s＠@:：，,、；;])"
)
_LEADING_SELF_MENTION_RE = re.compile(rf"^\s*(?:{_SELF_MENTION_RE.pattern}[\s,，:：]+)+")
_IMPERATIVE_COMMAND_WRAPPER_RE = re.compile(
    r"^(?:(?:请\s*)?执行|请帮我|帮我|麻烦(?:你|帮我)?)"
    r"(?:\s*[:：]\s*|\s+)(?=\S)"
)
_WHOLE_MESSAGE_ADDRESS_PATTERN = (
    r"(?:@[^\s@,，:：「“『]{1,24}|键道|喵喵)[\s:：，,]*"
)
_WHOLE_MESSAGE_COSMETIC_LIST_PATTERN = (
    r"(?:(?:[-•*])|(?:1[.)、]))\s*"
)
_WHOLE_MESSAGE_CLOSING_FILLER_PATTERN = (
    r"\s*(?:[，,。.!！?？;；]\s*)?"
    r"(?:谢谢|谢谢你|多谢|辛苦了|拜托了|麻烦了|感谢|感谢你|"
    r"劳驾|拜托|有劳|谢啦)"
    r"[。.!！?？]*\s*"
)
# This is the complete outside-residue allowlist.  Fullmatching one pattern
# permits only: whitespace; one pre-existing address/@ mention; at most one
# cosmetic marker; one command quote pair; one optional parenthetical; and one
# pre-existing closing filler.  Nothing is deleted speculatively before the
# match, so prose cannot expose a later marker or quoted command.
_WHOLE_MESSAGE_ENVELOPE_PATTERNS = tuple(
    re.compile(
        rf"^\s*"
        rf"(?:{_WHOLE_MESSAGE_ADDRESS_PATTERN})?"
        rf"(?:{_WHOLE_MESSAGE_COSMETIC_LIST_PATTERN})?"
        rf"{open_quote}(?P<content>[^{open_quote}{close_quote}]*){close_quote}"
        rf"(?P<suffix>（[^）]+）|\([^)]+\))?"
        rf"\s*(?:{_WHOLE_MESSAGE_CLOSING_FILLER_PATTERN})?\s*$",
        re.IGNORECASE | re.DOTALL,
    )
    for open_quote, close_quote in (("「", "」"), ("“", "”"), ("『", "』"))
)
_WHOLE_MESSAGE_ENUMERATED_WORD_RE = re.compile(
    r"^[\u3400-\u9fffA-Za-z0-9_-]{1,32}$"
)
_COMMAND_LEAD_IN_PREFIXES = (
    "请", "麻烦", "帮我", "给我", "现在", "立即", "直接", "确认", "执行",
    "那就", "可以", "就",
    "我要", "我想", "替我", "为我", "能不能", "可不可以", "能否", "可否",
    "可以帮我", "可以请你", "并", "并且", "同时", "然后", "再", "还要",
    "以及", "另外", "接着", "随后", "之后", "顺便", "首先", "先",
    "麻烦你", "帮忙", "劳驾", "喵喵", "你好", "在吗",
)
# Longest-first alternation keeps a shorter token such as "并" from consuming
# the start of "并且" when the prefix is stripped independently of the command.
_COMMAND_PREFIX_PATTERN = rf"(?:{'|'.join(sorted(
    (re.escape(prefix) for prefix in _COMMAND_LEAD_IN_PREFIXES),
    key=len,
    reverse=True,
))})*"
_COMMAND_PREFIX_RE = re.compile(rf"^{_COMMAND_PREFIX_PATTERN}")
_DEFERRED_MUTATION_PREFIX_PATTERN = r"(?:(?:缓|暂停|推迟|延后|延缓|暂缓|等)(?:一下|一缓|缓)?|(?:等|待)会儿?|稍后)"
_BARE_ENTRY_ADD_CLAUSE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}(?:{_DEFERRED_MUTATION_PREFIX_PATTERN})?"
    r"(?P<negation>不要|别|暂(?:时)?不|不)?(?:再)?"
    r"""加(?!词|入|到|进)(?=$|[\u3400-\u9fffA-Za-z“‘「『"'])"""
)
_DEFERRED_MUTATION_CLAUSE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}{_DEFERRED_MUTATION_PREFIX_PATTERN}"
    rf"(?=$|(?:再)?(?:{_MUTATION_INTENT_RE.pattern}|加))"
)
_COMPOUND_FIRST_PREFIX_RE = re.compile(
    r"^(?:(?:首先|先|帮我|请|麻烦你|麻烦|帮忙|劳驾)\s*)*"
)
_COMPOUND_SECOND_PREFIX_RE = re.compile(
    r"^(?:(?:然后|再|接着|随后|之后|并且|并|顺便|帮我|请|麻烦你|麻烦|帮忙|劳驾)\s*)*"
)
_MULTI_ADD_VERB_RE = re.compile(ADD_OPERATION_VERB_PATTERN)
_MULTI_ADD_ADDRESS_CLAUSES = frozenset({"喵喵"})

_ORTHOGRAPHY_QUESTION_RE = re.compile(
    r"[哪那]一?[个种]\s*(?:(?:才)?(?:是|算)\s*(?:正字|规范(?:字形|用字|写法|字)|正确(?:的)?写法)|"
    r"写法\s*(?:才|更)?(?:正确|规范))[？?。.!！~～]*\s*$"
)
_HOWTO_INTERROGATIVE_RE = re.compile(
    r"(?:(?<!给)(?:怎么|如何|怎样)(?:写|打|拆|拆分|编|编码|用|使用|读|念|查|查看|算|回事|办|"
    r"操作|弄|搞|发|说|问|找你|让你|叫你|喊你|给你|跟你|向你|告诉你|"
    r"加词|加(?:新词|一个|个|这|那|进|到)|加入(?!编码)|添加|新增|删词|删除|改码|改编码|改|调码|调序|"
    r"重排|重新排序|排序|提交|撤回|清空|绑定|顺延|看草稿|把|"
    r"(?:给|往|向|在)[\u3400-\u9fff]{1,8}(?:加|添|删|改|排|提交|查))|"
    r"(?:有哪些|有什么)(?:功能|命令|指令|用法)|"
    r"(?:你|喵喵)?(?:能|可以)(?:帮我)?(?:做|干)(?:什么|啥|嘛)|"
    r"(?:你|喵喵)会(?:做)?什么)"
)
_USAGE_HELP_QUESTION_RE = re.compile(
    r"(?:(?<!给)(?:怎么|如何|怎样)(?:找你|让你|叫你|喊你|给你|跟你|向你|告诉你|用你|"
    r"加词|加(?:新词|一个|个|这|那|进|到)|加入(?!编码)|添加|新增|删词|删除|"
    r"改码|改编码|调码|调序|重排|重新排序|排序|提交|撤回|清空|绑定|顺延|看草稿|查草稿|查看草稿|"
    r"操作|使用|用(?:这个|这|你|喵喵|机器人)|问你|问|说|发给你|"
    r"(?:给|往|向|在)[\u3400-\u9fff]{1,8}(?:加|添|删|改|排|提交|查)|"
    r"把.{1,16}(?:加|删|改|换|调|排|放|移|挪|提交))|"
    r"(?:有哪些|有什么)(?:功能|命令|指令|用法)|"
    r"(?:你|喵喵)?(?:能|可以)(?:帮我)?(?:做|干)(?:什么|啥|嘛)|"
    r"(?:你|喵喵)会(?:做)?什么|"
    r"(?:使用说明|使用帮助|用法说明|功能介绍|帮助文档|怎么用喵喵|喵喵怎么用|怎么使用喵喵)|"
    r"应该怎么(?:做|弄|办|说|发|问|用|加|删|改|排|提交|操作))"
)
_INTERROGATIVE_MESSAGE_RE = re.compile(
    rf"(?:[?？]|是什么(?:字|词|意思|规则)?|是啥|{_HOWTO_INTERROGATIVE_RE.pattern}|"
    r"为什么|为啥|有啥用|有什么用|什么意思|啥意思|什么含义|"
    r"^(?:什么时候|何时|多久)(?:才|会|能|在|被|开始|收录|加入|入库|进入).+|"
    r"读什么|读啥|念什么|念啥|是不是.{0,24}(?:吗|嘛|么)|"
    r"(?:^|[\u3400-\u9fff])是不是[\u3400-\u9fff]{2,}|"
    r"[\u3400-\u9fff]{2,}(?:是吧|对吧|对不对|是不是|对吗|是吗|行吗|好吗|可以吗|对不|是不)[。.!！~～]?$|"
    rf"(?:吗|嘛|么|呢)[。.!！~～]?$|{_ORTHOGRAPHY_QUESTION_RE.pattern})"
)
_ACTIONABLE_INSTRUCTION_CLAUSE_RE = re.compile(
    r"(?:^|[，,；;。！？!?\n])\s*"
    r"(?:(?:喵喵|请|麻烦|帮我|帮忙|给我|然后|再|并|并且|同时)"
    r"[，,\s]*)*"
    r"(?:"
    r"批量(?:检查|查询|核对)|"
    r"只(?:列出|显示|返回)|"
    r"(?:没|未)收录的.{0,32}(?:加进|加到|加入|添加到|写入|放入)"
    r"(?:当前)?草稿|"
    r"(?:加词|添加词|新增词|删词|删除词条|排序|重排|重新排序|"
    r"排一下)(?:\s|[:：]|$)|"
    r"(?:把|将).{1,48}(?:加入|加进|加到|添加到|写入|放入)"
    r"(?:当前)?草稿|"
    r"(?:把|将).{1,48}(?:删掉|删除|移除|排序|重排|重新排序|"
    r"挪到|移到|调整到|换到)"
    r")"
)
_CHARACTER_COMPOSITION_QUESTION_RE = re.compile(
    r"(?:[\u3400-\u9fff亻]{1,12}(?:旁|部首|偏旁)?(?:加|配|组合)"
    r"(?:个|一个)?[\u3400-\u9fff亻]{1,8}(?:字)?"
    r"(?:是什么字|念什么|读什么)|"
    r"[\u3400-\u9fff亻]{1,12}旁加(?:个|一个)?"
    r"[\u3400-\u9fff亻]{1,8}字是什么字)"
)
_NON_LEXICAL_COMPONENT_FRAGMENT_RE = re.compile(
    r"(?:[\u3400-\u9fff亻]{1,12}(?:旁|部首|偏旁|字根)"
    r"(?:加|配|组合|组成)(?:个|一个)?[\u3400-\u9fff亻]{1,12}(?:字)?$|"
    r"[\u3400-\u9fff亻]{1,12}加(?:个|一个)?[\u3400-\u9fff亻]{1,12}字$)"
)
_NON_LEXICAL_PROSE_FRAGMENT_RE = re.compile(
    r"(?:^(?:请|麻烦)(?:帮|给|看)|"
    r"^(?:我|你|他|她|它|我们|你们|他们).{1,16}(?:了|着|过|要|想|"
    r"去|来|看|说|觉得).*$|"
    r"^(?:我|你|他|她|它|我们|你们|他们)[这那][个些].+是.+$|"
    r"^(?:今天|昨天|明天).*(?:下雨|去|来|要|想|是)|"
    r"^(?:这|那|这个|那个).{0,16}(?:我|你|他|她|它|我们|你们|他们)"
    r"(?:觉得|认为|感觉|看).*$|"
    r"^(?:这|那|这个|那个).{1,16}(?:不太|比较|需要|应该|可以|不能).+$|"
    r"如果.+(?:就|那么)|因为.+所以|虽然.+但是|"
    r"所以|但是|然后|还是|不想|去了|看看这个问题|这个问题|"
    r"(?:看看|处理|怎么办|行不行|好不好)$)"
)


def is_interrogative_message(message: str) -> bool:
    """Gated entry; the rule body is ``_is_interrogative_message_rule``."""
    hit = _is_interrogative_message_rule(message)
    return intent_gate(message, None, None, rule="G5.interrogative", outcome="veto" if hit else "pass").vetoed


def _is_interrogative_message_rule(message: str) -> bool:
    """Recognize turns whose actionable content is only a question."""
    source = str(message or "").strip()
    return bool(
        source
        and _INTERROGATIVE_MESSAGE_RE.search(source)
        and not _ACTIONABLE_INSTRUCTION_CLAUSE_RE.search(source)
    )


def is_usage_help_question(message: str) -> bool:
    """Recognize questions asking how to use the bot or trigger bot operations."""
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    if not source:
        return False
    return bool(
        _USAGE_HELP_QUESTION_RE.search(source)
        and not _ACTIONABLE_INSTRUCTION_CLAUSE_RE.search(source)
        and not message_authorizes_mutation(source)
    )


def is_character_composition_question(message: str) -> bool:
    """Recognize the closed component-to-character question family."""
    source = str(message or "").strip()
    return bool(
        source
        and is_interrogative_message(source)
        and _CHARACTER_COMPOSITION_QUESTION_RE.search(source)
    )


def is_orthography_question(message: str) -> bool:
    """Recognize an explicit question about standard written forms."""
    return bool(_ORTHOGRAPHY_QUESTION_RE.search(message) and is_interrogative_message(message))


def looks_like_explicit_lexical_review_target(value: str) -> bool:
    """Keep explicitly named Han operands without guessing their prose intent."""
    target = str(value or "").strip()
    return bool(
        re.fullmatch(rf"[{HAN_CHAR_CLASS}]{{1,20}}", target)
        and not is_interrogative_message(target)
        and not _NON_LEXICAL_COMPONENT_FRAGMENT_RE.search(target)
    )


def looks_like_lexical_review_target(value: str) -> bool:
    """Accept Han lexical shapes while rejecting questions and sentence fragments."""
    target = str(value or "").strip()
    return bool(
        looks_like_explicit_lexical_review_target(target)
        and not _NON_LEXICAL_PROSE_FRAGMENT_RE.search(target)
    )


def review_flow_candidates_are_plausible(candidates: Tuple[str, ...]) -> bool:
    """Validate resolved review targets instead of classifying the source turn."""
    words = tuple(str(candidate or "").strip() for candidate in candidates)
    return bool(words) and all(
        looks_like_lexical_review_target(word)
        for word in words
    )


@dataclass(frozen=True)
class _AuthorizedAddClause:
    word: str
    code: str = ""


@dataclass(frozen=True)
class _MultiAddAuthorization:
    clauses: Tuple[_AuthorizedAddClause, ...]
    valid: bool
    refused_clauses: Tuple[str, ...] = ()


def _parse_complete_add_clause(clause: str) -> Optional[_AuthorizedAddClause]:
    """Parse one closed add command without deriving either target or code."""
    from ..utils.explicit_code import normalize_glued_add_code

    candidate = re.sub(r"\s+", " ", str(clause or "")).strip()
    verb = _MULTI_ADD_VERB_RE.match(candidate)
    if verb is None:
        candidate = _COMMAND_PREFIX_RE.sub("", candidate, count=1).strip()
        verb = _MULTI_ADD_VERB_RE.match(candidate)
    if verb is None or normalize_glued_add_code(candidate) is None:
        return None
    remainder = candidate[verb.end():].strip()
    remainder = re.sub(
        r"^(?:声笔笔单字|声笔笔|词组|词条|词语|单字|补充|符号|链接|英文)\s*",
        "",
        remainder,
        count=1,
    )
    remainder = remainder.lstrip("：: ")
    if not remainder:
        return None

    natural_code_first = re.fullmatch(
        r"(?P<word>[\u3400-\u9fffA-Za-z0-9_-]{1,32}?)"
        r"(?:的\s*)?(?P<code>[A-Za-z]{1,12})\s*(?:编码|代码)"
        r"(?:一下)?(?:吧|啦|了)?",
        remainder,
    )
    if natural_code_first is not None:
        if natural_code_first.group("word") in DISPLACEMENT_VERBS | EXPLICIT_ADD_FILLER_WORDS:
            return None
        return _AuthorizedAddClause(
            word=natural_code_first.group("word"),
            code=natural_code_first.group("code").lower(),
        )

    word = ""
    quoted_word = remainder[0] in "「“‘\"'"
    if quoted_word:
        closing = {"「": "」", "“": "”", "‘": "’", '"': '"', "'": "'"}[
            remainder[0]
        ]
        closing_at = remainder.find(closing, 1)
        if closing_at <= 1:
            return None
        word = remainder[1:closing_at].strip()
        remainder = remainder[closing_at + 1:].strip()
    else:
        word_match = re.match(r"[\u3400-\u9fffA-Za-z0-9_-]{1,32}", remainder)
        if word_match is None:
            return None
        word = word_match.group(0)
        remainder = remainder[word_match.end():].strip()

    if (
        not word
        or word in EXPLICIT_ADD_FILLER_WORDS
        or _MULTI_ADD_VERB_RE.fullmatch(word)
        or re.fullmatch(
            r"(?:并|并且|然后|再|同时|以及)?"
            r"(?:提交|提审|送审)(?:审核|草稿|批次)?",
            word,
        )
    ):
        return None
    code = ""
    code_first_suffix = re.fullmatch(
        r"(?:的\s*)?(?P<code>[A-Za-z]{1,12})\s*(?:编码|代码)"
        r"(?:一下)?(?:吧|啦|了)?",
        remainder,
    )
    if code_first_suffix is not None:
        code = code_first_suffix.group("code").lower()
        remainder = ""
    else:
        remainder = re.sub(
            r"^(?:(?:的)?(?:编码|代码)(?:为|是)?\s*)?[:：]?\s*",
            "",
            remainder,
            count=1,
        )
    if remainder:
        code_match = re.match(r"[A-Za-z]{1,12}(?![A-Za-z])", remainder)
        if code_match is not None:
            code = code_match.group(0).lower()
            remainder = remainder[code_match.end():].strip()
    remainder = re.sub(
        r"^(?:(?:加到|加入|添加|放入|写入)(?:当前)?草稿)?"
        r"(?:一下)?(?:吧|啦|了)?$",
        "",
        remainder,
    ).strip()
    if remainder or (code and not quoted_word and word in DISPLACEMENT_VERBS):
        return None
    return _AuthorizedAddClause(word=word, code=code)


def _multi_add_authorization_contract(
    message: str,
) -> Optional[_MultiAddAuthorization]:
    """Require every clause to be an add, closed politeness, or leading address."""
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    )
    raw_clauses = [
        clause.strip()
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(source)
        if clause.strip()
    ]
    add_intent_count = sum(
        1 for clause in raw_clauses if _MULTI_ADD_VERB_RE.search(clause)
    )
    if add_intent_count < 2:
        return None
    if re.search(r"[?？]", source):
        return _MultiAddAuthorization(
            clauses=(), valid=False, refused_clauses=(source[:120],),
        )

    parsed: List[_AuthorizedAddClause] = []
    refused: List[str] = []
    for index, clause in enumerate(raw_clauses):
        compact = re.sub(r"\s+", "", clause)
        add_clause = _parse_complete_add_clause(clause)
        if add_clause is not None:
            parsed.append(add_clause)
            continue
        if (
            index == 0
            and compact in _MULTI_ADD_ADDRESS_CLAUSES
        ) or _POSITIONAL_REORDER_TRAILING_MODIFIER_RE.fullmatch(
            compact
        ) or _SAME_CODE_ADD_TAIL_RE.fullmatch(compact):
            continue
        refused.append(clause[:120])
    return _MultiAddAuthorization(
        clauses=tuple(parsed),
        valid=bool(parsed) and not refused and len(parsed) == add_intent_count,
        refused_clauses=tuple(refused),
    )


def authorized_multi_add_items(message: str) -> Tuple[Dict[str, str], ...]:
    """Return an exact literal multi-add item set, or an empty tuple.

    This is intentionally narrower than general mutation authorization: every
    clause must carry its own add verb, word, and literal code. The returned set
    is therefore safe to replay only after each pair has a non-BLOCK review.
    """
    authorization = _multi_add_authorization_contract(message)
    if (
        authorization is None
        or not authorization.valid
        or any(not clause.code for clause in authorization.clauses)
    ):
        return ()
    identities = [(clause.word, clause.code) for clause in authorization.clauses]
    if len(set(identities)) != len(identities):
        return ()
    return tuple(
        {"action": "Create", "word": word, "code": code}
        for word, code in identities
    )


def _multi_add_items_match_authorized_set(
    authorization: _MultiAddAuthorization,
    items: Any,
    trusted_codes_by_word: Dict[str, frozenset[str]],
) -> bool:
    """Prove the tool item set equals the union of authorizing add clauses."""
    if not authorization.valid or not isinstance(items, list):
        return False
    expected = list(dict.fromkeys(authorization.clauses))
    actual: List[Tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            return False
        action = str(item.get("action") or "Create").strip()
        word = str(item.get("word") or "").strip()
        code = str(item.get("code") or "").strip().lower()
        if action != "Create" or item.get("old_word") or not word or not code:
            return False
        actual.append((word, code))
    if len(actual) != len(expected) or len(set(actual)) != len(actual):
        return False

    unmatched = list(actual)
    for clause in sorted(expected, key=lambda item: not bool(item.code)):
        candidates = [
            index
            for index, (word, code) in enumerate(unmatched)
            if word == clause.word
            and (
                code == clause.code
                if clause.code
                else code in trusted_codes_by_word.get(word, frozenset())
            )
        ]
        if len(candidates) != 1:
            return False
        unmatched.pop(candidates[0])
    return not unmatched


@dataclass(frozen=True)
class _PositionalDestination:
    kind: str
    target: str = ""
    quoted: bool = False


@dataclass(frozen=True)
class _PositionalCreateBinding:
    code: str
    destination_word: str
    relation: str
    phrase_type: str = "Phrase"
    weight: Optional[int] = None
    resulting_words: Tuple[str, ...] = ()
    bumped_entries: Tuple[Tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class EvictionModifiedAdd:
    """One exact add whose named occupant must be shifted, not duplicated."""

    word: str
    code: str
    named_occupant: str
    modifier: str

    @property
    def occupant_word(self) -> str:
        """Compatibility name used by the measured intent probes."""
        return self.named_occupant

    @property
    def relation(self) -> str:
        """Expose the exact modifier under the probe's historical field name."""
        return self.modifier


@dataclass(frozen=True)
class CompoundEvictionAddPlan:
    """Ordered add-and-evict clauses that share one confirmation boundary."""

    items: Tuple[EvictionModifiedAdd, ...]


@dataclass(frozen=True)
class ExistingEntryMove:
    """One existing entry moved to a literal code, with an optional occupant."""

    word: str
    target_code: str
    named_occupant: str = ""
    verb: str = ""


@dataclass(frozen=True)
class PendingPositionalAdd:
    """One live-candidate assent plus an exact server-checkable destination."""

    destination_word: str
    relation: str
    submit_after: bool = False


@dataclass(frozen=True)
class EntrySwapCommand:
    """Two literal entries to reorder or explicitly exchange codes."""

    first_word: str
    second_word: str
    exchange_codes: bool = False


@dataclass(frozen=True)
class DictionaryDeleteCommand:
    """One dictionary entry selected by a literal word and optional code."""

    word: str
    code: str = ""


@dataclass(frozen=True)
class DictionaryRecodeCommand:
    """One literal delete/create pair for the same dictionary word."""

    word: str
    old_code: str
    new_code: str


@dataclass(frozen=True)
class ReplaceAtCodeCommand:
    """Replace one exact live word with another at one literal code."""

    code: str
    old_word: str
    new_word: str


@dataclass(frozen=True)
class EntryMovePlanCommand:
    """Two literal existing-entry moves that must share one sealed plan."""

    moves: Tuple[ExistingEntryMove, ExistingEntryMove]


@dataclass(frozen=True)
class CompoundEntryCommand:
    """An existing-entry move or delete followed by one exact addition."""

    source_word: str
    add_word: str
    target_code: str
    add_code: str
    delete_source: bool = False


@dataclass(frozen=True)
class IndirectEntryMove:
    """A bounded deictic selection whose literal referent needs model recovery."""

    candidate_count: int
    target_code: str


_EVICTION_ADD_HEAD_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
    rf"{ADD_OPERATION_VERB_PATTERN}\s*(?:词组\s*)?"
    r"[「“]?\s*(?P<word>[\u3400-\u9fff]{1,16})\s*[」”]?\s*"
    r"(?:的\s*)?(?:编码|代码)?\s*"
    rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*"
    r"(?:[，,；;]\s*(?:并(?:且)?\s*)?|并(?:且)?\s*)"
    r"(?P<tail>.+?)\s*$",
    re.IGNORECASE,
)
_EVICTION_CHANGE_HEAD_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
    r"(?:把|将)\s*[「“]?\s*"
    r"(?P<word>[\u3400-\u9fff]{1,16})\s*[」”]?\s*"
    r"(?:的\s*)?(?:编码|代码)?\s*"
    r"改到\s*"
    rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*"
    r"(?:[，,；;]\s*(?:并(?:且)?\s*)?|并(?:且)?\s*)"
    r"(?P<tail>.+?)\s*$",
    re.IGNORECASE,
)
_EVICTION_USE_HEAD_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
    r"[「“]?\s*(?P<word>[\u3400-\u9fff]{1,16})\s*[」”]?\s*"
    r"(?:的\s*)?(?:编码|代码)?\s*(?:用|占)\s*"
    rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*"
    r"(?:[，,；;]\s*(?:并(?:且)?\s*)?|并(?:且)?\s*)"
    r"(?P<tail>.+?)\s*$",
    re.IGNORECASE,
)
_ECHOED_EVICTION_ADD_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
    rf"以\s*(?:编码|代码)\s*(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*"
    r"将\s*[「“]?\s*(?P<word>[\u3400-\u9fff]{1,16})\s*[」”]?\s*"
    rf"{ADD_OPERATION_VERB_PATTERN}(?:到|进|入)?(?:当前)?草稿\s*"
    r"[，,；;]\s*排在\s*[「“]?\s*"
    r"(?P<occupant>[\u3400-\u9fff]{1,16})\s*[」”]?\s*前面\s*$",
    re.IGNORECASE,
)
_EVICTION_ADD_OCCUPANT_PATTERN = r"(?![把将])[\u3400-\u9fff]{1,16}"
_EVICTION_MODIFIER_PATTERN = r"顺延|挪开|挪走|往后排|重新编码|顶替|顶掉|顶下去|挤掉|换下来"
_EVICTION_ADD_TAIL_RES = (
    re.compile(
        rf"^(?:让\s*)?(?P<occupant>{_EVICTION_ADD_OCCUPANT_PATTERN})\s*"
        rf"(?P<modifier>{_EVICTION_MODIFIER_PATTERN})$"
    ),
    re.compile(
        rf"^(?:把|将)\s*(?P<occupant>{_EVICTION_ADD_OCCUPANT_PATTERN})\s*"
        rf"(?P<modifier>{_EVICTION_MODIFIER_PATTERN})$"
    ),
    re.compile(
        rf"^(?P<modifier>{_EVICTION_MODIFIER_PATTERN})\s*"
        rf"(?P<occupant>{_EVICTION_ADD_OCCUPANT_PATTERN})$"
    ),
)
_EVICTION_ADD_BY_OCCUPANT_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
    rf"{ADD_OPERATION_VERB_PATTERN}\s*(?:词组\s*)?"
    r"[「“]?\s*(?P<word>[\u3400-\u9fff]{1,16})\s*[」”]?\s*"
    r"[，,；;]?\s*(?:把|将)\s*"
    rf"(?P<occupant>{_EVICTION_ADD_OCCUPANT_PATTERN})\s*"
    rf"(?P<modifier>{_EVICTION_MODIFIER_PATTERN})$",
    re.IGNORECASE,
)
_SHIFT_ADD_WORD = r"[\u3400-\u9fff]{1,16}"
_SHIFT_ADD_OPERAND = rf'(?:「{_SHIFT_ADD_WORD}」|“{_SHIFT_ADD_WORD}”|"{_SHIFT_ADD_WORD}"|{_SHIFT_ADD_WORD})'
_NAMED_SHIFT_ADD_RE = re.compile(
    rf"(?:(?P<add_clause>{ADD_OPERATION_VERB_PATTERN}\s*(?P<word>{_SHIFT_ADD_OPERAND}))|"
    rf"(?P<word_first>{_SHIFT_ADD_OPERAND})\s*(?:添加|加入|新增))\s*[，,；;]\s*"
    rf"(?:顺延\s*(?P<occupant>{_SHIFT_ADD_OPERAND})|(?P<occupant_first>{_SHIFT_ADD_OPERAND})\s*顺延)"
)
_OCCUPY_SLOT_ADD_RE = re.compile(
    rf"^[「“](?P<word>[\u3400-\u9fff]{{1,16}})[」”]\s*占\s*"
    rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})"
    r"(?:\s*、\s*[「“](?P<occupant>[\u3400-\u9fff]{1,16})[」”]\s*顺延)?$",
    re.IGNORECASE,
)
_EVICTION_ADD_TRAILING_FILLER_RE = re.compile(
    r"(?:一下|吧|了|谢谢|谢谢你|辛苦了|麻烦了|拜托了)[。.!！]?$"
)
_UNNAMED_EVICTION_MODIFIED_ADD_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
    rf"{ADD_OPERATION_VERB_PATTERN}\s*(?:词组\s*)?"
    r"[「“]?\s*(?P<word>[\u3400-\u9fff]{1,16})\s*[」”]?\s*"
    r"(?:的\s*)?(?:编码|代码)?\s*"
    rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*"
    r"(?:[，,；;]\s*)?"
    r"(?:重新编码|腾位|顺延(?:其他|其余|相关)?(?:的)?(?:词|词条)?|"
    r"顶掉(?:其他|其余|相关)?(?:的)?(?:词|词条)?|"
    r"挪开(?:其他|其余|相关)?(?:的)?(?:词|词条)?)$",
    re.IGNORECASE,
)
_EXPLICIT_QUOTED_EVICTION_ADD_LINE_RE = re.compile(
    r"^(?P<add>.+?)[，,；;]\s*"
    r"(?:(?:并且|而且|同时)\s*)?为\s*"
    r"[\"“「](?P<occupant>[\u3400-\u9fff]{1,16})\s+"
    rf"(?P<occupant_code>{_POSITIONAL_REORDER_CODE_PATTERN})[\"”」]\s*"
    r"(?P<modifier>重新编码|顺延(?:编码)?)$",
    re.IGNORECASE,
)


_PENDING_POSITIONAL_ADD_WHOLE_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我|"
    rf"好的|好|可以|行|嗯|那就|就)\s*)*"
    r"(?:(?:把|将)?(?:这个|当前|该)?(?:候选|词条|这个词)?\s*)?"
    r"(?P<add>加入|添加|加上|加进去|写入|放入)"
    r"(?:(?:到|进|入)?(?:当前)?草稿)?"
    r"(?P<submit>(?:并|并且|然后|再|同时|以及)(?:提交|提审|送审)(?:审核|草稿|批次)?)?"
    r"(?:一下)?(?:吧|啦|了)?\s*[，,；;]\s*"
    r"(?:把|将)?(?:它|这个词|该词|候选词)?\s*"
    r"(?:排在|放在|放到|排到|调到|调整到|移到|移至|挪到|挪去)\s*"
    r"[「“]?(?P<destination>[\u3400-\u9fff]{1,16})[」”]?\s*"
    r"(?P<relation>前面|后面|之前|之后|前|后)"
    r"(?:一下)?(?:吧|啦|了)?$"
)


def parse_pending_positional_add(message: str) -> Optional[PendingPositionalAdd]:
    """Parse a whole live-ticket assent without inventing its omitted subject."""
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    if (
        not source
        or veto_on_match("G3.positional_add", r"[?？\"'“”‘’『』]", source)
        or _NEGATIVE_MODAL_RE.search(source)
        or _NEGATED_NON_POSITIONAL_MUTATION_RE.search(source)
        or _POSITIONAL_REPORTED_CONTEXT_RE.search(source)
        or _DATA_CONTEXT_RE.search(source)
    ):
        return None
    match = _PENDING_POSITIONAL_ADD_WHOLE_RE.fullmatch(source)
    if match is None:
        return None
    return PendingPositionalAdd(
        destination_word=match.group("destination").strip(),
        relation=match.group("relation"),
        submit_after=bool(match.group("submit")),
    )


_ENTRY_SWAP_WHOLE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}(?:把|将)?\s*"
    r"[「“]?(?P<first>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:的\s*(?P<first_code_subject>编码|码位|码))?\s*"
    r"(?:和|与|跟|、)\s*"
    r"[「“]?(?P<second>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:(?:的\s*|\s+)(?P<subject>编码|码位|码|位置|顺序|优先级))?\s*"
    r"(?:互换(?:一下)?位置|换(?:个|一下)?位置|位置(?:互换|对调)|"
    r"(?:调换|对换|对调|互换|交换|换)(?:一下)?(?P<destination>位置|顺序|编码)?)"
    r"(?:吧|啦|了)?$"
)
_ENTRY_PRIORITY_SWAP_WHOLE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}(?:把|将)?\s*"
    r"[「“]?(?P<first>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:和|与|跟|、)\s*"
    r"[「“]?(?P<second>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:调换|互换|对调)(?:一下)?(?:优先级|优先顺序)"
    r"(?:吧|啦|了)?$"
)
_ENTRY_PRIORITY_SWAP_PREFIX_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}(?:调换|互换|对调)(?:一下)?\s*"
    r"[「“]?(?P<first>[\u3400-\u9fff]{1,16}?)[」”]?\s+"
    r"[「“]?(?P<second>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"的?(?:优先级|优先顺序)(?:吧|啦|了)?$"
)
_ENTRY_CODE_SWAP_VERB_PATTERN = r"(?:(?:调换|对换|对调|互换|交换)(?:一下)?|换一下)"
_ENTRY_SWAP_HAN_WORD = r"[\u3400-\u9fff]{1,16}"
_ENTRY_SWAP_QUOTED_WORD_RE = re.compile(
    rf'''(?:“\s*{_ENTRY_SWAP_HAN_WORD}\s*”|"\s*{_ENTRY_SWAP_HAN_WORD}\s*"|'''
    rf"""‘\s*{_ENTRY_SWAP_HAN_WORD}\s*’|'\s*{_ENTRY_SWAP_HAN_WORD}\s*'|『\s*{_ENTRY_SWAP_HAN_WORD}\s*』)"""
)
_ENTRY_SPACE_SWAP_PREFIX_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}{_ENTRY_CODE_SWAP_VERB_PATTERN}\s*"
    r"[「“]?(?P<first>[\u3400-\u9fff]{1,16}?)[」”]?\s+"
    r"[「“]?(?P<second>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:吧|啦|(?<=[」”\s])了)?$"
)
_ENTRY_CODE_SWAP_PREFIX_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}(?:调整)?{_ENTRY_CODE_SWAP_VERB_PATTERN}\s*(?:把|将)?\s*"
    r"[「“]?(?P<first>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:的\s*(?P<first_code_subject>编码|码位|码))?\s*"
    r"(?:和|与|跟|、)\s*"
    r"[「“]?(?P<second>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:(?:(?P<short_code_subject>的\s*码)|(?:的\s*)?(?P<subject>编码|码位|位置|顺序|优先级|词条))"
    r"(?:吧|啦|了)?|吧|啦|(?<=[」”\s])了)?$"
)
_ENTRY_CODE_SWAP_SUFFIX_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}(?:把|将)?\s*"
    r"[「“]?(?P<first>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    r"(?:和|与|跟|、)\s*"
    r"[「“]?(?P<second>[\u3400-\u9fff]{1,16}?)[」”]?\s*"
    rf"的?(?:编码|码位)\s*{_ENTRY_CODE_SWAP_VERB_PATTERN}"
    r"(?:吧|啦|了)?$"
)

_DICTIONARY_DELETE_WORD_PATTERN = r"[\u3400-\u9fff]{1,30}"
_DICTIONARY_DELETE_CODE_TOKEN = (
    rf"[「“\"'『‘]?(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})"
    r"[」”\"'』’]?"
)
_DICTIONARY_DELETE_WORD_TOKEN = (
    rf"[「“\"'『‘]?(?P<word>{_DICTIONARY_DELETE_WORD_PATTERN})"
    r"[」”\"'』’]?"
)
_DICTIONARY_DELETE_PATTERNS = (
    re.compile(
        rf"^{_COMMAND_PREFIX_PATTERN}(?:删词|删除词条)\s*"
        r"[「“]?(?P<word>[\u3400-\u9fffA-Za-z][\u3400-\u9fffA-Za-z0-9'.-]{0,29})[」”]?"
        rf"(?:\s+(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN}))?"
        r"(?:吧|啦|了)?$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^{_COMMAND_PREFIX_PATTERN}(?:删除|删掉|移除)\s*"
        r"词库(?:里|中)?(?:的)?\s*"
        rf"[「“]?(?P<word>{_DICTIONARY_DELETE_WORD_PATTERN})[」”]?"
        rf"(?:\s+(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN}))?"
        r"(?:吧|啦|了)?$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^{_COMMAND_PREFIX_PATTERN}(?:把|将)\s*"
        rf"{_DICTIONARY_DELETE_CODE_TOKEN}\s*(?:的|上的)\s*"
        rf"{_DICTIONARY_DELETE_WORD_TOKEN}\s*"
        r"(?:删除|删掉|删了|移除)(?:吧|啦|了)?$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^{_COMMAND_PREFIX_PATTERN}(?:删除|删掉|移除)\s*"
        rf"{_DICTIONARY_DELETE_CODE_TOKEN}\s*(?:的|上的)\s*"
        rf"{_DICTIONARY_DELETE_WORD_TOKEN}"
        r"(?:吧|啦|了)?$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^{_COMMAND_PREFIX_PATTERN}(?:删除|删掉|移除)\s*"
        rf"[「“]?(?P<word>{_DICTIONARY_DELETE_WORD_PATTERN})[」”]?\s*"
        rf"@\s*(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})"
        r"(?:吧|啦|了)?$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^{_COMMAND_PREFIX_PATTERN}(?:删除|删掉)(?:\s*[:：]\s*|\s+)"
        r"(?!(?:(?:当前|这个|我的)?(?:草稿|批次|条目|词条)|全部|所有)(?:吧|啦|了)?$)"
        rf"{_DICTIONARY_DELETE_WORD_TOKEN}$",
        re.IGNORECASE,
    ),
)

# Recode also covers English entries (e.g. Google); delete/create words must match.
_DICTIONARY_RECODE_WORD_PATTERN = (
    rf"(?:{_DICTIONARY_DELETE_WORD_PATTERN}|[A-Za-z][A-Za-z0-9'.-]{{0,29}})"
)
_DICTIONARY_RECODE_WHOLE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}(?:删除|删掉|移除)\s*"
    rf"(?P<delete_word>{_DICTIONARY_RECODE_WORD_PATTERN})\s+"
    rf"(?P<old_code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*[；;]\s*"
    rf"(?:添加|新增|加入)\s*"
    rf"(?P<create_word>{_DICTIONARY_RECODE_WORD_PATTERN})\s+"
    rf"(?P<new_code>{_POSITIONAL_REORDER_CODE_PATTERN})"
    r"(?:吧|啦|了)?$",
    re.IGNORECASE,
)

_REPLACE_AT_CODE_ENTRY_PATTERN = (
    r'(?:「[^」\r\n]{1,16}」|“[^”\r\n]{1,16}”|'
    r'‘[^’\r\n]{1,16}’|『[^』\r\n]{1,16}』|'
    r'"[^"\r\n]{1,16}"|\'[^\'\r\n]{1,16}\'|'
    r'[\u3400-\u9fff]{1,16})'
)
_NUMBERED_REPLACEMENT_RE = re.compile(
    rf"1\.[ \t]*删词[ \t]*(?P<old>{_REPLACE_AT_CODE_ENTRY_PATTERN})[ \t]*"
    r"（(?P<code>[a-z]{1,12})）[。.]?[ \t]*\r?\n"
    rf"[ \t]*2\.[ \t]*加词[ \t]*(?P<new>{_REPLACE_AT_CODE_ENTRY_PATTERN})[ \t]*（(?P=code)）"
)
_NUMBERED_REPLACEMENT_CLAUSE_RE = re.compile(
    rf"^[ \t]*(?:1\.[ \t]*删词|2\.[ \t]*加词)[ \t]*"
    rf"{_REPLACE_AT_CODE_ENTRY_PATTERN}[ \t]*[（(]",
    re.MULTILINE,
)
_REPLACE_AT_CODE_PATTERNS = (
    re.compile(
        rf"^(?:把|将)\s*(?:编码|代码)?\s*"
        rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*的\s*"
        rf"(?P<old>{_REPLACE_AT_CODE_ENTRY_PATTERN})\s*"
        rf"(?:改成|改为|换成)\s*"
        rf"(?P<new>{_REPLACE_AT_CODE_ENTRY_PATTERN})$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^(?:编码|代码)\s*"
        rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*(?:的\s*)?"
        rf"(?P<old>{_REPLACE_AT_CODE_ENTRY_PATTERN})\s*"
        rf"(?:改成|改为|换成)\s*"
        rf"(?P<new>{_REPLACE_AT_CODE_ENTRY_PATTERN})$",
        re.IGNORECASE,
    ),
    re.compile(
        rf"^(?:修改|替换)\s*(?:编码|代码)?\s*"
        rf"(?P<code>{_POSITIONAL_REORDER_CODE_PATTERN})\s*[：:]\s*"
        rf"(?P<old>{_REPLACE_AT_CODE_ENTRY_PATTERN})\s*"
        r"(?:→|->|=>|⇒|⟶|➡)\s*"
        rf"(?P<new>{_REPLACE_AT_CODE_ENTRY_PATTERN})$",
        re.IGNORECASE,
    ),
)

_INDIRECT_ENTRY_MOVE_WHOLE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}"
    r"(?:把|将)?(?:这|上述|上面|前面)(?P<count>[二两三四五六七八九十]|[2-9]|1[0-9])"
    r"(?:个|条)?词(?:里|中)"
    r"(?:词频最高|使用频率最高|最常用)的?"
    r"(?:那个|那一个|那个词|那条词|词条)?"
    r"(?:放在|放到|移到|调整到|改到|换到)"
    r"(?:编码)?(?P<code>[a-z]{1,12})(?:上|里|位置)?"
    r"(?:一下)?(?:吧|啦|了)?$",
    re.IGNORECASE,
)
_CHINESE_COUNT_VALUES = {
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _safe_whole_entry_command_source(message: str, *, normalize_swap_quotes: bool = False) -> str:
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    if normalize_swap_quotes:
        source = _ENTRY_SWAP_QUOTED_WORD_RE.sub(
            lambda quoted: f"「{quoted.group(0)[1:-1].strip()}」", source,
        )
    if (
        not source
        or veto_on_match("G3.whole_entry_command", r"[?？\"'“”‘’『』]", source)
        or _NEGATIVE_MODAL_RE.search(source)
        or _NEGATED_NON_POSITIONAL_MUTATION_RE.search(source)
        or _has_standalone_negation_before_mutation(source)
        or _POSITIONAL_REPORTED_CONTEXT_RE.search(source)
        or _DATA_CONTEXT_RE.search(source)
    ):
        return ""
    return source


def parse_entry_swap(message: str) -> Optional[EntrySwapCommand]:
    """Parse one positive whole-message pair swap."""
    source = _safe_whole_entry_command_source(message, normalize_swap_quotes=True)
    if not source or _QUESTION_RE.search(source):
        return None
    match = (
        _ENTRY_SWAP_WHOLE_RE.fullmatch(source)
        or _ENTRY_PRIORITY_SWAP_WHOLE_RE.fullmatch(source)
        or _ENTRY_PRIORITY_SWAP_PREFIX_RE.fullmatch(source)
        or _ENTRY_CODE_SWAP_PREFIX_RE.fullmatch(source)
        or _ENTRY_CODE_SWAP_SUFFIX_RE.fullmatch(source)
        or _ENTRY_SPACE_SWAP_PREFIX_RE.fullmatch(source)
    )
    if match is None:
        return None
    first = match.group("first").strip()
    second = match.group("second").strip()
    groups = match.groupdict()
    exchange_codes = (
        match.re is _ENTRY_CODE_SWAP_SUFFIX_RE
        or groups.get("first_code_subject") is not None
        or groups.get("short_code_subject") is not None
        or groups.get("subject") in {"编码", "码位", "码"}
        or groups.get("destination") in {"编码", "码位", "码"}
    )
    return EntrySwapCommand(first, second, exchange_codes) if first and second and first != second else None


def parse_dictionary_delete_command(
    message: str,
) -> Optional[DictionaryDeleteCommand]:
    """Parse a positive whole-message delete of one live dictionary row."""
    source = _safe_whole_entry_command_source(message)
    if not source:
        # Quoted operands are still command operands for this closed grammar.
        # Reported speech and explanatory/data frames remain excluded by the
        # same whole-message guards below and by the anchored patterns.
        quoted_source = _LEADING_MENTION_RE.sub(
            "", trusted_mutation_source(message), count=1
        ).strip()
        if not (
            not quoted_source
            or _NEGATIVE_MODAL_RE.search(quoted_source)
            or _NEGATED_NON_POSITIONAL_MUTATION_RE.search(quoted_source)
            or _has_standalone_negation_before_mutation(quoted_source)
            or _POSITIONAL_REPORTED_CONTEXT_RE.search(quoted_source)
            or _DATA_CONTEXT_RE.search(quoted_source)
        ):
            source = quoted_source
    if not source:
        return None
    source = source.rstrip("。.!！").strip()
    match = next(
        (
            candidate.fullmatch(source)
            for candidate in _DICTIONARY_DELETE_PATTERNS
            if candidate.fullmatch(source) is not None
        ),
        None,
    )
    if match is None:
        return None
    word = str(match.group("word") or "").strip()
    code = str(match.groupdict().get("code") or "").strip().lower()
    if not word or (code and re.fullmatch(_POSITIONAL_REORDER_CODE_PATTERN, code) is None):
        return None
    return DictionaryDeleteCommand(word=word, code=code)


def parse_dictionary_recode_command(
    message: str,
) -> Optional[DictionaryRecodeCommand]:
    """Parse one explicit same-word delete/create pair as an atomic plan."""
    source = _LEADING_MENTION_RE.sub("", trusted_mutation_source(message), count=1).strip()
    match = _DICTIONARY_RECODE_WHOLE_RE.fullmatch(
        source.rstrip("。.!！").strip()
    )
    if match is None:
        return None
    masked = source
    for name in ("create_word", "delete_word"):
        start, end = match.span(name)
        masked = masked[:start] + "词条" + masked[end:]
    if not _safe_whole_entry_command_source(masked):
        return None
    delete_word = match.group("delete_word").strip()
    create_word = match.group("create_word").strip()
    old_code = match.group("old_code").strip().lower()
    new_code = match.group("new_code").strip().lower()
    if delete_word != create_word or old_code == new_code:
        return None
    return DictionaryRecodeCommand(
        word=delete_word,
        old_code=old_code,
        new_code=new_code,
    )


def _replace_at_code_word(value: str) -> str:
    raw = str(value or "").strip()
    quote_pairs = {
        "「": "」",
        "“": "”",
        "‘": "’",
        "『": "』",
        '"': '"',
        "'": "'",
    }
    closing = quote_pairs.get(raw[:1])
    if closing is not None:
        if len(raw) < 3 or not raw.endswith(closing):
            return ""
        raw = raw[1:-1].strip()
    return raw if re.fullmatch(r"[\u3400-\u9fff]{1,16}", raw) else ""


def parse_replace_at_code(message: str) -> Optional[ReplaceAtCodeCommand]:
    """Parse one closed code-scoped replacement as Delete old + Create new."""
    raw = str(message or "")
    if not (
        (
            re.search(r"(?:改成|改为|换成)", raw)
            and re.search(r"(?:把|将|编码|代码)", raw)
        )
        or (
            re.search(r"(?:修改|替换)", raw)
            and re.search(r"(?:→|->|=>|⇒|⟶|➡)", raw)
        )
    ):
        return None
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(raw), count=1
    ).strip()
    if (
        not source
        or re.search(r"[?？]", source)
        or _NEGATIVE_MODAL_RE.search(source)
        or _NEGATED_NON_POSITIONAL_MUTATION_RE.search(source)
        or _has_standalone_negation_before_mutation(source)
        or _POSITIONAL_REPORTED_CONTEXT_RE.search(source)
        or _DATA_CONTEXT_RE.search(source)
        or _META_DISCUSSION_RE.search(source)
        or _EXPLANATION_ONLY_RE.search(source)
        or _TEXT_TRANSFORM_RE.search(source)
    ):
        return None
    source = re.sub(
        r"^\s*(?:确认执行)\s*[：:]\s*",
        "",
        source,
        count=1,
    )
    source = _COMMAND_PREFIX_RE.sub("", source, count=1)
    source = source.rstrip("。.!！").strip()
    match = next(
        (
            candidate.fullmatch(source)
            for candidate in _REPLACE_AT_CODE_PATTERNS
            if candidate.fullmatch(source) is not None
        ),
        None,
    )
    if match is None:
        return None
    code = str(match.group("code") or "").strip().lower()
    old_word = _replace_at_code_word(match.group("old"))
    new_word = _replace_at_code_word(match.group("new"))
    if not code or not old_word or not new_word or old_word == new_word:
        return None
    return ReplaceAtCodeCommand(
        code=code,
        old_word=old_word,
        new_word=new_word,
    )


def replace_at_code_items_match(
    command: ReplaceAtCodeCommand,
    items: object,
    *,
    phrase_type: str = "",
) -> bool:
    """Bind a replacement to exactly one typed Delete+Create item pair."""
    if not isinstance(items, list) or len(items) != 2:
        return False
    delete_item, create_item = items
    if not isinstance(delete_item, dict) or not isinstance(create_item, dict):
        return False
    delete_type = str(delete_item.get("type") or "").strip()
    create_type = str(create_item.get("type") or "").strip()
    expected_type = phrase_type or delete_type
    return bool(
        expected_type
        and delete_type == create_type == expected_type
        and str(delete_item.get("action") or "").strip() == "Delete"
        and str(delete_item.get("word") or "").strip() == command.old_word
        and str(delete_item.get("code") or "").strip().lower() == command.code
        and str(create_item.get("action") or "Create").strip() == "Create"
        and str(create_item.get("word") or "").strip() == command.new_word
        and str(create_item.get("code") or "").strip().lower() == command.code
    )


def dictionary_recode_items_match(
    command: DictionaryRecodeCommand,
    items: object,
    *,
    phrase_type: str = "",
) -> bool:
    """Bind a parsed recode to exactly one typed Delete+Create item pair."""
    if not isinstance(items, list) or len(items) != 2:
        return False
    normalized = []
    for item in items:
        if not isinstance(item, dict):
            return False
        item_type = str(item.get("type") or "").strip()
        if phrase_type and item_type != phrase_type:
            return False
        normalized.append((
            str(item.get("action") or "Create").strip(),
            str(item.get("word") or "").strip(),
            str(item.get("code") or "").strip().lower(),
            item_type,
        ))
    expected_type = phrase_type or normalized[0][3]
    return normalized == [
        ("Delete", command.word, command.old_code, expected_type),
        ("Create", command.word, command.new_code, expected_type),
    ]


def parse_entry_move_plan(message: str) -> Optional[EntryMovePlanCommand]:
    """Parse exactly two literal existing-entry moves as one instruction."""
    source = trusted_mutation_source(message).strip().rstrip("。.!！").strip()
    if not source or re.search(r"[?？]", source):
        return None
    # Try separators only when both complete sides parse. A separator-like
    # character inside a quoted entry cannot accidentally split that entry.
    for separator in re.finditer(
        r"[，,；;、]\s*(?:(?:和|并且)\s*)?|并且|和", source
    ):
        first = _parse_existing_entry_move_clause(source[:separator.start()])
        second = _parse_existing_entry_move_clause(source[separator.end():])
        if (
            first is not None
            and second is not None
            and not first.named_occupant
            and not second.named_occupant
            and first.word != second.word
            and first.target_code != second.target_code
        ):
            return EntryMovePlanCommand(moves=(first, second))
    return None


def has_numbered_replacement_clause(message: str) -> bool:
    """Keep even an incomplete replacement out of single-operation writers."""
    return _NUMBERED_REPLACEMENT_CLAUSE_RE.search(normalize_mutation_command_source(message)) is not None


def parse_compound_entry_command(message: str) -> Optional[CompoundEntryCommand]:
    """Consume both operations before issuing any executable preview."""
    raw = normalize_mutation_command_source(message).rstrip("。.!！").strip()
    source = trusted_mutation_source(message).strip().rstrip("。.!！").strip()
    if (
        not source or _QUESTION_RE.search(source)
        or _whole_message_unquoted_source(raw) is not None
        or _is_quoted_compound_entry_command(raw)
        or _NEGATIVE_MODAL_RE.search(source)
        or _ABORT_RE.search(source)
        or _POSITIONAL_REPORTED_CONTEXT_RE.search(raw)
        or _DATA_CONTEXT_RE.search(raw)
    ):
        return None
    if has_numbered_replacement_clause(raw):
        numbered = _NUMBERED_REPLACEMENT_RE.fullmatch(raw) if raw == source else None
        if numbered is None:
            return None
        old_word = _replace_at_code_word(numbered["old"])
        new_word = _replace_at_code_word(numbered["new"])
        if old_word and new_word and old_word != new_word:
            # The replacement executor checks this shared code against the live old row.
            return CompoundEntryCommand(old_word, new_word, "", numbered["code"], delete_source=True)
        return None
    if "。" in source:
        preamble, source = source.rsplit("。", 1)
        if _MUTATION_INTENT_RE.search(preamble) or _has_deferred_mutation_clause(preamble):
            return None
    if _EXPLANATION_ONLY_RE.search(source):
        return None
    clauses = re.split(r"[，,；;\n]+", source)
    if len(clauses) != 2 or any(_QUESTION_RE.search(clause.strip()) for clause in clauses):
        return None
    clauses = (
        _COMPOUND_FIRST_PREFIX_RE.sub("", clauses[0].strip(), count=1),
        _COMPOUND_SECOND_PREFIX_RE.sub("", clauses[1].strip(), count=1),
    )
    operand = _REPLACE_AT_CODE_ENTRY_PATTERN
    add_pattern = (
        rf"(?:添加|加入|加词)\s*[:：]?\s*(?P<word>{operand})"
        r"\s*(?:的?编码\s*(?:为|是)?\s*)?(?P<code>[a-z]{1,12})?"
    )
    encoded_pattern = rf"(?:把|将)\s*(?P<word>{operand})\s*编码成\s*(?P<code>[a-z]{{1,12}})"
    move_pattern = rf"(?:把|将)?\s*(?P<word>{operand})\s*(?:的)?编码\s*(?:改成|改为|调整为)\s*(?P<code>[a-z]{{1,12}})"
    for add_index in (0, 1):
        add_clause = clauses[add_index].strip()
        add = re.fullmatch(add_pattern, add_clause) or re.fullmatch(encoded_pattern, add_clause)
        if add is None:
            continue
        other = clauses[1 - add_index].strip()
        move = parse_existing_entry_move(other)
        recode = re.fullmatch(move_pattern, other)
        deletion = parse_dictionary_delete_command(other)
        delete_match = re.fullmatch(rf"(?:{_ENTRY_DELETE_VERB_PATTERN})\s*[:：]?\s*(?P<word>{operand})", other)
        delete_word = deletion.word if deletion and not deletion.code else _replace_at_code_word(delete_match["word"]) if delete_match else ""
        source_word = move.word if move else _replace_at_code_word(recode["word"]) if recode else delete_word
        add_word = _replace_at_code_word(add["word"])
        target_code = move.target_code if move else recode["code"] if recode else ""
        add_code = add["code"] or ""
        if source_word and add_word and source_word != add_word and (delete_word or add_code):
            return CompoundEntryCommand(source_word, add_word, target_code, add_code, bool(delete_word))
    return None


def parse_indirect_entry_move(message: str) -> Optional[IndirectEntryMove]:
    """Parse one bounded superlative selector plus a literal target code."""
    match = _INDIRECT_ENTRY_MOVE_WHOLE_RE.fullmatch(
        _safe_whole_entry_command_source(message)
    )
    if match is None:
        return None
    raw_count = match.group("count")
    count = _CHINESE_COUNT_VALUES.get(raw_count)
    if count is None:
        try:
            count = int(raw_count)
        except ValueError:
            return None
    return IndirectEntryMove(
        candidate_count=count,
        target_code=match.group("code").strip().lower(),
    )


def parse_eviction_modified_add(message: str) -> Optional[EvictionModifiedAdd]:
    """Parse only a closed ``add W C, shift X`` command from current text."""
    source = _LEADING_MENTION_RE.sub(
        "",
        trusted_mutation_source(message),
        count=1,
    ).strip()
    if not source or re.search(r"[?？]", source):
        return None
    if any(
        _NO_SHIFT_DUPLICATE_TAIL_RE.fullmatch(re.sub(r"\s+", "", clause))
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(source)
        if clause.strip()
    ):
        return None
    source = _EVICTION_ADD_TRAILING_FILLER_RE.sub("", source).strip()
    source = source.rstrip("。.!！").strip()
    occupy_match = _OCCUPY_SLOT_ADD_RE.fullmatch(source)
    if occupy_match is not None:
        parsed = EvictionModifiedAdd(
            word=occupy_match.group("word").strip(),
            code=occupy_match.group("code").strip().lower(),
            named_occupant=str(occupy_match.group("occupant") or "").strip(),
            modifier="顺延" if occupy_match.group("occupant") else "占",
        )
        return (
            parsed
            if not parsed.named_occupant or parsed.word != parsed.named_occupant
            else None
        )
    echoed_match = _ECHOED_EVICTION_ADD_RE.fullmatch(source)
    if echoed_match is not None:
        parsed = EvictionModifiedAdd(
            word=echoed_match.group("word").strip(),
            code=echoed_match.group("code").strip().lower(),
            named_occupant=echoed_match.group("occupant").strip(),
            modifier="排在前面",
        )
        return parsed if parsed.word != parsed.named_occupant else None

    occupant_match = _EVICTION_ADD_BY_OCCUPANT_RE.fullmatch(source)
    if occupant_match is not None:
        parsed = EvictionModifiedAdd(
            word=occupant_match.group("word").strip(),
            code="",
            named_occupant=occupant_match.group("occupant").strip(),
            modifier=occupant_match.group("modifier").strip(),
        )
        return parsed if parsed.word != parsed.named_occupant else None

    shift_match = _NAMED_SHIFT_ADD_RE.fullmatch(source)
    if shift_match is not None:
        word = (shift_match["word"] or shift_match["word_first"]).strip('「」“”"')
        occupant = (shift_match["occupant"] or shift_match["occupant_first"]).strip('「」“”"')
        add_clause = shift_match["add_clause"]
        if (
            word != occupant and not _QUESTION_RE.search(source)
            and not _NEGATIVE_MODAL_RE.search(source)
            and not _NEGATED_NON_POSITIONAL_MUTATION_RE.search(source)
            and not _POSITIONAL_REPORTED_CONTEXT_RE.search(source)
            and not (add_clause and parse_pending_assent_phrase(add_clause).matched)
            and looks_like_lexical_review_target(word)
            and looks_like_lexical_review_target(occupant)
        ):
            return EvictionModifiedAdd(word, "", occupant, "顺延")
        return None

    positional = _positional_create_operands(source)
    if positional is not None:
        word, destination_word, relation = positional
        if (
            relation in (
                _POSITIONAL_CREATE_FRONT_RELATIONS
                | _POSITIONAL_CREATE_BACK_RELATIONS
            )
            and word != destination_word
            and not _NEGATED_POSITIONAL_REORDER_RE.search(source)
            and not _POSITIONAL_CONTEXT_NEGATION_RE.search(source)
            and not _POSITIONAL_BARE_DATA_CONTEXT_RE.search(source)
            and not _POSITIONAL_REPORTED_CONTEXT_RE.search(source)
            and not _POSITIONAL_REORDER_EXPLANATION_RE.search(source)
            and not _POSITIONAL_REORDER_LOCATIVE_DESTINATION_RE.search(source)
            and not _has_positional_choice_question(source)
            and not _POSITIONAL_REORDER_NARRATIVE_TAIL_RE.search(source)
            and not _META_DISCUSSION_RE.search(source)
            and not _DATA_CONTEXT_RE.search(source)
            and not _EXPLANATION_ONLY_RE.search(source)
            and not _TEXT_TRANSFORM_RE.search(source)
        ):
            return EvictionModifiedAdd(
                word=word,
                code="",
                named_occupant=destination_word,
                modifier=relation,
            )

    match = next(
        (
            candidate.fullmatch(source)
            for candidate in (
                _EVICTION_ADD_HEAD_RE,
                _EVICTION_CHANGE_HEAD_RE,
                _EVICTION_USE_HEAD_RE,
            )
            if candidate.fullmatch(source) is not None
        ),
        None,
    )
    if match is None:
        return None
    tail = re.sub(r"\s+", "", match.group("tail"))
    tail_match = next(
        (candidate.fullmatch(tail) for candidate in _EVICTION_ADD_TAIL_RES
         if candidate.fullmatch(tail) is not None),
        None,
    )
    if tail_match is None:
        return None
    parsed = EvictionModifiedAdd(
        word=match.group("word").strip(),
        code=match.group("code").strip().lower(),
        named_occupant=tail_match.group("occupant").strip(),
        modifier=tail_match.group("modifier").strip(),
    )
    if parsed.word == parsed.named_occupant:
        return None
    return parsed


_CONTEXTUAL_RELATIVE_POSITION_RE = re.compile(
    r"^(?P<correction>(?:错了|不对)\s*[，,]?\s*是\s*)?"
    r"(?P<word>(?:「[^」]{1,16}」|“[^”]{1,16}”|‘[^’]{1,16}’|"
    r"[\u3400-\u9fff]{1,16}?))\s*在\s*"
    r"(?P<destination>(?:「[^」]{1,16}」|“[^”]{1,16}”|‘[^’]{1,16}’|"
    r"[\u3400-\u9fff]{1,16}?))\s*"
    r"(?P<relation>前面|后面|之前|之后|前|后)"
    r"(?:一下|吧|了)?[。.!！]?$"
)
_CONTEXTUAL_FRONT_PREFERENCE_TAIL_RE = re.compile(
    r"(?:[，,；;]\s*)?"
    r"(?:(?:把|将)\s*(?:它|这个词|该词)\s*)?"
    r"(?:换|放|挪|移|调)(?:到|在)?\s*前面"
    r"(?:一下|吧|了)?[。.!！]?$"
)
_CONTEXTUAL_FRONT_PREFERENCE_NEGATION_RE = re.compile(
    r"(?:不要|别|不应|不该|不能|不可|无需|不用|先不|暂时不|"
    r"不必|不再|不需要).{0,24}"
    r"(?:换|放|挪|移|调)(?:到|在)?\s*前面"
)


def contextual_front_preference_matches(
    message: str,
    expected_word: str,
) -> bool:
    """Match a read-only front preference against one live reviewed word."""
    expected = str(expected_word or "").strip()
    source = _LEADING_MENTION_RE.sub(
        "",
        trusted_mutation_source(message),
        count=1,
    ).strip()
    if (
        not expected
        or not source
        or veto_on_match("G3.front_preference", r"[?？\"'“”‘’「」『』]", source)
        or _CONTEXTUAL_FRONT_PREFERENCE_NEGATION_RE.search(source)
        or _POSITIONAL_REPORTED_CONTEXT_RE.match(source)
        or _DATA_CONTEXT_RE.match(source)
    ):
        return False
    subject = re.match(re.escape(expected), source)
    if subject is None:
        return False
    return bool(
        _CONTEXTUAL_FRONT_PREFERENCE_TAIL_RE.search(
            source[subject.end():]
        )
    )


def parse_contextual_relative_position(
    message: str,
    expected_word: str,
) -> Optional[EvictionModifiedAdd]:
    """Claim a complete verbless position only from one live word context."""
    expected = str(expected_word or "").strip()
    source = _LEADING_MENTION_RE.sub(
        "",
        trusted_mutation_source(message),
        count=1,
    ).strip()
    if not expected or not source or re.search(r"[?？]", source):
        return None
    match = _CONTEXTUAL_RELATIVE_POSITION_RE.fullmatch(source)
    if match is None:
        return None
    raw_word = match.group("word").strip()
    raw_destination = match.group("destination").strip()
    word = _unquote_positional_entry(raw_word) or raw_word
    destination = _unquote_positional_entry(raw_destination) or raw_destination
    correction = bool(match.group("correction"))
    if (
        word == destination
        or (word != expected and not correction)
    ):
        return None
    return EvictionModifiedAdd(
        word=word,
        code="",
        named_occupant=destination,
        modifier=match.group("relation"),
    )


_CONTEXTUAL_WORD_CORRECTION_RE = re.compile(
    r"^(?:错了|不对)\s*[，,]?\s*是\s*"
    r"(?P<word>[\u3400-\u9fff]{1,16})[。.!！]?$"
)


def parse_contextual_word_correction(
    message: str,
    expected_word: str,
) -> Optional[str]:
    """Claim one explicit lexical correction against a live word target."""
    expected = str(expected_word or "").strip()
    source = _LEADING_MENTION_RE.sub(
        "",
        trusted_mutation_source(message),
        count=1,
    ).strip()
    if not expected or not source or re.search(r"[?？]", source):
        return None
    match = _CONTEXTUAL_WORD_CORRECTION_RE.fullmatch(source)
    if match is None:
        return None
    corrected = match.group("word").strip()
    return corrected if corrected != expected else None


def parse_compound_eviction_add_plan(
    message: str,
) -> Optional[CompoundEvictionAddPlan]:
    """Parse two or more complete add-and-evict lines as one ordered plan."""
    source = _LEADING_MENTION_RE.sub(
        "",
        trusted_mutation_source(message),
        count=1,
    ).strip()
    if not source or re.search(r"[?？]", source):
        return None
    lines = tuple(line.strip() for line in source.splitlines() if line.strip())
    if len(lines) < 2 or len(lines) > 20:
        return None

    items: list[EvictionModifiedAdd] = []
    for line in lines:
        parsed = parse_eviction_modified_add(line)
        if parsed is None:
            match = _EXPLICIT_QUOTED_EVICTION_ADD_LINE_RE.fullmatch(line)
            if match is None:
                return None
            add_clause = _parse_complete_add_clause(match.group("add"))
            occupant_code = match.group("occupant_code").strip().lower()
            occupant = match.group("occupant").strip()
            if (
                add_clause is None
                or not add_clause.code
                or add_clause.code != occupant_code
                or add_clause.word == occupant
            ):
                return None
            parsed = EvictionModifiedAdd(
                word=add_clause.word,
                code=add_clause.code,
                named_occupant=occupant,
                modifier="顺延",
            )
        if not parsed.code or not parsed.named_occupant:
            return None
        items.append(parsed)

    exact_targets = tuple((item.word, item.code) for item in items)
    if len(set(exact_targets)) != len(exact_targets):
        return None
    return CompoundEvictionAddPlan(items=tuple(items))


def render_compound_eviction_add_command(plan: CompoundEvictionAddPlan) -> str:
    """Render the exact executable command from the shared plan object."""
    if not isinstance(plan, CompoundEvictionAddPlan) or len(plan.items) < 2:
        return ""
    return "\n".join(
        f"添加「{item.word}」 {item.code}，{item.named_occupant}顺延"
        for item in plan.items
    )


_EXISTING_ENTRY_MOVE_VERB_PATTERN = (
    r"调整到|调到|调至|挪到|挪至|移到|移至|换到|放到|放在|改到|换成|用"
)
_MOVE_CODE_TOKEN_PATTERN = (
    rf"(?:「\s*{_POSITIONAL_REORDER_CODE_PATTERN}\s*」|"
    rf"“\s*{_POSITIONAL_REORDER_CODE_PATTERN}\s*”|"
    rf"‘\s*{_POSITIONAL_REORDER_CODE_PATTERN}\s*’|"
    rf"『\s*{_POSITIONAL_REORDER_CODE_PATTERN}\s*』|"
    rf"\"\s*{_POSITIONAL_REORDER_CODE_PATTERN}\s*\"|"
    rf"'\s*{_POSITIONAL_REORDER_CODE_PATTERN}\s*'|"
    rf"{_POSITIONAL_REORDER_CODE_PATTERN})"
)
_EXISTING_ENTRY_MOVE_RE = re.compile(
    rf"^(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
    rf"(?:把\s*|将\s*)?(?P<word>{_REPLACE_AT_CODE_ENTRY_PATTERN})\s*"
    rf"(?P<verb>{_EXISTING_ENTRY_MOVE_VERB_PATTERN})\s*"
    rf"(?P<code>{_MOVE_CODE_TOKEN_PATTERN})"
    r"(?P<tail>.*)$",
    re.IGNORECASE,
)
_EXISTING_ENTRY_MOVE_TAIL_RE = re.compile(
    r"^(?:[，,；;、]\s*(?:并(?:且)?\s*)?|并(?:且)?\s*)"
    rf"(?:(?:顺延|挤掉|顶替)\s*(?P<before>{_REPLACE_AT_CODE_ENTRY_PATTERN})?"
    rf"|(?P<after>{_REPLACE_AT_CODE_ENTRY_PATTERN})\s*顺延)$"
)


def _parse_existing_entry_move_clause(source: str) -> Optional[ExistingEntryMove]:
    source = source.strip()
    guard_source = _COMMAND_PREFIX_RE.sub("", source, count=1)
    if (
        _NEGATIVE_MODAL_RE.match(guard_source)
        or any(
            re.match(
                r"^(?:先不要|暂时不|没|未|尚未|并非|无须|毋须|绝不能|甭|勿)",
                candidate,
            )
            for candidate in (source, guard_source)
        )
        or _POSITIONAL_REPORTED_CONTEXT_RE.search(guard_source)
        or _DATA_CONTEXT_RE.search(guard_source)
        or _META_DISCUSSION_RE.search(guard_source)
        or _EXPLANATION_ONLY_RE.search(guard_source)
        or _POSITIONAL_REORDER_EXPLANATION_RE.search(guard_source)
        or _TEXT_TRANSFORM_RE.search(guard_source)
    ):
        return None
    match = _EXISTING_ENTRY_MOVE_RE.fullmatch(source)
    if match is None:
        return None
    word = _replace_at_code_word(match.group("word"))
    code = match.group("code").strip().strip("「」“”‘’『』\"'").strip().lower()
    if not word or re.fullmatch(_POSITIONAL_REORDER_CODE_PATTERN, code) is None:
        return None
    occupant = ""
    tail = match.group("tail").strip()
    if tail:
        tail_match = _EXISTING_ENTRY_MOVE_TAIL_RE.fullmatch(tail)
        if tail_match is None:
            return None
        raw_occupant = tail_match.group("before") or tail_match.group("after") or ""
        occupant = _replace_at_code_word(raw_occupant) if raw_occupant else ""
        if (raw_occupant and not occupant) or occupant == word:
            return None
        if not occupant and not re.fullmatch(r"(?:[，,；;、]\s*)?并(?:且)?\s*顺延", tail):
            return None
    return ExistingEntryMove(
        word=word, target_code=code, named_occupant=occupant,
        verb=match.group("verb").strip(),
    )


def parse_existing_entry_move(message: str) -> Optional[ExistingEntryMove]:
    """Parse the closed existing-entry move family advertised to users."""
    source = trusted_mutation_source(message).strip()
    if not source or re.search(r"[?？]", source):
        return None
    source = _EVICTION_ADD_TRAILING_FILLER_RE.sub("", source).strip()
    source = source.rstrip("。.!！").strip()
    return _parse_existing_entry_move_clause(source)


_ENTRY_DISPLACEMENT_RE = re.compile(
    rf"(?:(?:请帮我|帮我|请|用|把|将)(?:[ \t]+|(?=[「“‘『\"']))){{0,2}}"
    rf"(?P<word>{_REPLACE_AT_CODE_ENTRY_PATTERN})[ \t]*挤掉[ \t]*"
    rf"(?P<occupant>{_REPLACE_AT_CODE_ENTRY_PATTERN})"
)


def parse_entry_displacement(message: str) -> Optional[Tuple[str, str]]:
    """Parse a standalone request to move one existing word into another's slot."""
    source = trusted_mutation_source(message).strip().rstrip("。.!！").strip()
    if "挤掉" not in source or source.startswith(("请问", "我说", "转发")):
        return None
    match = _ENTRY_DISPLACEMENT_RE.fullmatch(source)
    if match is None:
        return None
    operands = tuple(
        (_replace_at_code_word(raw), raw) for raw in match.groups()
    )
    if any(
        not word or (word == raw and (
            not _unquoted_shift_word_is_literal(word)
            or _TEXT_TRANSFORM_RE.search(word)
            or "挤掉" in word
            or word.endswith(("不要", "不能", "先别"))
        ))
        for word, raw in operands
    ):
        return None
    word, occupant = (word for word, _ in operands)
    return (word, occupant) if word != occupant else None


def parse_code_only_recode(message: str) -> Optional[Tuple[str, str]]:
    """Bind an old-code lookup only to a complete literal recode clause."""
    source = trusted_mutation_source(message).strip().rstrip("。.!！").strip()
    match = re.fullmatch(
        r"(?:(?:请|请你|请帮我|帮我|麻烦|麻烦你|麻烦帮我|劳驾|拜托|给我)\s*)?"
        r"(?:把\s*|将\s*)?编码\s*(?:由|从)\s*(?P<old>[a-z]{1,6})\s*"
        r"(?:改为|改成)\s*(?P<new>[a-z]{1,6})", source,
    )
    return (match["old"], match["new"]) if match is not None else None


def _unquote_positional_entry(value: str) -> Optional[str]:
    pairs = {"「": "」", "“": "”", "‘": "’"}
    if len(value) >= 3 and pairs.get(value[0]) == value[-1]:
        return value[1:-1]
    return None


def _parse_positional_destination(destination: str) -> Optional[_PositionalDestination]:
    value = str(destination or "").strip()
    if not value:
        return None
    if re.fullmatch(_POSITIONAL_REORDER_CODE_PATTERN, value):
        return _PositionalDestination("code", target=value)
    if re.fullmatch(_POSITIONAL_REORDER_ORDINAL_PATTERN, value):
        return _PositionalDestination("ordinal")
    if re.fullmatch(_POSITIONAL_REORDER_RELATION_PATTERN, value):
        return _PositionalDestination("relative")

    quoted = _unquote_positional_entry(value)
    if quoted is not None:
        return _PositionalDestination("entry", target=quoted, quoted=True)

    for relation in ("前面", "后面", "之前", "之后", "前", "后"):
        if not value.endswith(relation):
            continue
        raw_target = value[:-len(relation)]
        if not raw_target:
            return _PositionalDestination("relative")
        quoted_target = _unquote_positional_entry(raw_target)
        if quoted_target is not None:
            return _PositionalDestination(
                "entry",
                target=quoted_target,
                quoted=True,
            )
        if re.fullmatch(_POSITIONAL_REORDER_PLAIN_ENTRY_PATTERN, raw_target):
            return _PositionalDestination("entry", target=raw_target)
        return None

    if re.fullmatch(_POSITIONAL_REORDER_PLAIN_ENTRY_PATTERN, value):
        return _PositionalDestination("entry", target=value)
    return None


def _positional_command_clauses(
    message: str,
) -> Tuple[List[str], str]:
    """Return one positional clause and its optional same-occupant shift tail."""
    message, _marker_found = _normalize_positional_same_code_markers(message)
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    source = _POSITIONAL_REORDER_INLINE_POLITENESS_RE.sub("", source).strip()
    questioned_eviction_tail = bool(re.search(
        r"[，,；;]\s*(?:让\s*|把\s*|将\s*)?"
        r"[㐀-鿿]{1,16}\s*"
        r"(?:顺延|挪开|往后排|重新编码)"
        r"(?:到\s*下一个空位)?[?？]\s*$",
        source,
    ))
    clauses = [
        clause.strip()
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(source)
        if clause.strip()
    ]
    while (
        len(clauses) > 1
        and (
            _POSITIONAL_REORDER_TRAILING_MODIFIER_RE.fullmatch(clauses[-1])
            or _POSITIONAL_REDUNDANT_SHIFT_TAIL_RE.fullmatch(
                re.sub(r"\s+", "", clauses[-1])
            )
        )
    ):
        clauses.pop()
    trailing_occupant = ""
    if len(clauses) > 1 and not questioned_eviction_tail:
        trailing_match = _POSITIONAL_REORDER_EVICTION_TAIL_RE.fullmatch(
            clauses[-1]
        )
        if trailing_match is not None:
            trailing_occupant = trailing_match.group("occupant").strip()
            clauses.pop()
    return clauses, trailing_occupant


def _positional_create_operands(
    message: str,
) -> Optional[Tuple[str, str, str]]:
    """Extract subject, named destination, and explicit relative side."""
    # Resolve through the legacy re-export so existing patch targets keep the
    # same effect after this mechanical module move.
    from . import tools as legacy_tools

    if not legacy_tools._has_complete_positional_reorder_command(message):
        return None
    clauses, trailing_occupant = _positional_command_clauses(message)
    if len(clauses) != 1:
        return None
    candidate = _COMMAND_PREFIX_RE.sub("", clauses[0], count=1).lstrip()
    candidate = re.sub(r"\s+", "", candidate)
    subject_match = re.match(
        rf"^(?:(?:把|将)\s*(?P<prefixed>{_POSITIONAL_REORDER_SUBJECT_PATTERN})|"
        rf"(?P<bare>{_POSITIONAL_REORDER_BARE_SUBJECT_PATTERN}))\s*"
        rf"(?:的编码)?\s*{_POSITIONAL_COMMAND_VERB_PATTERN}",
        candidate,
    )
    if subject_match is None:
        return None
    raw_subject = str(
        subject_match.group("prefixed") or subject_match.group("bare") or ""
    ).strip()
    subject = _unquote_positional_entry(raw_subject) or raw_subject
    raw_destination = _raw_positional_destination_from_command(message)
    parsed_destination = _positional_destination_from_command(message)
    if (
        not subject
        or raw_destination is None
        or parsed_destination is None
        or parsed_destination.kind != "entry"
        or (
            trailing_occupant
            and trailing_occupant != parsed_destination.target
        )
    ):
        return None
    relation = ""
    for candidate_relation in ("前面", "后面", "之前", "之后", "前", "后"):
        if not raw_destination.endswith(candidate_relation):
            continue
        base = raw_destination[:-len(candidate_relation)].strip()
        parsed_base = _parse_positional_destination(base)
        if (
            parsed_base is not None
            and parsed_base.kind == "entry"
            and parsed_base.target == parsed_destination.target
        ):
            relation = candidate_relation
            break
    return subject, parsed_destination.target, relation


def _positional_destination_from_command(message: str) -> Optional[_PositionalDestination]:
    clauses, trailing_occupant = _positional_command_clauses(message)
    if len(clauses) != 1:
        return None
    candidate = _COMMAND_PREFIX_RE.sub("", clauses[0], count=1).lstrip()
    candidate = re.sub(r"\s+", "", candidate)
    if not _POSITIONAL_REORDER_COMMAND_RE.fullmatch(candidate):
        return None
    match = _POSITIONAL_REORDER_DESTINATION_CAPTURE_RE.search(candidate)
    if match is None:
        return _PositionalDestination("relative")
    parsed = _parse_positional_destination(match.group("destination"))
    if (
        trailing_occupant
        and (
            parsed is None
            or parsed.kind != "entry"
            or parsed.target != trailing_occupant
        )
    ):
        return None
    return parsed


def _raw_positional_destination_from_command(message: str) -> Optional[str]:
    clauses, trailing_occupant = _positional_command_clauses(message)
    if len(clauses) != 1:
        return None
    candidate = _COMMAND_PREFIX_RE.sub("", clauses[0], count=1).lstrip()
    candidate = re.sub(r"\s+", "", candidate)
    match = _POSITIONAL_REORDER_RAW_COMMAND_RE.fullmatch(candidate)
    if match is None:
        return None
    destination = match.group("destination").strip()
    parsed = _parse_positional_destination(destination)
    if (
        trailing_occupant
        and (
            parsed is None
            or parsed.kind != "entry"
            or parsed.target != trailing_occupant
        )
    ):
        return None
    return destination


def _has_raw_positional_relative_tail(message: str) -> bool:
    clauses, trailing_occupant = _positional_command_clauses(message)
    if trailing_occupant:
        return False
    if len(clauses) != 1:
        return False
    candidate = _COMMAND_PREFIX_RE.sub("", clauses[0], count=1).lstrip()
    candidate = re.sub(r"\s+", "", candidate)
    return bool(
        re.search(
            rf".{{1,32}}(?:{_POSITIONAL_REORDER_RELATIVE_EXPRESSION_PATTERN})"
            r"(?:一下|吧|了|好吗|行吗|可以吗)?[。.!！?？]?$",
            candidate,
        )
    )


def _has_complete_positional_reorder_command(message: str) -> bool:
    """Match positional grammar without erasing subject-boundary whitespace."""
    clauses, trailing_occupant = _positional_command_clauses(message)
    # Only a closed trailing politeness clause may follow the instruction.
    # Arbitrary extra clauses never become positional authority.
    if len(clauses) != 1:
        return False
    for clause in clauses:
        candidate = clause.strip()
        candidate = _COMMAND_PREFIX_RE.sub("", candidate, count=1).lstrip()
        candidate = re.sub(r"\s+", "", candidate)
        if (
            _POSITIONAL_REORDER_COMMAND_RE.fullmatch(candidate)
            and not _positional_destination_is_ambiguous_non_command(candidate)
        ):
            if trailing_occupant:
                destination_match = _POSITIONAL_REORDER_DESTINATION_CAPTURE_RE.search(
                    candidate
                )
                parsed = (
                    _parse_positional_destination(
                        destination_match.group("destination")
                    )
                    if destination_match is not None
                    else None
                )
                if (
                    parsed is None
                    or parsed.kind != "entry"
                    or parsed.target != trailing_occupant
                ):
                    return False
            return True
    return False


def _positional_destination_is_ambiguous_non_command(candidate: str) -> bool:
    """Fail closed for plain destinations that also read as questions or places.

    A quoted operand, a code, or an explicit ``前面/后面`` relation has a
    structural word/code boundary.  A bare destination such as ``哪`` or
    ``冰箱旁`` does not: treating it as a dictionary word would turn questions
    and ordinary location statements into write consent.  Users can remove
    that ambiguity by quoting the word or naming the relative side.
    """
    match = _POSITIONAL_REORDER_DESTINATION_CAPTURE_RE.search(candidate)
    if match is None:
        return False
    parsed = _parse_positional_destination(match.group("destination"))
    if parsed is None:
        return True
    if parsed.kind in {"code", "ordinal", "relative"} or parsed.quoted:
        return False
    return bool(
        re.search(r"哪|谁|什么|何处|何人|不", parsed.target)
        or _POSITIONAL_REORDER_PLAIN_LOCATIVE_SUFFIX_RE.search(parsed.target)
        or _POSITIONAL_REORDER_TEMPORAL_DESTINATION_RE.fullmatch(parsed.target)
    )


def _has_positional_choice_question(text: str) -> bool:
    masked = _QUOTED_DATA_RE.sub("", text)
    return bool(_POSITIONAL_REORDER_CHOICE_QUESTION_RE.search(masked))


_ENTRY_MUTATION_FOR_FRAME_OPERAND_RE = _MUTATION_INTENT_RE
_RECORD_FRAME_OPERAND_AFTER_RE = re.compile(
    # Keep this filler vocabulary closed and bounded. It describes only the
    # entry label, its code, and the common "的编码" bridge; arbitrary prose
    # must never be skipped before looking for the mutation verb.
    r"^(?:(?:(?:这个|该)?(?:词|词条)|的(?:编码|代码)|[A-Za-z]{1,12})){0,3}"
    rf"(?:{_MUTATION_INTENT_RE.pattern})"
)
_RECORD_FRAME_DRAFT_DELETE_PREFIX_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}"
    r"(?:删除|删掉|去掉|移除)(?:草稿|批次)(?:里|里的|中|中的)$"
)
_RECORD_FRAME_POSTPOSED_OPERAND_RE = re.compile(
    r"(?:"
    r"(?:把|将)(?:这个|该)(?:词|词条)(?:加入|加到|放入|写入)草稿|"
    r"(?:添加|新增|创建)(?:词条|词语)"
    r")[：:]$"
)
_RECORD_FRAME_EMBEDDED_MUTATION_SUFFIX_RE = re.compile(
    r"^(?:(?:的(?:编码|代码)|(?:这个|该)?(?:词|词条)|[A-Za-z]{1,12})){0,3}$"
)
_RECORD_FRAME_SEPARATOR_CHARS = frozenset("、：:—，。 \t\r\n")
_COMPLETE_MUTATION_NOISE_RE = re.compile(
    r"(?:请|請|麻烦|麻煩|帮我|幫我|给我|給我|替我|为我|為我|"
    r"我要|我想|现在|現在|立即|直接|确认|確認|执行|執行|"
    r"能不能|可不可以|能否|可否|可以帮我|可以幫我|可以请你|可以請你|"
    r"把|将|將|这句|這句|这段|這段|这条|這條|一句话|一句話|"
    r"消息|内容|內容|用户请求|用戶請求|先|再|然后|然後|并且|並且|"
    r"同时|同時|一下|吧|呢|啊|哦|嘛|呀|就行|即可|可以了|"
    r"谢谢|謝謝|谢了|謝了|辛苦了)"
)
_RECORD_ANALYSIS_TRANSLATION = str.maketrans({
    "請": "请",
    "刪": "删",
    "條": "条",
    "將": "将",
    "詞": "词",
    "錄": "录",
    "寫": "写",
    "標": "标",
    "記": "记",
    "轉": "转",
    "傳": "传",
    "歸": "归",
    "檔": "档",
    "備": "备",
    "註": "注",
})
_NEGATIVE_MODAL_RE = GatedPattern("G5.negative_modal", re.compile(
    r"(?:不要|别|不|无需|不用|禁止|不得|请勿|不予|严禁|不许|不可|不能|"
    r"切勿|拒绝|莫)"
))
_CLAUSE_BOUNDARY_RE = re.compile(r"[。！？!?;；\n]")
_ACTION_TOKENS = {
    "Create": re.compile(ADD_OPERATION_VERB_PATTERN),
    "Change": re.compile(
        r"修改|改成|改为|改到|换到|调整到|替换|重新编码|顺延|挪开|"
        r"调整权重|修改权重|权重调整|权重修改|权重改|"
        + _POSITIONAL_COMMAND_VERB_PATTERN
    ),
    "Delete": re.compile(_ENTRY_DELETE_VERB_PATTERN),
    "Keep": re.compile(
        r"只保留|仅保留|保留|留下|别动|不要动|"
        r"不动|别删|不要删|不删|留着"
    ),
}
_WORD_LEFT_PREFIXES = (
    *ADD_OPERATION_VERB_FORMS,
    "修改", "改成", "替换", *_ENTRY_DELETE_VERB_PATTERN.split("|"), "保留", "只保留", "仅保留",
    "顺延", "放在", "放到", "排在", "排到", "移到", "移至", "挪到", "挪去", "提到", "提前到", "调到", "改到",
    "换到", "调整到",
    "往前", "往后", "靠前", "靠后",
    "把", "将", "词条", "词语", "提到的",
)
_WORD_RIGHT_SUFFIXES = (
    "编码", "代码", "改成", "改为", "修改为", "替换为", "加入", "添加",
    "加到草稿", "加入草稿", "删除", "删掉", "删了", "移除", "到草稿", "放入草稿",
    "这条删了", "这条删除", "这条删掉", "这条移除",
    "顺延", "的编码", "的代码", "到", "放在", "放到", "排在", "排到", "移到", "移至", "挪到", "挪去",
    "提到", "提前到", "调到", "改到", "换到", "调整到", "往前", "往后", "靠前", "靠后",
    "和", "与", "及", "、", "都", "并", "以", "为",
)
# Machine-readable block reasons.  The model is only allowed to relay the
# structured reason plus ``suggestedCommand``; it must never invent a format.
BLOCK_REASON_SOURCE_UNTRUSTED = "source_untrusted"
BLOCK_REASON_VERB_NOT_MATCHED = "verb_not_matched"
BLOCK_REASON_PRESERVE_PENDING = "preserve_pending"
BLOCK_REASON_BINDING_INCOMPLETE = "binding_incomplete"
BLOCK_REASON_INTENT_MISMATCH = "intent_mismatch"
BLOCK_REASON_CANDIDATE_RECORD_MISSING = "candidate_record_missing"
BLOCK_REASON_TICKET_REQUIRED = "ticket_required"
BLOCK_REASON_BULK_DELETE_NOT_REQUESTED = "bulk_delete_not_requested"
BLOCK_REASON_MANUAL_SHIFT_FORBIDDEN = "manual_shift_forbidden"
BLOCK_REASON_BATCH_TOO_LARGE = "batch_too_large"
BLOCK_REASON_UNTRUSTED_BATCH = "untrusted_batch_reference"
# Group chats drop any message that does not mention the bot, so every
# remediation command has to carry the mention that makes it deliverable.
SUGGESTION_MENTION_PREFIX = "@我 "
_MAX_SUGGESTED_BATCH_ITEMS = 6
_MAX_SUGGESTED_DELETE_IDS = 12
MUTATING_TOOL_NAMES = frozenset({
    "keytao_create_phrase",
    "keytao_remove_draft_item",
    "keytao_update_draft_item_weight",
    "keytao_batch_add_to_draft",
    "keytao_batch_remove_draft_items",
    "keytao_shift_phrase_code",
    "keytao_recall_batch",
    "keytao_submit_batch",
})
_MAX_STAGED_MUTATION_LIST_ITEMS = 50
_PROTECTED_WORD_RE = (
    r"(?:别动|不要动|别改|不要改|不动|保持(?:原样)?|"
    r"保留|别碰|不要碰|别删|不要删|不删除|不修改|不顺延|不移动|"
    r"(?:不得|请勿|不予|严禁|不许|不可|不能|切勿|拒绝|莫).{0,3}"
    r"(?:添加|加入|收录|录入|记入|删除|删掉|移除|修改|替换|顺延|移动))"
)
_TYPE_HINTS = [
    ("声笔笔单字", "CSSSingle"),
    ("CSSSingle", "CSSSingle"),
    ("css-single", "CSSSingle"),
    ("声笔笔", "CSS"),
    ("CSS", "CSS"),
    ("词组", "Phrase"),
    ("词语", "Phrase"),
    ("单字", "Single"),
    ("补充", "Supplement"),
    ("符号", "Symbol"),
    ("链接", "Link"),
    ("英文", "English"),
]
_PHRASE_TYPES = frozenset(value for _hint, value in _TYPE_HINTS)
_PHRASE_TYPE_BASE_WEIGHTS = {
    "Single": 10,
    "Phrase": 100,
    "Supplement": 100,
    "Symbol": 10,
    "Link": 10000,
    "CSS": 100,
    "CSSSingle": 10,
    "English": 100,
}


# A quoted span is treated as an operable command (not a dictionary entry) when
# it names a verb *and* something to act on: a draft/batch/item, a quantifier,
# or a code-like token.  Real entries are short and carry none of those.
_QUOTED_COMMAND_OPERAND_RE = re.compile(r"草稿|批次|条目|全部|所有|[A-Za-z0-9]{2,}")
_MAX_QUOTED_ENTRY_CHARS = 8


def _quoted_span_is_command(content: str) -> bool:
    if not (
        _MUTATION_INTENT_RE.search(content)
        or _DELETE_INTENT_RE.search(content)
    ):
        return False
    return bool(
        len(content) > _MAX_QUOTED_ENTRY_CHARS
        or _QUOTED_COMMAND_OPERAND_RE.search(content)
    )


def _stateless_rendered_suffix_matches_command(
    content: str,
    enumerated: Tuple[str, ...],
) -> bool:
    """Validate renderer metadata without letting it invent write operands."""
    single_add = _parse_complete_add_clause(content)
    if single_add is not None:
        return enumerated == (single_add.word,)

    multi_add = _multi_add_authorization_contract(content)
    if multi_add is not None:
        if not multi_add.valid:
            return False
        command_words = tuple(clause.word for clause in multi_add.clauses)
        return command_words == enumerated

    compact = re.sub(r"\s+", "", content)
    counted_batch = re.fullmatch(
        rf"{_COMMAND_PREFIX_PATTERN}(?:把|将)?这(?P<count>\d{{1,3}})个词"
        r"(?:加入|添加到|加到|写入|放入)(?:当前)?草稿"
        r"(?:一下)?(?:吧|啦|了)?",
        compact,
    )
    if counted_batch is not None:
        return int(counted_batch.group("count")) == len(enumerated)

    # Other self-contained commands are authorized solely by their quoted
    # content. Their cosmetic suffix cannot provide a missing target because
    # it is discarded before the tool-binding layer sees the command.
    return True


def _whole_message_quote_content(
    message: str,
    allowed_trailing_words: Tuple[str, ...] = (),
) -> Optional[str]:
    """Return one command quote only when all outside residue is allowlisted."""
    candidate = str(message or "")
    for pattern in _WHOLE_MESSAGE_ENVELOPE_PATTERNS:
        match = pattern.fullmatch(candidate)
        if match is not None:
            content = match.group("content")
            suffix = match.group("suffix") or ""
            if not suffix:
                return content
            body = suffix[1:-1].strip()
            enumerated = tuple(
                token.strip().strip("「」『』“”")
                for token in re.split(r"[\s、,，;；]+", body)
                if token.strip()
            )
            if (
                not enumerated
                or len(set(enumerated)) != len(enumerated)
                or any(
                    _WHOLE_MESSAGE_ENUMERATED_WORD_RE.fullmatch(word) is None
                    for word in enumerated
                )
            ):
                return None
            live_words = tuple(
                str(word or "").strip()
                for word in allowed_trailing_words
                if str(word or "").strip()
            )
            # With an active record the parenthetical is record metadata, never
            # command prose: require the renderer's exact ordered word tuple.
            # Without a record it is still only renderer metadata.  Unwrap the
            # command after validating the envelope; the authorization parser
            # below must accept or reject the quoted content on its own, so the
            # suffix can never supply a missing verb or operand binding.
            if live_words:
                return content if enumerated == live_words else None
            return (
                content
                if _stateless_rendered_suffix_matches_command(
                    content,
                    enumerated,
                )
                else None
            )
    return None


def _whole_message_unquoted_source(
    message: str,
    allowed_trailing_words: Tuple[str, ...] = (),
) -> Optional[str]:
    """Unwrap at most one exact command quote after envelope removal."""
    content = _whole_message_quote_content(message, allowed_trailing_words)
    if content is None:
        return None
    # The next layer remains quoted data. Refusing the outer unwrap here keeps
    # repeated authorization passes from peeling a second quote layer.
    if _whole_message_quote_content(content) is not None:
        return None
    return content


def strip_self_mention_tokens(message: str) -> str:
    """Remove repeated self-address tokens without erasing other users or word substrings."""
    return _SELF_MENTION_RE.sub("", str(message or ""))


def strip_add_command_modifier(message: str) -> str:
    """Strip an explicit force modifier before an add command."""
    stripped = re.sub(
        r"^(?:强制|强行|硬加)\s*(?=(?:加入|添加|新增|补充|追加|加词|加\s*编码|再\s*加|用\s+|把\s*|给\s*))",
        "",
        message,
    )
    if stripped != message:
        return stripped
    stripped = re.sub(r"^硬(?=加\s*编码)", "", message)
    if stripped != message:
        return stripped
    return re.sub(r"^(?:(?:强制|强行)\s*加|硬加)(?=\s+\S)", "加入", message)


def has_add_command_force_modifier(message: str) -> bool:
    """Return True only when a direct, unquoted add command carries a force modifier."""
    text = unicodedata.normalize("NFKC", str(message or "")).strip()
    if not text or re.search(r"[?？]", text):
        return False
    text = _LEADING_SELF_MENTION_RE.sub("", text, count=1)
    text = strip_self_mention_tokens(text).strip()
    text = _LEADING_MENTION_RE.sub("", text, count=1).strip()
    text = re.sub(
        r"^(?:(?:@\S+|喵喵)[\s:：，,]*|键道[\s:：，,]*)+",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = _IMPERATIVE_COMMAND_WRAPPER_RE.sub("", text, count=1).strip()
    unquoted = _whole_message_unquoted_source(text)
    if unquoted is not None:
        text = unquoted.strip()
    return strip_add_command_modifier(text) != text


def normalize_mutation_command_source(message: str) -> str:
    """Remove routing metadata and explicit imperative wrappers once, upstream."""
    source = _LEADING_SELF_MENTION_RE.sub("", str(message or ""), count=1)
    source = strip_self_mention_tokens(source)
    source = _LEADING_MENTION_RE.sub("", source, count=1).strip()
    source = _IMPERATIVE_COMMAND_WRAPPER_RE.sub("", source, count=1).strip()
    return strip_add_command_modifier(source)


def trusted_mutation_source(message: str) -> str:
    """Preserve line structure while removing quoted or marked untrusted data."""
    text = normalize_mutation_command_source(message)
    unquoted = _whole_message_unquoted_source(text)
    if unquoted is not None:
        text = unquoted
    pieces: List[str] = []
    cursor = 0
    for match in _QUOTED_DATA_RE.finditer(text):
        pieces.append(text[cursor:match.start()])
        prefix = text[max(0, match.start() - 24):match.start()]
        # Redacting a span merely because its content is a verb would delete the
        # very dictionary entries this bot exists to edit ("保留", "提交", "顺延").
        # A span is untrusted when its frame says so, or when it spells out a
        # whole command rather than an entry.
        quoted_content = match.group(0)[1:-1]
        blank = bool(
            _UNTRUSTED_QUOTE_PREFIX_RE.search(prefix)
            or _quoted_span_is_command(quoted_content)
        )
        decision = intent_gate(
            message, None, None, rule="G4.trusted_mutation_source",
            outcome="rewrite" if blank else "pass",
        )
        pieces.append(
            " " * (match.end() - match.start())
            if decision.rewritten
            else match.group(0)
        )
        cursor = match.end()
    pieces.append(text[cursor:])
    text = _INLINE_CODE_RE.sub("", "".join(pieces))
    return _UNTRUSTED_DATA_TAIL_RE.sub("", text)


def _parse_code_word_changes(message: str) -> Tuple[Tuple[str, str], ...]:
    """Parse a change header followed by strictly alternating code/word tokens."""
    source = re.sub(
        r"^\s*(?:[@＠][^\s@＠,，:：]{1,24}|喵喵)[\s,，:：]+", "", message, count=1,
    )
    source = trusted_mutation_source(source)
    match = re.fullmatch(r"(?:修改|改)(?:\s*[,，:：]\s*|\s+)(.+)", source, re.DOTALL)
    if match is None:
        return ()
    tokens = re.split(r"[\s,，、;；]+", match.group(1).strip())
    if len(tokens) % 2:
        return ()
    code_first = re.fullmatch(r"[A-Za-z]{1,6}", tokens[0]) is not None
    pairs: List[Tuple[str, str]] = []
    for index in range(0, len(tokens), 2):
        code, word = tokens[index:index + 2] if code_first else tokens[index:index + 2][::-1]
        if not (
            re.fullmatch(r"[A-Za-z]{1,6}", code)
            and re.fullmatch(r"[\u3400-\u9fff]{1,16}", word)
        ):
            return ()
        pairs.append((code.lower(), word))
    if (len({code for code, _word in pairs}) != len(pairs)
        or len({word for _code, word in pairs}) != len(pairs)):
        return ()
    return tuple(pairs)


def _code_word_changes_match(
    pairs: Tuple[Tuple[str, str], ...], items: object, context: ToolContext,
) -> bool:
    """Bind replacement sources to server reads and destinations to raw pairs."""
    from .tools import ToolExecutor

    if not pairs or not isinstance(items, list) or len(items) != len(pairs):
        return False
    actual = []
    for item in items:
        if not isinstance(item, dict):
            return False
        word = str(item.get("word") or "").strip()
        code = str(item.get("code") or "").strip().lower()
        old_word = str(item.get("old_word") or "").strip()
        if (
            item.get("action") != "Change"
            or not old_word or old_word == word
            or ToolExecutor._trusted_phrase_type(context, old_word, code) is None
        ):
            return False
        actual.append((code, word))
    return sorted(actual) == sorted(pairs)


def _has_standalone_negation_before_mutation(message: str) -> bool:
    """Bind an unambiguous standalone negation to the immediately next clause."""
    text = _LEADING_MENTION_RE.sub("", trusted_mutation_source(message), count=1)
    # A quoted negator is lexical data, not a standalone refusal.
    text = _QUOTED_DATA_RE.sub("", text)
    clauses = [
        re.sub(r"\s+", "", clause).strip()
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(text)
    ]
    clauses = [clause for clause in clauses if clause]
    for previous, current in zip(clauses, clauses[1:]):
        if (
            (_STANDALONE_NEGATION_CLAUSE_RE.fullmatch(previous)
             or _DEFERRED_MUTATION_CLAUSE_RE.fullmatch(previous))
            and _MUTATION_INTENT_RE.search(current)
        ):
            return True
    return False


def _mutation_authorization_view(message: str) -> str:
    """Return only positive command clauses plus explicit protection clauses."""
    changes = _parse_code_word_changes(message)
    if changes:
        return "；".join(f"修改 {code} {word}" for code, word in changes)
    text = _LEADING_MENTION_RE.sub("", trusted_mutation_source(message), count=1)

    trusted_clauses: List[str] = []
    for clause in _COMMAND_CLAUSE_SPLIT_RE.split(text):
        # The clause is judged without whitespace (so prefixes and verbs keep
        # matching at position 0) but stored with token boundaries intact, so
        # downstream span/distance binding can still tell "吃席 wkxk" apart
        # from "吃席wkxk" instead of guessing.
        compact = re.sub(r"\s+", "", clause).strip()
        normalized = re.sub(r"\s+", " ", clause).strip()
        if not compact:
            continue
        candidate = (
            compact
            if _MUTATION_INTENT_RE.match(compact)
            else _COMMAND_PREFIX_RE.sub("", compact, count=1)
        )
        has_mutation = bool(_MUTATION_INTENT_RE.search(candidate))
        mutation_at_start = _MUTATION_INTENT_RE.match(candidate)
        positional_command = bool(
            not _POSITIONAL_SUBORDINATE_CONTEXT_RE.fullmatch(candidate)
            and _has_complete_positional_reorder_command(clause)
        )
        generic_ba_command = bool(
            re.match(
                rf"(?:把|将).{{1,80}}(?:{_NON_POSITIONAL_MUTATION_INTENT_PATTERN})",
                candidate,
            )
        )
        is_positive_command = bool(
            (
                mutation_at_start
                and not _POSITIONAL_REORDER_INTENT_RE.match(candidate)
            )
            or positional_command
            or generic_ba_command
            or re.match(r"除了.{1,80}(?:都删|删除|删掉|去掉|移除)", candidate)
            or re.match(
                r"(?:草稿|批次)(?:中的)?(?:全部|都|所有)(?:条目)?"
                r"(?:删除|删掉|去掉|移除)",
                candidate,
            )
            or _positive_bare_entry_mutation(clause)
            or parse_existing_entry_move(clause) is not None
            or parse_entry_swap(clause) is not None
            or parse_indirect_entry_move(clause) is not None
        )
        is_protection_clause = bool(
            (has_mutation and _NEGATIVE_MODAL_RE.search(candidate))
            or re.search(_PROTECTED_WORD_RE, candidate)
            or _is_negated_bare_entry_add_clause(compact)
        )
        if is_positive_command or is_protection_clause:
            trusted_clauses.append(normalized)
    return "；".join(trusted_clauses)


def _has_deferred_mutation_clause(message: str) -> bool:
    text = re.sub(r"\s+", "", _QUOTED_DATA_RE.sub("", message))
    return any(_DEFERRED_MUTATION_CLAUSE_RE.match(clause) for clause in _COMMAND_CLAUSE_SPLIT_RE.split(text))


def _is_negated_bare_entry_add_clause(clause: str) -> bool:
    if "加" not in clause:
        return False
    match = _BARE_ENTRY_ADD_CLAUSE_RE.match(re.sub(r"\s+", "", clause))
    return bool(match and match["negation"])


def _has_blocking_negated_bare_add(clauses: List[str]) -> bool:
    if not any(_is_negated_bare_entry_add_clause(clause) for clause in clauses):
        return False
    first = next(clause for clause in clauses if clause.strip())
    compact = re.sub(r"\s+", "", first)
    primary = _COMMAND_PREFIX_RE.sub("", compact, count=1)
    positive_add = (
        re.match(rf"^{_COMMAND_PREFIX_PATTERN}(?:{ADD_OPERATION_VERB_PATTERN}|只加)", compact)
        or (primary.startswith(("把", "将")) and _CREATE_VERB_RE.search(primary))
    )
    # A trailing add exclusion only narrows an add-only request.
    return not positive_add or any(
        (_DELETE_VERB_RE.search(clause) or _CHANGE_VERB_RE.search(clause))
        for clause in clauses
        if not _is_negated_bare_entry_add_clause(clause)
    )


def _has_delete_add_question(message: str, action_text: str) -> bool:
    if not _DELETE_VERB_RE.search(action_text):
        return False
    clauses = re.split(r"[，,;；\n]", message)
    return bool(
        any(_QUESTION_RE.search(clause) for clause in clauses)
        and (
            _CREATE_VERB_RE.search(action_text)
            or any(_BARE_ENTRY_ADD_CLAUSE_RE.match(clause.strip()) for clause in clauses)
        )
    )


def _has_mutation_instruction_shape(message: str) -> bool:
    """Recognize mutation syntax without deciding whether the user consents."""
    text = re.sub(r"\s+", "", _mutation_authorization_view(message))
    authorization_text = _QUOTED_DATA_RE.sub("", text)
    stripped_command_text = _COMMAND_PREFIX_RE.sub("", text, count=1)
    positional_command = _has_complete_positional_reorder_command(message)
    mutation_match = _MUTATION_INTENT_RE.search(authorization_text)
    if not authorization_text or (mutation_match is None and not positional_command):
        return False

    # The final checks here describe instruction shape, but the input view also
    # admits explicit protection clauses via _NEGATIVE_MODAL_RE and
    # _PROTECTED_WORD_RE.  That admission is not consent: the outer core still
    # rejects negation, questions, aborts, explanations, transforms and data
    # context independently.  Moving those consent checks out of this helper is
    # precautionary separation; the measured record-frame defect was limited
    # to standalone negation, not the other consent-predicate groups.
    stripped_text = (
        authorization_text
        if _MUTATION_INTENT_RE.match(authorization_text)
        else _COMMAND_PREFIX_RE.sub("", authorization_text, count=1)
    )
    stripped_match = _MUTATION_INTENT_RE.search(stripped_text)
    return bool(
        (
            stripped_match is not None
            and stripped_match.start() == 0
            and (
                not _POSITIONAL_REORDER_INTENT_RE.match(stripped_text)
                or positional_command
            )
        )
        or positional_command
        or (
            re.match(
                rf"(?:把|将).{{1,80}}(?:{_NON_POSITIONAL_MUTATION_INTENT_PATTERN})",
                stripped_command_text,
            )
        )
        or (
            _EXPLICIT_REQUEST_PREFIX_RE.match(authorization_text)
            and (
                not _POSITIONAL_REORDER_INTENT_RE.search(authorization_text)
                or positional_command
            )
        )
        or re.match(
            r"(?:草稿|批次)(?:中的)?(?:全部|都|所有)(?:条目)?"
            r"(?:删除|删掉|去掉|移除)",
            authorization_text,
        )
    )


def _message_authorizes_mutation_core(message: str) -> bool:
    """Judge mutation consent after higher-level data framing is excluded."""
    raw_text = re.sub(r"\s+", "", str(message or ""))
    text = re.sub(r"\s+", "", _mutation_authorization_view(message))
    authorization_clauses = [
        _QUOTED_DATA_RE.sub("", clause)
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(text)
    ]
    authorization_text = "；".join(
        clause for clause in authorization_clauses if clause
    )
    has_negated_mutation_clause = any(
        _NEGATED_NON_POSITIONAL_MUTATION_RE.search(clause)
        for clause in authorization_clauses
    ) or _has_blocking_negated_bare_add(authorization_clauses)
    stripped_command_text = (
        text
        if _MUTATION_INTENT_RE.match(text)
        else _COMMAND_PREFIX_RE.sub("", text, count=1)
    )
    positional_command = _has_complete_positional_reorder_command(message)
    positional_scope = bool(
        positional_command
        or _raw_positional_destination_from_command(message) is not None
        or _has_raw_positional_relative_tail(message)
    )
    direct_command_after_lead_in = bool(
        (
            _MUTATION_INTENT_RE.match(stripped_command_text)
            and not _POSITIONAL_REORDER_INTENT_RE.match(stripped_command_text)
        )
        or positional_command
        or (
            re.match(
                rf"(?:把|将).{{1,80}}(?:{_NON_POSITIONAL_MUTATION_INTENT_PATTERN})",
                stripped_command_text,
            )
        )
    )
    question_is_execution_request = bool(
        _QUESTION_RE.search(raw_text)
        and (
            _POLITE_EXECUTION_PREFIX_RE.search(raw_text)
            or (
                re.match(r"^(?:能不能|可不可以|能否|可否)", raw_text)
                and direct_command_after_lead_in
            )
        )
        and not _EXPLANATION_ONLY_RE.search(raw_text)
        and not _META_DISCUSSION_RE.search(raw_text)
        and not _DATA_CONTEXT_RE.search(raw_text)
    )
    if (
        not authorization_text
        or _has_standalone_negation_before_mutation(message)
        or has_negated_mutation_clause
        or _has_delete_add_question(raw_text, authorization_text)
        or (
            positional_scope
            and (
                _NEGATED_POSITIONAL_REORDER_RE.search(raw_text)
                or _POSITIONAL_CONTEXT_NEGATION_RE.search(raw_text)
                or _POSITIONAL_BARE_DATA_CONTEXT_RE.search(raw_text)
                or _POSITIONAL_REPORTED_CONTEXT_RE.search(raw_text)
                or _POSITIONAL_REORDER_EXPLANATION_RE.search(raw_text)
                or _POSITIONAL_REORDER_LOCATIVE_DESTINATION_RE.search(raw_text)
                or _has_positional_choice_question(raw_text)
                or _POSITIONAL_REORDER_NARRATIVE_TAIL_RE.search(raw_text)
            )
        )
        or (_QUESTION_RE.search(raw_text) and not question_is_execution_request)
        or _ABORT_RE.search(raw_text)
    ):
        return False
    if (
        _META_DISCUSSION_RE.search(text)
        or _DATA_CONTEXT_RE.search(authorization_text)
        or re.search(r"(?:作为|设为).{0,8}(?:文章)?标题", authorization_text)
    ):
        return False
    if (
        _EXPLANATION_ONLY_RE.search(authorization_text)
        or _TEXT_TRANSFORM_RE.search(authorization_text)
    ):
        return False
    return _has_mutation_instruction_shape(message)


def _mask_quoted_record_frames(message: str) -> str:
    """Keep source offsets stable while hiding quoted data and inline code."""
    masked = list(message)
    for pattern in (
        _QUOTED_DATA_RE,
        _INLINE_CODE_RE,
        _RECORD_FRAME_BRACKETED_DATA_RE,
    ):
        for match in pattern.finditer(message):
            masked[match.start():match.end()] = " " * (match.end() - match.start())
    return "".join(masked)


def _normalize_positional_same_code_markers(
    message: str,
) -> Tuple[str, bool]:
    """Remove trusted same-code markers from their positional command clause.

    The returned text keeps source offsets stable. Quoted text, inline code,
    and record-shaped data are masked before marker matching, so none of them
    can opt a positional command into duplicate behavior. A marker in a
    separate clause is also left intact and cannot modify another clause.
    """
    trusted = trusted_mutation_source(str(message or ""))
    masked = _mask_quoted_record_frames(trusted)
    normalized = list(trusted)
    marker_found = False
    clause_start = 0
    boundaries = [
        (match.start(), match.end())
        for match in _COMMAND_CLAUSE_SPLIT_RE.finditer(masked)
    ]
    for clause_end, separator_end in [*boundaries, (len(masked), len(masked))]:
        masked_clause = masked[clause_start:clause_end]
        if _POSITIONAL_COMMAND_VERB_RE.search(masked_clause):
            for marker in _POSITIONAL_SAME_CODE_MARKER_RE.finditer(masked_clause):
                start = clause_start + marker.start()
                end = clause_start + marker.end()
                normalized[start:end] = " " * (end - start)
                marker_found = True
        clause_start = separator_end
    return "".join(normalized), marker_found


def _positional_same_code_requested(message: str) -> bool:
    """Return whether a complete positional command explicitly requests a duplicate."""
    normalized, marker_found = _normalize_positional_same_code_markers(message)
    return bool(
        marker_found
        and _has_complete_positional_reorder_command(normalized)
    )


def explicit_same_code_requested(message: str) -> bool:
    """Recognize a trusted, unquoted same-code opt-in for any add flow."""
    if not message_authorizes_mutation(message):
        return False
    trusted = trusted_mutation_source(str(message or ""))
    masked = _mask_quoted_record_frames(trusted)
    if any(
        _NO_SHIFT_DUPLICATE_TAIL_RE.fullmatch(re.sub(r"\s+", "", clause))
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(masked)
        if clause.strip()
    ):
        return True
    for match in _POSITIONAL_SAME_CODE_MARKER_RE.finditer(masked):
        prefix = re.sub(r"\s+", "", masked[max(0, match.start() - 8):match.start()])
        if re.search(r"(?:不要|别|不许|禁止|避免)$", prefix):
            continue
        return True
    return False


def _record_frame_is_mutation_operand(
    masked_message: str,
    frame_match: re.Match,
) -> bool:
    """Return whether the record-shaped words are the dictionary entry itself."""
    prefix = re.sub(r"\s+", "", masked_message[:frame_match.start()])
    suffix = re.sub(r"\s+", "", masked_message[frame_match.end():])
    frame_text = re.sub(r"\s+", "", frame_match.group(0))

    # A label attached to quoted data ("引用…作为备注") describes that data;
    # it does not turn an otherwise genuine mutation into reported speech.
    if re.search(r"(?:作为|当作|用作)$", prefix) and not re.match(r"[：:]", suffix):
        return True

    # Prefix verbs take the following text as their entry operand:
    # "删除记下来", "添加词条 记录一下", "顺延记下来".
    if re.fullmatch(
        rf"{_COMMAND_PREFIX_PATTERN}"
        rf"(?:{_ENTRY_MUTATION_FOR_FRAME_OPERAND_RE.pattern})"
        r"(?:词条|词语)?(?:做|作|留)?(?:个|份)?[：:]?$",
        prefix,
    ):
        return True

    # Some frame spellings begin with a mutation verb themselves ("写入笔记").
    # They are a direct entry command only when the surrounding text is exactly
    # a legal command lead-in plus optional operand decoration/code.  A
    # separator or another instruction after the frame keeps it framing data.
    if (
        _MUTATION_INTENT_RE.match(frame_text)
        and re.fullmatch(_COMMAND_PREFIX_PATTERN, prefix)
        and _RECORD_FRAME_EMBEDDED_MUTATION_SUFFIX_RE.fullmatch(suffix)
    ):
        return True

    # The regex can also begin one character inside a preceding mutation verb:
    # in "保留记录" it prefers the frame "留记录".  Recover the complete
    # mutation token before deciding whether the remainder is a direct operand.
    for mutation_match in _MUTATION_INTENT_RE.finditer(masked_message):
        if not (
            mutation_match.start() < frame_match.start() < mutation_match.end()
        ):
            continue
        lead_in = re.sub(r"\s+", "", masked_message[:mutation_match.start()])
        if (
            re.fullmatch(_COMMAND_PREFIX_PATTERN, lead_in)
            and _RECORD_FRAME_EMBEDDED_MUTATION_SUFFIX_RE.fullmatch(suffix)
        ):
            return True

    # A draft container can sit between a prefix delete verb and the entry:
    # "删除草稿里的记录". Keep this anchored to the whole prefix so reported
    # instructions such as "请把这句删除...记录下来" cannot qualify.
    if _RECORD_FRAME_DRAFT_DELETE_PREFIX_RE.fullmatch(prefix):
        return True

    # In a 把/将 construction the operand precedes the action verb:
    # "把记下来加到草稿" and "把记录这个词加入草稿".
    if (
        re.search(r"(?:把|将|將)[：:]?$", prefix)
        and _RECORD_FRAME_OPERAND_AFTER_RE.match(suffix)
    ):
        return True

    # A postposed entry after a colon is still the object referred to by
    # "这个词"/"词条", rather than a request to record the earlier command.
    return bool(_RECORD_FRAME_POSTPOSED_OPERAND_RE.search(prefix))


def _has_complete_mutation_instruction(message: str) -> bool:
    """Require a mutation verb plus material that can serve as its operand."""
    raw_view = re.sub(r"\s+", "", trusted_mutation_source(message))
    raw_stripped = _COMMAND_PREFIX_RE.sub("", raw_view, count=1)
    if (
        _POSITIONAL_REORDER_INTENT_RE.match(raw_stripped)
        or _POSITIONAL_REORDER_RELATIVE_FRAGMENT_RE.fullmatch(raw_stripped)
    ):
        # Used only after a reporting frame has been removed.  A greedy
        # "传达给某人" frame can consume the subject and leave precisely this
        # verb + destination suffix behind.
        return True
    if not _has_mutation_instruction_shape(message):
        return False

    authorization_view = re.sub(r"\s+", "", _mutation_authorization_view(message))
    stripped_view = _COMMAND_PREFIX_RE.sub("", authorization_view, count=1)
    if (
        _POSITIONAL_REORDER_COMMAND_RE.fullmatch(stripped_view)
        # A trailing record frame can greedily consume the subject and the
        # start of the verb (for example "传达给管理员把吃席放在...").  The
        # remaining verb + destination is still enough to prove that the frame
        # wrapped a complete positional instruction; this only strengthens the
        # framing refusal and grants no direct authorization class.
        or _POSITIONAL_REORDER_INTENT_RE.match(stripped_view)
        or _POSITIONAL_REORDER_RELATIVE_FRAGMENT_RE.fullmatch(stripped_view)
    ):
        return True

    authorization_text = re.sub(r"\s+", "", authorization_view)
    for mutation_match in _MUTATION_INTENT_RE.finditer(authorization_text):
        residual = (
            authorization_text[:mutation_match.start()]
            + authorization_text[mutation_match.end():]
        )
        residual = _COMPLETE_MUTATION_NOISE_RE.sub("", residual)
        if re.sub(r"[\W_]+", "", residual, flags=re.UNICODE):
            return True
    return False


def _record_frame_wraps_complete_mutation(message: str) -> bool:
    """Detect an instruction being recorded/relayed instead of executed.

    A lexical record-frame match is not enough: the matched words may be the
    dictionary entry being edited.  Only block when removing a non-operand
    frame, under either the whole-frame or mutation-overlap interpretation,
    leaves an independently complete mutation instruction.
    """
    raw_message = str(message or "")
    # A relay frame with a bounded recipient is lexically ambiguous at its
    # right edge: ``传达给管理员把吃席往前`` can be greedily consumed through
    # ``往前`` by the frame's recipient slot.  Try every exact frame boundary
    # before the generic erase-and-recheck pass.  This only strengthens the
    # record-frame refusal and never creates a positive authorization path.
    for split_at in range(1, len(raw_message)):
        frame_prefix = raw_message[:split_at].rstrip()
        command_suffix = raw_message[split_at:].lstrip(
            "、：:—，。 \t\r\n"
        )
        if not command_suffix:
            continue
        compact_suffix = re.sub(r"\s+", "", command_suffix)
        stripped_suffix = _COMMAND_PREFIX_RE.sub("", compact_suffix, count=1)
        if (
            _RECORD_FRAME_RE.fullmatch(frame_prefix)
            and _POSITIONAL_REORDER_COMMAND_RE.fullmatch(stripped_suffix)
        ):
            return True

    masked_message = _mask_quoted_record_frames(raw_message)
    frame_matches = list(_RECORD_FRAME_RE.finditer(masked_message))
    framing_matches = [
        match
        for match in frame_matches
        if not _record_frame_is_mutation_operand(masked_message, match)
    ]
    if not framing_matches:
        return False

    mutation_spans = [
        match.span()
        for match in _MUTATION_INTENT_RE.finditer(masked_message)
    ]
    for frame_match in framing_matches:
        frame_start, frame_end = frame_match.span()
        for preserve_mutation_tokens in (False, True):
            candidate = list(raw_message)

            # First test the ordinary interpretation that removes the whole
            # frame.  Then test the overlap interpretation: "保留备忘" is
            # matched as "留备忘", so erasing the whole match would also erase
            # half of the real mutation token.  "写入笔记" is another overlap,
            # with a complete mutation token at the start of the frame.
            for index in range(frame_start, frame_end):
                mutation_overlap = any(
                    start <= index < end for start, end in mutation_spans
                )
                if not preserve_mutation_tokens or not mutation_overlap:
                    candidate[index] = " "

            # Separators belong to the reporting frame, not to the command
            # being tested after that frame is removed.  Consume every
            # product-supported boundary spelling on either side, including
            # the no-separator case.
            left = frame_start - 1
            while left >= 0 and raw_message[left] in _RECORD_FRAME_SEPARATOR_CHARS:
                candidate[left] = "；"
                left -= 1
            right = frame_end
            while right < len(raw_message) and raw_message[right] in _RECORD_FRAME_SEPARATOR_CHARS:
                candidate[right] = "；"
                right += 1

            normalized_candidate = "".join(candidate).translate(_RECORD_ANALYSIS_TRANSLATION)
            if _has_complete_mutation_instruction(normalized_candidate):
                return True
    return False


_BARE_CODE_CHANGE_WHOLE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}"
    r"(?P<word>[\u3400-\u9fff]{1,16})"
    r"(?:的?(?:编码|码))?"
    r"(?:改成|改为|改到|换成|换到)"
    r"(?:编码)?(?P<code>[a-z]{1,6})"
    r"(?:一下)?(?:吧|啦|了)?$",
    re.IGNORECASE,
)
_POSTPOSED_DELETE_WHOLE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}"
    r"(?P<word>[\u3400-\u9fff]{1,16})"
    r"(?:这|该)(?:条|个)(?:词|词条)?"
    r"(?:删除|删掉|删了|移除)"
    r"(?:一下)?(?:吧|啦|了)?$"
)
_PREPOSED_RECALL_WHOLE_RE = re.compile(
    rf"^{_COMMAND_PREFIX_PATTERN}"
    r"(?:最近|上次|刚才)(?:那次|一次|的)?"
    r"(?:提交|提审|送审)(?:撤回|撤销|召回|回退)"
    r"(?:一下)?(?:吧|啦|了)?$"
)


def _positive_bare_entry_mutation(message: str) -> bool:
    """Accept the two whole-message postposed shapes users actually issue."""
    trusted_source = trusted_mutation_source(message)
    source = re.sub(r"[\s，,。.!！~～]+", "", trusted_source)
    if (
        re.search(r"[?？]", trusted_source)
        or _NEGATED_NON_POSITIONAL_MUTATION_RE.search(source)
        or _has_standalone_negation_before_mutation(trusted_source)
        or _DATA_CONTEXT_RE.search(source)
        or _POSITIONAL_REPORTED_CONTEXT_RE.search(source)
    ):
        return False
    return bool(
        _BARE_CODE_CHANGE_WHOLE_RE.fullmatch(source)
        or _POSTPOSED_DELETE_WHOLE_RE.fullmatch(source)
        or _PREPOSED_RECALL_WHOLE_RE.fullmatch(source)
    )


def _positive_complete_add_multiclause(message: str) -> Optional[bool]:
    """Close a literal add clause over the rest of the whole message."""
    source = trusted_mutation_source(message)
    clauses = tuple(
        clause.strip()
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(source)
        if clause.strip()
    )
    if len(clauses) < 2:
        return None
    first = _parse_complete_add_clause(clauses[0])
    if first is None or not first.code:
        return None
    multi_add = _multi_add_authorization_contract(source)
    if multi_add is not None:
        return multi_add.valid
    if (
        len(clauses) == 2
        and re.fullmatch(
            rf"{_COMMAND_PREFIX_PATTERN}"
            r"(?:提交|提审|送审)(?:审核|草稿|批次)?"
            r"(?:一下)?(?:吧|啦|了)?",
            re.sub(r"\s+", "", clauses[1]),
        )
    ):
        return True
    return all(
        (
            _POSITIONAL_REORDER_TRAILING_MODIFIER_RE.fullmatch(
                re.sub(r"\s+", "", clause)
            )
            is not None
            or _POSITIONAL_SUBORDINATE_CONTEXT_RE.fullmatch(
                re.sub(r"\s+", "", clause)
            )
            is not None
            or _NEGATED_POSITIONAL_REORDER_RE.fullmatch(
                re.sub(r"\s+", "", clause)
            )
            is not None
            or _SAME_CODE_ADD_TAIL_RE.fullmatch(
                re.sub(r"\s+", "", clause)
            )
            is not None
            or _NO_SHIFT_DUPLICATE_TAIL_RE.fullmatch(
                re.sub(r"\s+", "", clause)
            )
            is not None
            or _POSITIVE_SHIFT_TAIL_RE.fullmatch(
                re.sub(r"\s+", "", clause)
            )
            is not None
        )
        for clause in clauses[1:]
    )


def _explicit_add_or_change_with_closed_shift_modifiers(
    message: str,
) -> Optional[bool]:
    """Preserve a literal add/change verb across known trailing shift policy."""
    source = trusted_mutation_source(message)
    clauses = tuple(
        clause.strip()
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(source)
        if clause.strip()
    )
    if len(clauses) < 2:
        return None
    modifiers = tuple(re.sub(r"\s+", "", clause) for clause in clauses[1:])
    if not all(
        _NO_SHIFT_DUPLICATE_TAIL_RE.fullmatch(modifier)
        or _POSITIVE_SHIFT_TAIL_RE.fullmatch(modifier)
        for modifier in modifiers
    ):
        return None
    first = clauses[0]
    parsed_add = _parse_complete_add_clause(first)
    if parsed_add is not None and parsed_add.code:
        return True
    compact_first = re.sub(r"\s+", "", first)
    if (
        re.search(r"(?:改成|改为|改到|换成|换到)", compact_first)
        and _message_authorizes_mutation_core(first)
    ):
        return True
    return False


_COMPOUND_QUOTE_PAIRS = {"“": "”", "「": "」", "『": "』", '"': '"', "'": "'", "‘": "’"}
_QUOTED_COMPOUND_PREFIX_RE = re.compile(
    r"""^(?:(?:[-•*]|\d+[.)、])\s*)?(?:[^“‘「『"'\n]{1,80}?(?:说|表示|称|写道|回复|发了)\s*[:：]?\s*)?"""
    r"""(?P<quote>[“‘「『"'])"""
)


def _is_quoted_compound_entry_command(source: str) -> bool:
    if not any(opening in source for opening in _COMPOUND_QUOTE_PAIRS):
        return False
    match = _QUOTED_COMPOUND_PREFIX_RE.match(source)
    if match is None:
        return False
    opening = match["quote"]
    closing = _COMPOUND_QUOTE_PAIRS[opening]
    # Read the outer quote before masking its quoted operands.
    if opening == closing:
        end = source.rfind(closing, match.end())
        if end < 0:
            return False
    else:
        depth = 1
        for end in range(match.end(), len(source)):
            if source[end] == closing:
                depth -= 1
                if depth == 0:
                    break
            elif source[end] == opening:
                depth += 1
        else:
            return False
    content = _mask_quoted_record_frames(source[match.end():end])
    clauses = _COMMAND_CLAUSE_SPLIT_RE.split(content)
    return bool(
        len(clauses) > 1
        and (_DELETE_VERB_RE.search(content) or _CHANGE_VERB_RE.search(content))
        and (
            _CREATE_VERB_RE.search(content) or "编码成" in content
            or any(_BARE_ENTRY_ADD_CLAUSE_RE.match(re.sub(r"\s+", "", clause)) for clause in clauses)
        )
    )


def message_authorizes_mutation(message: str) -> bool:
    """Gated entry; the rule body is ``_message_authorizes_mutation_rule``."""
    authorized = _message_authorizes_mutation_rule(message)
    return not intent_gate(message, None, None, rule="G5.message_authorizes_mutation", outcome="pass" if authorized else "veto").vetoed


def _message_authorizes_mutation_rule(message: str) -> bool:
    """Accept write authority only from the current user's explicit raw text."""
    # Resolve through the legacy re-export so existing patch targets keep the
    # same effect after this mechanical module move.
    from . import tools as legacy_tools

    raw = normalize_mutation_command_source(message).rstrip("。.!！").strip()
    if has_numbered_replacement_clause(raw) or _is_quoted_compound_entry_command(raw):
        return False
    unquoted = legacy_tools._whole_message_unquoted_source(message)
    if unquoted is not None:
        if parse_compound_entry_command(unquoted) is not None:
            return False
        message = unquoted
    if "推荐" in message or "默认" in message:
        selection = parse_reviewed_selection_command(normalize_mutation_command_source(message))
        if selection is not None and selection.rest_recommended:
            return False
    raw_source = re.sub(r"\s+", "", trusted_mutation_source(message))
    # The authorization view intentionally keeps a later standalone command
    # clause after harmless chatter.  Report/record frames are not harmless:
    # once they lead the raw turn, punctuation must not launder the following
    # positional text into a fresh command.
    if (
        _DATA_CONTEXT_RE.search(raw_source)
        or _POSITIONAL_BARE_DATA_CONTEXT_RE.search(raw_source)
        or _has_deferred_mutation_clause(raw_source)
    ):
        return False
    if _record_frame_wraps_complete_mutation(message):
        return False
    modifier_authorization = _explicit_add_or_change_with_closed_shift_modifiers(
        message
    )
    if modifier_authorization is not None:
        return modifier_authorization
    # The bot advertises this exact first-person shape. Its inner corner
    # quotes delimit live word operands; they are not a quotation frame around
    # the command. The closed parser has already rejected report prefixes,
    # questions, negation, extra actions, and malformed operands.
    if parse_eviction_modified_add(message) is not None:
        return True
    if parse_compound_eviction_add_plan(message) is not None:
        return True
    from ..utils.explicit_code import parse_explicit_entry_code_request

    if parse_explicit_entry_code_request(message) is not None:
        return True
    if parse_existing_entry_move(message) is not None:
        return True
    if parse_entry_displacement(message) is not None:
        return True
    if parse_code_only_recode(message) is not None:
        return True
    if parse_entry_swap(message) is not None:
        return True
    if parse_dictionary_delete_command(message) is not None:
        return True
    if parse_replace_at_code(message) is not None:
        return True
    if parse_dictionary_recode_command(message) is not None:
        return True
    if parse_entry_move_plan(message) is not None:
        return True
    if parse_compound_entry_command(message) is not None:
        return True
    if parse_indirect_entry_move(message) is not None:
        return True
    if _positive_bare_entry_mutation(message):
        return True
    if _is_explicit_draft_keep_only_command(message):
        return True
    complete_add_multiclause = _positive_complete_add_multiclause(message)
    if complete_add_multiclause is not None:
        return complete_add_multiclause
    if not _message_authorizes_mutation_core(message):
        return False
    multi_add = _multi_add_authorization_contract(message)
    return multi_add is None or multi_add.valid


@dataclass(frozen=True)
class ReviewedSelectionCommand:
    pairs: Tuple[Tuple[str, str], ...]
    action: str = ""
    readings: Tuple[Tuple[str, str], ...] = ()
    shift_words: Tuple[str, ...] = ()
    rest_recommended: bool = False


_REVIEWED_SHIFT_WORD = (
    r'(?:「[\u3400-\u9fff]{1,32}」|“[\u3400-\u9fff]{1,32}”|"[\u3400-\u9fff]{1,32}"|'
    r'[\u3400-\u9fff]{1,32}?(?=[ \t]*和[ \t]*[「“"\u3400-\u9fff]|[ \t]*$))'
)
_UNQUOTED_SHIFT_NON_OPERAND_RE = re.compile(
    r"怎么|怎样|如何|什么|为啥|咋|何时|何处|谁|啥|多少|"
    r"^(?:到|往)?哪$|哪[个些种里儿天年月日次位一二三四五六七八九十几条样边头方款本只张片项部辆所座家套组段份间件篇把支块台批场点]|"
    r"^几$|几[个位次条天年月日时种]|"
    r"^(?:已经|正在|曾经)|"
    r"^(?:请|麻烦)?(?:帮|替|给|为)(?:我|我们|你|你们)|"
    r"^(?:(?:我|你|您|他|她|它|咱)(?:们)?|自己|大家|"
    r"(?:这|那)(?:个|些|种|样|里|儿)?|请|请问|麻烦|帮忙|帮|替|给|为|"
    r"要|想|该|应该|应当|能|能够|会|可以|可能|需|需要|必须|得|"
    r"已|刚刚|刚才|正|即将|将|待|还|再|就|先|一下|一下子|一位|不|没|未|[吗呢吧啊呀嘛么了过的呗哦喔啦咯哇哟])+$"
)


def _unquoted_shift_word_is_literal(word: str) -> bool:
    """Require quotes for function words and conversational fragments."""
    return not (
        _NEGATIVE_MODAL_RE.match(word) or _POSITIONAL_REPORTED_CONTEXT_RE.match(word)
        or _QUESTION_RE.search(word) or _EXPLANATION_ONLY_RE.search(word)
        or _UNQUOTED_SHIFT_NON_OPERAND_RE.search(word)
    )


def parse_standalone_shift(
    message: str, *, known_words: Tuple[str, ...] = (), allow_unbound_word: bool = False,
) -> Optional[ExistingEntryMove]:
    """Bind a shift; unbound discovery requires an exact lookup before use."""
    source = str(message or "").strip()
    while (mention := _SELF_MENTION_RE.match(source)) is not None:
        source = source[mention.end():].lstrip(" \t:：，,")
    source = source.rstrip("。.!！").strip()
    word = r'(?:「[\u3400-\u9fff]{1,32}」|“[\u3400-\u9fff]{1,32}”|"[\u3400-\u9fff]{1,32}"|『[\u3400-\u9fff]{1,32}』)'
    bound = "|".join(re.escape(value) for value in sorted(set(known_words), key=len, reverse=True)
                     if re.fullmatch(r"[\u3400-\u9fff]{1,32}", value))
    if bound:
        word = rf'(?:{word}|{bound})'
    if allow_unbound_word:
        word = rf'(?:{word}|[\u3400-\u9fff]{{1,32}}?)'
    match = re.fullmatch(
        rf'(?:顺延\s*(?P<front>{word})|(?:把\s*)?(?P<back>{word})\s*顺延)'
        r'(?:\s*这个词)?(?:\s*一位)?'
        r'(?:\s*到\s*(?P<code>[a-z]{1,12}|[0-9]+号?))?', source,
    )
    if match is None:
        return None
    value = match["front"] or match["back"]
    if (
        allow_unbound_word and value not in known_words
        and not value.startswith(('「', '“', '"', '『'))
        and not _unquoted_shift_word_is_literal(value)
    ):
        return None
    return ExistingEntryMove(value.strip('「」“”"『』'), match["code"] or "", verb="顺延")


def parse_displayed_word_shift(message: str, known_words: Tuple[str, ...]) -> Optional[ExistingEntryMove]:
    """Accept only an exact displayed operand, without guessing a word boundary."""
    source = strip_self_mention_tokens(message).strip().rstrip("。.!！").strip()
    for word in sorted(set(known_words), key=len, reverse=True):
        if re.fullmatch(r"[\u3400-\u9fff]{1,32}", word) and re.fullmatch(
            rf"(?:把\s*|将\s*)?{re.escape(word)}\s*(?:顺延|往后移|后移|后置)(?:\s*一码|\s*一位)?",
            source,
        ):
            return ExistingEntryMove(word, "", verb="顺延")
    return None


def parse_reviewed_shift_words(
    message: str, *, known_words: Tuple[str, ...] = (),
) -> Optional[Tuple[str, ...]]:
    """Parse named displacements; the caller must bind every word to a plan."""
    source = str(message or "").strip().rstrip("。.").strip()
    if not source or len(source) > 4096:
        return None
    words: List[str] = []
    for clause in re.split(r"[，、,；;]", source):
        match = re.fullmatch(r"(?:顺延[ \t]*(?P<front>.+)|(?P<back>.+?)[ \t]*顺延)", clause.strip())
        if match is None:
            return None
        body = (match.group("front") or match.group("back")).strip()
        while body:
            known = next((word for word in sorted(set(known_words), key=len, reverse=True)
                          if body.startswith(word) and (
                              not body[len(word):].strip()
                              or body[len(word):].strip().startswith("和")
                          )), "")
            if known:
                word, consumed = known, len(known)
            else:
                operand = re.match(_REVIEWED_SHIFT_WORD, body)
                if operand is None:
                    return None
                quoted = operand.group().startswith(('「', '“', '"'))
                word, consumed = operand.group().strip('「」“”"'), operand.end()
                if not quoted and not _unquoted_shift_word_is_literal(word):
                    return None
            words.append(word)
            body = body[consumed:].strip()
            if body:
                if not body.startswith("和") or not body[1:].strip():
                    return None
                body = body[1:].strip()
    return tuple(dict.fromkeys(words))


_REVIEWED_SELECTION_ACTION_PATTERN = r"(?:只要|只|仅|就|光)?\s*(?:加入草稿并提交|加到草稿并提交|加入并提交|加入草稿|加到草稿|写入草稿|加入|添加|加词)"
_REVIEWED_REST_PATTERN = (
    r"(?:其他|其它|其余|剩下的?)(?:的)?(?:词)?(?:都|全)?(?:用|按|走)?"
    r"(?:推荐|默认)(?:的|编码|的编码)?"
)


def parse_reviewed_rest_command(message: str) -> Optional[str]:
    """Recognize a whole-ticket default request without granting write authority."""
    source = str(message or "").strip().rstrip("。.").strip()
    source = _whole_message_unquoted_source(source) or source
    match = re.fullmatch(
        rf"{_REVIEWED_REST_PATTERN}(?:(?:[ \t]*[，,][ \t]*|[ \t]+)"
        rf"(?P<action>{_REVIEWED_SELECTION_ACTION_PATTERN}))?", source,
    )
    return (match.group("action") or "加入") if match is not None else None


def parse_reviewed_selection_command(
    message: str, *, known_shift_words: Tuple[str, ...] = (),
) -> Optional[ReviewedSelectionCommand]:
    """Consume the complete selection and optional action, without granting authority."""
    source = str(message or "").strip().rstrip("。.").strip()
    unquoted = _whole_message_unquoted_source(source)
    if unquoted is not None:
        source = unquoted
    source = strip_add_command_modifier(source)
    if not source or len(source) > 4096:
        return None
    action_pattern = _REVIEWED_SELECTION_ACTION_PATTERN
    separator = r"(?:[ \t]*[，、,；;][ \t]*|[ \t]+)"
    action = ""
    leading = re.fullmatch(rf"(?P<action>{action_pattern}){separator}(?P<body>.+)", source)
    trailing = re.fullmatch(rf"(?P<body>.+?){separator}(?P<action>{action_pattern})", source)
    if leading or trailing:
        match = leading or trailing
        action, source = match.group("action"), match.group("body")
    rest = re.fullmatch(
        r"(?P<body>.+?)(?:[ \t]*[，,][ \t]*|[ \t]+)"
        + _REVIEWED_REST_PATTERN, source,
    )
    if rest is not None:
        source = rest.group("body")
    pairs: List[Tuple[str, str]] = []
    readings: List[Tuple[str, str]] = []
    shift_words: List[str] = []
    seen_pairs: set[Tuple[str, str]] = set()
    selector = r"(?:[1-9][0-9]{0,2}|[a-zA-Z]{1,12})"
    for clause in re.split(r"[，、,；;](?![ \t]*[0-9a-zA-Z])", source):
        remaining = clause.strip()
        if not remaining:
            return None
        while remaining:
            shifted = parse_reviewed_shift_words(remaining, known_words=known_shift_words)
            if shifted is not None:
                shift_words.extend(shifted)
                break
            shift_end = remaining.find("顺延") + len("顺延")
            shifted = parse_reviewed_shift_words(
                remaining[:shift_end], known_words=known_shift_words,
            ) if shift_end >= len("顺延") else None
            if shifted is not None and (shift_end == len(remaining) or remaining[shift_end] in " \t"):
                shift_words.extend(shifted)
                remaining = remaining[shift_end:].strip()
                continue
            match = re.match(
                r"(?P<word>[\u3400-\u9fff]{1,32})[ \t]*"
                r"(?P<add>添加[ \t]+)?"
                r"(?:(?P<reading>[a-zA-ZüÜāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ \t]+)[:：][ \t]*)?"
                rf"(?P<selectors>{selector}(?:(?:[ \t]*[，、,和][ \t]*|[ \t]+){selector})*)(?=$|[ \t])",
                remaining,
            )
            if match is None:
                return None
            word = match.group("word")
            selectors = re.split(r"[ \t，、,和]+", match.group("selectors").lower())
            selected = [(word, value) for value in selectors]
            if len(set(selectors)) != len(selectors) or any(pair in seen_pairs for pair in selected):
                return None
            seen_pairs.update(selected)
            pairs.extend(selected)
            if match.group("reading"):
                if any(value.isdecimal() for value in selectors):
                    return None
                reading = " ".join(match.group("reading").split())
                if word in dict(readings) and dict(readings)[word] != reading:
                    return None
                readings.append((word, reading))
            if match.group("add") and not action:
                action = "加入"
            remaining = remaining[match.end():].strip()
    if rest is not None and not pairs:
        return None
    return ReviewedSelectionCommand(
        tuple(pairs), action, tuple(readings), tuple(dict.fromkeys(shift_words)),
        rest_recommended=rest is not None,
    )


def parse_reviewed_multi_word_selection(
    message: str,
) -> Optional[Tuple[Tuple[str, str], ...]]:
    """Compatibility projection; mutation still needs an action and live binding."""
    parsed = parse_reviewed_selection_command(message)
    return parsed.pairs if parsed is not None and not parsed.rest_recommended else None


def looks_like_mutation_grammar_gap(message: str) -> bool:
    """Gated entry; the rule body is ``_looks_like_mutation_grammar_gap_rule``."""
    hit = _looks_like_mutation_grammar_gap_rule(message)
    return intent_gate(message, None, None, rule="G5.mutation_grammar_gap", outcome="veto" if hit else "pass").vetoed


def _looks_like_mutation_grammar_gap_rule(message: str) -> bool:
    """Flag a positive write-shaped turn after authorization already failed."""
    raw = normalize_mutation_command_source(message).rstrip("。.!！").strip()
    if has_numbered_replacement_clause(raw):
        return False
    unquoted = _whole_message_unquoted_source(raw)
    if _is_quoted_compound_entry_command(raw) or (unquoted is not None and parse_compound_entry_command(unquoted) is not None):
        return False
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    selection = parse_reviewed_selection_command(source)
    if selection is not None and selection.rest_recommended:
        return False
    compact = re.sub(r"\s+", "", source)
    masked_source = _mask_quoted_record_frames(source)
    if (
        not compact
        or re.search(r"[?？]", compact)
        or is_interrogative_message(source)
        or _has_delete_add_question(compact, masked_source)
        or _has_deferred_mutation_clause(source)
        or _ABORT_RE.search(masked_source)
        or re.match(r"^(?:请)?(?:解释|说明|复述|翻译|引用|转述|原话)", compact)
        or _NEGATIVE_MODAL_RE.search(compact)
        or re.match(r"^(?:先不要|暂时不|没|未|尚未|并非|无须|毋须|绝不能|甭|勿)", compact)
        or _NEGATED_NON_POSITIONAL_MUTATION_RE.search(compact)
        or any(_is_negated_bare_entry_add_clause(clause) for clause in _COMMAND_CLAUSE_SPLIT_RE.split(masked_source))
        or _has_standalone_negation_before_mutation(source)
        or _POSITIONAL_REPORTED_CONTEXT_RE.search(compact)
        or _DATA_CONTEXT_RE.search(compact)
        or _META_DISCUSSION_RE.search(compact)
        or _EXPLANATION_ONLY_RE.search(compact)
        or _TEXT_TRANSFORM_RE.search(compact)
        # A grammar gap cannot require a fully parsed inner command before
        # recognizing that the command is merely being recorded or relayed.
        or any(not _record_frame_is_mutation_operand(masked_source, match)
               for match in _RECORD_FRAME_RE.finditer(masked_source))
    ):
        return False
    return bool(
        (
            _MUTATION_INTENT_RE.search(compact)
            or re.fullmatch(
                rf"(?:把|将)\s*{_REPLACE_AT_CODE_ENTRY_PATTERN}\s*"
                rf"[\u3400-\u9fff]{{1,6}}(?:到|至)\s*"
                rf"{_MOVE_CODE_TOKEN_PATTERN}[。.!！]?",
                source,
                re.IGNORECASE,
            )
        )
        # A reviewed add may name an ordinal instead of spelling out a code.
        # This detects intent only; the executor still validates every operand.
        and (re.search(r"[a-z]{1,12}", compact, re.IGNORECASE)
             or re.search(ADD_OPERATION_VERB_PATTERN, compact))
        and re.search(r"[\u3400-\u9fff]{1,16}", compact)
    )


# Verbs that express "change where this code sits" in everyday Chinese.  Most
# remain helpfulness-only because they are too common to grant write authority
# ("放到明天再说", "调到静音模式").  The narrower positional subset above is
# promoted only when the entire dictionary reorder grammar matches.
_POSITIONAL_CHANGE_RE = re.compile(
    # Deliberately excludes bare position words ("占用|提前|前面|后面|位置"):
    # they carry no request by themselves and appear constantly in small talk.
    r"放在|放到|调到|调整到|挪到|挪开|排在|插到|插入|抢占|移到|改到|换到|"
    r"提到|提前到|往前|往后|靠前|靠后"
)
_CHANGE_VERB_RE = re.compile(
    r"修改|改成|改为|改到|换到|替换|重新编码|顺延|挪开|移到|"
    r"调整权重|修改权重|权重调整|权重修改|权重改|"
    + _POSITIONAL_CHANGE_RE.pattern
)
_WEIGHT_ADJUST_VERB_RE = re.compile(
    r"调整权重|修改权重|权重(?:调整|修改|改)(?:为|到)?"
)
_CREATE_VERB_RE = re.compile(ADD_OPERATION_VERB_PATTERN)
_DELETE_VERB_RE = re.compile(
    _ENTRY_DELETE_VERB_PATTERN + r"|清空|清理"
)
_SUBMIT_VERB_RE = re.compile(r"提交|提审|送审|发起审核")
_RECALL_VERB_RE = re.compile(r"撤回|撤销|召回|回退|取消")
_DRAFT_BATCH_REMOVE_VERB_RE = re.compile(
    _ENTRY_DELETE_VERB_PATTERN + r"|清空|清理|清掉|清除|删空|只保留|仅保留|只留"
)
_DRAFT_CLEAR_COMMAND_RE = re.compile(
    r"(?:清空|清理|清掉|清除|删空|全部删(?:除|掉)?|都删(?:除|掉)?)(?:当前|我的|全部|所有)?草稿"
    r"|(?:把|将)?(?:当前|我的|全部|所有)?草稿(?:里|中)?(?:的)?(?:内容|词条|条目|全部|所有)?(?:清空|清理|清掉|清除|删空|全部删(?:除|掉)?|都删(?:除|掉)?)"
)
_DRAFT_KEEP_ONLY_MARKER_RE = re.compile(r"(?:只保留|仅保留|只留)")
_REPLACE_CHAR_PAIR_RE = re.compile(
    r"(?:把|将)?(?:其中|里面|里|中)?(?:的)?[「“\"']?(?P<old>[\u3400-\u9fff])[」”\"']?(?:字)?"
    r"(?:全部|统一|全都|都)?(?:改(?:成|为|作)|替换(?:成|为)|换(?:成|为))[「“\"']?(?P<new>[\u3400-\u9fff])[」”\"']?(?:字)?"
)


def _is_explicit_draft_keep_only_command(message: str) -> bool:
    """Authorize explicit non-interrogative, non-negated draft keep-only commands."""
    source = trusted_mutation_source(message or "")
    if not source or _QUESTION_RE.search(source) or _NEGATIVE_MODAL_RE.search(source):
        return False
    compact = re.sub(r"\s+", "", source)
    if not _DRAFT_KEEP_ONLY_MARKER_RE.search(compact):
        return False
    return bool("草稿" in compact or re.search(r"(?:其余|其他|剩下)(?:的)?(?:都)?(?:删|清|移除|去掉)", compact))


_SHIFT_TOOL_VERB_RE = re.compile(
    _CHANGE_VERB_RE.pattern + r"|排到|互换|交换|对调|换位|调序|重排|重新排序|挪去|移至"
)
_TOOL_INTENT_PATTERNS = {
    "keytao_shift_phrase_code": _SHIFT_TOOL_VERB_RE,
    "keytao_remove_draft_item": _DELETE_VERB_RE,
    "keytao_update_draft_item_weight": _WEIGHT_ADJUST_VERB_RE,
    "keytao_batch_remove_draft_items": _DRAFT_BATCH_REMOVE_VERB_RE,
    "keytao_submit_batch": _SUBMIT_VERB_RE,
    "keytao_recall_batch": _RECALL_VERB_RE,
}


def _tool_intent_pattern(tool_name: str, arguments: Dict) -> Optional[re.Pattern]:
    """Which verb the user must have used for this tool to be what they meant."""
    if tool_name in _TOOL_INTENT_PATTERNS:
        return _TOOL_INTENT_PATTERNS[tool_name]
    items = (
        [arguments]
        if tool_name == "keytao_create_phrase"
        else arguments.get("items") if isinstance(arguments, dict) else None
    )
    if not isinstance(items, list) or not items:
        return None
    actions = {
        str(item.get("action") or "Create")
        for item in items
        if isinstance(item, dict)
    }
    patterns = {
        "Create": _CREATE_VERB_RE,
        "Change": _CHANGE_VERB_RE,
        "Delete": _DELETE_VERB_RE,
    }
    if len(actions) != 1:
        return None
    return patterns.get(next(iter(actions)))


def message_requests_change(
    message: str,
    tool_name: str,
    arguments: Dict,
) -> bool:
    """Report whether this message itself asks for this kind of change.

    This is a *helpfulness* gate, never an authorization gate: it decides
    whether the bot may hand the user a ready-to-send command.  It is looser
    than ``message_authorizes_mutation`` on purpose (it accepts the positional
    verbs that must never grant authority), and stricter in one way that
    matters: a question, an explanation, a negation or an abort never counts.
    """
    if not isinstance(arguments, dict):
        return False
    unquoted = _whole_message_unquoted_source(message)
    if unquoted is not None:
        message = unquoted
    pattern = _tool_intent_pattern(tool_name, arguments)
    if pattern is None:
        return False
    source_text = trusted_mutation_source(message)
    text = re.sub(r"\s+", "", source_text)
    if not text:
        return False
    positional_command = _has_complete_positional_reorder_command(message)
    positional_scope = bool(
        positional_command
        or _raw_positional_destination_from_command(message) is not None
        or _has_raw_positional_relative_tail(message)
    )
    authorization_clauses = [
        _QUOTED_DATA_RE.sub("", re.sub(r"\s+", "", clause))
        for clause in _COMMAND_CLAUSE_SPLIT_RE.split(source_text)
    ]
    authorization_text = "；".join(
        clause for clause in authorization_clauses if clause
    )
    has_negated_mutation_clause = any(
        _NEGATED_NON_POSITIONAL_MUTATION_RE.search(clause)
        for clause in authorization_clauses
    ) or _has_blocking_negated_bare_add(authorization_clauses)
    if (
        _EXPLANATION_ONLY_RE.search(text)
        or _TEXT_TRANSFORM_RE.search(text)
        or _META_DISCUSSION_RE.search(text)
        or _DATA_CONTEXT_RE.search(text)
        or _record_frame_wraps_complete_mutation(message)
        or _ABORT_RE.search(text)
        or _has_standalone_negation_before_mutation(message)
        or has_negated_mutation_clause
        or (
            positional_scope
            and (
                _NEGATED_POSITIONAL_REORDER_RE.search(text)
                or _POSITIONAL_CONTEXT_NEGATION_RE.search(text)
                or _POSITIONAL_BARE_DATA_CONTEXT_RE.search(text)
                or _POSITIONAL_REPORTED_CONTEXT_RE.search(text)
                or _POSITIONAL_REORDER_EXPLANATION_RE.search(text)
                or _POSITIONAL_REORDER_LOCATIVE_DESTINATION_RE.search(text)
                or _has_positional_choice_question(text)
                or _POSITIONAL_REORDER_NARRATIVE_TAIL_RE.search(text)
            )
        )
    ):
        return False
    if (
        tool_name == "keytao_shift_phrase_code"
        and (
            _POSITIONAL_REPORTED_CONTEXT_RE.search(text)
            or _POSITIONAL_BARE_DATA_CONTEXT_RE.search(text)
            or _POSITIONAL_CONTEXT_NEGATION_RE.search(text)
            or _POSITIONAL_REORDER_EXPLANATION_RE.search(text)
            or (
                (
                    _POSITIONAL_REORDER_NARRATIVE_TAIL_RE.search(text)
                    or _has_positional_choice_question(text)
                )
                and re.search(
                    _POSITIONAL_COMMAND_VERB_PATTERN,
                    text,
                )
            )
            or (
                _POSITIONAL_REORDER_INTENT_RE.search(text)
                and not positional_command
            )
        )
    ):
        return False
    raw_text = re.sub(r"\s+", "", str(message or ""))
    stripped_text = _COMMAND_PREFIX_RE.sub("", text, count=1)
    direct_command_after_lead_in = bool(
        (
            _MUTATION_INTENT_RE.match(stripped_text)
            and not _POSITIONAL_REORDER_INTENT_RE.match(stripped_text)
        )
        or positional_command
        or (
            re.match(
                rf"(?:把|将).{{1,80}}(?:{_NON_POSITIONAL_MUTATION_INTENT_PATTERN})",
                stripped_text,
            )
        )
    )
    question_is_execution_request = bool(
        _POLITE_EXECUTION_PREFIX_RE.search(raw_text)
        or (
            re.match(r"^(?:能不能|可不可以|能否|可否)", raw_text)
            and direct_command_after_lead_in
        )
    )
    if _QUESTION_RE.search(raw_text) and not question_is_execution_request:
        return False
    return bool(pattern.search(authorization_text))


def _suggestion_operands(tool_name: str, arguments: Dict) -> List[str]:
    """The entities a suggestion would name back at the user."""
    if not isinstance(arguments, dict):
        return []
    if tool_name in {"keytao_submit_batch", "keytao_recall_batch"}:
        return []
    if tool_name == "keytao_shift_phrase_code":
        return [
            str(arguments.get("word") or "").strip(),
            str(arguments.get("target_code") or "").strip(),
        ]
    if tool_name == "keytao_remove_draft_item":
        return [str(arguments.get("pr_id") or "").strip()]
    if tool_name == "keytao_update_draft_item_weight":
        weight = arguments.get("weight")
        return [
            str(arguments.get("word") or "").strip(),
            str(arguments.get("code") or "").strip(),
            str(weight if weight is not None else "").strip(),
        ]
    if tool_name == "keytao_batch_remove_draft_items":
        ids = arguments.get("ids")
        return [str(item).strip() for item in ids] if isinstance(ids, list) else [""]
    items = (
        [arguments]
        if tool_name == "keytao_create_phrase"
        else arguments.get("items")
    )
    if not isinstance(items, list) or not items:
        return [""]
    operands: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            return [""]
        operands.append(str(item.get("word") or "").strip())
        code = str(item.get("code") or "").strip()
        if code:
            operands.append(code)
        old_word = str(item.get("old_word") or "").strip()
        if old_word:
            operands.append(old_word)
    return operands


def _operands_are_present(message: str, tool_name: str, arguments: Dict) -> bool:
    """Require the user to have named every entity we would hand back.

    Without this, the verb alone decides: a user who says "把吃席的编码放在赤溪前面"
    would get back a ready-to-send command for whatever word and code the model
    happened to propose - which is exactly the injection path the suggestion
    mechanism must not open.
    """
    operands = _suggestion_operands(tool_name, arguments)
    return all(
        operand and _contains_exact_target(message, operand)
        for operand in operands
    )


def message_mentions_change_request(message: str) -> bool:
    """Cheap pre-check: could this message be asking for any kind of change?"""
    return any(
        message_requests_change(message, tool_name, arguments)
        for tool_name, arguments in (
            ("keytao_shift_phrase_code", {"word": "x", "target_code": "y"}),
            ("keytao_create_phrase", {"word": "x", "code": "y"}),
            ("keytao_remove_draft_item", {"pr_id": "1"}),
            (
                "keytao_update_draft_item_weight",
                {"word": "x", "code": "y", "weight": 100},
            ),
            ("keytao_submit_batch", {}),
            ("keytao_recall_batch", {}),
        )
    )


def _type_hint_label(phrase_type: str) -> str:
    """Return the Chinese hint a user can type to pin this phrase type."""
    for hint, value in _TYPE_HINTS:
        if value == phrase_type and _is_han(hint[:1]):
            return hint
    return ""


def _suggested_item_command(item: Dict) -> str:
    word = str(item.get("word") or "").strip()
    code = str(item.get("code") or "").strip()
    action = str(item.get("action") or "Create").strip() or "Create"
    old_word = str(item.get("old_word") or "").strip()
    label = _type_hint_label(str(item.get("type") or "").strip())
    if not word:
        return ""
    if action == "Create":
        return f"添加{label}「{word}」 {code}" if code else ""
    if action == "Delete":
        return f"删除{label}「{word}」 {code}".rstrip() if label else ""
    if action == "Change":
        if not old_word or not code or not label:
            return ""
        return f"把{label}「{old_word}」改成「{word}」 {code}"
    return ""


def _suggested_command_text(tool_name: str, arguments: Dict) -> str:
    """Compose the command a user could send to authorize this exact call."""
    if not isinstance(arguments, dict):
        return ""
    if tool_name == "keytao_shift_phrase_code":
        word = str(arguments.get("word") or "").strip()
        code = str(arguments.get("target_code") or "").strip()
        return f"顺延「{word}」到 {code}" if word and code else ""
    if tool_name == "keytao_create_phrase":
        return _suggested_item_command(arguments)
    if tool_name == "keytao_batch_add_to_draft":
        items = arguments.get("items")
        if (
            not isinstance(items, list)
            or not items
            or len(items) > _MAX_SUGGESTED_BATCH_ITEMS
            or not all(isinstance(item, dict) for item in items)
        ):
            return ""
        parts = [_suggested_item_command(item) for item in items]
        return "；".join(parts) if all(parts) else ""
    if tool_name == "keytao_remove_draft_item":
        pr_id = str(arguments.get("pr_id") or "").strip()
        return f"删除草稿条目 {pr_id}" if pr_id else ""
    if tool_name == "keytao_update_draft_item_weight":
        word = str(arguments.get("word") or "").strip()
        code = str(arguments.get("code") or "").strip()
        weight = arguments.get("weight")
        if (
            not word
            or not code
            or not isinstance(weight, int)
            or isinstance(weight, bool)
        ):
            return ""
        return f"将草稿中「{word}」{code} 的权重调整为 {weight}"
    if tool_name == "keytao_batch_remove_draft_items":
        ids = arguments.get("ids")
        if (
            not isinstance(ids, list)
            or not ids
            or len(ids) > _MAX_SUGGESTED_DELETE_IDS
        ):
            return ""
        joined = " ".join(str(item).strip() for item in ids)
        return f"删除草稿条目 {joined}" if joined.strip() else ""
    if tool_name == "keytao_submit_batch":
        return "提交草稿"
    if tool_name == "keytao_recall_batch":
        return "撤回提审"
    return ""


def self_checked_suggested_command(
    tool_name: str,
    arguments: Dict,
    context: "ToolContext",
) -> str:
    """Return a remediation command only if it passes the real validators.

    The bot used to invent a new "correct format" on every rejection, none of
    which the validator would have accepted.  A suggestion is now replayed
    through the same authorization and binding checks it will face when the
    user actually sends it; if it does not pass, no suggestion is offered.

    A suggestion is a ready-made authorization, so it is only ever handed to a
    user who asked for this kind of change in this very message.  Someone who
    merely asked a question - or whose turn only carries an injected proposal
    from memory, a quote or an attachment - gets the reason and nothing else.
    """
    from .tools import ToolContext, ToolExecutor

    raw_message = context.current_message or ""
    if not message_requests_change(raw_message, tool_name, arguments):
        return ""
    if not _operands_are_present(raw_message, tool_name, arguments):
        return ""
    if (
        tool_name == "keytao_shift_phrase_code"
        and _raw_positional_destination_from_command(raw_message) is not None
    ):
        word = str(arguments.get("word") or "").strip()
        target_code = str(arguments.get("target_code") or "").strip()
        trusted_codes = context.trusted_codes_by_word or {}
        if (
            target_code not in trusted_codes.get(word, frozenset())
            and not _positional_message_explicitly_labels_code(
                raw_message,
                word,
                target_code,
            )
        ):
            return ""
    if tool_name == "keytao_shift_phrase_code":
        word = str(arguments.get("word") or "").strip()
        target_code = str(arguments.get("target_code") or "").strip().lower()
        capability = (context.trusted_reviewed_items_by_key or {}).get(
            (word, target_code)
        )
        candidate_codes = tuple(
            str(value or "").strip().lower()
            for value in (capability or {}).get("candidate_codes") or ()
        )
        matching_slots = [
            occupied
            for code, occupied in (
                (context.trusted_candidate_slots_by_word or {}).get(word, ())
            )
            if code == target_code
        ]
        if (
            not str((capability or {}).get("pinyin") or "").strip()
            or target_code not in candidate_codes
            or len(candidate_codes) != len(set(candidate_codes))
            or len(matching_slots) != 1
            or not isinstance(matching_slots[0], bool)
        ):
            return ""
    candidate = _suggested_command_text(tool_name, arguments)
    if not candidate:
        return ""
    display = SUGGESTION_MENTION_PREFIX + candidate
    if not suggestion_preserves_expressed_operation(raw_message, display):
        return ""
    if not message_authorizes_mutation(display):
        return ""
    strict = ToolContext(
        platform=context.platform,
        user_id=context.user_id,
        current_message=display,
        writes_allowed=True,
    )
    if ToolExecutor._validate_current_message_binding(
        tool_name, arguments, strict
    ) is None:
        return display
    live = replace(context, current_message=display, writes_allowed=True)
    if ToolExecutor._validate_current_message_binding(
        tool_name, arguments, live
    ) is None:
        return display
    return ""


def policy_block(
    reason: str,
    message: str,
    *,
    missing: Optional[List[str]] = None,
    suggestion: str = "",
    **extra: Any,
) -> Dict:
    """Return a machine-readable rejection instead of free-form prose."""
    payload: Dict[str, Any] = {
        "success": False,
        "policyBlocked": True,
        "requiresTextFollowUp": True,
        "blockReason": reason,
        "message": message,
    }
    if missing:
        payload["missing"] = list(missing)
    if suggestion:
        payload["suggestedCommand"] = suggestion
        payload["modelInstruction"] = (
            "只有执行器给出了可执行命令时才逐字转述那一条；"
            "仅在对方确有操作请求时直接询问缺少的具体目标，不要自行编写或改写命令。"
            "普通聊天自然回应，不旁述对方意图，不报告没有命令或决定不做什么。"
        )
    payload.update(extra)
    if reason == BLOCK_REASON_SOURCE_UNTRUSTED:
        review_flags.apply_review_disposition(
            payload,
            "injection_shaped_input",
        )
    return payload


def text_follow_up(reason: str, message: str, **extra: Any) -> Dict:
    """Return a non-policy clarification request without touching a sink."""
    payload: Dict[str, Any] = {
        "success": False,
        "requiresTextFollowUp": True,
        "reason": reason,
        "message": message,
    }
    payload.update(extra)
    return payload


_AUTO_CONFIRM_CREATE_WARNING_SITES = {
    "duplicate_code": "duplicate_formation",
    "code_chain_priority": "code_chain_priority",
}
_AUTO_CONFIRM_CREATE_WARNING_TYPES = frozenset(
    warning_type
    for warning_type, site in _AUTO_CONFIRM_CREATE_WARNING_SITES.items()
    if review_flags.review_disposition_for_site(site)
    is review_flags.ReviewDisposition.SEAL
)


def server_warning_confirmation_binding(
    preview: Dict,
) -> Optional[Dict[str, Any]]:
    """Return the CAS fields carried by one complete server warning ticket."""
    if not isinstance(preview, dict):
        return None
    content_version = preview.get("contentVersion")
    batch_id = str(preview.get("batchId") or "").strip()
    warning_digest = str(preview.get("warningDigest") or "").strip().lower()
    warnings = preview.get("warnings")
    warned_count = preview.get("warnedCount")
    conflict_markers = (
        "staleConfirmation",
        "contentVersionConflict",
        "batchStateChanged",
        "uncertain",
    )
    if (
        preview.get("success") is not False
        or preview.get("requiresConfirmation") is not True
        or not batch_id
        or not isinstance(content_version, int)
        or isinstance(content_version, bool)
        or content_version < 0
        or not re.fullmatch(r"[0-9a-f]{64}", warning_digest)
        or not isinstance(warnings, list)
        or (
            warned_count is not None
            and (
                not isinstance(warned_count, int)
                or isinstance(warned_count, bool)
                or warned_count != len(warnings)
            )
        )
        or any(preview.get(marker) for marker in conflict_markers)
        or bool(preview.get("conflicts"))
        or bool(preview.get("failed"))
        or bool(preview.get("failedCount"))
    ):
        return None
    return {
        "confirmed": True,
        "batch_id": batch_id,
        "expected_content_version": content_version,
        "expected_warning_digest": warning_digest,
    }


def create_warning_confirmation_binding(
    preview: Dict,
    arguments: Dict,
) -> Optional[Dict[str, Any]]:
    """Return an exact replay ticket for a clean or informational Create."""
    if not isinstance(preview, dict) or not isinstance(arguments, dict):
        return None
    word = str(arguments.get("word") or "").strip()
    code = str(arguments.get("code") or "").strip().lower()
    action = str(arguments.get("action") or "Create").strip()
    binding = server_warning_confirmation_binding(preview)
    warnings = preview.get("warnings")
    if (
        action != "Create"
        or not word
        or not code
        or binding is None
    ):
        return None
    for warning in warnings:
        if not isinstance(warning, dict):
            return None
        warning_type = str(warning.get("warningType") or "").strip()
        if warning_type not in _AUTO_CONFIRM_CREATE_WARNING_TYPES:
            return None
        item = warning.get("item")
        source = item if isinstance(item, dict) else warning
        warning_word = str(source.get("word") or "").strip()
        warning_code = str(source.get("code") or "").strip().lower()
        warning_action = str(source.get("action") or "Create").strip()
        if (
            warning_word != word
            or warning_code != code
            or warning_action != "Create"
        ):
            return None
    return binding


def batch_warning_confirmation_binding(
    preview: Dict,
    arguments: Dict,
) -> Optional[Dict[str, Any]]:
    """Return an exact replay ticket for a bound clean/informational batch."""
    if not isinstance(arguments, dict):
        return None
    binding = server_warning_confirmation_binding(preview)
    items = arguments.get("items")
    if binding is None or not isinstance(items, list) or not items:
        return None
    exact_items: set[Tuple[str, str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            return None
        action = str(item.get("action") or "Create").strip()
        word = str(item.get("word") or "").strip()
        code = str(item.get("code") or "").strip().lower()
        identity = (action, word, code)
        if action != "Create" or not word or not code or identity in exact_items:
            return None
        exact_items.add(identity)
    for warning in preview.get("warnings") or []:
        if not isinstance(warning, dict):
            return None
        warning_type = str(warning.get("warningType") or "").strip()
        if warning_type not in _AUTO_CONFIRM_CREATE_WARNING_TYPES:
            return None
        item = warning.get("item")
        source = item if isinstance(item, dict) else warning
        warning_identity = (
            str(source.get("action") or "Create").strip(),
            str(source.get("word") or "").strip(),
            str(source.get("code") or "").strip().lower(),
        )
        if warning_identity not in exact_items:
            return None
    return binding


def front_insert_batch_warning_confirmation_binding(
    preview: Dict,
    authorization_arguments: Dict,
    execution_route: ToolExecutionRoute,
) -> Optional[Dict[str, Any]]:
    """Bind the narrow same-code front insert already named by the user.

    Only the destination occupant may be bumped automatically. A later entry
    in the same weight chain is a real additional displacement, even when the
    +1 cascade makes it mechanically necessary, so that wider plan remains an
    explicit-confirmation operation.
    """
    if (
        not isinstance(authorization_arguments, dict)
        or execution_route.tool_name != "keytao_batch_add_to_draft"
        or execution_route.positional_binding is None
    ):
        return None
    binding = server_warning_confirmation_binding(preview)
    positional = execution_route.positional_binding
    newcomer = str(authorization_arguments.get("word") or "").strip()
    code = str(authorization_arguments.get("code") or "").strip().lower()
    action = str(authorization_arguments.get("action") or "Create").strip()
    items = execution_route.arguments.get("items")
    if (
        binding is None
        or action != "Create"
        or not newcomer
        or code != positional.code
        or positional.relation not in _POSITIONAL_CREATE_FRONT_RELATIONS
        or not isinstance(items, list)
        or len(items) != 2
        or len(positional.bumped_entries) != 1
    ):
        return None
    bumped_word, old_weight, new_weight = positional.bumped_entries[0]
    if (
        bumped_word != positional.destination_word
        or not isinstance(old_weight, int)
        or isinstance(old_weight, bool)
        or not isinstance(new_weight, int)
        or isinstance(new_weight, bool)
        or new_weight != old_weight + 1
        or positional.weight != old_weight
    ):
        return None

    create_items = [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("action") or "Create").strip() == "Create"
    ]
    change_items = [
        item for item in items
        if isinstance(item, dict)
        and str(item.get("action") or "Create").strip() == "Change"
    ]
    if len(create_items) != 1 or len(change_items) != 1:
        return None
    create_item = create_items[0]
    change_item = change_items[0]
    if (
        str(create_item.get("word") or "").strip() != newcomer
        or str(create_item.get("code") or "").strip().lower() != positional.code
        or str(create_item.get("type") or "").strip() != positional.phrase_type
        or create_item.get("weight") != positional.weight
        or str(change_item.get("old_word") or "").strip()
        != positional.destination_word
        or str(change_item.get("word") or "").strip()
        != positional.destination_word
        or str(change_item.get("code") or "").strip().lower() != positional.code
        or str(change_item.get("type") or "").strip() != positional.phrase_type
        or change_item.get("weight") != new_weight
    ):
        return None

    for warning in preview.get("warnings") or []:
        if not isinstance(warning, dict):
            return None
        warning_type = str(warning.get("warningType") or "").strip()
        item = warning.get("item")
        source = item if isinstance(item, dict) else warning
        if (
            warning_type not in _AUTO_CONFIRM_CREATE_WARNING_TYPES
            or str(source.get("action") or "Create").strip() != "Create"
            or str(source.get("word") or "").strip() != newcomer
            or str(source.get("code") or "").strip().lower() != positional.code
        ):
            return None
    return binding


def _strip_execution_result_suffix(compact: str) -> str:
    compact = re.sub(r"(?:吗|么|好不好|行不行|可不可以|可以吗|好吗|行吗)$", "", compact)
    return re.sub(
        r"(?:(?:并|并且|然后|再|完成后|处理完后|操作完后)?"
        r"(?:告诉我|回复我|通知我)(?:一下)?(?:处理)?(?:结果)?"
        r"|(?:并|并且|然后|再)?(?:告诉我|回复我|通知我)(?:一下)?)$",
        "",
        compact,
    )


def _explicit_submit_command_matches(compact: str) -> bool:
    compact = _strip_execution_result_suffix(compact)
    prefix = (
        r"(?:请|麻烦|帮我|给我|现在|立即|直接|确认|那就|可以|就|我要|我想|替我|为我|"
        r"能不能|可不可以|能否|可否|可以帮我|可以请你)*"
    )
    target = r"(?:(?:当前|这个|我的)?(?:草稿|批次))"
    action = r"(?:提交|提审|送审)(?:审核)?"
    polite = r"(?:一下)?(?:吧|啦|了)?"
    return bool(
        re.fullmatch(rf"{prefix}(?:{action}(?:一下)?(?:{target})?|(?:把|将)?{target}{action}|发起审核){polite}", compact)
    )


def explicit_combined_add_submit_item(message: str) -> Optional[Dict[str, str]]:
    """Return the one literal add authorized together with same-turn submit."""
    if not message_authorizes_mutation(message):
        return None
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    match = re.fullmatch(
        r"(?P<add>.+?)\s*(?:并|并且|然后|再)\s*"
        r"(?:提交|提审|送审)(?:审核)?(?:当前)?(?:草稿|批次)?"
        r"(?:一下)?(?:吧|啦|了)?\s*",
        source,
    )
    if match is None:
        return None
    clause = _parse_complete_add_clause(match.group("add"))
    if clause is None or not clause.code:
        return None
    return {
        "action": "Create",
        "word": clause.word,
        "code": clause.code,
    }


def explicit_complete_add_item(message: str) -> Optional[Dict[str, object]]:
    """Return one closed word+code add, with optional same-turn submit."""
    combined = explicit_combined_add_submit_item(message)
    if combined is not None:
        return {**combined, "submitAfter": True}
    if not message_authorizes_mutation(message):
        return None
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    clauses = tuple(
        part.strip()
        for part in _COMMAND_CLAUSE_SPLIT_RE.split(source)
        if part.strip()
    )
    if (
        len(clauses) >= 2
        and all(
            (
                _SAME_CODE_ADD_TAIL_RE.fullmatch(re.sub(r"\s+", "", part))
                or _NO_SHIFT_DUPLICATE_TAIL_RE.fullmatch(
                    re.sub(r"\s+", "", part)
                )
            )
            is not None
            for part in clauses[1:]
        )
    ):
        clause = _parse_complete_add_clause(clauses[0])
    else:
        clause = _parse_complete_add_clause(source)
    if clause is None or not clause.code:
        return None
    return {
        "action": "Create",
        "word": clause.word,
        "code": clause.code,
        "submitAfter": False,
    }


def explicit_shift_modified_add_item(message: str) -> Optional[Dict[str, object]]:
    """Return one closed word+code add whose trailing policy requests shifting."""
    parsed = parse_eviction_modified_add(message)
    if parsed is not None and parsed.code:
        return {
            "action": "Create",
            "word": parsed.word,
            "code": parsed.code,
            "submitAfter": False,
        }
    if not message_authorizes_mutation(message):
        return None
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    clauses = tuple(
        part.strip()
        for part in _COMMAND_CLAUSE_SPLIT_RE.split(source)
        if part.strip()
    )
    if len(clauses) < 2 or not all(
        _POSITIVE_SHIFT_TAIL_RE.fullmatch(re.sub(r"\s+", "", part))
        is not None
        for part in clauses[1:]
    ):
        return None
    clause = _parse_complete_add_clause(clauses[0])
    if clause is None or not clause.code:
        return None
    return {
        "action": "Create",
        "word": clause.word,
        "code": clause.code,
        "submitAfter": False,
    }


def unnamed_eviction_modified_add_item(
    message: str,
) -> Optional[dict[str, object]]:
    """Return trusted add operands when the requested eviction omits its occupant."""
    if not message_authorizes_mutation(message):
        return None
    source = _LEADING_MENTION_RE.sub(
        "", trusted_mutation_source(message), count=1
    ).strip()
    source = _EVICTION_ADD_TRAILING_FILLER_RE.sub("", source).strip()
    source = source.rstrip("。.!！").strip()
    match = _UNNAMED_EVICTION_MODIFIED_ADD_RE.fullmatch(source)
    if match is None:
        return None
    return {
        "action": "Create",
        "word": match.group("word").strip(),
        "code": match.group("code").strip().lower(),
        "submitAfter": False,
    }


def _has_unnamed_eviction_modified_add(message: str) -> bool:
    """Recognize an add whose requested eviction omits the live occupant."""
    return unnamed_eviction_modified_add_item(message) is not None


def parsed_operation_kinds(message: str) -> frozenset[str]:
    """Return only operation kinds closed by the current user message.

    This deliberately models compound-operation closure, not tool authority.
    It lets remediation compare the operation it proposes with the operation
    the user actually asked for, so an add-and-evict request cannot degrade to
    a bare add (and an add-and-submit request cannot degrade to add-only).
    """
    if parse_eviction_modified_add(message) is not None:
        return frozenset({"add", "evict"})
    if (
        explicit_shift_modified_add_item(message) is not None
        or _has_unnamed_eviction_modified_add(message)
    ):
        return frozenset({"add", "evict"})
    if explicit_combined_add_submit_item(message) is not None:
        return frozenset({"add", "submit"})
    if explicit_complete_add_item(message) is not None:
        return frozenset({"add"})
    return frozenset()


def suggestion_preserves_expressed_operation(
    user_message: str,
    suggested_command: str,
) -> bool:
    """Reject a parsed remediation that silently drops an operation kind."""
    required = parsed_operation_kinds(user_message)
    # This closure guard protects the inseparable add-and-evict operation.
    # Other compound flows can have a truthful partial success (for example,
    # add succeeded and submit failed), where suggesting only the unfinished
    # operation is correct and must remain available.
    if "evict" not in required:
        return True
    proposed = parsed_operation_kinds(suggested_command)
    return required.issubset(proposed)


def _explicit_recall_command_matches(compact: str) -> bool:
    compact = _strip_execution_result_suffix(compact)
    prefix = (
        r"(?:请|麻烦|帮我|给我|现在|立即|直接|确认|那就|可以|就|我要|我想|替我|为我|"
        r"能不能|可不可以|能否|可否|可以帮我|可以请你)*"
    )
    scope = r"(?:(?:最近|上次|刚才|刚刚|刚)(?:一次|的)?)?"
    recall = (
        rf"(?:(?:撤回|撤销|召回|回退)(?:"
        rf"{scope}(?:提交|提审|送审|审核|批次)?|"
        rf"{scope}(?:提交|提审|送审)(?:的)?(?:批次|草稿(?:批次)?))"
        rf"|取消{scope}(?:提审|送审)"
        rf"|(?:最近|上次|刚才|刚刚|刚)(?:那次|一次|的)?"
        rf"(?:提交|提审|送审)(?:的)?(?:批次|草稿(?:批次)?)?(?:撤回|撤销|召回|回退))"
    )
    return bool(re.fullmatch(rf"{prefix}{recall}(?:一下)?(?:吧|啦|了)?", compact))


def _extract_explicit_phrase_type(message: str) -> Optional[str]:
    for hint, phrase_type in _TYPE_HINTS:
        if hint in message:
            return phrase_type
    return None


def _extract_phrase_type_for_target(message: str, target: str) -> Optional[str]:
    """Resolve an explicit type only from the target's own clause."""
    spans = _exact_target_spans(message, target)
    if not spans:
        return None
    for target_start, target_end in spans:
        clause_start = 0
        clause_end = len(message)
        for boundary in _CLAUSE_BOUNDARY_RE.finditer(message):
            if boundary.end() <= target_start:
                clause_start = boundary.end()
                continue
            if boundary.start() >= target_end:
                clause_end = boundary.start()
                break
        candidates: List[tuple[int, int, str]] = []
        for hint, phrase_type in _TYPE_HINTS:
            start = clause_start
            while True:
                index = message.find(hint, start, clause_end)
                if index < 0:
                    break
                hint_end = index + len(hint)
                if hint_end <= target_start:
                    distance = target_start - hint_end
                elif index >= target_end:
                    distance = index - target_end
                else:
                    distance = 0
                candidates.append((distance, -len(hint), phrase_type))
                start = index + len(hint)
        if candidates:
            minimum = min(
                (distance, negative_length)
                for distance, negative_length, _phrase_type in candidates
            )
            nearest = {
                phrase_type
                for distance, negative_length, phrase_type in candidates
                if (distance, negative_length) == minimum
            }
            if minimum[0] <= 24 and len(nearest) == 1:
                return next(iter(nearest))
    return None


def _is_word_protected(message: str, word: str) -> bool:
    escaped_word = re.escape(word)
    return bool(
        re.search(escaped_word + r".{0,8}" + _PROTECTED_WORD_RE, message)
        or re.search(_PROTECTED_WORD_RE + r".{0,8}" + escaped_word, message)
    )


def _quoted_target_spans(message: str, target: str) -> List[tuple[int, int]]:
    """Return only the occurrences the user explicitly cited as an entry."""
    if not target:
        return []
    spans: List[tuple[int, int]] = []
    for opening, closing in (("「", "」"), ("“", "”"), ("‘", "’"), ('"', '"'), ("'", "'")):
        quoted = f"{opening}{target}{closing}"
        start = 0
        while True:
            index = message.find(quoted, start)
            if index < 0:
                break
            spans.append((index + len(opening), index + len(opening) + len(target)))
            start = index + len(quoted)
    return sorted(set(spans))


def _has_protection_outside_target(message: str, target: str) -> bool:
    """Ignore only the protection word the user cited as the entry itself.

    A quoted 「保留」 is the entry being moved; a bare "保留原编码" in the same
    message is still the user protecting something and must keep blocking.
    """
    spans = _quoted_target_spans(message, target)
    for match in re.finditer(_PROTECTED_WORD_RE, message):
        if any(
            match.start() < end and start < match.end()
            for start, end in spans
        ):
            continue
        return True
    return False


def _action_match_is_negated(
    message: str,
    match_start: int,
    clause_start: int,
) -> bool:
    prefix = message[max(clause_start, match_start - 10):match_start]
    return bool(
        re.search(
            r"(?:不要|别|不|无需|不用|禁止|不得|请勿|不予|严禁|不许|不可|不能|切勿|拒绝|莫)"
            r"(?:再|真的)?\s*$",
            prefix,
        )
    )


def is_han(character: str) -> bool:
    if not character or len(character) != 1:
        return False
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x323AF
    )


_is_han = is_han


def _exact_target_spans(message: str, target: str) -> List[tuple[int, int]]:
    """Return occurrences that represent a complete user-written target."""
    if not target:
        return []
    if re.fullmatch(r"[A-Za-z0-9_-]+", target):
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_-]){re.escape(target)}(?![A-Za-z0-9_-])"
        )
        return [match.span() for match in pattern.finditer(message)]

    quoted_patterns = (
        f"「{target}」", f"“{target}”", f"‘{target}’",
        f'"{target}"', f"'{target}'",
    )
    spans: List[tuple[int, int]] = []
    for quoted in quoted_patterns:
        start = 0
        while True:
            index = message.find(quoted, start)
            if index < 0:
                break
            offset = 1
            spans.append((index + offset, index + offset + len(target)))
            start = index + len(quoted)

    start = 0
    while True:
        index = message.find(target, start)
        if index < 0:
            break
        end = index + len(target)
        before = message[:index]
        after = message[end:]
        left_char = before[-1:] or ""
        right_char = after[:1] or ""
        left_ok = (
            not left_char
            or not _is_han(left_char)
            or left_char in "和与及、把将"
            or any(before.endswith(prefix) for prefix in _WORD_LEFT_PREFIXES)
        )
        right_ok = (
            not right_char
            or not _is_han(right_char)
            or any(after.startswith(suffix) for suffix in _WORD_RIGHT_SUFFIXES)
            or re.match(
                r"的\s*[A-Za-z]{1,12}\s*(?:编码|代码)",
                after,
            ) is not None
        )
        if left_ok and right_ok:
            spans.append((index, end))
        start = index + 1
    return sorted(set(spans))


def _contains_exact_target(message: str, target: str) -> bool:
    return bool(_exact_target_spans(message, target))


def _action_is_bound_to_target(message: str, target: str, action: str) -> bool:
    """Require the nearest action in the same clause to match this target."""
    if action not in _ACTION_TOKENS:
        return False
    for target_start, target_end in _exact_target_spans(message, target):
        clause_start = 0
        clause_end = len(message)
        for boundary in _CLAUSE_BOUNDARY_RE.finditer(message):
            if boundary.end() <= target_start:
                clause_start = boundary.end()
                continue
            if boundary.start() >= target_end:
                clause_end = boundary.start()
                break
        matches: List[tuple[int, str, bool]] = []
        for label, pattern in _ACTION_TOKENS.items():
            for match in pattern.finditer(message, clause_start, clause_end):
                if match.end() <= target_start:
                    distance = target_start - match.end()
                elif match.start() >= target_end:
                    distance = match.start() - target_end
                else:
                    # The token is part of the target itself ("删除"/"保留" are
                    # legitimate dictionary entries).  A word cannot be its own
                    # verb, so it must not win the nearest-action vote.
                    continue
                matches.append((
                    distance,
                    label,
                    _action_match_is_negated(message, match.start(), clause_start),
                ))
        if not matches:
            continue
        minimum = min(distance for distance, _label, _negated in matches)
        nearest = [
            (label, negated)
            for distance, label, negated in matches
            if distance == minimum
        ]
        if any(negated for _label, negated in nearest):
            continue
        nearest_labels = {
            label for label, _negated in nearest
        }
        if minimum <= 24 and nearest_labels == {action}:
            return True
    return False


def _clause_bounds(message: str, start: int, end: int) -> tuple[int, int]:
    clause_start = 0
    clause_end = len(message)
    for boundary in _CLAUSE_BOUNDARY_RE.finditer(message):
        if boundary.end() <= start:
            clause_start = boundary.end()
            continue
        if boundary.start() >= end:
            clause_end = boundary.start()
            break
    return clause_start, clause_end


def _span_distance(left: tuple[int, int], right: tuple[int, int]) -> int:
    if left[1] <= right[0]:
        return right[0] - left[1]
    if right[1] <= left[0]:
        return left[0] - right[1]
    return 0


_NON_CODE_ASCII_TOKENS = frozenset({
    "css", "csssingle", "single", "phrase", "supplement", "symbol",
    "link", "english", "create", "change", "delete", "confirmed",
    "true", "false",
})


def _explicit_code_spans(
    message: str,
    clause_start: int,
    clause_end: int,
    target_span: tuple[int, int],
) -> List[tuple[str, tuple[int, int]]]:
    tokens: List[tuple[str, tuple[int, int]]] = []
    for match in re.finditer(r"(?<![A-Za-z])[A-Za-z]{1,12}(?![A-Za-z])", message):
        span = match.span()
        value = match.group(0)
        if span[0] < clause_start or span[1] > clause_end:
            continue
        # Only a token that overlaps the target is part of the target.  A code
        # written immediately next to it ("顺延：吃席 wkxk") is the whole point
        # of the instruction and must stay bindable.
        if span[0] < target_span[1] and target_span[0] < span[1]:
            continue
        if value.lower() in _NON_CODE_ASCII_TOKENS:
            continue
        tokens.append((value, span))
    return tokens


def _code_is_bound_to_target(
    message: str,
    target: str,
    code: str,
    trusted_codes: frozenset[str],
) -> bool:
    """Bind an explicit code by proximity, or use an unopposed read capability."""
    if not code:
        return True
    code_is_explicit = _contains_exact_target(message, code)
    for target_span in _exact_target_spans(message, target):
        clause_start, clause_end = _clause_bounds(message, *target_span)
        tokens = _explicit_code_spans(
            message,
            clause_start,
            clause_end,
            target_span,
        )
        if code_is_explicit:
            distances = [
                (_span_distance(target_span, span), value)
                for value, span in tokens
            ]
            if not distances:
                continue
            minimum = min(distance for distance, _value in distances)
            nearest = {
                value for distance, value in distances if distance == minimum
            }
            if nearest == {code}:
                return True
            continue
        if code in trusted_codes and not tokens:
            return True
    return False


def _target_clause_has_explicit_code_token(message: str, target: str) -> bool:
    """Report whether the target clause already supplies any code candidate."""
    for target_span in _exact_target_spans(message, target):
        clause_start, clause_end = _clause_bounds(message, *target_span)
        if _explicit_code_spans(
            message,
            clause_start,
            clause_end,
            target_span,
        ):
            return True
    return False


def _create_clause_names_second_target(
    message: str,
    word: str,
    code: str,
) -> bool:
    """Reject one Create call when its literal clause names another target."""
    if not word or not code:
        return False
    spans = _exact_target_spans(message, word)
    if not spans:
        return False
    other_word = r"[\u3400-\u9fffA-Za-z0-9_-]{1,32}"
    separator = r"(?:和|与|及|、)"
    for span in spans:
        clause_start, clause_end = _clause_bounds(message, *span)
        clause = message[clause_start:clause_end]
        if (
            re.search(
                rf"{re.escape(word)}\s*{separator}\s*{other_word}.{{0,24}}"
                rf"{re.escape(code)}(?![A-Za-z])",
                clause,
                re.IGNORECASE,
            )
            or re.search(
                rf"{other_word}\s*{separator}\s*{re.escape(word)}.{{0,24}}"
                rf"{re.escape(code)}(?![A-Za-z])",
                clause,
                re.IGNORECASE,
            )
        ):
            return True
    return False


def _create_clause_names_other_action(message: str, word: str) -> bool:
    """Keep one Create authorization from absorbing another action."""
    competing = re.compile(
        rf"(?:{_CHANGE_VERB_RE.pattern}|{_DELETE_VERB_RE.pattern}|"
        rf"{_RECALL_VERB_RE.pattern}|{_WEIGHT_ADJUST_VERB_RE.pattern})"
    )
    source = str(message or "")
    target_spans = _exact_target_spans(source, word)
    for match in competing.finditer(source):
        if any(
            match.start() < target_end and target_start < match.end()
            for target_start, target_end in target_spans
        ):
            continue
        clause_start, _clause_end = _clause_bounds(
            source,
            match.start(),
            match.end(),
        )
        if _action_match_is_negated(source, match.start(), clause_start):
            continue
        return True
    return False


def _server_knows_positional_entry(
    context: ToolContext,
    target: str,
) -> bool:
    if not target:
        return False
    if target in (context.trusted_draft_words_by_id or {}).values():
        return True
    if any(
        word == target
        for word, _code in (context.trusted_phrase_types_by_key or {})
    ):
        return True
    return any(
        str(item.get("word") or "").strip() == target
        for item in (context.trusted_draft_items_by_id or {}).values()
        if isinstance(item, dict)
    )


def _positional_create_order(
    entries: Tuple[Tuple[str, int], ...],
    word: str,
    destination_word: str,
    relation: str,
    base_weight: int,
) -> Tuple[
    Optional[int],
    Tuple[str, ...],
    Tuple[Tuple[str, int, int], ...],
]:
    """Plan an exact same-code ordering without ever going below type base."""
    # Ordering authority: keytao-next/lib/services/batchPriorityOrderWarnings.ts
    # lines 30-34 and 73-82 sort by ascending weight and name index + 1
    # as the entry behind the current one. Lower weights therefore rank first.
    normalized: List[Tuple[str, int]] = []
    seen_entries: set[Tuple[str, int]] = set()
    for entry_word, entry_weight in entries:
        clean_word = str(entry_word or "").strip()
        if (
            not clean_word
            or not isinstance(entry_weight, int)
            or isinstance(entry_weight, bool)
            or entry_weight < base_weight
        ):
            return None, (), ()
        entry = (clean_word, entry_weight)
        if entry not in seen_entries:
            normalized.append(entry)
            seen_entries.add(entry)
    if not normalized:
        return None, (), ()
    weights = [entry_weight for _entry_word, entry_weight in normalized]
    if len(set(weights)) != len(weights):
        return None, (), ()
    normalized.sort(key=lambda item: item[1])
    destinations = [
        index
        for index, (entry_word, _entry_weight) in enumerate(normalized)
        if entry_word == destination_word
    ]
    if len(destinations) != 1:
        return None, (), ()
    destination_index = destinations[0]
    destination_weight = normalized[destination_index][1]
    if relation in _POSITIONAL_CREATE_FRONT_RELATIONS:
        requested_weight = destination_weight
        insert_index = destination_index
        bumped_entries = tuple(
            (entry_word, entry_weight, entry_weight + 1)
            for entry_word, entry_weight in normalized
            if entry_weight >= destination_weight
        )
    elif relation in _POSITIONAL_CREATE_BACK_RELATIONS:
        next_weight = (
            normalized[destination_index + 1][1]
            if destination_index + 1 < len(normalized)
            else None
        )
        requested_weight = destination_weight + 1
        insert_index = destination_index + 1
        if next_weight is not None and requested_weight >= next_weight:
            bumped_entries = tuple(
                (entry_word, entry_weight, entry_weight + 1)
                for entry_word, entry_weight in normalized
                if entry_weight > destination_weight
            )
        else:
            bumped_entries = ()
    else:
        return None, (), ()
    resulting = [entry_word for entry_word, _entry_weight in normalized]
    resulting.insert(insert_index, word)
    return requested_weight, tuple(resulting), bumped_entries


def _positional_message_explicitly_labels_code(
    message: str,
    word: str,
    target_code: str,
) -> bool:
    return bool(
        word
        and target_code
        and re.search(
            rf"{re.escape(word)}\s*的(?:编码|代码)\s*"
            rf"{_POSITIONAL_COMMAND_VERB_PATTERN}\s*"
            rf"{re.escape(target_code)}(?:\s|$|[。.!！?？])",
            message,
        )
    )


def _positional_phrase_type(
    arguments: Dict,
    context: ToolContext,
    word: str,
    code: str,
    destination_word: str,
) -> str:
    """Resolve one server-backed type for a same-code weight chain."""
    explicit = str(arguments.get("type") or "").strip()
    if explicit in _PHRASE_TYPES:
        return explicit
    reviewed = (context.trusted_reviewed_items_by_key or {}).get((word, code))
    reviewed_type = str((reviewed or {}).get("type") or "").strip()
    if reviewed_type in _PHRASE_TYPES:
        return reviewed_type
    destination_types = (
        context.trusted_phrase_types_by_key or {}
    ).get((destination_word, code), frozenset())
    normalized = {value for value in destination_types if value in _PHRASE_TYPES}
    return next(iter(normalized)) if len(normalized) == 1 else "Phrase"


def _same_type_positional_entries(
    entries: Tuple[Tuple[str, int], ...],
    code: str,
    phrase_type: str,
    context: ToolContext,
) -> Tuple[Tuple[str, int], ...]:
    """Keep only entries proven to belong to this type; retain unknown legacy data."""
    selected: List[Tuple[str, int]] = []
    for entry_word, entry_weight in entries:
        known_types = (
            context.trusted_phrase_types_by_key or {}
        ).get((entry_word, code), frozenset())
        normalized = {value for value in known_types if value in _PHRASE_TYPES}
        if not normalized or normalized == {phrase_type}:
            selected.append((entry_word, entry_weight))
    return tuple(selected)


def _pending_positional_create_binding(
    message: str,
    arguments: Dict,
    context: ToolContext,
) -> Optional[_PositionalCreateBinding]:
    """Authorize one create call from an exact live candidate conjunction."""
    capability = context.pending_candidate
    if capability is None or not capability.state_matches:
        return None

    operands = _positional_create_operands(message)
    if operands is None:
        pending_command = parse_pending_positional_add(
            context.current_message or message
        )
        if pending_command is not None:
            operands = (
                capability.word,
                pending_command.destination_word,
                pending_command.relation,
            )
    if operands is None:
        return None
    subject, destination_word, relation = operands
    word = str(arguments.get("word") or "").strip()
    code = str(arguments.get("code") or "").strip().lower()
    action = str(arguments.get("action") or "Create").strip()
    old_word = str(arguments.get("old_word") or "").strip()

    if (
        action != "Create"
        or old_word
        or not word
        or subject != word
        or word != capability.word
    ):
        return None

    candidates = dict(capability.candidates)
    if (
        len(candidates) != len(capability.candidates)
        or code not in candidates
        or candidates[code] is not True
    ):
        return None

    occupied_words = dict(capability.occupied_words)
    destination_codes = [
        candidate_code
        for candidate_code, words in capability.occupied_words
        if destination_word in words
    ]
    if (
        len(occupied_words) != len(capability.occupied_words)
        or destination_codes != [code]
    ):
        return None

    if relation not in {"前面", "后面", "之前", "之后", "前", "后"}:
        return None

    raw_entries = tuple(
        (entry_word, entry_weight)
        for entry_code, entry_word, entry_weight in capability.entries
        if entry_code == code
    )
    phrase_type = _positional_phrase_type(
        arguments, context, word, code, destination_word
    )
    entries = _same_type_positional_entries(
        raw_entries, code, phrase_type, context
    )
    weight, resulting_words, bumped_entries = _positional_create_order(
        entries,
        word,
        destination_word,
        relation,
        _PHRASE_TYPE_BASE_WEIGHTS[phrase_type],
    )

    return _PositionalCreateBinding(
        code=code,
        destination_word=destination_word,
        relation=relation,
        phrase_type=phrase_type,
        weight=weight,
        resulting_words=resulting_words,
        bumped_entries=bumped_entries,
    )


def _eviction_modified_create_binding(
    message: str,
    arguments: Dict,
    context: ToolContext,
) -> Optional[_PositionalCreateBinding]:
    """Bind an eviction add only to the occupant read from its target code."""
    parsed = parse_eviction_modified_add(context.current_message or message)
    if parsed is None:
        return None
    word = str(arguments.get("word") or "").strip()
    code = str(arguments.get("code") or "").strip().lower()
    action = str(arguments.get("action") or "Create").strip()
    resolved_codes = [
        slot_code
        for slot_code, occupied in (
            (context.trusted_candidate_slots_by_word or {}).get(word, ())
        )
        if (
            occupied is True
            and sum(
                entry_word == parsed.named_occupant
                for entry_word, _entry_weight in (
                    (context.trusted_entries_by_code or {}).get(slot_code, ())
                )
            ) == 1
        )
    ]
    target_code = parsed.code or (
        resolved_codes[0] if len(resolved_codes) == 1 else ""
    )
    if (
        action != "Create"
        or arguments.get("old_word")
        or word != parsed.word
        or not target_code
        or code != target_code
        or (word, code) not in (context.trusted_reviewed_items_by_key or {})
    ):
        return None

    slots = (context.trusted_candidate_slots_by_word or {}).get(word, ())
    matching_slots = [
        occupied for slot_code, occupied in slots if slot_code == target_code
    ]
    entries = (context.trusted_entries_by_code or {}).get(target_code, ())
    if (
        matching_slots != [True]
        or sum(
            entry_word == parsed.named_occupant
            for entry_word, _entry_weight in entries
        ) != 1
    ):
        return None

    destination_word = parsed.named_occupant
    phrase_type = _positional_phrase_type(
        arguments,
        context,
        word,
        code,
        destination_word,
    )
    same_type_entries = _same_type_positional_entries(
        entries,
        code,
        phrase_type,
        context,
    )
    weight, resulting_words, bumped_entries = _positional_create_order(
        same_type_entries,
        word,
        destination_word,
        "前面",
        _PHRASE_TYPE_BASE_WEIGHTS[phrase_type],
    )
    return _PositionalCreateBinding(
        code=code,
        destination_word=destination_word,
        relation="前面",
        phrase_type=phrase_type,
        weight=weight,
        resulting_words=resulting_words,
        bumped_entries=bumped_entries,
    )


def _pending_create_is_bound(
    message: str,
    arguments: Dict,
    context: ToolContext,
) -> bool:
    """Bind an add to a candidate preserved in a live server snapshot."""
    capability = context.pending_candidate
    if capability is None or not capability.state_matches:
        return False
    word = str(arguments.get("word") or "").strip()
    code = str(arguments.get("code") or "").strip().lower()
    action = str(arguments.get("action") or "Create").strip()
    old_word = str(arguments.get("old_word") or "").strip()
    candidates = dict(capability.candidates)
    return bool(
        action == "Create"
        and not old_word
        and word
        and word == capability.word
        and _contains_exact_target(message, word)
        and _action_is_bound_to_target(message, word, "Create")
        and not _is_word_protected(message, word)
        and len(candidates) == len(capability.candidates)
        and code in candidates
    )


def _pending_batch_selected_items(
    message: str,
    context: ToolContext,
) -> Optional[Tuple[Tuple[str, str, str], ...]]:
    """Resolve an exact multi-selection against one live server snapshot."""
    capability = context.pending_candidate
    if capability is None or not capability.state_matches:
        return None
    selection = parse_pending_candidate_selection(message)
    if selection is None:
        return None
    candidates = dict(capability.candidates)
    if len(candidates) != len(capability.candidates):
        return None
    if selection.indices:
        if (
            len(set(selection.indices)) != len(selection.indices)
            or any(
                not 1 <= index <= len(capability.candidates)
                for index in selection.indices
            )
        ):
            return None
        codes = tuple(
            capability.candidates[index - 1][0]
            for index in selection.indices
        )
    else:
        if (
            len(set(selection.codes)) != len(selection.codes)
            or any(code not in candidates for code in selection.codes)
        ):
            return None
        codes = selection.codes
    return tuple(("Create", capability.word, code) for code in codes)


def _pending_batch_items_match_selection(
    items: Any,
    selected_items: Optional[Tuple[Tuple[str, str, str], ...]],
) -> bool:
    if selected_items is None or not isinstance(items, list):
        return False
    normalized: List[Tuple[str, str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            return False
        action = str(item.get("action") or "Create").strip()
        word = str(item.get("word") or "").strip()
        code = str(item.get("code") or "").strip().lower()
        if action != "Create" or not word or not code or item.get("old_word"):
            return False
        normalized.append((action, word, code))
    return (
        len(normalized) == len(selected_items)
        and set(normalized) == set(selected_items)
    )


def _positional_destination_operand_is_exact(
    message: str,
    destination_word: str,
) -> bool:
    """Require the parsed destination to be the current command's exact Y."""
    operands = _positional_create_operands(message)
    return bool(
        operands is not None
        and destination_word
        and operands[1] == destination_word
    )


def _destination_derived_positional_create_binding(
    message: str,
    arguments: Dict,
    context: ToolContext,
) -> Optional[_PositionalCreateBinding]:
    """Bind one create to a unique destination entry read in this turn."""
    binding_message, _marker_found = _normalize_positional_same_code_markers(
        message
    )
    operands = _positional_create_operands(binding_message)
    if operands is None:
        return None
    subject, destination_word, relation = operands
    word = str(arguments.get("word") or "").strip()
    code = str(arguments.get("code") or "").strip().lower()
    action = str(arguments.get("action") or "Create").strip()
    old_word = str(arguments.get("old_word") or "").strip()
    destination_codes = (
        context.trusted_word_lookup_codes_by_word or {}
    ).get(destination_word, frozenset())
    if (
        action != "Create"
        or old_word
        or not word
        or subject != word
        or not _contains_exact_target(binding_message, word)
        or not destination_word
        or not _positional_destination_operand_is_exact(
            binding_message,
            destination_word,
        )
        or len(destination_codes) != 1
        or code not in destination_codes
        or relation not in {
            "前面", "后面", "之前", "之后", "前", "后",
        }
    ):
        return None
    phrase_type = _positional_phrase_type(
        arguments, context, word, code, destination_word
    )
    entries = _same_type_positional_entries(
        (context.trusted_entries_by_code or {}).get(code, ()),
        code,
        phrase_type,
        context,
    )
    weight, resulting_words, bumped_entries = _positional_create_order(
        entries,
        word,
        destination_word,
        relation,
        _PHRASE_TYPE_BASE_WEIGHTS[phrase_type],
    )
    return _PositionalCreateBinding(
        code=code,
        destination_word=destination_word,
        relation=relation,
        phrase_type=phrase_type,
        weight=weight,
        resulting_words=resulting_words,
        bumped_entries=bumped_entries,
    )


def _served_candidate_slots(
    context: ToolContext,
    word: str,
) -> Tuple[Tuple[str, bool], ...]:
    """Return one ordered, occupancy-checked candidate chain for ``word``."""
    capability = context.pending_candidate
    if (
        capability is not None
        and capability.state_matches
        and capability.word == word
    ):
        raw_slots = capability.candidates
    else:
        raw_slots = (context.trusted_candidate_slots_by_word or {}).get(
            word,
            (),
        )
    normalized: List[Tuple[str, bool]] = []
    seen: set[str] = set()
    for raw_code, occupied in raw_slots:
        code = str(raw_code or "").strip().lower()
        if (
            not re.fullmatch(_POSITIONAL_REORDER_CODE_PATTERN, code)
            or not isinstance(occupied, bool)
            or code in seen
        ):
            return ()
        normalized.append((code, occupied))
        seen.add(code)
    return tuple(normalized)


def _next_free_served_candidate(
    context: ToolContext,
    word: str,
    current_code: str,
) -> Tuple[str, Tuple[Tuple[str, bool], ...]]:
    slots = _served_candidate_slots(context, word)
    codes = [code for code, _occupied in slots]
    if current_code not in codes:
        return "", slots
    current_index = codes.index(current_code)
    if not slots[current_index][1]:
        return "", slots
    for code, occupied in slots[current_index + 1:]:
        if not occupied:
            return code, slots
    return "", slots


def _positional_destination_is_bound(
    message: str,
    word: str,
    target_code: str,
    context: ToolContext,
) -> bool:
    """Require provenance for every destination in positional syntax.

    Bare ASCII is not evidence that a token is a KeyTao code.  Positional
    commands therefore need a candidate code returned by a read tool for the
    moved word.  A named destination additionally needs either explicit quotes
    or a server-read entry capability.  Legacy ``顺延`` commands keep their
    existing binding contract and never enter this helper.
    """
    parsed = _positional_destination_from_command(message)
    raw_destination = _raw_positional_destination_from_command(message)
    if parsed is None and raw_destination is None:
        return True
    if parsed is None:
        return False

    trusted_codes = context.trusted_codes_by_word or {}
    word_codes = trusted_codes.get(word, frozenset())
    if not re.fullmatch(_POSITIONAL_REORDER_CODE_PATTERN, target_code):
        return False
    if parsed.kind == "code":
        return bool(
            parsed.target == target_code
            and target_code in word_codes
        )
    if target_code not in word_codes:
        return False
    if parsed.kind == "entry":
        return parsed.quoted or _server_knows_positional_entry(
            context,
            parsed.target,
        )
    return parsed.kind in {"ordinal", "relative"}


def _change_transition_is_bound(message: str, old_word: str, new_word: str) -> bool:
    """Require old_word -> change verb -> new_word within one clause."""
    if not old_word or not new_word:
        return False
    for old_span in _exact_target_spans(message, old_word):
        clause_start, clause_end = _clause_bounds(message, *old_span)
        for new_span in _exact_target_spans(message, new_word):
            if new_span[0] < clause_start or new_span[1] > clause_end:
                continue
            if old_span[1] > new_span[0]:
                continue
            between = message[old_span[1]:new_span[0]]
            if (
                _ACTION_TOKENS["Change"].search(between)
                and not re.search(
                    r"(?:不要|别|不).{0,6}(?:修改|改成|改为|替换|重新编码|顺延)",
                    between,
                )
            ):
                return True
    return False


def _draft_item_reference_is_bound(
    message: str,
    item_id: str,
    words_by_id: Dict[str, str],
    items_by_id: Dict[str, Dict[str, str]],
) -> bool:
    """Bind a derived draft ID to enough current text to disambiguate it."""
    item = items_by_id.get(item_id) or {}
    word = str(item.get("word") or words_by_id.get(item_id) or "").strip()
    if (
        not word
        or not _contains_exact_target(message, word)
        or not _action_is_bound_to_target(message, word, "Delete")
        or _is_word_protected(message, word)
    ):
        return False

    same_word_ids = {
        draft_id
        for draft_id, draft_word in words_by_id.items()
        if draft_word == word
    }
    same_word_ids.update(
        draft_id
        for draft_id, draft_item in items_by_id.items()
        if str(draft_item.get("word") or "").strip() == word
    )
    if len(same_word_ids) <= 1:
        return True

    code = str(item.get("code") or "").strip()
    if not code or not _code_is_bound_to_target(message, word, code, frozenset()):
        return False
    same_code_ids = {
        draft_id
        for draft_id in same_word_ids
        if str((items_by_id.get(draft_id) or {}).get("code") or "").strip() == code
    }
    if len(same_code_ids) <= 1:
        return True

    phrase_type = str(item.get("type") or "").strip()
    explicit_type = _extract_phrase_type_for_target(message, word)
    if not phrase_type or explicit_type != phrase_type:
        return False
    same_type_ids = {
        draft_id
        for draft_id in same_code_ids
        if str((items_by_id.get(draft_id) or {}).get("type") or "").strip()
        == phrase_type
    }
    return len(same_type_ids) <= 1


def _find_code_reassignments(items: object) -> List[Dict[str, str]]:
    if not isinstance(items, list):
        return []

    deletes: Dict[str, set[str]] = {}
    creates: Dict[str, set[str]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        word = item.get("word")
        code = item.get("code")
        action = item.get("action", "Create")
        if not isinstance(word, str) or not isinstance(code, str):
            continue
        if action == "Delete":
            deletes.setdefault(word, set()).add(code)
        elif action == "Create":
            creates.setdefault(word, set()).add(code)

    reassignments: List[Dict[str, str]] = []
    for word, old_codes in deletes.items():
        for new_code in creates.get(word, set()):
            for old_code in old_codes:
                if old_code != new_code:
                    reassignments.append({"word": word, "oldCode": old_code, "newCode": new_code})
    return reassignments

def _draft_clear_ids_bound(
    message: str,
    ids: Any,
    trusted_draft_items: Dict[str, Dict[str, Any]],
) -> bool:
    """Authorize clearing all live draft IDs verified in the same turn."""
    if not isinstance(ids, list) or not ids or not trusted_draft_items:
        return False
    source = trusted_mutation_source(message or "")
    if not source or _QUESTION_RE.search(source) or _NEGATIVE_MODAL_RE.search(source):
        return False
    compact = re.sub(r"\s+", "", source)
    if not _DRAFT_CLEAR_COMMAND_RE.search(compact):
        return False
    requested_ids = {str(item).strip() for item in ids if str(item).strip()}
    if not requested_ids or requested_ids != set(trusted_draft_items.keys()):
        return False
    for draft_id in requested_ids:
        word = str((trusted_draft_items.get(draft_id) or {}).get("word") or "").strip()
        if word and _is_word_protected(source, word):
            return False
    return True


def _draft_keep_only_ids_bound(
    message: str,
    ids: Any,
    trusted_draft_items: Dict[str, Dict[str, Any]],
) -> bool:
    """Authorize removing the exact complement of explicitly named kept draft items."""
    if not isinstance(ids, list) or not ids or not trusted_draft_items:
        return False
    if not _is_explicit_draft_keep_only_command(message):
        return False
    source = trusted_mutation_source(message or "")
    requested_ids = {str(item).strip() for item in ids if str(item).strip()}
    all_ids = set(trusted_draft_items.keys())
    if not requested_ids or not requested_ids.issubset(all_ids):
        return False
    kept_ids = all_ids - requested_ids
    if not kept_ids:
        return False
    # Every kept item must be grounded in the user's message, and no deleted item may be protected.
    for draft_id in kept_ids:
        item = trusted_draft_items.get(draft_id) or {}
        word = str(item.get("word") or "").strip()
        code = str(item.get("code") or "").strip().lower()
        if not (
            (word and _contains_exact_target(source, word))
            or (code and _contains_exact_target(source, code))
        ):
            return False
    for draft_id in requested_ids:
        item = trusted_draft_items.get(draft_id) or {}
        word = str(item.get("word") or "").strip()
        if word and _is_word_protected(source, word):
            return False
    return True


def replace_char_change_items_bound(
    message: str,
    items: Any,
    context: Any,
) -> bool:
    """Authorize AI-planned batch character-replacement Change items grounded in message or lookup."""
    if not isinstance(items, list) or not items:
        return False
    source = trusted_mutation_source(message or "")
    if not source or _QUESTION_RE.search(source) or _NEGATIVE_MODAL_RE.search(source):
        return False
    pairs = [
        (m.group("old"), m.group("new"))
        for m in _REPLACE_CHAR_PAIR_RE.finditer(source)
        if m.group("old") != m.group("new")
    ]
    if not pairs:
        return False
    trusted_entries = getattr(context, "trusted_entries_by_code", None) or {}
    trusted_types = getattr(context, "trusted_phrase_types_by_key", None) or {}
    for old_char, new_char in pairs:
        matched_all = True
        for raw in items:
            if not isinstance(raw, dict):
                matched_all = False
                break
            action = str(raw.get("action") or "Create").strip()
            old_word = str(raw.get("old_word") or "").strip()
            word = str(raw.get("word") or "").strip()
            code = str(raw.get("code") or "").strip().lower()
            if (
                action != "Change"
                or not old_word
                or not word
                or not re.fullmatch(r"[a-z]{1,6}", code)
                or old_char not in old_word
                or word != old_word.replace(old_char, new_char)
                or _is_word_protected(source, old_word)
                or not _contains_exact_target(source, code)
            ):
                matched_all = False
                break
            word_in_msg = _contains_exact_target(source, old_word)
            word_in_lookup = (
                (old_word, code) in trusted_types
                or any(entry_word == old_word for entry_word, _w in trusted_entries.get(code, ()))
            )
            if not (word_in_msg or word_in_lookup):
                matched_all = False
                break
        if matched_all:
            return True
    return False


def dictionary_code_delete_items_bound(
    message: str,
    items: Any,
    context: Any,
) -> bool:
    """Authorize AI-planned dictionary Delete items grounded by same-turn server lookup."""
    if not isinstance(items, list) or not items:
        return False
    source = trusted_mutation_source(message or "")
    if not source or _QUESTION_RE.search(source) or _NEGATIVE_MODAL_RE.search(source):
        return False
    if not _DELETE_VERB_RE.search(source):
        return False
    trusted_types = getattr(context, "trusted_phrase_types_by_key", None) or {}
    for raw in items:
        if not isinstance(raw, dict):
            return False
        action = str(raw.get("action") or "Create").strip()
        word = str(raw.get("word") or "").strip()
        code = str(raw.get("code") or "").strip().lower()
        phrase_type = str(raw.get("type") or "").strip()
        if action != "Delete" or not word or not code or phrase_type not in _PHRASE_TYPES:
            return False
        live_types = trusted_types.get((word, code), frozenset())
        if phrase_type not in live_types:
            return False
        if not (_contains_exact_target(source, code) or _contains_exact_target(source, word)):
            return False
        if _is_word_protected(source, word):
            return False
    return True


def dictionary_recode_batch_items_bound(
    message: str,
    items: Any,
    context: Any,
) -> bool:
    """Authorize AI-planned paired Delete(old_code, live_type)+Create(new_code, live_type) recodes."""
    if not isinstance(items, list) or len(items) < 2 or len(items) % 2 != 0:
        return False
    source = trusted_mutation_source(message or "")
    if not source or _QUESTION_RE.search(source) or _NEGATIVE_MODAL_RE.search(source):
        return False
    if not _SHIFT_TOOL_VERB_RE.search(source):
        return False
    trusted_types = getattr(context, "trusted_phrase_types_by_key", None) or {}
    deletes: Dict[str, List[Tuple[str, str]]] = {}
    creates: Dict[str, List[Tuple[str, str]]] = {}
    for raw in items:
        if not isinstance(raw, dict):
            return False
        action = str(raw.get("action") or "Create").strip()
        word = str(raw.get("word") or "").strip()
        code = str(raw.get("code") or "").strip().lower()
        phrase_type = str(raw.get("type") or "").strip()
        if (
            action not in {"Delete", "Create"}
            or not word
            or not re.fullmatch(r"[a-z]{1,6}", code)
            or phrase_type not in _PHRASE_TYPES
        ):
            return False
        if action == "Delete":
            deletes.setdefault(word, []).append((code, phrase_type))
        else:
            creates.setdefault(word, []).append((code, phrase_type))
    if not deletes or set(deletes) != set(creates):
        return False
    for word, del_pairs in deletes.items():
        cre_pairs = creates.get(word, [])
        if len(del_pairs) != len(cre_pairs) or len(del_pairs) != 1:
            return False
        (old_code, old_type), (new_code, new_type) = del_pairs[0], cre_pairs[0]
        if old_code == new_code or old_type != new_type:
            return False
        if old_type not in trusted_types.get((word, old_code), frozenset()):
            return False
        word_mentioned = (
            _contains_exact_target(source, word)
            if word.isascii()
            else word in source
        )
        if not (word_mentioned or _contains_exact_target(source, old_code)):
            return False
        if not _contains_exact_target(source, new_code):
            return False
        if _is_word_protected(source, word):
            return False
    return True


def _single_entry_recode_shift_bound(
    message: str,
    word: str,
    target_code: str,
    context: Any,
) -> bool:
    """Authorize AI-planned single-word keytao_shift_phrase_code recode when server-verified."""
    if not word or not re.fullmatch(r"[a-z]{1,6}", target_code):
        return False
    source = trusted_mutation_source(message or "")
    if not source or _QUESTION_RE.search(source) or _NEGATIVE_MODAL_RE.search(source):
        return False
    if not _SHIFT_TOOL_VERB_RE.search(source):
        return False
    word_mentioned = (
        _contains_exact_target(source, word)
        if word.isascii()
        else word in source
    )
    if (
        not word_mentioned
        or _is_word_protected(source, word)
        or _has_protection_outside_target(source, word)
    ):
        return False
    if not _contains_exact_target(source, target_code):
        return False
    live_codes = set(
        (getattr(context, "trusted_word_lookup_codes_by_word", None) or {}).get(word, frozenset())
    )
    for (known_word, known_code) in (getattr(context, "trusted_phrase_types_by_key", None) or {}):
        if known_word == word and known_code:
            live_codes.add(known_code)
    if not live_codes or target_code in live_codes:
        return False
    if len(live_codes) == 1:
        return True
    # When a word has multiple live codes, _select_current_phrase picks the shortest/lexicographically-first code.
    # Only allow shift without explicit source_code when the user explicitly named that exact code.
    first_live = sorted(live_codes, key=lambda c: (len(c), c))[0]
    mentioned_live = {c for c in live_codes if _contains_exact_target(source, c)}
    return mentioned_live == {first_live}


def _same_code_reorder_or_swap_bound(
    message: str,
    word: str,
    target_code: str,
    ordered_words: Any,
    expected_codes: Any,
    context: Any,
) -> bool:
    """Authorize AI-planned keytao_shift_phrase_code same-code reorder, swap, or multi-recode."""
    if not word or not re.fullmatch(r"[a-z]{1,6}", target_code):
        return False
    if not isinstance(ordered_words, list) or len(ordered_words) < 2:
        return False
    cleaned_words = [str(w or "").strip() for w in ordered_words]
    if any(not w for w in cleaned_words) or len(set(cleaned_words)) != len(cleaned_words) or cleaned_words[0] != word:
        return False
    source = trusted_mutation_source(message or "")
    if not source or _QUESTION_RE.search(source) or _NEGATIVE_MODAL_RE.search(source):
        return False
    if not _SHIFT_TOOL_VERB_RE.search(source):
        return False
    for item_word in cleaned_words:
        word_mentioned = (
            _contains_exact_target(source, item_word)
            if item_word.isascii()
            else item_word in source
        )
        if not word_mentioned or _is_word_protected(source, item_word):
            return False
    trusted_types = getattr(context, "trusted_phrase_types_by_key", None) or {}
    trusted_entries = getattr(context, "trusted_entries_by_code", None) or {}
    lookup_codes = getattr(context, "trusted_word_lookup_codes_by_word", None) or {}

    # Multi-word explicit target codes: every word must exist in server lookup and every target code in message.
    if expected_codes is not None:
        if not isinstance(expected_codes, list) or len(expected_codes) != len(cleaned_words):
            return False
        cleaned_codes = [str(c or "").strip().lower() for c in expected_codes]
        if any(not re.fullmatch(r"[a-z]{1,6}", c) for c in cleaned_codes):
            return False
        if target_code not in cleaned_codes:
            return False
        for item_word, item_code in zip(cleaned_words, cleaned_codes):
            if not _contains_exact_target(source, item_code):
                return False
            has_live = bool(
                lookup_codes.get(item_word)
                or any(w == item_word for w, _c in trusted_types)
            )
            if not has_live:
                return False
        return True

    # Same-code reorder or two-word swap: every word must be server-verified at target_code (or code-swapped).
    code_entries = {w for w, _weight in trusted_entries.get(target_code, ())}
    all_on_target_code = all(
        item_word in code_entries
        or bool(trusted_types.get((item_word, target_code)))
        or target_code in lookup_codes.get(item_word, frozenset())
        for item_word in cleaned_words
    )
    if all_on_target_code:
        return True
    # Two-word code swap across distinct codes: target_code must be verified on the other word.
    if len(cleaned_words) == 2:
        other_word = cleaned_words[1]
        first_live = bool(lookup_codes.get(word) or any(w == word for w, _c in trusted_types))
        second_on_target = bool(
            other_word in code_entries
            or trusted_types.get((other_word, target_code))
            or target_code in lookup_codes.get(other_word, frozenset())
        )
        if first_live and second_on_target:
            return True
    return False


def cross_category_move_items_bound(
    message: str,
    items: Any,
    context: Any,
) -> bool:
    """Authorize AI-planned paired Delete(old_type)+Create(new_type) category migrations."""
    if not isinstance(items, list) or len(items) < 2 or len(items) % 2 != 0:
        return False
    source = trusted_mutation_source(message or "")
    if not source:
        return False
    mentioned_types = {
        canonical
        for alias, canonical in _TYPE_HINTS
        if re.search(
            rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])"
            if alias.isascii()
            else re.escape(alias),
            source,
            re.IGNORECASE,
        )
    }
    if not mentioned_types:
        return False

    trusted_types = getattr(context, "trusted_phrase_types_by_key", None) or {}
    deletes: Dict[Tuple[str, str], List[str]] = {}
    creates: Dict[Tuple[str, str], List[str]] = {}
    for raw in items:
        if not isinstance(raw, dict):
            return False
        action = str(raw.get("action") or "Create").strip()
        word = str(raw.get("word") or "").strip()
        code = str(raw.get("code") or "").strip().lower()
        phrase_type = str(raw.get("type") or "").strip()
        if (
            action not in {"Delete", "Create"}
            or not word
            or not code
            or phrase_type not in _PHRASE_TYPES
        ):
            return False
        if action == "Delete":
            deletes.setdefault((word, code), []).append(phrase_type)
        else:
            creates.setdefault((word, code), []).append(phrase_type)

    if not deletes or set(deletes) != set(creates):
        return False
    for (word, code), old_types in deletes.items():
        new_types = creates.get((word, code), [])
        if len(old_types) != 1 or len(new_types) != 1:
            return False
        old_type, new_type = old_types[0], new_types[0]
        if old_type == new_type:
            return False
        # Require same-turn server lookup proof for the live source entry and type.
        live_types = trusted_types.get((word, code), frozenset())
        if old_type not in live_types:
            return False
        # Require the user to have named either the code or the word, and the target category.
        if not (_contains_exact_target(source, code) or _contains_exact_target(source, word)):
            return False
        if _is_word_protected(source, word):
            return False
        if new_type not in mentioned_types:
            return False
    return True


def _validate_current_message_binding(
    tool_name: str,
    arguments: Dict,
    context: ToolContext,
) -> Optional[Dict]:
    """Bind model-generated mutation targets to entities in current raw text."""
    from .tools import ToolExecutor

    if parse_entry_displacement(context.current_message or "") is not None:
        return policy_block(
            BLOCK_REASON_BINDING_INCOMPLETE,
            "这条挤掉指令需要先核对现有码位和完整顺延方案。",
            missing=["exactDisplacementPlan"],
        )
    message = _mutation_authorization_view(context.current_message or "")
    code_word_changes = _parse_code_word_changes(context.current_message or "")
    multi_add = _multi_add_authorization_contract(
        context.current_message or ""
    )
    trusted_codes = context.trusted_codes_by_word or {}
    trusted_word_lookup_codes = (
        context.trusted_word_lookup_codes_by_word or {}
    )
    trusted_draft_words = context.trusted_draft_words_by_id or {}
    trusted_draft_items = context.trusted_draft_items_by_id or {}
    compact_message = re.sub(r"[\s，,。.!！?？~～]+", "", message)
    if tool_name == "keytao_submit_batch":
        combined_item = explicit_combined_add_submit_item(
            context.current_message or ""
        )
        same_turn_batches = context.same_turn_write_batch_ids or frozenset()
        submitted_batch = str(arguments.get("batch_id") or "").strip()
        combined_is_bound = bool(
            combined_item is not None
            and len(same_turn_batches) == 1
            and submitted_batch in same_turn_batches
        )
        if not (
            _explicit_submit_command_matches(compact_message)
            or combined_is_bound
        ):
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}提交需要独立提交指令，或绑定到本轮同一条"
                "合并指令刚写入的唯一批次。",
                missing=["submitCommand"],
            )
    if tool_name == "keytao_recall_batch":
        if not _explicit_recall_command_matches(compact_message):
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}撤回只能由本轮明确、独立的撤回指令授权。",
                missing=["recallCommand"],
            )
    if tool_name == "keytao_update_draft_item_weight":
        word = str(arguments.get("word") or "").strip()
        code = str(arguments.get("code") or "").strip().lower()
        weight = arguments.get("weight")
        matching_items = [
            item
            for item in trusted_draft_items.values()
            if isinstance(item, dict)
            and str(item.get("word") or "").strip() == word
            and str(item.get("code") or "").strip().lower() == code
        ]
        value_bound = bool(
            isinstance(weight, int)
            and not isinstance(weight, bool)
            and re.search(rf"(?<!\d){weight}(?!\d)", message)
        )
        item_pair_bound = bool(
            word
            and code
            and re.search(
                rf"[「“]?{re.escape(word)}[」”]?\s*{re.escape(code)}(?![A-Za-z])",
                message,
            )
        )
        if not (
            word
            and code
            and len(matching_items) == 1
            and item_pair_bound
            and value_bound
            and _WEIGHT_ADJUST_VERB_RE.search(message)
            and not _is_word_protected(message, word)
        ):
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}权重调整必须把词条、编码、整数权重与本轮读取到的唯一草稿条目完整绑定。",
                missing=["draftItemWord", "draftItemCode", "weight"],
            )
    if tool_name == "keytao_remove_draft_item":
        pr_id = str(arguments.get("pr_id") or "").strip()
        id_bound = bool(
            pr_id
            and _contains_exact_target(message, pr_id)
            and _action_is_bound_to_target(message, pr_id, "Delete")
            and not _is_word_protected(message, pr_id)
        )
        word_bound = _draft_item_reference_is_bound(
            message,
            pr_id,
            trusted_draft_words,
            trusted_draft_items,
        )
        if (
            not pr_id
            or not (id_bound or word_bound)
        ):
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}删除条目的 ID 或词条未精确出现在用户本轮原始文字中。",
                missing=["draftItemId"],
            )
    if tool_name == "keytao_batch_remove_draft_items":
        ids = arguments.get("ids")
        if _draft_clear_ids_bound(message, ids, trusted_draft_items) or _draft_keep_only_ids_bound(
            message, ids, trusted_draft_items,
        ):
            return None
        missing_ids = [
            str(item) for item in ids or []
            if not (
                (
                    _contains_exact_target(message, str(item))
                    and _action_is_bound_to_target(
                        message,
                        str(item),
                        "Delete",
                    )
                    and not _is_word_protected(message, str(item))
                )
                or (
                    _draft_item_reference_is_bound(
                        message,
                        str(item),
                        trusted_draft_words,
                        trusted_draft_items,
                    )
                )
            )
        ] if isinstance(ids, list) else ["(missing ids)"]
        if missing_ids or not re.search(r"(?:删除|删掉|移除|只保留|仅保留|只留|清空|清理|清掉|清除|删空)", message):
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}批量删除 ID 未全部出现在用户本轮原始文字中。",
                missing=["draftItemId"],
                unboundIds=missing_ids[:12],
            )
    if tool_name == "keytao_create_phrase":
        word = str(arguments.get("word") or "").strip()
        code = str(arguments.get("code") or "").strip()
        action = str(arguments.get("action") or "Create")
        old_word = str(arguments.get("old_word") or "").strip()
        if (
            (action == "Change" and replace_char_change_items_bound(message, [arguments], context))
            or (action == "Delete" and dictionary_code_delete_items_bound(message, [arguments], context))
        ):
            return None
        binding_message, _marker_found = (
            _normalize_positional_same_code_markers(message)
        )
        pending_positional_create = _pending_positional_create_binding(
            message,
            arguments,
            context,
        )
        eviction_positional_create = _eviction_modified_create_binding(
            message,
            arguments,
            context,
        )
        destination_positional_create = (
            _destination_derived_positional_create_binding(
                message,
                arguments,
                context,
            )
        )
        positional_create = (
            pending_positional_create
            or eviction_positional_create
            or destination_positional_create
        )
        if (
            positional_create is not None
            and positional_create.weight is None
            and _positional_same_code_requested(message)
        ):
            return text_follow_up(
                BLOCK_REASON_BINDING_INCOMPLETE,
                render_remediation_reply(
                    "同码链权重不完整，本次未写入"
                ),
                word=word,
                destinationWord=positional_create.destination_word,
                relation=positional_create.relation,
            )
        targets = [word]
        if action == "Change" and old_word:
            targets.append(old_word)
        missing_targets = [
            target for target in targets
            if not target
            or not _contains_exact_target(binding_message, target)
        ]
        create_intent_is_bound = bool(
            action == "Create"
            and not old_word
            and word
            and _contains_exact_target(binding_message, word)
            and _action_is_bound_to_target(
                binding_message,
                word,
                "Create",
            )
            and not _is_word_protected(binding_message, word)
        )
        explicit_create_is_bound = bool(
            create_intent_is_bound
            and code
            and not _create_clause_names_second_target(message, word, code)
            and not _create_clause_names_other_action(message, word)
            and _code_is_bound_to_target(
                message,
                word,
                code,
                frozenset(),
            )
        )
        pending_create_is_bound = _pending_create_is_bound(
            message,
            arguments,
            context,
        )
        create_is_bound = bool(
            explicit_create_is_bound
            or pending_create_is_bound
            or positional_create is not None
        )
        positional_operands = _positional_create_operands(binding_message)
        if (
            action == "Create"
            and not old_word
            and not create_is_bound
            and positional_operands is not None
            and positional_operands[0] == word
            and positional_operands[2] in {
                "前面", "后面", "之前", "之后", "前", "后",
            }
            and _contains_exact_target(binding_message, word)
            and not _is_word_protected(binding_message, word)
        ):
            destination_word = positional_operands[1]
            destination_codes = trusted_word_lookup_codes.get(
                destination_word,
                frozenset(),
            )
            if len(destination_codes) != 1:
                return text_follow_up(
                    (
                        "destination_code_ambiguous"
                        if len(destination_codes) > 1
                        else "code_required"
                    ),
                    (
                        f"“{destination_word}”对应多个编码："
                        f"{'、'.join(sorted(destination_codes))}。"
                        f"请问要把“{word}”加到哪个编码？"
                        if len(destination_codes) > 1
                        else (
                            f"请先调用 keytao_lookup_by_word 查询"
                            f"“{destination_word}”的全部编码，再用查询结果"
                            "重试本次 keytao_create_phrase；"
                            "此阶段不要向用户询问编码。"
                        )
                    ),
                    word=word,
                    destinationWord=destination_word,
                    candidateCodes=sorted(destination_codes),
                    nextAction=(
                        {
                            "type": "ask_user_to_choose_code",
                            "candidateCodes": sorted(destination_codes),
                        }
                        if len(destination_codes) > 1
                        else {
                            "tool": "keytao_lookup_by_word",
                            "arguments": {"word": destination_word},
                            "then": "retry_same_create",
                            "askUserForCode": False,
                        }
                    ),
                )
        if (
            action == "Create"
            and not old_word
            and not create_is_bound
            and create_intent_is_bound
            and not _target_clause_has_explicit_code_token(message, word)
        ):
            return text_follow_up(
                "code_required",
                f"请问要把“{word}”添加到哪个编码？",
                word=word,
            )
        if (
            action == "Create"
            and not create_is_bound
        ) or (action != "Create" and not _code_word_changes_match(
            code_word_changes, [arguments], context,
        ) and (
            missing_targets
            or not _action_is_bound_to_target(message, word, action)
            or any(_is_word_protected(message, target) for target in targets)
            or not _code_is_bound_to_target(
                message,
                word,
                code,
                trusted_codes.get(word, frozenset()),
            )
            or (
                action == "Change"
                and not _change_transition_is_bound(message, old_word, word)
            )
            or (
                action in {"Change", "Delete"}
                and not (
                    _extract_phrase_type_for_target(
                        message,
                        old_word if action == "Change" and old_word else word,
                    )
                    or ToolExecutor._trusted_phrase_type(
                        context,
                        old_word if action == "Change" and old_word else word,
                        code,
                    )
                )
            )
        )):
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}当前操作中的词条或编码"
                "与这条消息不一致。",
                missing=["boundTarget"],
                unboundTargets=missing_targets[:12],
            )
    elif tool_name == "keytao_batch_add_to_draft":
        items = arguments.get("items")
        if not isinstance(items, list) or not items:
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}批量操作缺少可绑定的词条。",
                missing=["items"],
            )
        dictionary_delete = parse_dictionary_delete_command(
            context.current_message or ""
        )
        dictionary_recode = parse_dictionary_recode_command(
            context.current_message or ""
        )
        replace_at_code = parse_replace_at_code(
            context.current_message or ""
        )
        dictionary_delete_is_bound = False
        dictionary_recode_is_bound = False
        replace_at_code_is_bound = False
        cross_category_move_is_bound = cross_category_move_items_bound(
            message, items, context,
        )
        replace_char_is_bound = replace_char_change_items_bound(
            message, items, context,
        )
        dictionary_code_delete_is_bound = dictionary_code_delete_items_bound(
            message, items, context,
        )
        dictionary_recode_batch_is_bound = dictionary_recode_batch_items_bound(
            message, items, context,
        )
        if replace_at_code is not None:
            trusted_type = ToolExecutor._trusted_phrase_type(
                context,
                replace_at_code.old_word,
                replace_at_code.code,
            )
            reviewed_create = (
                context.trusted_reviewed_items_by_key or {}
            ).get((replace_at_code.new_word, replace_at_code.code))
            replace_at_code_is_bound = bool(
                trusted_type
                and isinstance(reviewed_create, dict)
                and str(reviewed_create.get("word") or "").strip()
                == replace_at_code.new_word
                and str(reviewed_create.get("code") or "").strip().lower()
                == replace_at_code.code
                and str(reviewed_create.get("type") or "").strip()
                == trusted_type
                and replace_at_code.code
                in trusted_word_lookup_codes.get(
                    replace_at_code.old_word,
                    frozenset(),
                )
                and replace_at_code_items_match(
                    replace_at_code,
                    items,
                    phrase_type=trusted_type,
                )
            )
            if not replace_at_code_is_bound:
                return policy_block(
                    BLOCK_REASON_BINDING_INCOMPLETE,
                    f"{POLICY_BLOCK_TEMPLATE_PREFIX}替换计划与本轮词条、编码"
                    "或服务端词库记录不一致；整批均未写入。",
                    missing=["exactReplaceAtCodeSet"],
                )
        elif dictionary_recode is not None:
            trusted_type = ToolExecutor._trusted_phrase_type(
                context,
                dictionary_recode.word,
                dictionary_recode.old_code,
            )
            dictionary_recode_is_bound = bool(
                trusted_type
                and dictionary_recode.old_code
                in trusted_word_lookup_codes.get(
                    dictionary_recode.word,
                    frozenset(),
                )
                and dictionary_recode_items_match(
                    dictionary_recode,
                    items,
                    phrase_type=trusted_type,
                )
            )
            if not dictionary_recode_is_bound:
                return policy_block(
                    BLOCK_REASON_BINDING_INCOMPLETE,
                    f"{POLICY_BLOCK_TEMPLATE_PREFIX}改码计划与本轮删除、添加操作数"
                    "或服务端词库记录不一致；整批均未写入。",
                    missing=["exactDictionaryRecodeSet"],
                )
        elif dictionary_delete is not None and len(items) == 1:
            delete_item = items[0] if isinstance(items[0], dict) else {}
            delete_word = str(delete_item.get("word") or "").strip()
            delete_code = str(delete_item.get("code") or "").strip().lower()
            delete_type = str(delete_item.get("type") or "").strip()
            lookup_codes = set(
                trusted_word_lookup_codes.get(
                    dictionary_delete.word,
                    frozenset(),
                )
            )
            lookup_codes.update(
                known_code
                for (known_word, known_code) in (context.trusted_phrase_types_by_key or {})
                if known_word == dictionary_delete.word
            )
            trusted_type = ToolExecutor._trusted_phrase_type(
                context,
                dictionary_delete.word,
                delete_code,
            )
            dictionary_delete_is_bound = bool(
                str(delete_item.get("action") or "Create").strip() == "Delete"
                and delete_word == dictionary_delete.word
                and delete_code in lookup_codes
                and (
                    delete_code == dictionary_delete.code
                    if dictionary_delete.code
                    else len(lookup_codes) == 1
                )
                and trusted_type is not None
                and delete_type == trusted_type
            )
            if not dictionary_delete_is_bound:
                return policy_block(
                    BLOCK_REASON_BINDING_INCOMPLETE,
                    f"{POLICY_BLOCK_TEMPLATE_PREFIX}词库删除目标与本轮服务端记录不一致；"
                    "整批均未写入。",
                    missing=["serverDictionaryTarget"],
                )
        elif dictionary_delete is not None:
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}本轮只授权删除一条词库记录；"
                "整批均未写入。",
                missing=["exactDictionaryDeleteSet"],
            )
        pending_selected_items = _pending_batch_selected_items(
            message,
            context,
        )
        pending_batch_is_bound = _pending_batch_items_match_selection(
            items,
            pending_selected_items,
        )
        if pending_selected_items is not None and not pending_batch_is_bound:
            expected_items = [
                {"action": action, "word": word, "code": code}
                for action, word, code in pending_selected_items
            ]
            expected_labels = "、".join(
                f"「{word}」{code}"
                for _action, word, code in pending_selected_items
            )
            retry = _suggested_command_text(
                "keytao_batch_add_to_draft",
                {"items": expected_items},
            )
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}本次批量写入无法与候选中选中的"
                f"{expected_labels}精确对应；整批均未写入。",
                missing=["exactAuthorizedItemSet"],
                suggestion=(SUGGESTION_MENTION_PREFIX + retry) if retry else "",
            )
        if (
            multi_add is not None
            and not _multi_add_items_match_authorized_set(
                multi_add,
                items,
                trusted_codes,
            )
        ):
            authorized_items = [
                f"{clause.word} {clause.code}".strip()
                for clause in dict.fromkeys(multi_add.clauses)
            ]
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}批量加词工具的完整条目集合必须与用户本轮"
                "逐句授权的条目集合完全一致，不能遗漏、调换编码或夹带未点名条目。",
                missing=["exactAuthorizedItemSet"],
                authorizedItems=authorized_items,
            )
        blocked_items: List[str] = []
        for item in (
            []
            if (
                pending_batch_is_bound
                or dictionary_delete_is_bound
                or dictionary_code_delete_is_bound
                or dictionary_recode_is_bound
                or dictionary_recode_batch_is_bound
                or replace_at_code_is_bound
                or cross_category_move_is_bound
                or replace_char_is_bound
                or _code_word_changes_match(code_word_changes, items, context)
            )
            else items
        ):
            if not isinstance(item, dict):
                blocked_items.append("无效条目")
                continue
            word = str(item.get("word") or "").strip()
            old_word = str(item.get("old_word") or "").strip()
            code = str(item.get("code") or "").strip()
            action = str(item.get("action") or "Create")
            targets = [word]
            if action == "Change" and old_word:
                targets.append(old_word)
            if (
                any(not target or not _contains_exact_target(message, target) for target in targets)
                or not _action_is_bound_to_target(message, word, action)
                or any(_is_word_protected(message, target) for target in targets)
                or not _code_is_bound_to_target(
                    message,
                    word,
                    code,
                    trusted_codes.get(word, frozenset()),
                )
                or (
                    action == "Change"
                    and not _change_transition_is_bound(message, old_word, word)
                )
                or (
                    action in {"Change", "Delete"}
                    and not (
                        _extract_phrase_type_for_target(
                            message,
                            old_word if action == "Change" and old_word else word,
                        )
                        or ToolExecutor._trusted_phrase_type(
                            context,
                            old_word if action == "Change" and old_word else word,
                            code,
                        )
                    )
                )
            ):
                visible_word = (
                    f"「{word}」"
                    if word and _contains_exact_target(message, word)
                    else "未能对应的词条"
                )
                visible_code = (
                    code
                    if code and _contains_exact_target(message, code)
                    else "编码未能对应"
                )
                blocked_items.append(
                    f"{visible_word}（{visible_code}）"
                )
        if blocked_items:
            safe_retry_items = [
                {
                    "action": "Create",
                    "word": str(item.get("word") or "").strip(),
                    "code": str(item.get("code") or "").strip(),
                }
                for item in items
                if isinstance(item, dict)
                and str(item.get("action") or "Create") == "Create"
            ]
            retry = (
                _suggested_command_text(
                    "keytao_batch_add_to_draft",
                    {"items": safe_retry_items},
                )
                if len(safe_retry_items) == len(items)
                and _operands_are_present(message, tool_name, arguments)
                else ""
            )
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"{POLICY_BLOCK_TEMPLATE_PREFIX}无法把以下条目与本轮消息逐项对应："
                + "、".join(blocked_items[:12])
                + "；整批均未写入。请在下一条消息中逐项写全动作、"
                "词条和编码后重试。",
                missing=["boundTarget"],
                unboundItems=blocked_items[:12],
                suggestion=(SUGGESTION_MENTION_PREFIX + retry) if retry else "",
            )
    elif tool_name == "keytao_shift_phrase_code":
        word = str(arguments.get("word") or "").strip()
        target_code = str(arguments.get("target_code") or "").strip()
        raw_message = context.current_message or ""
        entry_plan = parse_entry_move_plan(raw_message)
        if entry_plan is not None:
            expected_words = [move.word for move in entry_plan.moves]
            expected_codes = [move.target_code for move in entry_plan.moves]
            expected_root = min(expected_codes, key=lambda code: (len(code), code))
            lookup_codes = context.trusted_word_lookup_codes_by_word or {}
            plan_bound = bool(
                word == expected_words[0]
                and target_code == expected_root
                and arguments.get("ordered_words") == expected_words
                and arguments.get("listed_words") == expected_words
                and arguments.get("expected_codes") == expected_codes
                and all(lookup_codes.get(item) for item in expected_words)
            )
            if plan_bound:
                return None
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                f"你要同时移动「{'」和「'.join(expected_words)}」，"
                "但收到的操作没有保留两条词的完整去向；本次未移动。",
                missing=["completeMovePlan"],
            )
        existing_move = parse_existing_entry_move(
            raw_message
        )
        existing_move_bound = False
        if (
            existing_move is not None
            and existing_move.word == word
            and existing_move.target_code == target_code
        ):
            target_known = bool(
                (context.trusted_word_lookup_codes_by_word or {}).get(word)
                or any(
                    known_word == word
                    for known_word, _known_code
                    in (context.trusted_phrase_types_by_key or {})
                )
            )
            target_entries = (
                context.trusted_entries_by_code or {}
            ).get(target_code, ())
            occupant_bound = bool(
                not existing_move.named_occupant
                or sum(
                    entry_word == existing_move.named_occupant
                    for entry_word, _entry_weight in target_entries
                ) == 1
            )
            existing_move_bound = target_known and occupant_bound
        # The closed parser already binds the exact complete command. Its
        # destination is a user-selected code for an existing live entry,
        # rather than an inferred positional candidate. The shared planner
        # still validates its reading, occupancy and complete shift chain.
        if existing_move_bound:
            return None
        if _same_code_reorder_or_swap_bound(
            raw_message,
            word,
            target_code,
            arguments.get("ordered_words"),
            arguments.get("expected_codes"),
            context,
        ):
            return None
        if (
            arguments.get("ordered_words") is None
            and arguments.get("expected_codes") is None
            and _single_entry_recode_shift_bound(
                raw_message,
                word,
                target_code,
                context,
            )
        ):
            return None
        lookup_codes = context.trusted_word_lookup_codes_by_word or {}
        swap = parse_entry_swap(raw_message)
        swap_bound = False
        if swap is not None and swap.exchange_codes and word == swap.first_word:
            first_codes = lookup_codes.get(swap.first_word, frozenset())
            second_codes = lookup_codes.get(swap.second_word, frozenset())
            swap_bound = bool(
                len(first_codes) == 1
                and len(second_codes) == 1
                and target_code in second_codes
                and target_code not in first_codes
            )
        indirect = parse_indirect_entry_move(raw_message)
        indirect_bound = False
        if indirect is not None:
            resolved_candidates = {
                candidate_word: codes
                for candidate_word, codes in lookup_codes.items()
                if candidate_word and codes
            }
            indirect_bound = bool(
                target_code == indirect.target_code
                and len(resolved_candidates) == indirect.candidate_count
                and word in resolved_candidates
            )
        if (
            not (swap_bound or indirect_bound)
            and (
                not word
                or not _contains_exact_target(message, word)
                or not _action_is_bound_to_target(message, word, "Change")
                or _is_word_protected(message, word)
                # A protection word anywhere else in the message still stops the
                # shift; one that *is* the entry being moved does not.
                or _has_protection_outside_target(message, word)
                or not (
                    existing_move_bound
                    or _positional_destination_is_bound(
                        message,
                        word,
                        target_code,
                        context,
                    )
                )
                or not _code_is_bound_to_target(
                    message,
                    word,
                    target_code,
                    trusted_codes.get(word, frozenset()),
                )
            )
        ):
            return policy_block(
                BLOCK_REASON_BINDING_INCOMPLETE,
                "看到了位置调整请求，但现有词条、目标编码或占位词"
                "还无法逐项核对；本次未移动。",
                missing=["boundWord", "boundCode"],
            )
    return None
