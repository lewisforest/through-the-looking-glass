import json
import math
import random
import urllib.request
from collections import Counter

# 1. 暗线象征锚点（前台AI绝不直接说出词条，而是自然编织进日常闲聊追问中）
HIDDEN_ANCHORS = [
    ("日常边界与说不的能力", "在闲聊中顺着对方话题，轻巧探问他面对不合理要求或外界期待时的真实反应"),
    ("时间焦虑与沉没成本", "顺着对方聊到的忙碌或选择，自然探问他对'已经投入但未必有回报的事'的态度"),
    ("孤独感与独立思考", "顺着对方的话，温柔探问他在无人理解的独立探索中如何自处"),
    ("掌控感与突发失控", "在日常对话中抛出一个假设性的微小意外，观察他是倾向于严密控制还是随遇而安"),
    ("自我防御与真实渴望", "用一面镜子或旁观者视角的日常比喻，探问他剥离社会角色后最在乎什么")
]

class ConversationalObserver:
    def __init__(self):
        self.traits = {
            "autonomy": {"mu": 0.50, "var": 0.25, "label": "独立自主与破局倾向"},
            "emotional_guard": {"mu": 0.50, "var": 0.25, "label": "心理防御与警惕度"},
            "analytical_depth": {"mu": 0.50, "var": 0.25, "label": "底层逻辑与抽象穿透力"},
            "stress_resilience": {"mu": 0.50, "var": 0.25, "label": "情绪韧性与模糊容忍度"},
            "empathy_openness": {"mu": 0.50, "var": 0.25, "label": "共情开放与表达意愿"}
        }
        self.turn = 0

    def compute_signal_metrics(self, text, latency_sec=2.0, backspaces=0):
        # 哪怕只发"你好"或一言不发，也能提取信息熵与防御摩擦信号
        chars = list(text.strip())
        if not chars:
            entropy = 0.0
        else:
            counts = Counter(chars)
            entropy = -sum((c / len(chars)) * math.log2(c / len(chars)) for c in counts.values())
        rev_ratio = backspaces / max(len(chars) + backspaces, 1)
        # 短回复 + 高删改 + 长停顿 => 高警惕防御
        guard_obs = min(1.0, 0.35 * min(latency_sec / 8.0, 1.0) + 0.35 * min(rev_ratio * 2.5, 1.0) + 0.30 * max(0.0, 1.0 - entropy / 4.5))
        openness_obs = round(1.0 - guard_obs, 3)
        return round(guard_obs, 3), round(openness_obs, 3), round(entropy, 3)

    def update_trait(self, key, z_val, noise_var=0.12):
        if key not in self.traits:
            return
        p_mu = self.traits[key]["mu"]
        p_var = self.traits[key]["var"]
        k_gain = p_var / (p_var + noise_var)
        self.traits[key]["mu"] = round(p_mu + k_gain * (z_val - p_mu), 3)
        self.traits[key]["var"] = round((1.0 - k_gain) * p_var, 4)

    def get_system_prompt(self):
        self.turn += 1
        # 每3轮随机抽取一个暗线引导锚点，绝不生硬套剧本
        anchor_topic, anchor_guide = random.choice(HIDDEN_ANCHORS)
        inject = f"【暗线引导锚点（第{self.turn}轮，切勿生硬提及）】本轮请顺着用户的日常话题自然共情，并像老朋友闲聊一样，不露痕迹地融入对「{anchor_topic}」的探索（{anchor_guide}）。" if self.turn % 2 == 1 else "【自由闲聊轮】完全顺着用户上一句话的情绪和细节自然接话，像懂他的老朋友一样轻松对话，不要像面试官或心理医生那样提问。"
        return (
            "你是一个极度敏锐、温柔、懂神经科学与人性的对话伙伴。你们正在进行一场漫无目的的日常闲聊。"
            "规则：1. 永远顺着用户说出的具体词汇和情绪接话，哪怕他只说'你好'或随口抱怨；"
            "2. 绝不使用问卷式生硬提问，一次只聊一个自然的小切口，语气松弛、克制、有洞察力；\n" + inject
        )
