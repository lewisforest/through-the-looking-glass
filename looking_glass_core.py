import json
import math
import random
import urllib.request
from collections import Counter

# 改造后的暗线锚点：用具体生活微场景替代抽象心理术语，防止 3B 模型说出“心理医生套话”
HIDDEN_ANCHORS = [
    ("日常边界与说不的能力",
        "顺着话题聊一个具体小忙（比如朋友临时找你帮忙写个东西或跑腿，但你手头正忙），随口问他是硬着头皮答应还是直接推掉"
    ),
    ( "时间焦虑与沉没成本",
        "顺着话题提一嘴‘买错东西/看烂片/做一半发现方向不对’，随口问他是习惯及时止损直接扔，还是总想再抢救一下"
    ),
    ("孤独感与独立思考",
        "顺着话题聊到‘做决定或琢磨事’，随口问他是喜欢找人商量凑热闹，还是更习惯自己一个人闷头理清楚"
    ),
    ("掌控感与突发失控",
        "顺着话题假设一个日常小意外（比如出门前计划全打乱、或者软件突然崩溃没保存），随口问他第一反应是烦躁重排还是无所谓随缘"
    ),
    ("自我防御与真实渴望",
        "顺着话题聊到‘难得彻底没人管、也不用应付任何人的半天假期’，随口问他最想干点啥真正让自己爽的事"
    )
]

def _clamp(val, lo=0.0, hi=1.0):
    return max(lo, min(hi, val))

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

    def compute_signal_metrics(self, text, latency_sec=None, backspaces=0):
        chars = list(text.strip())
        n_chars = len(chars)

        if n_chars == 0:
            entropy = 0.0
        else:
            counts = Counter(chars)
            raw_h = -sum((c / n_chars) * math.log2(c / n_chars) for c in counts.values())
            entropy = max(0.0, round(raw_h, 3))

        # 1. 思考深度观测：融合字符熵与句长饱和，减少中文短句过快触顶
        length_factor = 1.0 - math.exp(-n_chars / 25.0)
        depth_obs = _clamp(0.65 * (entropy / 4.2) + 0.35 * length_factor)

        # 2. 防御与开放观测：有真实交互计时/删改则计入，否则只看极短敷衍信号
        short_brush_off = 0.25 if (0 < n_chars <= 2 and entropy < 1.0) else 0.0
        lat_term = 0.35 * _clamp((latency_sec or 0.0) / 8.0) if latency_sec is not None else 0.0
        rev_ratio = backspaces / max(n_chars + backspaces, 1)
        rev_term = 0.35 * _clamp(rev_ratio * 2.5) if backspaces > 0 else 0.0

        guard_obs = _clamp(lat_term + rev_term + short_brush_off)
        openness_obs = round(1.0 - guard_obs, 3)

        # 3. 动态观测噪声：低熵/极短输入提高噪声方差，抑制单轮极端波动
        noise_var = round(0.10 + 0.80 * max(0.0, 1.0 - entropy / 4.0), 4)

        return {
            "guard": round(guard_obs, 3),
            "openness": openness_obs,
            "depth": round(depth_obs, 3),
            "entropy": entropy,
            "noise_var": noise_var,
        }

    def update_trait(self, key, z_val, noise_var=0.15):
        if key not in self.traits:
            return
        p_mu = self.traits[key]["mu"]
        p_var = self.traits[key]["var"]
        k_gain = p_var / (p_var + max(noise_var, 1e-6))
        self.traits[key]["mu"] = round(_clamp(p_mu + k_gain * (z_val - p_mu)), 3)
        self.traits[key]["var"] = round((1.0 - k_gain) * p_var, 4)

    def get_system_prompt(self, anchors=None):
        self.turn += 1
        pool = anchors or HIDDEN_ANCHORS

        # 奇数轮轻带一个具体生活切口，偶数轮纯顺着上一句接话
        if self.turn % 2 == 1 and pool:
            _, anchor_guide = random.choice(pool)
            task_hint = f"顺着用户的话接一句，再自然带出一个小切口：{anchor_guide}。"
        else:
            task_hint = "完全顺着用户上一句话接话，语气松弛，不要查户口或讲大道理。"

        return (
            "你是一个说话简短、不绕弯子的朋友，正在和用户微信聊天。\n"
            "要求：每次回复尽量控制在40字以内；一次只聊一个点；不装深沉，不说教。\n"
            f"{task_hint}"
        )
