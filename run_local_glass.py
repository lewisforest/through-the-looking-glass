import json
import urllib.request
from looking_glass_core import ConversationalObserver, HIDDEN_ANCHORS
import random

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
MODEL_NAME = "qwen2.5:3b"

def chat_with_local_llm(messages):
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({"model": MODEL_NAME, "messages": messages, "temperature": 0.7}).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

def generate_local_report(obs, history):
    metrics_str = "\n".join([
        f"- {v['label']}：{'偏高（特征显著）' if v['mu'] >= 0.65 else ('偏低（特征微弱）' if v['mu'] <= 0.35 else '中等（表现均衡）')}"
        for v in obs.traits.values()
    ])
    chat_str = "\n".join([f"{'受访者' if m['role']=='user' else '引导者'}: {m['content']}" for m in history])
    
    prompt = (
        "你是一位资深的认知心理学家与人才评估专家。请根据以下【后台数学画像指标】和【自由闲聊记录】，为受访者写一份简明、犀利、有洞察力的《镜中认知与背景评估报告》。\n"
        "严格禁止把指标名称当成受访者说过的原话引用，必须只引用【对话记录】中受访者实际发出的句子。请严格按以下 4 点输出，不要废话：\n"
        "1. 【专业背景与知识结构推测】（从用词习惯、关注点推测其可能的学科或行业底色）；\n"
        "2. 【核心认知优势】（结合底层逻辑与抽象穿透力分数分析）；\n"
        "3. 【心理防御机制】（结合警惕防御分数与对话态度，分析他如何保护自己）；\n"
        "4. 【最佳合作与相处模式】（给出 2 条具体建议）。\n\n"
        f"【后台数学画像指标】\n{metrics_str}\n\n"
        f"【对话记录】\n{chat_str}"
    )
    print("\n[正在调用本地模型生成《镜中深层评估报告》，请稍候...]")
    return chat_with_local_llm([{"role": "user", "content": prompt}])


def main():
    obs = ConversationalObserver()
    history = []
    print("=== Through the Looking-Glass (本地极简版，输入 quit 查看画像) ===")
    opening_seeds = [
        "刚买了个挺贵但巨难用的小玩意，正纠结凑合用还是直接闲置",
        "追了一半的剧突然剧情崩了，在犹豫硬看完还是直接弃坑",
        "刚发现一个软件的小bug居然挺顺手，在想要不要留着当捷径",
        "照着教程一步步操作全对，最后出来的结果却完全跑偏了",
        "临时被放了鸽子，突然多出半天完全不知道干嘛的空白时间",
        "看着收藏夹里存了几十篇‘以后再看’的文章，一条都没点开过"
    ]
    seed = random.choice(opening_seeds)
    opening_prompt = (
    f"你是一个松弛、说话不绕弯子的朋友。此刻你刚{seed}。"
    "以此为由头随口说一句开场白（25字以内），像平时发微信一样自然，"
    "不抒情、不讲大道理、绝不问'忙不忙'或'有什么可以帮您'。"
    )
    first_msg = chat_with_local_llm([{"role": "user", "content": opening_prompt}])
    history.append({"role": "assistant", "content": first_msg})
    print(f"AI: {first_msg}")

    while True:
        user_text = input("\n你: ").strip()
        if not user_text:
            continue
        if user_text.lower() == "quit":
            break

        # 1. 本地纯数学计算 5 维行为观测信号（零外部依赖）
        guard, openness, entropy = obs.compute_signal_metrics(user_text, latency_sec=2.0, backspaces=0)
        obs.update_trait("emotional_guard", guard)
        obs.update_trait("empathy_openness", openness)
        obs.update_trait("analytical_depth", min(1.0, entropy / 4.2))

        # 独立自主与破局倾向：检测质疑、追问、打破常规的句式（如"为什么/凭什么/保证/笨/不/没劲"）
        challenge_hits = sum(1 for kw in ["为什么", "凭什么", "保证", "不对", "笨", "没劲", "未必", "但是", "难道"] if kw in user_text)
        # 在本地 run_local_glass.py 中增加语义排斥检测
        reject_hits = sum(1 for kw in ["关你屁事", "打扰", "不知趣", "闭嘴", "无聊", "烦", "别问", "滚", "没空"] if kw in user_text)
        if reject_hits > 0:
            guard = min(1.0, guard + 0.35 * reject_hits)
            openness = round(1.0 - guard, 3)
        autonomy_z = min(1.0, 0.45 + 0.18 * challenge_hits + 0.1 * (entropy / 4.5))
        obs.update_trait("autonomy", autonomy_z)

        # 情绪韧性与模糊容忍度：面对AI答非所问或模糊回应时，依然保持高信息熵输出（不敷衍退缩）
        resilience_z = min(1.0, 0.35 + 0.55 * (entropy / 4.5) - 0.2 * guard)
        obs.update_trait("stress_resilience", max(0.0, resilience_z))

        # 2. 给本地 3B 小模型喂“极短句约束 + 暗线锚点”
        anchor_topic, _ = random.choice(HIDDEN_ANCHORS)
        sys_prompt = (
            f"你是一个说话简短、真诚、不啰嗦的朋友。正在和用户微信闲聊。"
            f"严格规则：1. 每次回复必须控制在45字以内；2. 顺着用户的话接一句，然后顺势轻轻问一个关于「{anchor_topic}」的日常小问题；3. 绝对不要说教。"
        )
        messages = [{"role": "system", "content": sys_prompt}] + history[-6:] + [{"role": "user", "content": user_text}]

        reply = chat_with_local_llm(messages)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
        print(f"AI: {reply}")
        print(f"   [后台静默观测 -> 信息熵:{entropy} | 警惕防御:{obs.traits['emotional_guard']['mu']} | 思考深度:{obs.traits['analytical_depth']['mu']}]")

    print("\n=== 镜中潜意识画像收敛结果 ===")
    for k, v in obs.traits.items():
        print(f"- {v['label']}: {v['mu']} (不确定性方差: {v['var']})")

    report = generate_local_report(obs, history)
    print("\n=== 镜中深层背景与认知评估报告 ===")
    print(report)

if __name__ == "__main__":
    main()
