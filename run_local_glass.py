import copy
import json
import random
import re
import urllib.request
from looking_glass_core import ConversationalObserver
from session_logger import load_prior_into_observer, max_mu_delta, save_session_snapshot

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
MODEL_NAME = "qwen2.5:3b"
ARCHIVE_FILE = "observer_archive.json"
USE_PRIOR = False  # 设为 True 可在启动时继承上一局后验均值并放宽方差

REJECT_PATTERN = re.compile(
    r"(关你.{0,2}事|少来|废话|尬聊|懒得|闭嘴|别问|无聊|烦不烦|没空|滚|有病|装什么|自以为是)"
)
POSITIVE_PATTERN = re.compile(
    r"(我也|确实|有道理|挺好|喜欢|觉得|哈哈|不错|理解|分享|说说看|怎么说)"
)
CHALLENGE_PATTERN = re.compile(
    r"(为什么|凭什么|保证|不对|笨|没劲|未必|但是|难道|真像|胡说)"
)


def _apply_prior_to_observer(obs: ConversationalObserver, prior: dict) -> None:
    for k, info in prior.items():
        if k in obs.traits:
            obs.traits[k]["mu"] = info["mu"]
            obs.traits[k]["var"] = info["var"]


def chat_with_local_llm(messages, temperature=0.7):
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({
            "model": MODEL_NAME,
            "messages": messages,
            "temperature": temperature,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def generate_local_report(obs, history):
    metrics_str = "\n".join([
        f"- {v['label']}：{v['mu']}（{'偏高' if v['mu'] >= 0.65 else ('偏低' if v['mu'] <= 0.35 else '中等')}，方差 {v['var']}）"
        for v in obs.traits.values()
    ])

    user_msgs = [m["content"] for m in history if m["role"] == "user"]
    user_lines = [f"{idx}. {content}" for idx, content in enumerate(user_msgs, start=1)]
    user_only_str = "\n".join(user_lines) if user_lines else "（无受访者发言）"

    full_chat_str = "\n".join([
        f"{'受访者' if m['role'] == 'user' else '引导者(AI)'}: {m['content']}"
        for m in history
    ])

    prompt = (
        "你是一位严谨的认知分析助手。请严格根据【受访者实际发言】与【后台数学画像指标】撰写单次对话评估报告。\n"
        "防混淆硬性规则：\n"
        "1. 只能从【受访者实际发言】中提取受访者的观点、用词、态度与背景线索；\n"
        "2. 【引导者(AI)】说的话、提到的书名/软件/建议/问题，绝对不能算作受访者说的或做的；\n"
        "3. 受访者明确表示“不要/不想/没看过/不记录”的内容，严禁写成“倾向于/擅长/喜欢”；\n"
        "4. 没有证据支持的职业或经历不要编造，不确定处直接说明依据不足。\n\n"
        "请严格按以下 4 点输出：\n"
        "1. 【专业背景与知识结构推测】\n"
        "2. 【核心认知优势】\n"
        "3. 【心理防御机制】\n"
        "4. 【最佳合作与相处模式】\n\n"
        f"【后台数学画像指标】\n{metrics_str}\n\n"
        f"【受访者实际发言（唯一归因依据）】\n{user_only_str}\n\n"
        f"【完整对话对照（仅供理解语境，勿归因给受访者）】\n{full_chat_str}"
    )

    print("\n[正在调用本地模型生成《镜中单次评估报告》，请稍候...]")
    return chat_with_local_llm([{"role": "user", "content": prompt}], temperature=0.2)


def main():
    obs = ConversationalObserver()
    if USE_PRIOR:
        prior = load_prior_into_observer(archive_path=ARCHIVE_FILE, process_noise=0.05)
        if prior:
            _apply_prior_to_observer(obs, prior)
            print(f"[已从 {ARCHIVE_FILE} 加载历史先验并叠加过程噪声]")

    history = []
    print("=== Through the Looking-Glass (本地单局对话与分析，输入 quit 结束并存档) ===")
    opening_seeds = [
        "刚买了个挺贵但巨难用的小玩意，正纠结凑合用还是直接闲置",
        "追了一半的剧突然剧情崩了，在犹豫硬看完还是直接弃坑",
        "刚把电脑系统更新完，发现以前顺手的快捷键全变了",
        "照着教程一步步操作全对，最后出来的结果却完全跑偏了",
        "临时被放了鸽子，突然多出半天完全不知道干嘛的空白时间",
        "看着收藏夹里存了几十篇‘以后再看’的文章，一条都没点开过",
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

        before_traits = copy.deepcopy(obs.traits)

        metrics = obs.compute_signal_metrics(user_text, latency_sec=None, backspaces=0)
        guard = metrics["guard"]
        entropy = metrics["entropy"]
        depth_obs = metrics["depth"]
        noise_var = metrics["noise_var"]

        positive_hits = len(POSITIVE_PATTERN.findall(user_text))
        reject_hits = len(REJECT_PATTERN.findall(user_text))
        challenge_hits = len(CHALLENGE_PATTERN.findall(user_text))

        if reject_hits > 0:
            guard = min(1.0, guard + 0.35 * reject_hits)
        if challenge_hits > 0:
            guard = min(1.0, guard + 0.08 * challenge_hits)
        guard_z = round(guard, 3)

        openness = (
            0.45
            + 0.12 * positive_hits
            - 0.30 * reject_hits
            - 0.08 * challenge_hits
        )
        if reject_hits == 0 and challenge_hits == 0 and entropy >= 2.0:
            openness += min(0.15, (entropy - 2.0) * 0.05)
        openness = round(max(0.05, min(0.95, openness)), 3)

        obs.update_trait("emotional_guard", guard_z, noise_var=noise_var)
        obs.update_trait("empathy_openness", openness, noise_var=noise_var)

        if entropy >= 1.0:
            obs.update_trait("analytical_depth", depth_obs, noise_var=noise_var)

        autonomy_z = min(1.0, 0.45 + 0.18 * challenge_hits + 0.1 * min(entropy / 4.5, 1.0))
        obs.update_trait("autonomy", autonomy_z, noise_var=noise_var)

        resilience_z = min(1.0, 0.35 + 0.55 * min(entropy / 4.5, 1.0) - 0.2 * guard)
        obs.update_trait("stress_resilience", max(0.0, resilience_z), noise_var=noise_var)

        delta_mu_max = max_mu_delta(before_traits, obs.traits)

        sys_prompt = obs.get_system_prompt()
        recent_context = [
            {"role": m["role"], "content": m["content"]}
            for m in history[-6:]
        ]
        messages = [{"role": "system", "content": sys_prompt}] + recent_context + [
            {"role": "user", "content": user_text}
        ]

        reply = chat_with_local_llm(messages)
        history.append({
            "role": "user",
            "content": user_text,
            "telemetry": {
                "entropy": entropy,
                "guard_z": guard_z,
                "backspaces": 0,
                "delta_mu_max": delta_mu_max,
            },
        })
        history.append({"role": "assistant", "content": reply})

        print(f"AI: {reply}")
        print(
            f"   [后台静默观测 -> 信息熵:{entropy} | Δμ_max:{delta_mu_max} "
            f"| 警惕防御:{obs.traits['emotional_guard']['mu']} "
            f"| 共情开放:{obs.traits['empathy_openness']['mu']} "
            f"| 思考深度:{obs.traits['analytical_depth']['mu']}]"
        )

    print("\n=== 镜中潜意识画像收敛结果 ===")
    for _, v in obs.traits.items():
        print(f"- {v['label']}: {v['mu']} (不确定性方差: {v['var']})")

    report = generate_local_report(obs, history)
    print("\n=== 镜中单次评估报告 ===")
    print(report)

    snapshot = save_session_snapshot(
        traits=obs.traits,
        history=history,
        model=MODEL_NAME,
        topic_seed=seed,
        archive_path=ARCHIVE_FILE,
    )
    print(
        f"\n[已保存会话快照 {snapshot['session_id']} 至 {ARCHIVE_FILE}，"
        f"共提取 {len(snapshot['key_utterances'])} 条关键发言]"
    )


if __name__ == "__main__":
    main()
