import json
import math
from datetime import datetime, timezone
from pathlib import Path

TRAIT_LABELS = {
    "autonomy": "独立自主与破局倾向",
    "emotional_guard": "心理防御与警惕度",
    "analytical_depth": "底层逻辑与抽象穿透力",
    "stress_resilience": "情绪韧性与模糊容忍度",
    "empathy_openness": "共情开放与表达意愿",
}


def _classify_stability(range_mu: float, mean_mu: float) -> dict:
    if range_mu <= 0.05:
        stability = "高稳态基底"
        note = "跨会话波动极小，更接近相对稳定的基线水平。"
    elif range_mu <= 0.12:
        stability = "中度波动"
        note = "随话题或交互节奏有一定浮动，需结合具体发言语境解读。"
    else:
        stability = "高情景敏感"
        note = "跨会话跳变明显，受当前话题、触发词或交互姿态影响较大。"

    if mean_mu >= 0.65:
        level = "偏高"
    elif mean_mu <= 0.35:
        level = "偏低"
    else:
        level = "中等"

    return {
        "level": level,
        "stability": stability,
        "note": note,
    }


def analyze_longitudinal_archive(archive: dict) -> dict:
    sessions = archive.get("sessions", [])
    trait_keys = list(TRAIT_LABELS.keys())
    per_trait_mus = {k: [] for k in trait_keys}

    for sess in sessions:
        state = sess.get("converged_state", {})
        for k in trait_keys:
            mu = float(state.get(k, {}).get("mu", 0.5))
            per_trait_mus[k].append(mu)

    trait_analysis = {}
    for k in trait_keys:
        vals = per_trait_mus[k]
        if not vals:
            continue
        mean_mu = round(sum(vals) / len(vals), 4)
        min_mu = min(vals)
        max_mu = max(vals)
        range_mu = round(max_mu - min_mu, 4)
        diag = _classify_stability(range_mu, mean_mu)
        trait_analysis[k] = {
            "label": TRAIT_LABELS[k],
            "mean_mu": mean_mu,
            "min_mu": min_mu,
            "max_mu": max_mu,
            "range_mu": range_mu,
            **diag,
        }

    # 逐局对比：计算相对上一局的 mu 变化与关键原话
    session_deltas = []
    for i, sess in enumerate(sessions):
        curr_traits = sess.get("converged_state", {})
        prev_traits = sessions[i - 1].get("converged_state", {}) if i > 0 else None
        mu_shift_from_prev = {}
        for k in trait_keys:
            curr_mu = float(curr_traits.get(k, {}).get("mu", 0.5))
            if prev_traits is not None:
                prev_mu = float(prev_traits.get(k, {}).get("mu", 0.5))
                mu_shift_from_prev[k] = round(curr_mu - prev_mu, 4)
            else:
                mu_shift_from_prev[k] = None

        session_deltas.append({
            "session_id": sess.get("session_id"),
            "model": sess.get("model"),
            "topic_seed": sess.get("topic_seed"),
            "turn_count": sess.get("turn_count"),
            "mu_shift_from_prev": mu_shift_from_prev,
            "key_utterances": sess.get("key_utterances", []),
        })

    models_used = sorted({s.get("model") for s in sessions if s.get("model")})
    limitations = []
    if len(sessions) < 3:
        limitations.append(f"当前仅累计 {len(sessions)} 个会话，跨场景样本量偏少，部分特质仍处于早期收敛阶段。")
    if len(models_used) == 1:
        limitations.append(f"当前全部会话均由单一模型（{models_used[0]}）驱动，可能存在模型引导风格与本地规则计分的共同偏差。")

    return {
        "session_count": len(sessions),
        "models_used": models_used,
        "latest_state": archive.get("latest_state", {}),
        "trait_analysis": trait_analysis,
        "session_deltas": session_deltas,
        "methodological_limitations": limitations,
    }


def build_longitudinal_report_prompt(archive: dict) -> str:
    analysis = analyze_longitudinal_archive(archive)
    trait_lines = [
        (
            f"- {info['label']}（均值 {info['mean_mu']} / {info['level']}，"
            f"区间 {info['min_mu']}~{info['max_mu']}，极差 {info['range_mu']}，"
            f"定性：{info['stability']}——{info['note']}）"
        )
        for info in analysis["trait_analysis"].values()
    ]

    session_blocks = []
    for item in analysis["session_deltas"]:
        quotes = "\n".join(
            f"    * [轮次 {q.get('turn_index')}, 得分 {q.get('score')}] “{q.get('text')}”"
            for q in item.get("key_utterances", [])
        ) or "    * （无高分关键原话）"
        shift_str = (
            ", ".join(f"{k}:{v:+g}" for k, v in item["mu_shift_from_prev"].items() if v is not None)
            or "首局无前序对照"
        )
        session_blocks.append(
            f"会话 {item['session_id']}（模型: {item['model']}，轮数: {item['turn_count']}，开场种子: {item['topic_seed']}）\n"
            f"  较上一局均值变化: {shift_str}\n"
            f"  代表性原话:\n{quotes}"
        )

    limitation_str = "\n".join(f"- {x}" for x in analysis["methodological_limitations"]) or "- 无显著额外限制"

    return (
        "你是一位严谨的纵向认知与交互分析助手。请基于以下【跨会话统计分析】与【各局代表性原话】，"
        "撰写一份比单次对话评估更客观、克制的《跨会话纵向认知分析报告》。\n"
        "分析要求：\n"
        "1. 区分“跨局稳定特征”与“随轮次/话题波动特征”，不要把单局偶然情绪或反问吐槽绝对化为固定人格标签；\n"
        "2. 只能依据【代表性原话】归因，不得把引导者/模型的话或未在原话中出现的经历强加给受访者；\n"
        "3. 明确指出当前数据与规则的局限性，给出客观可信度说明。\n\n"
        "请按以下 4 部分输出：\n"
        "1. 【跨会话稳定特征与波动观察】\n"
        "2. 【局间变化与关键原话对照】\n"
        "3. 【交互姿态与边界特征】\n"
        "4. 【评估局限性与后续抽样建议】\n\n"
        "【五维跨会话统计】\n" + "\n".join(trait_lines) + "\n\n"
        "【逐局轨迹与关键原话】\n" + "\n\n".join(session_blocks) + "\n\n"
        "【已知方法与样本局限】\n" + limitation_str
    )

if __name__ == "__main__":
    archive_file = Path("observer_archive.json")
    if not archive_file.exists():
        print("未找到 observer_archive.json，请先运行 run_local_glass.py 生成会话记录。")
    else:
        archive_data = json.loads(archive_file.read_text(encoding="utf-8"))
        analysis_data = analyze_longitudinal_archive(archive_data)

        Path("observer_longitudinal.json").write_text(
            json.dumps(analysis_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        Path("longitudinal_prompt.txt").write_text(
            build_longitudinal_report_prompt(archive_data),
            encoding="utf-8",
        )

        print(f"已生成 observer_longitudinal.json 与 longitudinal_prompt.txt（共 {analysis_data['session_count']} 个会话）")
        for trait_k, info in analysis_data["trait_analysis"].items():
            print(
                f"  - {info['label']} ({trait_k}): mean={info['mean_mu']} [{info['level']}], "
                f"range={info['range_mu']} ({info['min_mu']} ~ {info['max_mu']}) -> {info['stability']}"
            )