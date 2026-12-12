from datetime import datetime, timezone
import json
import math
from pathlib import Path
import urllib.request

DEFAULT_ARCHIVE_PATH = "observer_archive.json"
DEFAULT_LONGITUDINAL_PATH = "observer_longitudinal.json"
DEFAULT_PROMPT_PATH = "longitudinal_prompt.txt"
DEFAULT_MAX_VAR = 0.25

TRAIT_LABELS = {
    "autonomy": "独立自主与破局倾向",
    "emotional_guard": "心理防御与警惕度",
    "analytical_depth": "底层逻辑与抽象穿透力",
    "stress_resilience": "情绪韧性与模糊容忍度",
    "empathy_openness": "共情开放与表达意愿",
}


def _empty_archive() -> dict:
    return {"session_count": 0, "latest_state": {}, "sessions": []}


def _read_archive(archive_path: str) -> dict | None:
    path = Path(archive_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_json(path_str: str, payload: dict) -> None:
    Path(path_str).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _normalize_traits(raw_traits: dict | None, var_delta: float = 0.0, max_var: float = DEFAULT_MAX_VAR) -> dict:
    source = raw_traits or {}
    normalized = {}
    for key, label in TRAIT_LABELS.items():
        item = source.get(key) or {}
        mu = max(0.0, min(1.0, float(item.get("mu", 0.5))))
        raw_var = float(item.get("var", item.get("v", max_var)))
        adj_var = min(max_var, max(0.0, raw_var + var_delta))
        normalized[key] = {
            "label": item.get("label") or label,
            "mu": round(mu, 4),
            "var": round(adj_var, 4),
        }
    return normalized


def _classify_level(mean_mu: float) -> str:
    if mean_mu >= 0.65:
        return "偏高"
    if mean_mu <= 0.35:
        return "偏低"
    return "中等"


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

    return {
        "level": _classify_level(mean_mu),
        "stability": stability,
        "note": note,
    }


def max_mu_delta(before_traits: dict, after_traits: dict) -> float:
    max_diff = 0.0
    for key, after_info in (after_traits or {}).items():
        before_info = (before_traits or {}).get(key)
        if before_info is not None:
            diff = abs(float(after_info.get("mu", 0.5)) - float(before_info.get("mu", 0.5)))
            if diff > max_diff:
                max_diff = diff
    return round(max_diff, 4)


def load_prior_into_observer(
    archive_path: str = DEFAULT_ARCHIVE_PATH,
    process_noise: float = 0.05,
    max_var: float = DEFAULT_MAX_VAR,
) -> dict | None:
    archive = _read_archive(archive_path)
    if not archive or not archive.get("latest_state"):
        return None
    return _normalize_traits(archive["latest_state"], var_delta=process_noise, max_var=max_var)


def _text_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    total = len(text)
    ent = sum(-(count / total) * math.log2(count / total) for count in freq.values())
    return round(max(0.0, ent), 3)


def select_key_utterances(history: list[dict], top_k: int = 4) -> list[dict]:
    scored = []
    for idx, msg in enumerate(history or [], start=1):
        if msg.get("role") != "user":
            continue
        text = (msg.get("content") or "").strip()
        if not text:
            continue
        tel = msg.get("telemetry") or {}
        ent = float(tel.get("entropy", _text_entropy(text)))
        dmu = float(tel.get("delta_mu_max", 0.0))
        guard_z = float(tel.get("guard_z", 0.0))
        score = round(0.45 * min(ent / 4.5, 1.0) + 0.40 * min(dmu / 0.15, 1.0) + 0.15 * guard_z, 4)
        scored.append({
            "turn_index": idx,
            "score": score,
            "text": text,
            "entropy": round(ent, 3),
            "delta_mu_max": round(dmu, 4),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def analyze_longitudinal_archive(archive: dict) -> dict:
    sessions = archive.get("sessions") or []
    trait_keys = list(TRAIT_LABELS.keys())
    per_trait_mus = {k: [] for k in trait_keys}

    for sess in sessions:
        state = sess.get("converged_state") or {}
        for k in trait_keys:
            per_trait_mus[k].append(float((state.get(k) or {}).get("mu", 0.5)))

    trait_analysis = {}
    for k in trait_keys:
        vals = per_trait_mus[k]
        if not vals:
            continue
        mean_mu = round(sum(vals) / len(vals), 4)
        min_mu = min(vals)
        max_mu = max(vals)
        range_mu = round(max_mu - min_mu, 4)
        trait_analysis[k] = {
            "label": TRAIT_LABELS[k],
            "mean_mu": mean_mu,
            "min_mu": min_mu,
            "max_mu": max_mu,
            "range_mu": range_mu,
            **_classify_stability(range_mu, mean_mu),
        }

    session_deltas = []
    for i, sess in enumerate(sessions):
        curr_traits = sess.get("converged_state") or {}
        prev_traits = (sessions[i - 1].get("converged_state") or {}) if i > 0 else None
        mu_shift_from_prev = {
            k: (round(float((curr_traits.get(k) or {}).get("mu", 0.5)) - float((prev_traits.get(k) or {}).get("mu", 0.5)), 4)
                if prev_traits is not None else None)
            for k in trait_keys
        }
        session_deltas.append({
            "session_id": sess.get("session_id"),
            "model": sess.get("model"),
            "topic_seed": sess.get("topic_seed"),
            "turn_count": sess.get("turn_count"),
            "mu_shift_from_prev": mu_shift_from_prev,
            "key_utterances": sess.get("key_utterances") or [],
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
        "latest_state": archive.get("latest_state") or {},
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
            for q in (item.get("key_utterances") or [])
        ) or "    * （无高分关键原话）"
        shift_str = (
            ", ".join(f"{k}:{v:+g}" for k, v in (item.get("mu_shift_from_prev") or {}).items() if v is not None)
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


def refresh_longitudinal_outputs(
    archive: dict,
    longitudinal_path: str = DEFAULT_LONGITUDINAL_PATH,
    prompt_path: str = DEFAULT_PROMPT_PATH,
) -> dict:
    analysis = analyze_longitudinal_archive(archive)
    _write_json(longitudinal_path, analysis)
    Path(prompt_path).write_text(build_longitudinal_report_prompt(archive), encoding="utf-8")
    return analysis


def save_session_snapshot(
    traits: dict,
    history: list[dict],
    model: str = "local-model",
    topic_seed: str = "",
    archive_path: str = DEFAULT_ARCHIVE_PATH,
) -> dict:
    archive = _read_archive(archive_path) or _empty_archive()
    sessions = archive.get("sessions") or []
    converged_state = _normalize_traits(traits, var_delta=0.0)
    safe_history = history or []

    snapshot = {
        "session_id": f"sess_{len(sessions) + 1:03d}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "topic_seed": topic_seed,
        "turn_count": sum(1 for m in safe_history if m.get("role") == "user"),
        "converged_state": converged_state,
        "key_utterances": select_key_utterances(safe_history, top_k=4),
        "history": safe_history,
    }

    sessions.append(snapshot)
    archive["sessions"] = sessions
    archive["session_count"] = len(sessions)
    archive["latest_state"] = converged_state

    _write_json(archive_path, archive)
    refresh_longitudinal_outputs(archive)
    return snapshot

OLLAMA_CHAT_URL = "http://localhost:11434/v1/chat/completions"
DEFAULT_LOCAL_MODEL = "qwen2.5:3b"
DEFAULT_REPORT_PATH = "longitudinal_report.txt"


def generate_local_longitudinal_report(
    prompt_text: str,
    model: str = DEFAULT_LOCAL_MODEL,
    api_url: str = OLLAMA_CHAT_URL,
    timeout: int = 45,
) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0.2,
    }).encode("utf-8")

    req = urllib.request.Request(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            return "本地模型未返回有效内容。"
        return ((choices[0].get("message") or {}).get("content") or "").strip()


if __name__ == "__main__":
    archive_data = _read_archive(DEFAULT_ARCHIVE_PATH)
    if not archive_data:
        print(f"未找到 {DEFAULT_ARCHIVE_PATH}，请先运行 run_local_glass.py 生成会话记录。")
    else:
        analysis_data = refresh_longitudinal_outputs(archive_data)
        prompt_text = Path(DEFAULT_PROMPT_PATH).read_text(encoding="utf-8")

        print(
            f"已生成 {DEFAULT_LONGITUDINAL_PATH} 与 {DEFAULT_PROMPT_PATH}"
            f"（共 {analysis_data['session_count']} 个会话）"
        )
        for trait_k, info in analysis_data["trait_analysis"].items():
            print(
                f"  - {info['label']} ({trait_k}): mean={info['mean_mu']} [{info['level']}], "
                f"range={info['range_mu']} ({info['min_mu']} ~ {info['max_mu']}) -> {info['stability']}"
            )

        print("\n[正在调用本地模型生成跨会话纵向观察报告...]")
        try:
            report_text = generate_local_longitudinal_report(prompt_text)
            Path(DEFAULT_REPORT_PATH).write_text(report_text, encoding="utf-8")
            print(f"\n=== 跨会话纵向观察报告（已保存至 {DEFAULT_REPORT_PATH}） ===\n")
            print(report_text)
        except Exception as exc:
            print(f"\n[本地模型调用失败，已保留 {DEFAULT_PROMPT_PATH} 可手动复制分析] 原因：{exc}")
