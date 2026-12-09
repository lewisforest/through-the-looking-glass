# 🪞 Through the Looking-Glass
**无剧本日常闲聊与贝叶斯潜空间状态画像引擎**

An unscripted conversational profiling & state-space estimation prototype combining **Ericksonian indirect inquiry**, **keystroke & temporal side-channels**, and **Bayesian belief updating**.

- 🌐 **Live Interactive Demo (Zero-Upload, Ephemeral in Browser RAM):** `https://github.io`
- 🐍 **Local CLI Prototype:** See `looking_glass_core.py` and `run_local_glass.py` for offline testing with local models.

---

## 🔬 Architecture & Modality Boundaries (How It Actually Works)
Unlike rigid questionnaires, this prototype separates **low-level behavioral dynamics** from **high-level semantic inference**:

1. **Physical Side-Channel Sensor ($\text{list}_i = (L_i, n_{\text{backspace}, i}, \Delta t_i, H_i)$):**
   - Directly measures first-keystroke latency, `Backspace` revision ratios, character-level Shannon entropy, and semantic resistance cues in browser memory.
   - **What it actually estimates:** Primarily tracks **Cognitive Guard / Vigilance** (and its inverse, expressive openness) as a real-time signal-to-noise proxy, alongside lightweight heuristic proxies for challenge/autonomy and depth.
2. **Diagonal Bayesian State Tracker:**
   - Treats each conversational turn $i \in \{1, \dots, N\}$ as a noisy observation feeding into 5 parallel 1D conjugate Gaussian filters, shrinking posterior variance ($\sigma_N^2$) as multi-turn evidence accumulates.
3. **LLM Pragmatic & Domain Synthesis (BYOK):**
   - Because physical keystroke metrics alone cannot orthogonally span full personality spaces (e.g., Big Five), the final profiling step fuses the converged Bayesian state vector with the full conversational transcript to infer domain background, defense mechanisms (such as intellectualization), and collaboration fit.

---

## 💡 Usage Tips & Recommended Turns
- **Optimal Session Length (~12–15 Turns):** Short 3–5 turn chats capture situational snapshots; **12–15 turns** allow multiple orthogonal conversational anchors to perturb the dialogue so posterior variances converge and surface lexical noise cancels out.
- **Model & Cost Flexibility (BYOK):** Higher-reasoning flagship LLMs yield deeper metaphorical resonance and sharper executive assessments. Adjust session length based on your own API rate limits and token budget.

---

## 🤝 Collaboration & Contact
Open for computational psychology, gamified HR assessment, and behavioral state-space modeling collaborations.  
欢迎计算心理学、游戏化人才测评及行为状态空间建模合作，如有需求请通过 **GitHub Issues** 联系作者。
