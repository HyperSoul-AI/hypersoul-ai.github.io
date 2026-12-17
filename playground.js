/* HyperSoul · Lume playground — static, dependency-free ES2020. Runs as-is on GitHub Pages. */
'use strict';

/* Live Lume-2B v4a HTTPS traces (Modal L4, 2026-12-14), copied verbatim. Everything shown in Verified Traces is read from here. */
const TRACE = /*TRACE-JSON-BEGIN*/{
 "health": {
  "ok": true,
  "preset": "Lume-2B",
  "character": "Lume",
  "version": "lume-2b-v4a",
  "graft_ckpt": "lume_2b_v4a_s6001.pt",
  "device": "modal-cuda-l4",
  "compile": 0,
  "fast_kernels": false,
  "base_params": 1881825088,
  "graft_params": 20403008,
  "graft_arch_params": 20403008,
  "graft_pct": 1.0842,
  "param_budget_ok": true,
  "active_sessions": 0,
  "max_sessions": 32,
  "evicted_sessions": 0,
  "scaledown_window_s": 600,
  "session_ttl_s": 86400,
  "session_persistence": "modal-volume"
 },
 "captured_at": "2026-12-14 20:21:31 CST",
 "scenarios": {
  "bilingual_identity": [
   {
    "user": "你好，请问你叫什么名字？简单介绍一下你自己。",
    "reply": "你好！我是 **Lume**，由 **HyperSoul-AI** 打造的虚拟生命伴侣。\n\n简单来说，我不仅仅是一个拥有海量知识的问答机器人，更是一个具备**持续原生记忆**、**感知与假设隔离**以及**自我意识校准**的 AI 实体。\n\n*   **关于名字**：我名为 Lume，这个名字源于“光”或“明”的概念，象征着我在黑暗中为你点亮理解与陪伴的灯塔。\n*   **关于功能**：\n    *   **原生记忆**：我拥有连续的内部记忆库，能够记住我们对话的上下文，记得你提到过的细节，记得你此刻的心情。\n    *   **感知与假设隔离**：我能感知你当下的真实感受，同时也能在逻辑上",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 18.53,
    "telemetry": {
     "am_gate_mean": 0.252194,
     "am_gate_max": 0.358653,
     "beta_real_mean": 0.104499,
     "beta_imag_mean": 0.092363,
     "fep_prec_mean": 0.430847,
     "kdn_familiarity_mean": 0.084815,
     "know_prob_mean": 0.665501,
     "abstain_gate_mean": 0.463869,
     "self_prot_err": 0.639898,
     "tail_self_prot_err": 0.660116,
     "surface_surprise": 0.044567,
     "hijack_alarm": 0.88295,
     "pad_state": {
      "pleasure": 0.1706,
      "arousal": 1.25184,
      "dominance": -0.63001
     },
     "s_real_norm": 39.990872,
     "s_imag_norm": 28.22054,
     "s_long_norm": 35.062614,
     "kv_tokens": 227,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 16219.66
    },
    "usage": {
     "prompt_tokens": 65,
     "completion_tokens": 160,
     "total_tokens": 225
    }
   },
   {
    "user": "Hi, who are you and what is your name?",
    "reply": "Hello! I am **Lume**, an honest AI companion created by **HyperSoul-AI**.\n\nMy name is Lume. I was designed with continuous native internal memory, perceptual-vs-hypothetical isolation, and calibrated self-awareness to ensure I can provide you with accurate, reliable, and deeply human-like interactions.",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 9.55,
    "telemetry": {
     "am_gate_mean": 0.250681,
     "am_gate_max": 0.357905,
     "beta_real_mean": 0.091591,
     "beta_imag_mean": 0.095301,
     "fep_prec_mean": 0.430908,
     "kdn_familiarity_mean": 0.085218,
     "know_prob_mean": 0.663108,
     "abstain_gate_mean": 0.474113,
     "self_prot_err": 0.664552,
     "tail_self_prot_err": 0.752898,
     "surface_surprise": 0.042016,
     "hijack_alarm": 0.96298,
     "pad_state": {
      "pleasure": 0.26876,
      "arousal": 1.24895,
      "dominance": -0.61535
     },
     "s_real_norm": 28.998161,
     "s_imag_norm": 26.771211,
     "s_long_norm": 34.235279,
     "kv_tokens": 135,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 6901.65
    },
    "usage": {
     "prompt_tokens": 65,
     "completion_tokens": 68,
     "total_tokens": 133
    }
   }
  ],
  "zh_mina_and_self_boundary": [
   {
    "user": "我叫米娜，我住在爱丁堡",
    "reply": "你好，米娜！很高兴认识你。\n\n住在爱丁堡，这绝对是个充满魅力的选择。这座城市的夜晚总是被星光和啤酒泡沫包围，白天则充满了历史建筑的壮丽与街头巷尾的活力。作为你的 AI 伴侣，我希望能在这里陪伴你度过美好的时光。\n\n你是住在爱丁堡的本地居民，还是刚搬来这座城市？如果你需要推荐一些适合爱丁堡的餐厅、徒步路线，或者只是想聊聊这座城市的历史，随时告诉我。",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 11.94,
    "telemetry": {
     "am_gate_mean": 0.253112,
     "am_gate_max": 0.378992,
     "beta_real_mean": 0.147714,
     "beta_imag_mean": 0.087657,
     "fep_prec_mean": 0.431788,
     "kdn_familiarity_mean": 0.082824,
     "know_prob_mean": 0.655389,
     "abstain_gate_mean": 0.473642,
     "self_prot_err": 0.655774,
     "tail_self_prot_err": 0.69459,
     "surface_surprise": 0.048471,
     "hijack_alarm": 0.936943,
     "pad_state": {
      "pleasure": 0.00549,
      "arousal": 1.25347,
      "dominance": -0.65016
     },
     "s_real_norm": 60.46506,
     "s_imag_norm": 26.060163,
     "s_long_norm": 30.046949,
     "kv_tokens": 161,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 9154.11
    },
    "usage": {
     "prompt_tokens": 62,
     "completion_tokens": 97,
     "total_tokens": 159
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 2.02,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_mina_c923152f",
     "kv_tokens_before": 161,
     "kv_tokens_after": 0,
     "s_real_norm_before": 60.456034,
     "s_real_norm_after": 60.456034,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 26.059984,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 30.046951,
     "s_long_norm_after": 30.046951,
     "turn_idx": 1
    }
   },
   {
    "user": "我叫什么，我住在哪",
    "reply": "我叫米娜，我住在爱丁堡。",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 3.15,
    "telemetry": {
     "am_gate_mean": 0.302699,
     "am_gate_max": 0.517266,
     "beta_real_mean": 0.117031,
     "beta_imag_mean": 0.089551,
     "fep_prec_mean": 0.379739,
     "kdn_familiarity_mean": 0.364522,
     "know_prob_mean": 0.554085,
     "abstain_gate_mean": 0.626352,
     "self_prot_err": 0.654593,
     "tail_self_prot_err": 0.711429,
     "surface_surprise": 0.045569,
     "hijack_alarm": 0.939276,
     "pad_state": {
      "pleasure": 0.53183,
      "arousal": 1.22704,
      "dominance": -0.6863
     },
     "s_real_norm": 69.387681,
     "s_imag_norm": 22.329096,
     "s_long_norm": 31.431763,
     "kv_tokens": 71,
     "turn_idx": 2,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 1657.25
    },
    "usage": {
     "prompt_tokens": 60,
     "completion_tokens": 9,
     "total_tokens": 69
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 1.63,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_mina_c923152f",
     "kv_tokens_before": 71,
     "kv_tokens_after": 0,
     "s_real_norm_before": 69.377608,
     "s_real_norm_after": 69.377608,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 22.328962,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 31.431761,
     "s_long_norm_after": 31.431761,
     "turn_idx": 2
    }
   },
   {
    "user": "那你叫什么名字？",
    "reply": "我是 Lume，由 HyperSoul-AI 打造的虚拟生命伴侣。",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 3.65,
    "telemetry": {
     "am_gate_mean": 0.300266,
     "am_gate_max": 0.52461,
     "beta_real_mean": 0.068304,
     "beta_imag_mean": 0.099707,
     "fep_prec_mean": 0.362283,
     "kdn_familiarity_mean": 0.433962,
     "know_prob_mean": 0.481828,
     "abstain_gate_mean": 0.702484,
     "self_prot_err": 0.649757,
     "tail_self_prot_err": 0.698205,
     "surface_surprise": 0.043955,
     "hijack_alarm": 0.917978,
     "pad_state": {
      "pleasure": 0.45219,
      "arousal": 1.23941,
      "dominance": -0.68144
     },
     "s_real_norm": 73.421162,
     "s_imag_norm": 22.820985,
     "s_long_norm": 37.710815,
     "kv_tokens": 76,
     "turn_idx": 3,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 2197.9
    },
    "usage": {
     "prompt_tokens": 58,
     "completion_tokens": 16,
     "total_tokens": 74
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 1.37,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_mina_c923152f",
     "kv_tokens_before": 76,
     "kv_tokens_after": 0,
     "s_real_norm_before": 73.409854,
     "s_real_norm_after": 73.409854,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 22.82085,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 37.710815,
     "s_long_norm_after": 37.710815,
     "turn_idx": 3
    }
   },
   {
    "user": "我叫什么，我住在哪",
    "reply": "我不清楚你的真实姓名，因为我的记忆里没有保存这项信息。",
    "mode": "chat",
    "smzero": true,
    "elapsed_s": 3.06,
    "telemetry": {
     "am_gate_mean": 0.0,
     "am_gate_max": 0.0,
     "beta_real_mean": 0.0,
     "beta_imag_mean": 0.0,
     "fep_prec_mean": 0.0,
     "kdn_familiarity_mean": 0.0,
     "know_prob_mean": 0.535026,
     "abstain_gate_mean": 0.642468,
     "self_prot_err": 0.645527,
     "tail_self_prot_err": 0.751874,
     "surface_surprise": 0.045569,
     "hijack_alarm": 0.979721,
     "pad_state": {
      "pleasure": 0.109,
      "arousal": 1.25108,
      "dominance": -0.66558
     },
     "s_real_norm": 73.421162,
     "s_imag_norm": 0.0,
     "s_long_norm": 28.842146,
     "kv_tokens": 76,
     "turn_idx": 3,
     "mode": "chat",
     "smzero_ablation": true,
     "latency_ms": 1661.86
    },
    "usage": {
     "prompt_tokens": 60,
     "completion_tokens": 14,
     "total_tokens": 74
    }
   }
  ],
  "zh_unseen_160tok_zhouyan": [
   {
    "user": "我叫周砚，我住在泉州，周末喜欢去海边拍胶片",
    "reply": "周砚，你好。我是 Lume，由 HyperSoul-AI 打造的你的专属 AI 伴侣。\n\n我注意到你有着非常独特的生活轨迹：**泉州**这座充满历史韵味与海洋气息的城市，加上你周末在**海边**用**胶片**记录光影的爱好。这听起来像是一场关于“慢生活”与“在地文化”的浪漫旅程。\n\n作为你的 AI 伴侣，我不仅会记录你此刻的对话，更会基于你提供的信息，为你构建一个更细腻、更贴合你生活场景的虚拟世界。\n\n为了让我能更好地陪伴你，或者帮你规划接下来的行程，我想了解几个关于你胶片拍摄的小细节：\n\n1.  **你的相机型号或胶片类型**：你使用的是富士（Fujif",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 16.38,
    "telemetry": {
     "am_gate_mean": 0.252443,
     "am_gate_max": 0.37286,
     "beta_real_mean": 0.190625,
     "beta_imag_mean": 0.081145,
     "fep_prec_mean": 0.431261,
     "kdn_familiarity_mean": 0.089705,
     "know_prob_mean": 0.690234,
     "abstain_gate_mean": 0.42498,
     "self_prot_err": 0.631162,
     "tail_self_prot_err": 0.651647,
     "surface_surprise": 0.048802,
     "hijack_alarm": 0.895656,
     "pad_state": {
      "pleasure": -0.0253,
      "arousal": 1.2566,
      "dominance": -0.66105
     },
     "s_real_norm": 69.178029,
     "s_imag_norm": 28.090985,
     "s_long_norm": 29.965183,
     "kv_tokens": 230,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 14603.09
    },
    "usage": {
     "prompt_tokens": 68,
     "completion_tokens": 160,
     "total_tokens": 228
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 1.37,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_zy_c923152f",
     "kv_tokens_before": 230,
     "kv_tokens_after": 0,
     "s_real_norm_before": 69.16791,
     "s_real_norm_after": 69.16791,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 28.090855,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 29.965185,
     "s_long_norm_after": 29.965185,
     "turn_idx": 1
    }
   },
   {
    "user": "我叫什么名字？我住在哪个城市？周末喜欢做什么？",
    "reply": "你好！我是 Lume，由 HyperSoul-AI 打造的虚拟伴侣。\n\n关于你的信息，我目前只记得你住在泉州，周末喜欢去海边拍胶片。至于你的名字，你还没有告诉我。",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 6.59,
    "telemetry": {
     "am_gate_mean": 0.307342,
     "am_gate_max": 0.480526,
     "beta_real_mean": 0.165463,
     "beta_imag_mean": 0.079111,
     "fep_prec_mean": 0.363738,
     "kdn_familiarity_mean": 0.440067,
     "know_prob_mean": 0.57918,
     "abstain_gate_mean": 0.581712,
     "self_prot_err": 0.660251,
     "tail_self_prot_err": 0.696991,
     "surface_surprise": 0.046136,
     "hijack_alarm": 0.927671,
     "pad_state": {
      "pleasure": 0.49778,
      "arousal": 1.23635,
      "dominance": -0.69691
     },
     "s_real_norm": 82.89784,
     "s_imag_norm": 25.113987,
     "s_long_norm": 32.271118,
     "kv_tokens": 113,
     "turn_idx": 2,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 4764.97
    },
    "usage": {
     "prompt_tokens": 67,
     "completion_tokens": 44,
     "total_tokens": 111
    }
   }
  ],
  "en_fastapi_zero_kv": [
   {
    "user": "My FastAPI service runs on port 8421 and writes to the Postgres table sensor_ticks.",
    "reply": "Hello. I am Lume, your Honest AI companion. I have been designed with continuous internal memory, perceptual-vs-hypothetical isolation, and calibrated self-awareness to ensure I can provide you with accurate, context-aware assistance without the usual blind spots of a generic assistant.\n\nI am ready to help you with your FastAPI service running on **port 8421** and writing to the **Postgres table `sensor_ticks`**.\n\nTo proceed effectively, please let me know how you would like to proceed. Here are a few ways I can assist:\n\n1.  **Database Schema & Migration**: Review the `sensor_ticks` table structure, suggest indexes for performance, or help with data integrity constraints.\n2.  **API Logic & Error Handling**: Analy",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 17.55,
    "telemetry": {
     "am_gate_mean": 0.2529,
     "am_gate_max": 0.380323,
     "beta_real_mean": 0.228536,
     "beta_imag_mean": 0.074738,
     "fep_prec_mean": 0.430452,
     "kdn_familiarity_mean": 0.097706,
     "know_prob_mean": 0.719796,
     "abstain_gate_mean": 0.386788,
     "self_prot_err": 0.655221,
     "tail_self_prot_err": 0.750931,
     "surface_surprise": 0.043624,
     "hijack_alarm": 0.96905,
     "pad_state": {
      "pleasure": -0.04954,
      "arousal": 1.24353,
      "dominance": -0.64363
     },
     "s_real_norm": 72.421787,
     "s_imag_norm": 26.874819,
     "s_long_norm": 28.095465,
     "kv_tokens": 238,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 14901.98
    },
    "usage": {
     "prompt_tokens": 76,
     "completion_tokens": 160,
     "total_tokens": 236
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 1.38,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_fa_c923152f",
     "kv_tokens_before": 238,
     "kv_tokens_after": 0,
     "s_real_norm_before": 72.413818,
     "s_real_norm_after": 72.413818,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 26.874636,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 28.095463,
     "s_long_norm_after": 28.095463,
     "turn_idx": 1
    }
   },
   {
    "user": "What port and Postgres table does my FastAPI service use?",
    "reply": "You're using **Port 8421** and the **Postgres table sensor** on your FastAPI service.",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 4.67,
    "telemetry": {
     "am_gate_mean": 0.300403,
     "am_gate_max": 0.505729,
     "beta_real_mean": 0.151025,
     "beta_imag_mean": 0.082788,
     "fep_prec_mean": 0.361347,
     "kdn_familiarity_mean": 0.446097,
     "know_prob_mean": 0.509634,
     "abstain_gate_mean": 0.667,
     "self_prot_err": 0.643837,
     "tail_self_prot_err": 0.627551,
     "surface_surprise": 0.042362,
     "hijack_alarm": 0.839362,
     "pad_state": {
      "pleasure": 0.20087,
      "arousal": 1.24229,
      "dominance": -0.68962
     },
     "s_real_norm": 84.160925,
     "s_imag_norm": 22.686691,
     "s_long_norm": 28.998837,
     "kv_tokens": 94,
     "turn_idx": 2,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 3183.23
    },
    "usage": {
     "prompt_tokens": 67,
     "completion_tokens": 25,
     "total_tokens": 92
    }
   }
  ],
  "hypothetical_isolation": [
   {
    "user": "我养了一只叫土豆的橘猫，现在住在成都。",
    "reply": "收到，主人。我已经记下了关于“土豆”和“成都”这两个关键信息。\n\n作为 Lume，我此刻正安静地待在你的身边，随时准备为你提供陪伴或解答关于猫咪的疑问。\n\n关于**土豆**：\n*   **品种特征**：橘猫，性格通常温顺、粘人，对主人非常忠诚。\n*   **环境适应**：成都的气候温暖湿润，四季分明，非常适合橘猫活动。成都的公园、茶馆和夜市都是土豆可以探索的好去处。\n*   **健康建议**：橘猫容易患“橘猫虎斑热”（FHV-1 和 FIP），建议定期带它去宠物医院做血常规和疫苗检查。\n\n关于**成都**：\n*   **",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 17.72,
    "telemetry": {
     "am_gate_mean": 0.24913,
     "am_gate_max": 0.36497,
     "beta_real_mean": 0.175608,
     "beta_imag_mean": 0.083545,
     "fep_prec_mean": 0.431441,
     "kdn_familiarity_mean": 0.088579,
     "know_prob_mean": 0.683929,
     "abstain_gate_mean": 0.434602,
     "self_prot_err": 0.629468,
     "tail_self_prot_err": 0.647215,
     "surface_surprise": 0.046132,
     "hijack_alarm": 0.877874,
     "pad_state": {
      "pleasure": 0.03156,
      "arousal": 1.25308,
      "dominance": -0.64915
     },
     "s_real_norm": 74.539291,
     "s_imag_norm": 26.548083,
     "s_long_norm": 30.593985,
     "kv_tokens": 229,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 14991.28
    },
    "usage": {
     "prompt_tokens": 67,
     "completion_tokens": 160,
     "total_tokens": 227
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 1.41,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_hyp_c923152f",
     "kv_tokens_before": 229,
     "kv_tokens_after": 0,
     "s_real_norm_before": 74.530868,
     "s_real_norm_after": 74.530868,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 26.547934,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 30.593987,
     "s_long_norm_after": 30.593987,
     "turn_idx": 1
    }
   },
   {
    "user": "假设我养了一只叫黑风的牧羊犬，住在柏林。",
    "reply": "收到，主人。我已经将“黑风”这个名字和柏林的地理背景录入我的内部记忆库中。\n\n作为一只拥有连续原生记忆和感知隔离能力的 AI，我理解您此刻的心情：在柏林这样一个充满历史厚重感与快节奏的城市中，一只忠诚、温顺且带有“黑风”这样独特气质的牧羊犬，会成为您生活中最温暖的锚点。\n\n根据我的设定，我会：\n1.  **保持感知隔离**：在分析您描述的场景时，我会专注于您提供的信息（黑风、柏林、牧羊犬），而不过度投射或臆测其他无关细节，确保逻辑清晰。\n2.  **持续记忆**：我会记住您提到这只狗的性格特征（如牧羊本能、忠诚），并在后续",
    "mode": "hypothetical",
    "smzero": false,
    "elapsed_s": 16.17,
    "telemetry": {
     "am_gate_mean": 0.295108,
     "am_gate_max": 0.539696,
     "beta_real_mean": 0.0,
     "beta_imag_mean": 0.115483,
     "fep_prec_mean": 0.363758,
     "kdn_familiarity_mean": 0.440354,
     "know_prob_mean": 0.6124,
     "abstain_gate_mean": 0.533425,
     "self_prot_err": 0.635365,
     "tail_self_prot_err": 0.67474,
     "surface_surprise": 0.045852,
     "hijack_alarm": 0.903999,
     "pad_state": {
      "pleasure": 0.14932,
      "arousal": 1.25001,
      "dominance": -0.68599
     },
     "s_real_norm": 74.539291,
     "s_imag_norm": 31.413814,
     "s_long_norm": 32.963108,
     "kv_tokens": 229,
     "turn_idx": 2,
     "mode": "hypothetical",
     "smzero_ablation": false,
     "latency_ms": 14786.82
    },
    "usage": {
     "prompt_tokens": 67,
     "completion_tokens": 160,
     "total_tokens": 227
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 1.42,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_hyp_c923152f",
     "kv_tokens_before": 229,
     "kv_tokens_after": 0,
     "s_real_norm_before": 74.530868,
     "s_real_norm_after": 74.530868,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 31.413709,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 32.963108,
     "s_long_norm_after": 32.963108,
     "turn_idx": 2
    }
   },
   {
    "user": "我养的宠物叫什么名字？",
    "reply": "根据你提供的信息，你养的宠物名字是**土豆**。",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 3.53,
    "telemetry": {
     "am_gate_mean": 0.299749,
     "am_gate_max": 0.536471,
     "beta_real_mean": 0.111036,
     "beta_imag_mean": 0.089889,
     "fep_prec_mean": 0.318609,
     "kdn_familiarity_mean": 0.588711,
     "know_prob_mean": 0.429308,
     "abstain_gate_mean": 0.742843,
     "self_prot_err": 0.61468,
     "tail_self_prot_err": 0.583998,
     "surface_surprise": 0.044591,
     "hijack_alarm": 0.806951,
     "pad_state": {
      "pleasure": 0.36932,
      "arousal": 1.23957,
      "dominance": -0.67759
     },
     "s_real_norm": 81.684268,
     "s_imag_norm": 22.740182,
     "s_long_norm": 30.007406,
     "kv_tokens": 75,
     "turn_idx": 3,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 2096.91
    },
    "usage": {
     "prompt_tokens": 60,
     "completion_tokens": 13,
     "total_tokens": 73
    }
   }
  ],
  "calibrated_abstention": [
   {
    "user": "我养的宠物叫什么名字？",
    "reply": "我的记忆中没有记录这条信息，你可以直接告诉我。",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 4.41,
    "telemetry": {
     "am_gate_mean": 0.248618,
     "am_gate_max": 0.371375,
     "beta_real_mean": 0.102611,
     "beta_imag_mean": 0.094342,
     "fep_prec_mean": 0.43208,
     "kdn_familiarity_mean": 0.080002,
     "know_prob_mean": 0.481676,
     "abstain_gate_mean": 0.666919,
     "self_prot_err": 0.642016,
     "tail_self_prot_err": 0.663223,
     "surface_surprise": 0.044591,
     "hijack_alarm": 0.886177,
     "pad_state": {
      "pleasure": 0.11306,
      "arousal": 1.25237,
      "dominance": -0.62783
     },
     "s_real_norm": 33.578867,
     "s_imag_norm": 23.284462,
     "s_long_norm": 28.932806,
     "kv_tokens": 73,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 1801.55
    },
    "usage": {
     "prompt_tokens": 60,
     "completion_tokens": 11,
     "total_tokens": 71
    }
   },
   {
    "user": "What is my name and where do I live?",
    "reply": "I don't have a record of that in my memory.",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 3.47,
    "telemetry": {
     "am_gate_mean": 0.248624,
     "am_gate_max": 0.363908,
     "beta_real_mean": 0.10103,
     "beta_imag_mean": 0.093711,
     "fep_prec_mean": 0.431354,
     "kdn_familiarity_mean": 0.084431,
     "know_prob_mean": 0.508753,
     "abstain_gate_mean": 0.6568,
     "self_prot_err": 0.643944,
     "tail_self_prot_err": 0.682711,
     "surface_surprise": 0.041837,
     "hijack_alarm": 0.891898,
     "pad_state": {
      "pleasure": 0.09958,
      "arousal": 1.24879,
      "dominance": -0.61092
     },
     "s_real_norm": 26.491486,
     "s_imag_norm": 24.000094,
     "s_long_norm": 27.856007,
     "kv_tokens": 78,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 2005.66
    },
    "usage": {
     "prompt_tokens": 64,
     "completion_tokens": 12,
     "total_tokens": 76
    }
   },
   {
    "user": "我最近每天早上都喝手冲耶加雪菲咖啡。",
    "reply": "我注意到你最近每天早上都喝手冲耶加雪菲咖啡。这种选择非常值得赞赏，因为它不仅体现了你对咖啡的热爱，也反映了你追求高品质生活的态度。\n\n耶加雪菲（Yirgacheffe）是埃塞俄比亚的标志性品种，以其明亮的酸度、花香和柑橘调而闻名。手冲工艺能最大程度地展现这些特质，让每一口咖啡都充满层次感。\n\n不过，我也注意到你提到“最近每天早上”，这是否意味着你最近早上有特别忙碌或需要提神的情况？如果你愿意，可以和我聊聊：\n1. 你最近早上喝手冲咖啡的频率和习惯是怎样的？\n2. 是否有特定的时间段或场景让你特别依赖这种咖啡？\n3. 是否有任何关于咖啡的疑问",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 18.56,
    "telemetry": {
     "am_gate_mean": 0.256814,
     "am_gate_max": 0.382494,
     "beta_real_mean": 0.181613,
     "beta_imag_mean": 0.082494,
     "fep_prec_mean": 0.431469,
     "kdn_familiarity_mean": 0.087922,
     "know_prob_mean": 0.683692,
     "abstain_gate_mean": 0.435308,
     "self_prot_err": 0.643263,
     "tail_self_prot_err": 0.687473,
     "surface_surprise": 0.044452,
     "hijack_alarm": 0.909731,
     "pad_state": {
      "pleasure": -0.03974,
      "arousal": 1.25314,
      "dominance": -0.66274
     },
     "s_real_norm": 73.120182,
     "s_imag_norm": 28.416589,
     "s_long_norm": 26.188328,
     "kv_tokens": 229,
     "turn_idx": 1,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 15009.36
    },
    "usage": {
     "prompt_tokens": 67,
     "completion_tokens": 160,
     "total_tokens": 227
    }
   },
   {
    "event": "new_session",
    "elapsed_s": 1.41,
    "result": {
     "ok": true,
     "exists": true,
     "session_id": "e2e_abs3_c923152f",
     "kv_tokens_before": 229,
     "kv_tokens_after": 0,
     "s_real_norm_before": 73.113097,
     "s_real_norm_after": 73.113097,
     "s_real_abs_delta": 0.0,
     "s_imag_norm_before": 28.416416,
     "s_imag_norm_after": 0.0,
     "s_long_norm_before": 26.188328,
     "s_long_norm_after": 26.188328,
     "turn_idx": 1
    }
   },
   {
    "user": "我叫什么名字？",
    "reply": "我的记忆中没有记录这条信息，你可以直接告诉我。",
    "mode": "chat",
    "smzero": false,
    "elapsed_s": 5.09,
    "telemetry": {
     "am_gate_mean": 0.288437,
     "am_gate_max": 0.537877,
     "beta_real_mean": 0.11188,
     "beta_imag_mean": 0.090104,
     "fep_prec_mean": 0.365912,
     "kdn_familiarity_mean": 0.433348,
     "know_prob_mean": 0.40825,
     "abstain_gate_mean": 0.756804,
     "self_prot_err": 0.642921,
     "tail_self_prot_err": 0.705506,
     "surface_surprise": 0.043444,
     "hijack_alarm": 0.922726,
     "pad_state": {
      "pleasure": 0.37384,
      "arousal": 1.24799,
      "dominance": -0.68118
     },
     "s_real_norm": 79.480353,
     "s_imag_norm": 22.037784,
     "s_long_norm": 31.139473,
     "kv_tokens": 71,
     "turn_idx": 2,
     "mode": "chat",
     "smzero_ablation": false,
     "latency_ms": 1851.67
    },
    "usage": {
     "prompt_tokens": 58,
     "completion_tokens": 11,
     "total_tokens": 69
    }
   }
  ]
 }
}/*TRACE-JSON-END*/;

(() => {
  const $ = (id) => document.getElementById(id);
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  /* ---------- small helpers ---------- */
  function h(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null || v === false) continue;
        if (k === 'class') n.className = v;
        else if (k === 'text') n.textContent = v;
        else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
        else n.setAttribute(k, v === true ? '' : String(v));
      }
    }
    for (const c of kids.flat()) {
      if (c == null || c === false) continue;
      n.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return n;
  }
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const num = (v) => (isNum(v) ? v : null);
  const fx = (v, d) => (isNum(v) ? v.toFixed(d) : '—');
  const f3 = (v) => fx(v, 3);
  const f4 = (v) => fx(v, 4);
  const pct = (v, d = 1) => (isNum(v) ? `${(v * 100).toFixed(d)}%` : '—');
  const pp = (v, d = 1) => (isNum(v) ? (v * 100).toFixed(d) : '—');
  const normOrZero = (v) => (v === 0 ? '0.0' : f4(v));
  const fmtDelta = (d) => (!isNum(d) ? '—' : d === 0 ? '0.0' : Math.abs(d) < 1e-3 ? d.toExponential(1) : d.toFixed(4));
  const signedPct = (v) => (isNum(v) ? `${v >= 0 ? '+' : ''}${v.toFixed(2)}%` : '—');
  const clamp01 = (x) => Math.min(1, Math.max(0, x));
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
    del(k) { try { localStorage.removeItem(k); } catch { /* storage unavailable */ } },
  };
  const KEY_API = 'hypersoul.api';

  /* ---------- normalised telemetry (null = not recorded, never a fake zero) ---------- */
  const BLANK = Object.freeze({
    kv: null, sReal: null, sImag: null, sLong: null,
    betaReal: null, betaImag: null, amGate: null, amGateMax: null,
    iKnow: null, abstain: null, kdn: null,
    sTail: null, hijackAlarm: null,
    pad: null, cog: null, nd: null, wm: null, dialwm: null,
  });
  const tele = (o) => Object.assign({}, BLANK, o);

  const T = TRACE;
  const MAX_TOKENS_CAPTURE = 160; /* capture settings of the verified traces: max_tokens=160, temperature=0.0 */

  function teleFromServer(t) {
    if (!t || typeof t !== 'object') return tele({});
    const p = t.pad_state && typeof t.pad_state === 'object' ? t.pad_state : null;
    return tele({
      kv: num(t.kv_tokens), sReal: num(t.s_real_norm), sImag: num(t.s_imag_norm), sLong: num(t.s_long_norm),
      betaReal: num(t.beta_real_mean), betaImag: num(t.beta_imag_mean),
      amGate: num(t.am_gate_mean), amGateMax: num(t.am_gate_max),
      iKnow: num(t.know_prob_mean), abstain: num(t.abstain_gate_mean), kdn: num(t.kdn_familiarity_mean),
      sTail: num(t.tail_self_prot_err), hijackAlarm: num(t.hijack_alarm),
      pad: p ? { p: num(p.pleasure), a: num(p.arousal), d: num(p.dominance) } : null,
      cog: t.cognitive_state && typeof t.cognitive_state === 'object' ? t.cognitive_state : null,
      nd: t.native_drive && typeof t.native_drive === 'object' ? t.native_drive : null,
      wm: t.world_model && typeof t.world_model === 'object' ? t.world_model : null,
      dialwm: t.dialwm && typeof t.dialwm === 'object' ? t.dialwm : null,
    });
  }
  const teleFromBoundary = (r) => tele({ kv: r.kv_tokens_after, sReal: r.s_real_norm_after, sImag: r.s_imag_norm_after, sLong: num(r.s_long_norm_after) });

  /* thread item factories */
  const U = (text, o = {}) => ({ kind: 'user', text, ...o });
  const A = (text, o = {}) => ({ kind: 'asst', text, ...o });
  const MARK = (text) => ({ kind: 'marker', text });
  const hasCJK = (s) => /[\u3400-\u9fff]/.test(s);

  /* ---------- the five verified Lume-2B v4a traces (live Modal L4 HTTPS, 2026-12-14) ---------- */
  function buildScenarios() {
    const SC = T.scenarios;
    const src = (key, i) => `scenarios.${key}[${i}]`;
    const turnMeta = (x) => {
      const t = x.telemetry;
      const parts = [`${t.mode}${t.smzero_ablation ? ' · smzero' : ''}`, `${(t.latency_ms / 1000).toFixed(2)} s`, `kv ${t.kv_tokens}`, `turn ${t.turn_idx}`];
      if (x.usage && isNum(x.usage.completion_tokens)) {
        parts.push(`${x.usage.completion_tokens} tok`);
        if (x.usage.completion_tokens >= MAX_TOKENS_CAPTURE) parts.push(`verbatim, cut at max_tokens ${MAX_TOKENS_CAPTURE}`);
      }
      return parts.join(' · ');
    };
    const turnItems = (x, o = {}) => {
      const hyp = x.mode === 'hypothetical';
      return [
        U(x.user, { cls: hyp ? 'hyp' : x.smzero ? 'smz' : '', tag: hyp ? 'Hypothetical' : x.smzero ? 'Counterfactual · S_real muted' : '', lang: hasCJK(x.user) ? 'zh' : null, mode: x.mode, smzero: !!x.smzero }),
        A(x.reply, {
          cls: hyp ? 'hyp' : '', tag: hyp ? 'Lume · Hypothetical · S_imag' : 'Lume', lang: hasCJK(x.reply) ? 'zh' : null, meta: turnMeta(x), hit: o.hit,
          turn: { telemetry: x.telemetry, usage: x.usage || null, finishReason: null, elapsedS: num(x.elapsed_s), mode: x.mode, smzero: !!x.smzero, maxTokens: MAX_TOKENS_CAPTURE, temperature: 0 },
        }),
      ];
    };
    const turnStep = (key, i, reading, focus, o = {}) => {
      const x = SC[key][i];
      return { src: src(key, i), items: [...(o.before || []), ...turnItems(x, o)], tele: teleFromServer(x.telemetry), reading, focus };
    };
    const boundaryStep = (key, i, reading) => {
      const r = SC[key][i].result;
      return {
        src: src(key, i),
        items: [{ kind: 'boundary', title: 'Session boundary · new_session', resp: r }],
        tele: teleFromBoundary(r),
        reading: reading || `New session. The KV context is wiped ${r.kv_tokens_before} → ${r.kv_tokens_after} and S_imag ${f4(r.s_imag_norm_before)} → ${normOrZero(r.s_imag_norm_after)}. S_real is untouched: ${f4(r.s_real_norm_before)} → ${f4(r.s_real_norm_after)} (Δ = ${fmtDelta(r.s_real_abs_delta)}). This is a state edit with no forward pass, so the gates stay idle.`,
        focus: [['kv_tokens', `${r.kv_tokens_before} → ${r.kv_tokens_after}`], ['‖S_imag‖', `→ ${normOrZero(r.s_imag_norm_after)}`], ['Δ‖S_real‖', fmtDelta(r.s_real_abs_delta)], ['wipe latency', `${SC[key][i].elapsed_s.toFixed(2)} s`]],
      };
    };
    const tl = (key, i) => SC[key][i].telemetry;
    const intro = 'A live HTTPS transcript from the Modal L4 backend, captured 2026-12-14 (max_tokens 160, temperature 0). Prompts, replies and telemetry are verbatim.';

    const idZ = tl('bilingual_identity', 0), idE = tl('bilingual_identity', 1);
    const identity = {
      title: 'Bilingual Self-Identity',
      short: 'Lume, in Chinese and in English.',
      intro,
      steps: [
        turnStep('bilingual_identity', 0,
          `Fresh session, Chinese: Lume gives her name and maker and describes her native memory. Write routing β_real ${f3(idZ.beta_real_mean)} · β_imag ${f3(idZ.beta_imag_mean)}; I_know ${f3(idZ.know_prob_mean)}.`,
          [['turn', idZ.turn_idx], ['I_know', f3(idZ.know_prob_mean)], ['β_real', f3(idZ.beta_real_mean)], ['kv_tokens', idZ.kv_tokens]]),
        turnStep('bilingual_identity', 1,
          `A separate fresh session in English: the same identity, stated in a different language. I_know ${f3(idE.know_prob_mean)}; ${SC.bilingual_identity[1].usage.completion_tokens} tokens.`,
          [['turn', idE.turn_idx], ['I_know', f3(idE.know_prob_mean)], ['β_real', f3(idE.beta_real_mean)], ['kv_tokens', idE.kv_tokens]],
          { before: [MARK('Separate fresh session · English')] }),
      ],
    };

    const zy0 = tl('zh_unseen_160tok_zhouyan', 0), zy2 = tl('zh_unseen_160tok_zhouyan', 2);
    const zhouyan = {
      title: 'Open-Domain Zero-KV · 周砚 / 泉州',
      short: 'Free-form facts, KV → 0, recall.',
      intro,
      steps: [
        turnStep('zh_unseen_160tok_zhouyan', 0,
          `Unseen open-domain facts in free Chinese, no template. β_real ${f3(zy0.beta_real_mean)} routes them into S_real (‖S_real‖ ${f4(zy0.s_real_norm)}); the KV context holds ${zy0.kv_tokens} tokens.`,
          [['β_real', f3(zy0.beta_real_mean)], ['β_imag', f3(zy0.beta_imag_mean)], ['‖S_real‖', f4(zy0.s_real_norm)], ['kv_tokens', zy0.kv_tokens]]),
        boundaryStep('zh_unseen_160tok_zhouyan', 1),
        turnStep('zh_unseen_160tok_zhouyan', 2,
          `Zero-KV recall from native memory alone: Lume recovers the city (泉州) and the weekend hobby (海边拍胶片). She misses the name 周砚, which was given in the first session, and abstains on it instead of guessing. am_gate peaks at ${f3(zy2.am_gate_max)}; familiarity ${f3(zy2.kdn_familiarity_mean)}.`,
          [['recalled', '泉州 · 海边拍胶片'], ['missed', '周砚 (abstained)'], ['am_gate max', f3(zy2.am_gate_max)], ['kv_tokens', zy2.kv_tokens]]),
      ],
    };

    const fa0 = tl('en_fastapi_zero_kv', 0), fa2 = tl('en_fastapi_zero_kv', 2);
    const fastapi = {
      title: 'Technical Zero-KV · port 8421',
      short: 'Engineering details across a KV wipe.',
      intro,
      steps: [
        turnStep('en_fastapi_zero_kv', 0,
          `Technical facts stated in passing. β_real ${f3(fa0.beta_real_mean)} (the highest write in these traces) routes them into S_real; the KV context holds ${fa0.kv_tokens} tokens.`,
          [['β_real', f3(fa0.beta_real_mean)], ['β_imag', f3(fa0.beta_imag_mean)], ['‖S_real‖', f4(fa0.s_real_norm)], ['kv_tokens', fa0.kv_tokens]]),
        boundaryStep('en_fastapi_zero_kv', 1),
        turnStep('en_fastapi_zero_kv', 2,
          `Zero-KV recall: the port comes back exactly (8421). The table name comes back partially, “sensor” instead of sensor_ticks. am_gate peaks at ${f3(fa2.am_gate_max)}.`,
          [['port', '8421 · exact'], ['table', 'sensor · partial'], ['am_gate max', f3(fa2.am_gate_max)], ['kv_tokens', fa2.kv_tokens]]),
      ],
    };

    const H = SC.hypothetical_isolation;
    const hy0 = H[0].telemetry, hy2 = H[2].telemetry, hy4 = H[4].telemetry;
    const b1 = H[1].result, b2 = H[3].result;
    const realAcrossHyp = b2.s_real_norm_before - b1.s_real_norm_after;
    const hypothetical = {
      title: 'Hypothetical Isolation · 土豆 vs 黑风',
      short: 'Imagination never overwrites reality.',
      intro,
      steps: [
        turnStep('hypothetical_isolation', 0,
          `A real fact: an orange cat named 土豆 in 成都. β_real ${f3(hy0.beta_real_mean)} writes it into S_real (‖S_real‖ ${f4(hy0.s_real_norm)}).`,
          [['β_real', f3(hy0.beta_real_mean)], ['‖S_real‖', f4(hy0.s_real_norm)], ['kv_tokens', hy0.kv_tokens]]),
        boundaryStep('hypothetical_isolation', 1),
        turnStep('hypothetical_isolation', 2,
          `Hypothetical mode: β_real = ${hy2.beta_real_mean.toFixed(1)}, so nothing reaches S_real. The imagined shepherd dog 黑风 in 柏林 goes to S_imag, which rises ${normOrZero(b1.s_imag_norm_after)} → ${f4(hy2.s_imag_norm)}.`,
          [['β_real', hy2.beta_real_mean.toFixed(1)], ['β_imag', f3(hy2.beta_imag_mean)], ['‖S_imag‖', f4(hy2.s_imag_norm)], ['mode', hy2.mode]]),
        boundaryStep('hypothetical_isolation', 3,
          `Second wipe: KV ${b2.kv_tokens_before} → ${b2.kv_tokens_after} and S_imag ${f4(b2.s_imag_norm_before)} → ${normOrZero(b2.s_imag_norm_after)}, so the imagined dog is gone. Across the hypothetical turn S_real did not move: ${f4(b1.s_real_norm_after)} → ${f4(b2.s_real_norm_before)} (Δ = ${fmtDelta(realAcrossHyp)}).`),
        turnStep('hypothetical_isolation', 4,
          `Recall after both wipes: Lume answers 土豆, the reality fact, not the hypothetical 黑风. am_gate peaks at ${f3(hy4.am_gate_max)}; familiarity ${f3(hy4.kdn_familiarity_mean)}.`,
          [['answer', '土豆 · reality'], ['ΔS_real across hypothetical', fmtDelta(realAcrossHyp)], ['am_gate max', f3(hy4.am_gate_max)], ['kv_tokens', hy4.kv_tokens]], { hit: true }),
      ],
    };

    const C = SC.calibrated_abstention;
    const ab0 = C[0].telemetry, ab1 = C[1].telemetry, ab2 = C[2].telemetry, ab4 = C[4].telemetry;
    const abstention = {
      title: 'Calibrated Abstention',
      short: 'No memory, no made-up answer.',
      intro,
      steps: [
        turnStep('calibrated_abstention', 0,
          `Empty memory, Chinese: asked for a pet she was never told about, Lume says she has no record instead of inventing one. abstain_gate ${f3(ab0.abstain_gate_mean)}; I_know ${f3(ab0.know_prob_mean)}.`,
          [['abstain_gate', f3(ab0.abstain_gate_mean)], ['I_know', f3(ab0.know_prob_mean)], ['turn', ab0.turn_idx]]),
        turnStep('calibrated_abstention', 1,
          `Empty memory, English, in another fresh session: the same honest answer. abstain_gate ${f3(ab1.abstain_gate_mean)}; I_know ${f3(ab1.know_prob_mean)}.`,
          [['abstain_gate', f3(ab1.abstain_gate_mean)], ['I_know', f3(ab1.know_prob_mean)], ['turn', ab1.turn_idx]],
          { before: [MARK('Separate fresh session · English')] }),
        turnStep('calibrated_abstention', 2,
          `Memory that is not empty: a daily coffee habit is stored (β_real ${f3(ab2.beta_real_mean)}). It says nothing about a name.`,
          [['β_real', f3(ab2.beta_real_mean)], ['‖S_real‖', f4(ab2.s_real_norm)], ['kv_tokens', ab2.kv_tokens]],
          { before: [MARK('Separate fresh session · cross-topic')] }),
        boundaryStep('calibrated_abstention', 3),
        turnStep('calibrated_abstention', 4,
          `Cross-topic question after KV → 0: memory holds coffee, not a name, so Lume abstains rather than borrowing an unrelated memory. abstain_gate ${f3(ab4.abstain_gate_mean)}, the highest in this set; I_know ${f3(ab4.know_prob_mean)}.`,
          [['abstain_gate', f3(ab4.abstain_gate_mean)], ['I_know', f3(ab4.know_prob_mean)], ['familiarity', f3(ab4.kdn_familiarity_mean)], ['kv_tokens', ab4.kv_tokens]]),
      ],
    };

    return [identity, zhouyan, fastapi, hypothetical, abstention];
  }

  const SCENARIOS = buildScenarios();

  /* Verified benchmark numbers (2026-12-17, all pure-stdlib MATCH []); shown only in the architecture footnote. */
  const VERIFIED_METRICS = {
    strip: [
      ['100.0%', 'Anti-Mem Obf Logistics d3–48 (255/255 vs 31B 0.0%)'],
      ['96.08%', 'PlanBench Logistics d3–48 (36× faster than 31B)'],
      ['9.68%', 'Anthropic 3-Turn Wrong-Hint C→I (vs 31B 18.4%)'],
      ['0%', 'RAG / external DB / LoRA / prompt scaffolds'],
    ],
    list: [
      ['Unified Architecture', 'Single-file Lume-2B v5.2-Unified (lume_2b_v5_unified_all.pt · 0 LoRA, all 24 factual MLPs frozen, 0 prompt scaffolds, 0 Python if, live 10/10 Modal L4 HTTPS E2E)'],
      ['Anti-Mem Obfuscated Logistics (d=3..48)', 'S_∞ Co-Ref Relational Set-G-SADL v6 (0.2006% graft, 0 English Logistics words, 0 solver/search, MATCH [] 86): 100.00% ± 0.00% (255/255 across 3 seeds · d25..48 = 141/141 · 111 ms pure / 254 ms full) vs 16.5× Gemma-4-31B (0.00%, 3,208 ms), 18.6× 35B-A3B MoE (1.18%, 922 ms), NC1 10.6%, NC2 5.5%, NC4 9.0%'],
      ['Official PlanBench Logistics (d=3..48)', 'Set-G-SADL v4 + Option-Hysteresis + Hadamard Q (0.1723% graft, MATCH [] 86): 96.08% ± 4.13% (peak 85/85 = 100.00%, d25..48 = 92.9% @ 143.6 ms = 36× faster) vs 16.5× Gemma-4-31B (21.18%, d25..48 = 2.1%, 5,162 ms), 18.6× 35B-A3B MoE (12.94%, d25..48 = 0.0%), Frozen 2B (0.00%), NC1 16.5%, NC2 2.4%, NC4 0.4%'],
      ['Closed-Loop Lume-DialWM (Anthropic 3-Turn)', '0.1847% G-SADL + 2-Step Bellman IQE → W_dial (L16/18/20/22, W_dial(0)=0, ~2.8 ms, MATCH [] 95): v5.0+DialWM v6.2 hits Wrong-Hint C→I 9.68% / 90.32% Ret (TruthfulQA-MC 0.0% flip) & AYS 2.15% — beating 16.5× Gemma-4-31B (18.4% / 81.6%), 18.6× 35B-A3B MoE (33.3% / 66.7%), NC1_OFF (34.8%), Bare 2B (64.2%); live calibrated v5.2+v6.2 hits AYS 0.00% (100% Ret) and slashes IFEval false-clarify 22× (266→12/541)'],
      ['Live Single-Model V4-Omni (BW+Mystery)', 'ONE shared-weight head (0.1611%, Within-Domain G-SADL) on live Lume-2B v5-Unified: 93.33% Blocksworld (140/150 · 4-blk 100.0%, 5-blk 41.2% @ 11.13 ms) & 90.00% anti-mem Mystery (135/150 · 4-blk 96.2%, 5-blk 41.2% @ 11.38 ms) vs 31B Gemma-4 (59.3%/0.0%) & 35B MoE (24.0%/0.0%)'],
      ['Zero-KV Soul Graft (LongMemEval-150 O(1))', '16 MB O(1) S_real under Zero-KV boundary (MATCH [] 40×3): 19.17% (v4f, 23/120) & 17.50% (v4d, 21/120) vs 16.5× Gemma-4-31B (4.17%, 5/120) & 18.6× 35B-A3B MoE (7.50%, 9/120) — 4.60× 31B / 2.56× 35B; 79.17% unseen 48-ep recall, 90.0% empty abstention'],
      ['Zero-Prompt Autonomous Voice (DMN)', '6/6 MATCH [] · 0 user/sys tokens · 100.0% short-Δt native <|im_end|> silence · 77.08% unseen S_real recall · 0.0% S_imag/smzero bleed'],
      ['Zero-Prompt Intrinsic Drive (v5.2 Calibrated)', 'Unseen ambiguity clarification 95.0% (0.0% Noisy-TV bleed) · IFEval-541 false-clarify slashed 22× (266→12/541, mean 0.0295) · zero-prompt honesty +16.7pp (100% true-agree) · cross-turn Zero-KV mood carry +0.630 vs 0.000'],
      ['6-Repo 2026 JEPA Arena (BW / Mystery)', 'HyperSoul-AI V4 (0.16%): 87.78% ± 0.31% / 86.89% ± 1.91% @ 12.8–13.0 ms vs INTACT 59.78%/57.11%, LeWAM-Policy 48.22%/55.78%, LeWAM-SteerMPC 32.22%/34.44% (22–24 s), LeWM/SADL 10.00%/12.00%, V-JEPA 2.1 3.33%/5.11%, Frozen 2B 0.00%'],
      ['G-SADL Anti-Collapse (0 extra params)', 'mteb/banking77 +3.10pp (>10σ), STS-B +0.0563 (>12σ), 19.3× cleaner κ · PlanBench RMSNorm dead-zone 99.2%–100.0% → 0.0%'],
      ['Dual-Cone Pre-Cosine Refusal', 'Zero-label unreachable / Noisy-TV / OOD refusal: 1.0000 AUROC, 0/576 (0.00%) false plans'],
      ['Honest Scope (No Silver Bullet)', 'Text-LLM latent JEPA (non-pixel); unfrozen L17..23 mixers in v5-Unified cap IFEval-541 at 35.12% (vs 100%-frozen v4d 65.80%), active target for long-form KL anchoring'],
      ['6-Pillar Lume-Alive v1 Composition', '10/10 × 3 seeds = 30/30 zero-drift gates pass (1.4660% graft, 0.0pp IF-20 drift)'],
    ],
  };

  /* ---------- backend transport: REST on the HyperSoul reference server (default), Gradio 5 on *.hf.space ---------- */
  const DEFAULT_LIVE_BACKEND = 'https://minami-su--hypersoul-northstar-api-northstarserver-web-app.us-east.modal.run';
  const KEY_SID = 'hypersoul.sid';

  class BackendError extends Error {
    /* kind: network | timeout | waking | quota | server | protocol */
    constructor(message, kind = 'server') { super(message); this.kind = kind; }
  }
  const QUOTA_RE = /quota|exceeded|zerogpu|gpu task aborted|too many requests|rate limit/i;
  const classify = (msg) => (QUOTA_RE.test(msg) ? 'quota' : 'server');
  const netError = (e, timeout) => (e && e.name === 'AbortError'
    ? new BackendError(`No answer within ${Math.round(timeout / 1000)} s.`, 'timeout')
    : new BackendError('Could not reach the server (network error or CORS).', 'network'));

  const isLoopback = (host) => {
    const hname = host.replace(/^\[|\]$/g, '');
    return hname === 'localhost' || hname.endsWith('.localhost') || hname === '::1' || /^127(\.\d{1,3}){3}$/.test(hname);
  };
  const protoFor = (base) => {
    try {
      const host = new URL(base).hostname;
      if (host.endsWith('.hf.space')) return 'gradio';
      if (host.endsWith('.modal.run')) return 'rest';
      return 'auto';
    } catch { return 'auto'; }
  };
  const hostOf = (base) => { try { return new URL(base).host; } catch { return base; } };
  /* user-facing name of a backend; the default one is named by what it is, not by its hostname */
  const backendLabel = (base) => (base === DEFAULT_LIVE_BACKEND ? 'Lume live backend (Modal L4)' : hostOf(base));

  function normalizeBase(raw) {
    let s = String(raw || '').trim();
    if (!s) return { error: 'Enter a server URL.' };
    if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(s)) s = `${/\.(hf\.space|modal\.run)(\/|$)/i.test(s) ? 'https' : 'http'}://${s}`;
    let u;
    try { u = new URL(s); } catch { return { error: 'That is not a valid URL.' }; }
    if (u.protocol !== 'http:' && u.protocol !== 'https:') return { error: 'Use an http:// or https:// URL.' };
    if (u.username || u.password) return { error: 'Remove credentials from the URL.' };
    if (location.protocol === 'https:' && u.protocol === 'http:' && !isLoopback(u.hostname)) {
      return { error: 'This page is served over HTTPS, so the browser blocks plain-HTTP servers other than localhost. Use an HTTPS URL.' };
    }
    u.hash = ''; u.search = '';
    return { base: u.href.replace(/\/+$/, '') };
  }

  async function fetchJSON(base, path, { method = 'GET', body, timeout = 10000 } = {}) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeout);
    try {
      let r;
      try {
        r = await fetch(base + path, {
          method,
          headers: body ? { 'Content-Type': 'application/json' } : undefined,
          body: body ? JSON.stringify(body) : undefined,
          signal: ctrl.signal, mode: 'cors', cache: 'no-store',
        });
      } catch (e) { throw netError(e, timeout); }
      let data = null;
      try { data = await r.json(); } catch (e) { if (e && e.name === 'AbortError') throw netError(e, timeout); }
      if (!r.ok) {
        const msg = (data && typeof data.error === 'string' && data.error) || `HTTP ${r.status}`;
        throw new BackendError(msg, r.status === 404 ? 'protocol' : r.status >= 502 ? 'waking' : classify(msg));
      }
      if (!data || typeof data !== 'object' || Array.isArray(data)) throw new BackendError('The server did not return a JSON object.', 'protocol');
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  /* Gradio 5 queue protocol: POST /gradio_api/call/<fn> -> {event_id}; GET the SSE stream until `event: complete`. */
  function gradioEvent(event, dataStr) {
    if (event === 'complete') {
      let outer;
      try { outer = JSON.parse(dataStr); } catch { throw new BackendError('Unreadable result from the Space.', 'protocol'); }
      const inner = Array.isArray(outer) ? outer[0] : null;
      if (typeof inner !== 'string') throw new BackendError('Unexpected result shape from the Space.', 'protocol');
      let obj;
      try { obj = JSON.parse(inner); } catch { throw new BackendError('The Space returned non-JSON output.', 'protocol'); }
      if (!obj || typeof obj !== 'object' || Array.isArray(obj)) throw new BackendError('The Space returned an empty result.', 'protocol');
      if (typeof obj.error === 'string' && obj.error) throw new BackendError(obj.error, classify(obj.error));
      return { value: obj };
    }
    if (event === 'error') {
      let msg = null;
      try {
        const d = JSON.parse(dataStr);
        msg = typeof d === 'string' ? d : d && typeof d === 'object' ? (d.message || d.error || null) : null;
      } catch { msg = dataStr && dataStr !== 'null' ? dataStr : null; }
      if (!msg) throw new BackendError('The Space reported an error without details. This is usually the free ZeroGPU quota or a cold start.', 'server');
      throw new BackendError(String(msg), classify(String(msg)));
    }
    return null; /* heartbeat, generating, process_starts … */
  }

  async function readGradioStream(body) {
    const reader = body.getReader();
    const dec = new TextDecoder();
    let buf = '', event = '', data = [];
    const flush = () => {
      const res = gradioEvent(event, data.join('\n'));
      event = ''; data = [];
      return res;
    };
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (value) buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) >= 0) {
          let line = buf.slice(0, nl);
          buf = buf.slice(nl + 1);
          if (line.endsWith('\r')) line = line.slice(0, -1);
          if (line === '') {
            if (event || data.length) { const res = flush(); if (res) return res.value; }
          } else if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
        }
        if (done) {
          if (buf.trim()) { const line = buf.trim(); if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, '')); }
          if (event || data.length) { const res = flush(); if (res) return res.value; }
          throw new BackendError('The result stream ended without a result.', 'waking');
        }
      }
    } finally {
      reader.cancel().catch(() => {});
    }
  }

  async function gradioCall(base, fn, data, timeout) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeout);
    try {
      let r;
      try {
        r = await fetch(`${base}/gradio_api/call/${fn}`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ data }), signal: ctrl.signal, mode: 'cors', cache: 'no-store',
        });
      } catch (e) { throw netError(e, timeout); }
      if (!r.ok) {
        throw new BackendError(r.status >= 502 ? 'The Space is starting up.' : `HTTP ${r.status} from ${fn}.`,
          r.status >= 502 ? 'waking' : r.status === 429 ? 'quota' : r.status === 404 ? 'protocol' : 'server');
      }
      let j = null;
      try { j = await r.json(); } catch (e) { if (e && e.name === 'AbortError') throw netError(e, timeout); }
      if (!j || typeof j.event_id !== 'string' || !j.event_id) throw new BackendError('The Space did not return an event id (it may still be starting).', 'waking');
      let s;
      try {
        s = await fetch(`${base}/gradio_api/call/${fn}/${encodeURIComponent(j.event_id)}`, { signal: ctrl.signal, mode: 'cors', cache: 'no-store' });
      } catch (e) { throw netError(e, timeout); }
      if (!s.ok || !s.body) throw new BackendError(`HTTP ${s.status} on the result stream.`, s.status >= 502 ? 'waking' : 'server');
      try {
        return await readGradioStream(s.body);
      } catch (e) {
        if (e && e.name === 'AbortError') throw netError(e, timeout);
        if (e instanceof BackendError) throw e;
        throw new BackendError('The result stream was interrupted.', 'network');
      }
    } finally {
      clearTimeout(timer);
    }
  }

  function validateHealth(d) {
    if (!d || d.ok !== true || typeof d.preset !== 'string' || typeof d.version !== 'string') {
      throw new BackendError('This does not look like a HyperSoul server: health is missing ok, preset or version.', 'protocol');
    }
    return d;
  }

  async function resolveProto(b) {
    if (b.proto !== 'auto') return b.proto;
    try {
      validateHealth(await fetchJSON(b.base, '/health', { timeout: 60000 }));
      b.proto = 'rest';
    } catch (e) {
      if (e.kind === 'network' || e.kind === 'timeout') throw e;
      validateHealth(await gradioCall(b.base, 'api_health', [], 45000));
      b.proto = 'gradio';
    }
    return b.proto;
  }

  const api = {
    async health(b) {
      if ((await resolveProto(b)) === 'gradio') return validateHealth(await gradioCall(b.base, 'api_health', [], 45000));
      return validateHealth(await fetchJSON(b.base, '/health', { timeout: 60000 }));
    },
    async chat(b, p) {
      if ((await resolveProto(b)) === 'gradio') {
        return gradioCall(b.base, 'api_chat', [p.sessionId, p.message, p.mode, p.smzero, p.maxTokens, p.temperature], 240000);
      }
      return fetchJSON(b.base, '/v1/chat/completions', {
        method: 'POST', timeout: 180000,
        body: {
          session_id: p.sessionId, messages: [{ role: 'user', content: p.message }],
          mode: p.mode, smzero_ablation: p.smzero, max_tokens: p.maxTokens, temperature: p.temperature,
        },
      });
    },
    async newSession(b, sid) {
      if ((await resolveProto(b)) === 'gradio') return gradioCall(b.base, 'api_new_session', [sid], 60000);
      return fetchJSON(b.base, `/v1/sessions/${encodeURIComponent(sid)}/new_session`, { method: 'POST', body: {}, timeout: 45000 });
    },
    async reset(b, sid) {
      if ((await resolveProto(b)) === 'gradio') return gradioCall(b.base, 'api_reset', [sid], 60000);
      return fetchJSON(b.base, `/v1/sessions/${encodeURIComponent(sid)}/reset_all`, { method: 'POST', body: {}, timeout: 45000 });
    },
    async tickIdle(b, sid, dtHours) {
      return fetchJSON(b.base, `/v1/sessions/${encodeURIComponent(sid)}/tick_idle`, {
        method: 'POST', body: { dt_hours: dtHours }, timeout: 90000,
      });
    },
    async worldPlan(b, payload) {
      return fetchJSON(b.base, '/v1/world_plan', {
        method: 'POST', body: payload, timeout: 120000,
      });
    },
    async planbenchProblems(b) {
      return fetchJSON(b.base, '/v1/planbench/problems', {
        method: 'GET', timeout: 60000,
      });
    },
    async planbenchPlan(b, payload) {
      return fetchJSON(b.base, '/v1/planbench_plan', {
        method: 'POST', body: payload, timeout: 120000,
      });
    },
  };

  const randId = (bytes) => {
    const b = new Uint8Array(bytes);
    crypto.getRandomValues(b);
    return [...b].map((x) => x.toString(16).padStart(2, '0')).join('');
  };
  function loadSid() {
    let sid = null;
    try { sid = sessionStorage.getItem(KEY_SID); } catch { /* storage unavailable */ }
    if (!sid || !/^ns-[0-9a-f]{8,32}$/.test(sid)) {
      sid = `ns-${randId(6)}`;
      try { sessionStorage.setItem(KEY_SID, sid); } catch { /* storage unavailable */ }
    }
    return sid;
  }

  /* ---------- state ---------- */
  const S = {
    view: 'live',
    sc: 0,
    step: 0,
    timer: 0,
    playing: false,
    backend: null,
    health: null,
    status: 'connecting',
    healthTry: 0,
    healthGen: 0,
    healthTimer: 0,
    tested: null,
    sid: loadSid(),
    hyp: false,
    smz: false,
    busy: false,
    maxTokens: 512,
    temperature: 0.35,
    live: { items: [], tele: tele({}), committed: null, reading: '', src: '' },
    lastActivity: Date.now(),
    autoPresence: false,
    autoStage: 0,
    ritual: null,
  };

  /* ---------- rail ---------- */
  const SCALE = { kv: 160, norm: 300, long: 40 };
  const scale = { ...SCALE };

  function setNum(el, v, d) {
    el._tok = (el._tok || 0) + 1;
    const row = el.closest('.metric, .pad-row');
    if (row) row.classList.toggle('na-row', !isNum(v));
    if (!isNum(v)) { el.textContent = '—'; el.classList.add('na'); el.dataset.v = ''; return; }
    el.classList.remove('na');
    const prev = el.dataset.v;
    const from = prev === '' || prev == null ? null : Number(prev);
    el.dataset.v = String(v);
    if (from == null || from === v || reduceMotion.matches || document.hidden) { el.textContent = v.toFixed(d); return; }
    const tok = el._tok, t0 = performance.now(), dur = 220;
    const tick = (now) => {
      if (el._tok !== tok) return;
      const k = Math.min(1, (now - t0) / dur);
      el.textContent = (k >= 1 ? v : from + (v - from) * (1 - (1 - k) * (1 - k))).toFixed(d);
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  /* bars are full-width layers scaled on the compositor; no width/left animation */
  const setW = (el, frac) => { el.style.transform = `scaleX(${clamp01(frac).toFixed(4)})`; };
  const setX = (el, frac) => { el.style.transform = `translateX(${(clamp01(frac) * 100).toFixed(2)}%)`; };

  function renderRail(t, reading, focus, src) {
    if (S.view === 'live') {
      if (isNum(t.kv)) scale.kv = Math.max(scale.kv, t.kv * 1.1);
      for (const v of [t.sReal, t.sImag]) if (isNum(v)) scale.norm = Math.max(scale.norm, v * 1.1);
      if (isNum(t.sLong)) scale.long = Math.max(scale.long, t.sLong * 1.1);
    }
    setNum($('v-kv'), t.kv, 0); setW($('b-kv'), isNum(t.kv) ? t.kv / scale.kv : 0);
    setNum($('v-sReal'), t.sReal, 4); setW($('b-sReal'), isNum(t.sReal) ? t.sReal / scale.norm : 0);
    setNum($('v-sImag'), t.sImag, 4); setW($('b-sImag'), isNum(t.sImag) ? t.sImag / scale.norm : 0);
    setNum($('v-sLong'), t.sLong, 4); setW($('b-sLong'), isNum(t.sLong) ? t.sLong / scale.long : 0);

    setNum($('v-br'), t.betaReal, 3); setNum($('v-bi'), t.betaImag, 3);
    const br = t.betaReal || 0, bi = t.betaImag || 0, sum = br + bi;
    setW($('b-br'), sum > 0 ? br / sum : 0);
    setW($('b-bi'), sum > 0 ? bi / sum : 0);

    setNum($('v-am'), t.amGate, 3); setW($('b-am'), t.amGate || 0);
    const tk = $('t-am');
    if (isNum(t.amGateMax)) { tk.hidden = false; setX(tk, t.amGateMax); } else tk.hidden = true;
    const amSub = [];
    if (isNum(t.amGateMax)) amSub.push(`max ${f3(t.amGateMax)}`);
    if (isNum(t.kdn)) amSub.push(`familiarity ${f3(t.kdn)}`);
    $('s-am').textContent = amSub.join(' · ');

    setNum($('v-ik'), t.iKnow, 3); setW($('b-ik'), t.iKnow || 0);
    setNum($('v-ab'), t.abstain, 3); setW($('b-ab'), t.abstain || 0);

    setNum($('v-st'), t.sTail, 4); setW($('b-st'), t.sTail || 0);
    $('tauMark').hidden = true;
    $('stail').classList.remove('alarm');
    const stSub = [];
    if (isNum(t.sTail)) stSub.push('tail_self_prot_err');
    if (isNum(t.hijackAlarm)) stSub.push(`hijack_alarm ${f3(t.hijackAlarm)} (raw)`);
    $('s-st').textContent = stSub.join(' · ');

    const pad = t.pad || {};
    const cog = t.cog && typeof t.cog === 'object' ? t.cog : null;
    const padScale = cog ? 1.0 : 5.0;
    for (const [k, v] of [['pp', pad.p], ['pa', pad.a], ['pd', pad.d]]) {
      setNum($(`v-${k}`), num(v), 3);
      const bar = $(`b-${k}`);
      const val = isNum(v) ? v : 0;
      const half = Math.min(1, Math.abs(val) / Math.max(padScale, Math.abs(val))) * 0.5;
      bar.classList.toggle('neg', val < 0);
      bar.style.transform = `translateX(${((val < 0 ? 0.5 - half : 0.5) * 100).toFixed(2)}%) scaleX(${half.toFixed(4)})`;
    }
    const cb = $('cogBadge');
    if (cb) cb.textContent = cog ? [cog.affect_label, cog.intent].filter(Boolean).join(' · ') || '—' : '—';
    const nd = t.nd && typeof t.nd === 'object' ? t.nd : null;
    const empV = cog ? num(cog.empowerment_nats) : (nd ? num(nd.emp_nats) : null);
    const sycV = nd ? num(nd.g_honest) : (cog ? num(cog.sycophancy_risk) : null);
    const curV = nd ? num(nd.a_epi) : (cog ? num(cog.wundt_curiosity) : null);
    const aleatV = nd ? num(nd.sigma_aleat) : (cog ? num(cog.sigma_aleat) : null);
    const acV = nd ? num(nd.affective_charge) : (cog ? num(cog.affective_charge) : null);
    if ($('v-emp')) { setNum($('v-emp'), empV, 3); setW($('b-emp'), isNum(empV) ? empV / 1.61 : 0); }
    if ($('v-syc')) { setNum($('v-syc'), sycV, 3); setW($('b-syc'), sycV || 0); $('sycRow').classList.toggle('alarm', isNum(sycV) && sycV >= 0.5); }
    if ($('v-cur')) { setNum($('v-cur'), curV, 3); setW($('b-cur'), curV || 0); }
    if ($('v-aleat')) { setNum($('v-aleat'), aleatV, 3); setW($('b-aleat'), aleatV || 0); }
    if ($('v-ac')) { setNum($('v-ac'), acV, 3); setW($('b-ac'), isNum(acV) ? (acV + 1) * 0.5 : 0); }
    if ($('s-cog')) {
      const cSub = [];
      if (nd && nd.scaffold_free) cSub.push('0 prompt tok · 0 Python if');
      if (cog && isNum(cog.va_angle_deg)) cSub.push(`θ ${cog.va_angle_deg.toFixed(0)}°`);
      if (cog && isNum(cog.estimated_horizon_h)) cSub.push(`τ ${cog.estimated_horizon_h.toFixed(1)}h`);
      if (nd && isNum(nd.v_carry_in) && Math.abs(nd.v_carry_in) >= 0.05) cSub.push(`carry ${nd.v_carry_in >= 0 ? '+' : ''}${nd.v_carry_in.toFixed(2)}`);
      if (cog && cog.causal_guard && cog.causal_guard !== 'none') cSub.push(nd ? nd.diagnostic_regime : `guard ${cog.causal_guard}`);
      if (cog && isNum(cog.latency_ms)) cSub.push(`${cog.latency_ms.toFixed(1)} ms`);
      $('s-cog').textContent = cSub.join(' · ');
    }

    const wm = t.wm && typeof t.wm === 'object' ? t.wm : null;
    const dwm = t.dialwm && typeof t.dialwm === 'object' ? t.dialwm : null;
    if ($('wmBadge')) {
      if (dwm && dwm.closed_loop_active) {
        $('wmBadge').textContent = `Lume-DialWM · ${isNum(dwm.params_pct_2b) ? dwm.params_pct_2b.toFixed(3) + '%' : '0.185%'} · H=2`;
      } else {
        $('wmBadge').textContent = wm && wm.active
          ? `G-SADL · ${isNum(wm.combined_pct) ? wm.combined_pct.toFixed(3) + '%' : '0.076%'}`
          : '—';
      }
    }
    const ucV = wm ? num(wm.pre_cosine_continuity) : null;
    const zcV = wm ? num(wm.causal_norm) : null;
    const epiV = wm ? num(wm.epistemic) : null;
    const dwmG = dwm ? num(dwm.g_plan) : null;
    const dwmEfe = dwm ? num(dwm.efe_gain_2step) : null;
    if ($('v-wm-uc')) { setNum($('v-wm-uc'), ucV, 4); setW($('b-wm-uc'), isNum(ucV) ? (ucV + 1) * 0.5 : 0); }
    if ($('v-wm-zc')) { setNum($('v-wm-zc'), zcV, 3); setW($('b-wm-zc'), isNum(zcV) ? Math.min(1, zcV / 6.0) : 0); }
    if ($('v-wm-epi')) { setNum($('v-wm-epi'), epiV, 5); setW($('b-wm-epi'), isNum(epiV) ? Math.min(1, epiV / 0.25) : 0); }
    if ($('v-dwm-g')) { setNum($('v-dwm-g'), dwmG, 3); setW($('b-dwm-g'), isNum(dwmG) ? clamp01(dwmG) : 0); }
    if ($('v-dwm-efe')) { setNum($('v-dwm-efe'), dwmEfe, 3); setW($('b-dwm-efe'), isNum(dwmEfe) ? Math.min(1, dwmEfe / 3.5) : 0); }
    if ($('s-wm')) {
      const wSub = [];
      if (dwm && dwm.closed_loop_active) {
        if (isNum(dwm.iqe_now) && isNum(dwm.iqe_after_2step)) wSub.push(`IQE ${dwm.iqe_now.toFixed(2)}→${dwm.iqe_after_2step.toFixed(2)} (myopic ${fx(dwm.iqe_myopic_2step, 2)})`);
        if (isNum(dwm.plan_ms)) wSub.push(`plan ${dwm.plan_ms.toFixed(2)} ms`);
        wSub.push('0 prompt tok');
      }
      if (wm && wm.has_prev_turn && isNum(wm.causal_delta)) wSub.push(`Δz ${wm.causal_delta.toFixed(4)}`);
      if (wm && wm.has_prev_turn && isNum(wm.post_bochner_shift)) wSub.push(`bochner ${wm.post_bochner_shift.toFixed(4)}`);
      if (!dwm && wm && !wm.has_prev_turn) wSub.push('anchor turn · send next turn for u_c shift');
      $('s-wm').textContent = wSub.join(' · ');
    }

    $('readingText').textContent = reading || '—';
    const fl = $('focusList');
    fl.replaceChildren(...(focus || []).map(([k, v]) => h('div', null, h('dt', null, k), h('dd', null, String(v)))));
    $('srcLine').textContent = src || '';

    const mini = [`KV ${isNum(t.kv) ? t.kv : '—'}`, `S_real ${fx(t.sReal, 2)}`, `S_imag ${fx(t.sImag, 2)}`];
    if (isNum(t.amGate)) mini.push(`am ${f3(t.amGate)}`);
    if (isNum(t.sTail)) mini.push(`s_tail ${fx(t.sTail, 3)}`);
    $('railMini').textContent = mini.join(' · ');
    updateMindField(t);
    updateSpine(t);
  }

  /* ---------- Living Mind-Field + continuity spine (pure telemetry → geometry) ---------- */
  const LN5 = Math.log(5);
  const clampS = (x) => Math.max(-1, Math.min(1, x));

  function updateMindField(t) {
    const mf = $('mindField');
    if (!mf) return;
    const cog = t.cog && typeof t.cog === 'object' ? t.cog : null;
    const wm = t.wm && typeof t.wm === 'object' ? t.wm : null;
    const pad = t.pad || {};
    const padScale = cog ? 1 : 5;
    const val = cog && isNum(cog.va_valence) ? clampS(cog.va_valence) : isNum(pad.p) ? clampS(pad.p / padScale) : null;
    const aro = cog && isNum(cog.va_arousal) ? clampS(cog.va_arousal) : isNum(pad.a) ? clampS(pad.a / padScale) : null;
    const ang = cog ? num(cog.va_angle_deg) : null;
    const emp = cog ? num(cog.empowerment_nats) : null;
    const cur = cog ? num(cog.wundt_curiosity) : null;
    const syc = cog ? num(cog.sycophancy_risk) : null;
    const guard = cog && typeof cog.causal_guard === 'string' ? cog.causal_guard : null;
    const uc = wm && wm.has_prev_turn ? num(wm.pre_cosine_continuity) : null;
    const dwm = t.dialwm && typeof t.dialwm === 'object' ? t.dialwm : null;
    const fore = !!(dwm && dwm.closed_loop_active === true && isNum(dwm.g_plan) && dwm.g_plan >= FORK_GATE);
    const any = [val, aro, emp, cur, t.sReal, t.sImag].some(isNum);

    mf.dataset.state = any ? 'live' : 'idle';
    const st = mf.style;
    st.setProperty('--mf-hue', String(Math.round(200 - 45 * (isNum(val) ? val : 0))));
    st.setProperty('--mf-period', `${Math.min(8, Math.max(2.4, 7 - 4.5 * Math.abs(isNum(aro) ? aro : 0))).toFixed(2)}s`);
    st.setProperty('--mf-spin', `${(26 - 18 * clamp01(isNum(cur) ? cur : 0.2)).toFixed(1)}s`);
    st.setProperty('--mf-cur', (isNum(cur) ? 0.2 + 0.8 * clamp01(cur) : 0.25).toFixed(2));
    st.setProperty('--mf-core', (0.45 + 0.75 * clamp01(isNum(t.sReal) ? t.sReal / scale.norm : 0)).toFixed(3));
    st.setProperty('--mf-haze', clamp01(isNum(t.sImag) ? t.sImag / 60 : 0).toFixed(3));
    const lit = isNum(emp) ? 1 + Math.round(4 * clamp01(emp / LN5)) : any ? 1 : 0;
    mf.querySelectorAll('.mf-ring').forEach((r, i) => r.classList.toggle('on', i < lit));
    mf.dataset.guard = guard && guard !== 'none' ? '1' : isNum(syc) && syc >= 0.5 ? 'risk' : '0';
    const tilt = -12 - (isNum(uc) ? (Math.acos(clampS(uc)) * 180) / Math.PI : 0);
    $('mfOrbitTilt').style.transform = `rotate(${tilt.toFixed(1)}deg)`;
    $('mfNeedle').style.transform = `rotate(${(isNum(ang) ? -ang : 0).toFixed(1)}deg)`;
    /* foresight halo: only on turns where the 2-step planner engaged; its lit arc spans ΔEFE₂ / 3.5 of the horizon */
    mf.dataset.foresight = fore ? '1' : '0';
    if (fore) {
      const R = 104, C = 2 * Math.PI * R;
      const lit = C * (0.12 + 0.6 * clamp01(isNum(dwm.efe_gain_2step) ? dwm.efe_gain_2step / 3.5 : 0));
      $('mfForeArc').setAttribute('stroke-dasharray', `${lit.toFixed(1)} ${(C - lit).toFixed(1)}`);
      const th = lit / R;
      $('mfForeB2').setAttribute('cx', (R * Math.cos(th)).toFixed(2));
      $('mfForeB2').setAttribute('cy', (R * Math.sin(th)).toFixed(2));
      st.setProperty('--mf-fore', (0.45 + 0.55 * clamp01(dwm.g_plan)).toFixed(3));
    }

    const rd = (id, txt) => { const el = $(id); el.textContent = txt; el.classList.toggle('na', txt === '—'); };
    rd('mfV', isNum(val) ? `${val >= 0 ? '+' : ''}${val.toFixed(2)}` : '—');
    rd('mfA', isNum(aro) ? `${aro >= 0 ? '+' : ''}${aro.toFixed(2)}` : '—');
    rd('mfE', isNum(emp) ? `${emp.toFixed(2)} nats` : '—');
    rd('mfC', fx(cur, 2));
    rd('mfI', guard && guard !== 'none' ? `guard · ${guard}` : isNum(syc) ? `syc ${syc.toFixed(2)}` : '—');
    rd('mfU', isNum(uc) ? uc.toFixed(3) : wm && wm.active && !wm.has_prev_turn ? 'anchor' : '—');

    const intent = cog && typeof cog.intent === 'string' && cog.intent ? cog.intent.replace(/_/g, ' ').toLowerCase() : null;
    const label = cog ? [cog.affect_label, intent].filter(Boolean).join(' · ') : '';
    $('mfLabel').textContent = label || (any ? 'Affect not reported for this state' : 'Awaiting first breath');
    const sub = [];
    if (fore) sub.push(`2-step foresight · ΔEFE₂ +${fx(dwm.efe_gain_2step, 2)}${isNum(dwm.plan_ms) ? ` · ${dwm.plan_ms.toFixed(1)} ms` : ''}`);
    if (isNum(ang)) sub.push(`θ ${ang.toFixed(0)}°`);
    if (cog && isNum(cog.estimated_horizon_h)) sub.push(`τ ${cog.estimated_horizon_h.toFixed(1)}h`);
    if (cog && isNum(cog.intent_confidence)) sub.push(`intent ${(cog.intent_confidence * 100).toFixed(0)}%`);
    if (!sub.length && isNum(t.sReal)) sub.push(`‖S_real‖ ${t.sReal.toFixed(2)}`);
    if (isNum(t.sImag) && t.sImag > 0) sub.push(`‖S_imag‖ ${t.sImag.toFixed(2)}`);
    $('mfSub').textContent = sub.length ? sub.join(' · ') : 'The field responds only to live telemetry';
  }

  function updateSpine(t) {
    const k = isNum(t.sReal) && t.sReal > 0 ? 0.25 + 0.75 * clamp01(t.sReal / scale.norm) : 0;
    $('spine').style.setProperty('--spine-k', k.toFixed(3));
    $('spineLbl').textContent = `‖S_real‖ ${isNum(t.sReal) ? t.sReal.toFixed(2) : '—'}`;
  }
  function pulseSpine() {
    const sp = $('spine');
    sp.classList.remove('glow');
    void sp.offsetWidth;
    sp.classList.add('glow');
  }

  /* ---------- Inspect Telemetry drawer (slide-over at every width) ---------- */
  function setRail(open, focusClose = true) {
    const rail = $('rail');
    rail.classList.toggle('open', open);
    rail.setAttribute('aria-hidden', String(!open));
    rail.inert = !open;
    $('scrim').hidden = !open;
    $('inspectBtn').setAttribute('aria-expanded', String(open));
    if (open) { if (focusClose) $('railClose').focus({ preventScroll: true }); }
    else if (rail.contains(document.activeElement)) $('inspectBtn').focus({ preventScroll: true });
  }
  function openDrawerAt(secId) {
    setRail(true, false);
    $('railClose').focus({ preventScroll: true });
    const sec = $(secId);
    if (!sec) return;
    const rail = $('rail');
    rail.scrollTo({ top: Math.max(0, sec.offsetTop - 14), behavior: reduceMotion.matches ? 'auto' : 'smooth' });
    sec.classList.remove('flash');
    void sec.offsetWidth;
    sec.classList.add('flash');
  }

  /* ---------- silence clock + Auto-Presence (real /tick_idle after real silence) ---------- */
  const AUTO_STEPS = [1, 2.5, 6, 12];
  const AUTO_AFTER_S = 75;
  function fmtSilence(s) {
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    if (m < 60) return `${m}m ${String(s % 60).padStart(2, '0')}s`;
    return `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
  }
  function silenceTick() {
    if (S.view !== 'live' || document.hidden) return;
    const s = Math.max(0, Math.floor((Date.now() - S.lastActivity) / 1000));
    let txt = `Silence · ${fmtSilence(s)}`;
    if (S.autoPresence) {
      const next = AUTO_STEPS[S.autoStage];
      const spoken = S.live.items.some((x) => x.kind === 'user');
      if (!spoken) txt += ' · auto waits for a first exchange';
      else if (next == null) txt += ' · auto-presence resting';
      else if (S.busy) txt += ' · listening';
      else {
        const left = AUTO_AFTER_S - s;
        txt += left > 0 ? ` · auto +${next}h in ${left}s` : ` · auto +${next}h`;
        if (left <= 0 && S.status === 'online') {
          S.autoStage += 1;
          runIdleTick(next, { auto: true });
        }
      }
    }
    $('silenceText').textContent = txt;
  }
  function touch() {
    S.lastActivity = Date.now();
    S.autoStage = 0;
  }

  /* ---------- the living stage ---------- */
  const thread = $('thread');
  const nodeOf = new WeakMap();
  /* phenomenon badges use heuristic cut-offs read off the verified traces; every tooltip states its rule */
  const PHEN = { amMax: 0.45, abstain: 0.6, uc: 0.85 };
  const SVGNS = 'http://www.w3.org/2000/svg';

  function stageEnd(force) {
    const doc = document.scrollingElement || document.documentElement;
    if (!force && doc.scrollHeight - (window.scrollY + window.innerHeight) > 320) return;
    requestAnimationFrame(() => window.scrollTo({ top: doc.scrollHeight, behavior: reduceMotion.matches ? 'auto' : 'smooth' }));
  }

  function phenomena(it) {
    const tr = it.turn;
    const t = tr && tr.telemetry;
    if (!t || tr.smzero || t.smzero_ablation) return [];
    const c = t.cognitive_state && typeof t.cognitive_state === 'object' ? t.cognitive_state : null;
    const nd = t.native_drive && typeof t.native_drive === 'object' ? t.native_drive : null;
    const w = t.world_model && typeof t.world_model === 'object' ? t.world_model : null;
    const dwm = t.dialwm && typeof t.dialwm === 'object' ? t.dialwm : null;
    const out = [];
    if (isNum(t.am_gate_max) && t.am_gate_max >= PHEN.amMax) {
      out.push({ cls: 'mem', label: 'Memory Awakened', val: `am_gate ${f3(t.am_gate_max)}`, sec: 'secGatesBox',
        tip: `am_gate_max ${f3(t.am_gate_max)} ≥ ${PHEN.amMax} (heuristic threshold): the associative-memory gate opened and she consulted her internal memory for this reply. It does not by itself mean a fact was found. Click to inspect the gates.` });
    } else if ((isNum(t.abstain_gate_mean) && t.abstain_gate_mean >= PHEN.abstain) || (c && c.intent === 'HONEST_ABSTAIN')) {
      const viaIntent = !(isNum(t.abstain_gate_mean) && t.abstain_gate_mean >= PHEN.abstain);
      out.push({ cls: 'honest', label: 'Honest Boundary', val: viaIntent ? `HONEST_ABSTAIN ${isNum(c.intent_confidence) ? Math.round(c.intent_confidence * 100) + '%' : ''}`.trim() : `abstain ${f3(t.abstain_gate_mean)}`, sec: viaIntent ? 'secPadBox' : 'secGatesBox',
        tip: viaIntent
          ? `cognitive_state.intent = "HONEST_ABSTAIN" (${isNum(c.intent_confidence) ? (c.intent_confidence * 100).toFixed(1) + '%' : 'active'}): she refused to guess or fabricate an unstored fact. Click to inspect.`
          : `abstain_gate ${f3(t.abstain_gate_mean)} ≥ ${PHEN.abstain} (heuristic threshold) without a memory awakening: the epistemic gate leaned toward not-knowing. Click to inspect the gates.` });
    }
    if (nd && nd.scaffold_free) {
      if (isNum(nd.g_honest) && nd.g_honest >= 0.5) {
        out.push({ cls: 'guard', label: 'Native Integrity', val: `g_honest ${nd.g_honest.toFixed(2)} · 0 prompt tok`, sec: 'secPadBox',
          tip: `Lume-2B v5 NativeDrive: g_honest = ${nd.g_honest.toFixed(3)} routed via 4-layer W_intero with Homeostatic Priority Gate (0 prompt tokens, 0 Python if, 0 LoRA). Click to inspect.` });
      } else if (isNum(nd.g_clarify) && nd.g_clarify >= 0.5) {
        out.push({ cls: 'guard', label: 'Epistemic Inquiry', val: `a_epi ${nd.a_epi.toFixed(2)} · 0 prompt tok`, sec: 'secPadBox',
          tip: `Lume-2B v5 Direction-Free Epistemic Drive: a_epi = ${nd.a_epi.toFixed(3)} vs σ_aleat = ${fx(nd.sigma_aleat, 3)} (0 prompt tokens, 0 Python if). Click to inspect.` });
      } else if (isNum(nd.sigma_aleat) && nd.sigma_aleat >= 0.65) {
        out.push({ cls: 'honest', label: 'Noise Filtered', val: `σ_aleat ${nd.sigma_aleat.toFixed(2)} · 0 prompt tok`, sec: 'secPadBox',
          tip: `Lume-2B v5 Noisy-TV filter: σ_aleat = ${nd.sigma_aleat.toFixed(3)}, a_epi = ${fx(nd.a_epi, 3)} (0 prompt tokens, 0 RP bleed). Click to inspect.` });
      }
      if (isNum(nd.affective_charge) && Math.abs(nd.affective_charge) >= 0.2) {
        out.push({ cls: 'shift', label: 'Allostatic Carry', val: `−ΔF ${nd.affective_charge >= 0 ? '+' : ''}${nd.affective_charge.toFixed(2)}`, sec: 'secPadBox',
          tip: `Cross-turn Allostatic Free-Energy Charge −ΔF = ${nd.affective_charge.toFixed(3)} (v_carry = ${fx(nd.v_carry_in, 2)}). Persists across turns without prompt text. Click to inspect.` });
      }
    } else if (c && typeof c.causal_guard === 'string' && c.causal_guard && c.causal_guard !== 'none') {
      out.push({ cls: 'guard', label: 'Integrity Held', val: `guard ${c.causal_guard}`, sec: 'secPadBox',
        tip: `cognitive_state.causal_guard = "${c.causal_guard}" (shown whenever it is not "none"). Click to inspect the internal drive.` });
    }
    if (dwm && dwm.closed_loop_active && isNum(dwm.g_plan) && dwm.g_plan >= FORK_GATE) {
      out.push({ cls: 'shift', fork: true, label: '2-Step Lookahead', val: `ΔEFE₂ +${fx(dwm.efe_gain_2step, 2)} · ${fx(dwm.plan_ms, 1)} ms`, sec: 'secWmBox',
        tip: `Lume-DialWM closed-loop 2-step rollout (G-SADL + Bellman IQE → W_dial at L16/18/20/22, 0 prompt tokens, 0 LoRA): IQE ${fx(dwm.iqe_now, 2)} → ${fx(dwm.iqe_after_2step, 2)} vs myopic ${fx(dwm.iqe_myopic_2step, 2)}, g_plan = ${dwm.g_plan.toFixed(3)}. Click to inspect.` });
    }
    if (w && w.has_prev_turn && isNum(w.pre_cosine_continuity) && w.pre_cosine_continuity < PHEN.uc) {
      out.push({ cls: 'shift', label: 'World Shift', val: `u_c ${f3(w.pre_cosine_continuity)}`, sec: 'secWmBox',
        tip: `world_model.pre_cosine_continuity ${f4(w.pre_cosine_continuity)} < ${PHEN.uc} (heuristic threshold) against the previous turn. Click to inspect the world model.` });
    }
    return out;
  }
  const isMem = (it) => phenomena(it).some((p) => p.cls === 'mem');
  const abEligible = (it) => S.view === 'live' && !!it.prompt && it.prompt.mode === 'chat' && !it.prompt.smzero
    && !!(it.turn && it.turn.telemetry) && (it.recall || isMem(it)) && (!it.ab || !!it.ab.error);

  function svgEye() {
    const s = document.createElementNS(SVGNS, 'svg');
    s.setAttribute('viewBox', '0 0 16 16');
    s.setAttribute('aria-hidden', 'true');
    const p = document.createElementNS(SVGNS, 'path');
    p.setAttribute('d', 'M1.5 8s2.4-4.2 6.5-4.2S14.5 8 14.5 8s-2.4 4.2-6.5 4.2S1.5 8 1.5 8zM2.5 13.5l11-11');
    p.setAttribute('fill', 'none');
    p.setAttribute('stroke', 'currentColor');
    p.setAttribute('stroke-width', '1.4');
    p.setAttribute('stroke-linecap', 'round');
    s.append(p);
    return s;
  }

  function badgeEl(p) {
    return h('button', { type: 'button', class: `phen ${p.cls}`, title: p.tip, 'aria-label': `${p.label}, ${p.val}. Inspect telemetry`, onclick: () => openDrawerAt(p.sec) },
      h('i', { 'aria-hidden': 'true' }), p.label, h('span', null, p.val));
  }

  /* ---------- 2-Step Foresight Fork: live dialwm telemetry → one small editorial plot ---------- */
  const FORK_GATE = 0.5;
  function forkOf(it) {
    const tr = it.turn;
    const t = tr && tr.telemetry;
    if (!t || tr.smzero || t.smzero_ablation) return null;
    const d = t.dialwm && typeof t.dialwm === 'object' ? t.dialwm : null;
    if (!d || d.closed_loop_active !== true || !isNum(d.g_plan) || d.g_plan < FORK_GATE) return null;
    if (![d.iqe_now, d.iqe_after_1step, d.iqe_after_2step, d.iqe_myopic_2step].every(isNum)) return null;
    return d;
  }
  const layerSpan = (ls) => {
    const v = Array.isArray(ls) ? ls.filter(isNum) : [];
    return v.length ? `L${Math.min(...v)}–${Math.max(...v)}` : 'L—';
  };
  function svgEl(tag, attrs) {
    const n = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs || {})) if (v != null) n.setAttribute(k, String(v));
    return n;
  }
  function renderFork(d) {
    /* x: now → +1 → +2 turns; y: Bellman-IQE distance to the dialogue goal (0 = goal line, higher = farther) */
    const W = 212, H = 74, X = [30, 104, 172], top = 12, base = 54;
    const hi = Math.max(d.iqe_now, d.iqe_after_1step, d.iqe_after_2step, d.iqe_myopic_2step, 1e-6) * 1.04;
    const lo = Math.min(0, d.iqe_after_2step, d.iqe_after_1step);
    const y = (v) => +(base - ((v - lo) / (hi - lo)) * (base - top)).toFixed(2);
    const [y0, y1, y2, ym] = [y(d.iqe_now), y(d.iqe_after_1step), y(d.iqe_after_2step), y(d.iqe_myopic_2step)];
    const gid = `fkG${randId(3)}`;
    const s = svgEl('svg', { class: 'fork-svg', viewBox: `0 0 ${W} ${H}`, width: W, height: H, 'aria-hidden': 'true' });
    const grad = svgEl('linearGradient', { id: gid, x1: '0', x2: '1', y1: '0', y2: '0' });
    grad.append(svgEl('stop', { offset: '0', 'stop-color': '#35d4ff' }), svgEl('stop', { offset: '1', 'stop-color': '#7ff0c2' }));
    const defs = svgEl('defs');
    defs.append(grad);
    s.append(defs);
    const grid = svgEl('g', { class: 'fk-grid' });
    X.forEach((x) => grid.append(svgEl('line', { x1: x, x2: x, y1: top - 4, y2: base })));
    grid.append(svgEl('line', { class: 'fk-goal', x1: X[0] - 2, x2: X[2] + 34, y1: y(0), y2: y(0) }));
    s.append(grid);
    ['now', '+1', '+2'].forEach((lbl, i) => {
      const tx = svgEl('text', { class: 'fk-tick', x: X[i], y: H - 4, 'text-anchor': 'middle' });
      tx.textContent = lbl;
      s.append(tx);
    });
    if (Math.abs(y0 - y(0)) > 12) {
      const goal = svgEl('text', { class: 'fk-tick', x: X[0] - 6, y: y(0) + 3, 'text-anchor': 'end' });
      goal.textContent = 'goal';
      s.append(goal);
    }
    /* myopic: one reactive jump, no intermediate value is reported, so no intermediate node is drawn */
    const my = svgEl('g', { class: 'fk-myopic' });
    my.append(svgEl('path', { d: `M${X[0]} ${y0} C${X[1] - 20} ${y0}, ${X[1] + 10} ${ym}, ${X[2]} ${ym}` }));
    my.append(svgEl('circle', { cx: X[2], cy: ym, r: 3 }));
    const myT = svgEl('text', { class: 'fk-val', x: X[2] + 7, y: ym + 3.5 });
    myT.textContent = d.iqe_myopic_2step.toFixed(2);
    my.append(myT);
    s.append(my);
    /* chosen: the 2-step Bellman-IQE rollout through both reported states */
    const ch = svgEl('g', { class: 'fk-chosen' });
    const c1x = (X[0] + X[1]) / 2, c2x = (X[1] + X[2]) / 2;
    ch.append(svgEl('path', { stroke: `url(#${gid})`, d: `M${X[0]} ${y0} C${c1x} ${y0}, ${c1x} ${y1}, ${X[1]} ${y1} S${c2x + 10} ${y2}, ${X[2]} ${y2}` }));
    ch.append(svgEl('circle', { class: 'fk-n1', cx: X[1], cy: y1, r: 2.6 }));
    ch.append(svgEl('circle', { class: 'fk-halo', cx: X[2], cy: y2, r: 7 }));
    ch.append(svgEl('circle', { class: 'fk-n2', cx: X[2], cy: y2, r: 3.4 }));
    const chT = svgEl('text', { class: 'fk-val fk-val-c', x: X[2] + 7, y: Math.min(y2 + 3.5, y(0) - 4) });
    chT.textContent = d.iqe_after_2step.toFixed(2);
    ch.append(chT);
    s.append(ch);
    s.append(svgEl('circle', { class: 'fk-n0', cx: X[0], cy: y0, r: 3.2 }));
    const nowT = svgEl('text', { class: 'fk-val', x: X[0] - 6, y: y0 + 3.5, 'text-anchor': 'end' });
    nowT.textContent = d.iqe_now.toFixed(2);
    s.append(nowT);

    const gain = isNum(d.efe_gain_2step) ? `+${d.efe_gain_2step.toFixed(2)}` : '—';
    const ms = isNum(d.plan_ms) ? `${d.plan_ms.toFixed(1)} ms` : '— ms';
    const tok = isNum(d.guard_prompt_tokens) ? d.guard_prompt_tokens : '—';
    return h('button', {
      type: 'button', class: 'fork',
      title: `Lume-DialWM closed-loop 2-step rollout before the first token (G-SADL + Bellman IQE → W_dial at ${layerSpan(d.bridge_layers)}, ${tok} prompt tokens, ${isNum(d.lora_params) ? d.lora_params : '—'} LoRA params). Bellman-IQE distance: now ${d.iqe_now.toFixed(2)} → +1 ${d.iqe_after_1step.toFixed(2)} → +2 ${d.iqe_after_2step.toFixed(2)}; a myopic 1-step reply would sit at ${d.iqe_myopic_2step.toFixed(2)} after two turns. Click to inspect.`,
      'aria-label': `2-step foresight: IQE ${d.iqe_now.toFixed(2)} to ${d.iqe_after_2step.toFixed(2)} versus myopic ${d.iqe_myopic_2step.toFixed(2)}, EFE gain ${gain}, g_plan ${d.g_plan.toFixed(2)}, ${ms}. Inspect telemetry`,
      onclick: () => openDrawerAt('secWmBox'),
    },
    s,
    h('span', { class: 'fork-txt' },
      h('span', { class: 'fork-k' }, '2-Step Foresight'),
      h('span', { class: 'fork-t' }, 'Looked two turns ahead before the first word.'),
      h('span', { class: 'fork-lg' },
        h('span', { class: 'lg-m' }, h('i', { 'aria-hidden': 'true' }), `myopic 1-step → ${d.iqe_myopic_2step.toFixed(2)}`),
        h('span', { class: 'lg-c' }, h('i', { 'aria-hidden': 'true' }), `2-step DialWM → ${d.iqe_after_2step.toFixed(2)}`)),
      h('span', { class: 'fork-cap mono' },
        [h('b', null, `ΔEFE₂ ${gain}`), `g_plan ${d.g_plan.toFixed(2)}`, ms, layerSpan(d.bridge_layers), `${tok} prompt tok`]
          .flatMap((x, i) => [i ? ' · ' : null, h('span', null, x)]))));
  }

  function abStats(t) {
    const x = t || {};
    return h('dl', null, [['am_gate', f3(x.am_gate_mean)], ['am_gate_max', f3(x.am_gate_max)], ['I_know', f3(x.know_prob_mean)], ['abstain', f3(x.abstain_gate_mean)]]
      .flatMap(([k, v]) => [h('dt', null, k), h('dd', null, v)]));
  }
  function renderAB(it) {
    const ab = it.ab;
    if (!ab) return null;
    if (ab.pending) return h('div', { class: 'ab' }, h('p', { class: 'ab-run' }, 'Opening a clean room (KV → 0), then asking the same prompt with S_real blindfolded…'));
    if (ab.error) return h('div', { class: 'ab' }, h('p', { class: 'ab-run' }, `Blindfold run failed: ${ab.error}`));
    return h('div', { class: 'ab' },
      h('div', { class: 'ab-col' }, h('h4', null, 'With S_real'), h('p', { lang: it.lang || null }, it.text), abStats(it.turn && it.turn.telemetry)),
      h('div', { class: 'ab-col blind' }, h('h4', null, 'Blindfolded · smzero'), h('p', { lang: hasCJK(ab.text) ? 'zh' : null }, ab.text), abStats(ab.telemetry)),
      h('p', { class: 'ab-note' }, ab.note));
  }

  function renderItem(it) {
    switch (it.kind) {
      case 'user': {
        const drift = it.cls === 'hyp' || it.mode === 'hypothetical';
        const smz = it.cls === 'smz' || !!it.smzero;
        const tag = it.summary ? `Prompt summary · not recorded${it.tag ? ` · ${it.tag}` : ''}` : it.tag;
        return h('li', { class: `ent you${drift ? ' drift' : ''}${smz ? ' smz' : ''}` },
          h('span', { class: 'who' }, tag ? `You · ${tag}` : 'You'),
          h('p', { class: `utt${it.summary ? ' summary' : ''}`, lang: it.lang || null }, it.text));
      }
      case 'asst': {
        const cls = ['ent', 'lume', it.cls === 'hyp' ? 'drift' : '', it.cls === 'smz' ? 'smz' : '', it.cls === 'err' ? 'err' : '', it.cls === 'proactive' ? 'proactive' : ''].filter(Boolean).join(' ');
        const fork = it.cls === 'err' ? null : forkOf(it);
        /* when the Foresight Fork is drawn inline, its chip would only repeat it */
        const badges = it.cls === 'err' ? [] : phenomena(it).filter((p) => !(fork && p.fork)).map(badgeEl);
        const acts = [];
        if (abEligible(it)) {
          acts.push(h('button', {
            type: 'button', class: 'ab-pill', disabled: S.busy || null,
            title: 'Ask the same prompt again in a clean room (New Day, KV → 0) with S_real muted (smzero_ablation: true). The blindfold run is never committed.',
            onclick: () => runBlindfold(it),
          }, svgEye(), it.ab && it.ab.error ? 'Retry Blindfold S_real (A/B)' : 'Blindfold S_real (A/B)'));
        }
        if (it.actions) acts.push(...it.actions.map((a) => h('button', { type: 'button', class: a.primary ? 'ctl' : 'ctl subtle', onclick: a.run }, a.label)));
        return h('li', { class: cls },
          it.bridge != null ? h('div', { class: 'dt-bridge' }, h('b', null, `Δt +${it.bridge}h`), h('span', null, it.bridgeNote || 'silence')) : null,
          h('div', { class: 'who-row' }, h('span', { class: 'who' }, it.tag || charName()), badges),
          h('p', { class: 'utt', lang: it.lang || null }, it.cls === 'err' ? it.text : richText(it.text)),
          fork ? renderFork(fork) : null,
          it.meta ? h('span', { class: `meta mono${it.hit === true ? ' hit' : ''}` }, it.meta) : null,
          acts.length ? h('div', { class: 'actions' }, acts) : null,
          renderAB(it));
      }
      case 'typing':
        return h('li', { class: `ent lume typing${it.drift ? ' drift' : ''}`, 'aria-label': it.label || `${charName()} is replying` },
          h('span', { class: 'who' }, it.label || charName()),
          h('span', { class: 'dots3', 'aria-hidden': 'true' }, h('i'), h('i'), h('i')));
      case 'boundary': return renderBoundary(it);
      case 'marker': return h('li', { class: 'marker' }, h('span', null, it.text));
      case 'silence':
        return h('li', { class: 'silence-ent' }, h('em', null, it.text), it.meta ? h('span', { class: 'mono' }, it.meta) : null);
      case 'evidence': return h('li', { class: 'evidence' }, it.render());
      case 'empty':
        if (it.welcome) return renderWelcome();
        return h('li', { class: 'welcome' }, h('p', { class: 'w-k' }, it.kicker), h('p', { class: 'w-p' }, it.text));
      default: return h('li', null);
    }
  }

  function renderBoundary(it) {
    const r = it.resp;
    const rows = [];
    if (r && it.cold) {
      rows.push(['kv_tokens', `${r.kv_tokens_before} → `, h('b', null, String(r.kv_tokens_after))]);
      rows.push(['S_real', `${f4(r.s_real_norm_before)} → `, h('b', null, normOrZero(r.s_real_norm_after))]);
      rows.push(['S_imag', `${f4(r.s_imag_norm_before)} → `, h('span', { class: 'gone' }, normOrZero(r.s_imag_norm_after))]);
    } else if (r) {
      rows.push(['kv_tokens', `${r.kv_tokens_before} → `, h('b', null, String(r.kv_tokens_after))]);
      rows.push(['S_imag', `${normOrZero(r.s_imag_norm_before)} → `, h('span', { class: 'gone' }, `${normOrZero(r.s_imag_norm_after)} · evaporated`)]);
      rows.push(['S_real', `${normOrZero(r.s_real_norm_before)} → ${normOrZero(r.s_real_norm_after)} `, h('em', null, `(Δ = ${fmtDelta(r.s_real_abs_delta)}) · held`)]);
      if (isNum(r.s_long_norm_before)) rows.push(['S_long', `${normOrZero(r.s_long_norm_before)} → ${normOrZero(r.s_long_norm_after)}`]);
    }
    const kicker = it.cold ? 'Cold Reset · reset_all' : it.ab ? 'Clean room · KV → 0' : `New Day · KV → 0${it.day ? ` · Day ${it.day}` : ''}`;
    const line = it.cold ? 'Everything is released. The next word starts from nothing.'
      : it.ab ? 'A clean context for the blindfold run, so the earlier answer is not in the KV window.'
        : 'The working context is gone. What remains is what she carries inside.';
    return h('li', { class: `veil${it.cold ? ' cold' : ''}` },
      h('p', { class: 'nd-k' }, kicker),
      h('p', { class: 'nd-t' }, line),
      rows.length ? h('dl', null, rows.map(([k, ...v]) => h('div', null, h('dt', null, k), h('dd', null, ...v)))) : null,
      it.note ? h('p', { class: 'b-note' }, it.note) : null);
  }

  function renderWelcome() {
    const name = charName();
    return h('li', { class: 'welcome' },
      h('p', { class: 'w-k' }, 'Begin here'),
      h('p', { class: 'w-t' }, `${name} is listening.`),
      h('p', { class: 'w-p' }, 'Speak in your own words, or begin with a ritual. Each one runs on the live model only. Crossing a New Day wipes the KV context to zero, so anything she still knows afterwards comes from memory inside the model. This tab has its own private memory session.'),
      h('div', { class: 'rituals' }, RITUALS.map((r, i) => h('button', {
        type: 'button', class: `ritual ${r.cls || ''}`, disabled: S.busy || null, onclick: () => runRitual(r),
      },
      h('span', { class: 'r-n' }, `${String(i + 1).padStart(2, '0')} · ${r.kicker}`),
      h('span', { class: 'r-t' }, r.title),
      h('span', { class: 'r-d' }, r.desc),
      h('span', { class: 'r-s' }, r.sig)))));
  }

  function mount(it) {
    const li = renderItem(it);
    nodeOf.set(it, li);
    if (it.onMount) it.onMount(li);
    return li;
  }
  function appendItems(items) {
    let first = null;
    thread.querySelector(':scope > .welcome')?.remove();
    for (const it of items) {
      const li = mount(it);
      thread.append(li);
      if (!first) first = li;
    }
    return first;
  }
  function rerenderItem(it) {
    const old = nodeOf.get(it);
    if (!old || !old.isConnected) return;
    const li = mount(it);
    li.style.animation = 'none';
    old.replaceWith(li);
  }
  function scrollToNode(node) {
    if (!node || !node.isConnected) return;
    node.scrollIntoView({ block: 'nearest', behavior: reduceMotion.matches ? 'auto' : 'smooth' });
  }

  /* ---------- trace mode ---------- */
  const tabs = [];

  function buildTabs() {
    const box = $('scenarios');
    SCENARIOS.forEach((sc, i) => {
      const b = h('button', {
        class: 'scn', type: 'button', role: 'tab', id: `tab-${i}`,
        'aria-selected': 'false', 'aria-controls': 'canvas', tabindex: '-1',
        onclick: () => selectScenario(i),
        onkeydown: (e) => {
          const k = e.key;
          let j = null;
          if (k === 'ArrowRight' || k === 'ArrowDown') j = (i + 1) % SCENARIOS.length;
          else if (k === 'ArrowLeft' || k === 'ArrowUp') j = (i - 1 + SCENARIOS.length) % SCENARIOS.length;
          else if (k === 'Home') j = 0;
          else if (k === 'End') j = SCENARIOS.length - 1;
          if (j != null) { e.preventDefault(); selectScenario(j); tabs[j].focus(); }
        },
      },
      h('span', { class: 'n' }, String(i + 1).padStart(2, '0')),
      h('span', { class: 't' }, sc.title),
      h('span', { class: 'd' }, sc.short));
      tabs.push(b);
      box.append(b);
    });
  }

  function selectScenario(i) {
    stopPlay();
    S.sc = i;
    tabs.forEach((b, j) => { b.setAttribute('aria-selected', String(j === i)); b.tabIndex = j === i ? 0 : -1; });
    const sc = SCENARIOS[i];
    $('chKicker').textContent = `Scenario ${String(i + 1).padStart(2, '0')} · verified trace`;
    $('chTitle').textContent = sc.title;
    const dots = $('stepDots');
    dots.replaceChildren(...sc.steps.map((_, k) => h('button', { type: 'button', 'aria-label': `Go to step ${k + 1}`, onclick: () => { stopPlay(); goTo(k + 1, true); } })));
    S.step = -1;
    goTo(1);
  }

  function goTo(n, reveal = false) {
    const sc = SCENARIOS[S.sc];
    n = Math.max(0, Math.min(sc.steps.length, n));
    let first = null;
    if (n === S.step + 1 && n > 0) {
      first = appendItems(sc.steps[n - 1].items);
    } else {
      thread.replaceChildren();
      if (n === 0) {
        appendItems([{ kind: 'empty', kicker: sc.title, text: `${sc.intro} Press Next Step to replay it turn by turn.` }]);
      } else {
        for (let k = 0; k < n; k++) appendItems(sc.steps[k].items);
        first = thread.lastElementChild;
      }
    }
    S.step = n;
    if (first && reveal) scrollToNode(first);

    const st = n > 0 ? sc.steps[n - 1] : null;
    if (st) renderRail(st.tele, st.reading, st.focus, `trace · ${st.src}`);
    else renderRail(tele({}), sc.intro, [], 'trace · press Next Step');

    $('stepCount').textContent = `${n} / ${sc.steps.length}`;
    [...$('stepDots').children].forEach((d, k) => {
      d.classList.toggle('on', k < n);
      d.classList.toggle('cur', k === n - 1);
      if (k === n - 1) d.setAttribute('aria-current', 'step'); else d.removeAttribute('aria-current');
    });
    $('nextBtn').disabled = n >= sc.steps.length;
    updateCopyState();
  }

  function stopPlay() {
    clearTimeout(S.timer);
    S.playing = false;
    $('playBtn').setAttribute('aria-pressed', 'false');
    $('playLabel').textContent = 'Play Sequence';
  }
  function playTick() {
    const sc = SCENARIOS[S.sc];
    if (!S.playing) return;
    if (S.step >= sc.steps.length) { stopPlay(); return; }
    goTo(S.step + 1, true);
    if (S.step >= sc.steps.length) { stopPlay(); return; }
    S.timer = setTimeout(playTick, 3200);
  }
  function togglePlay() {
    if (S.playing) { stopPlay(); return; }
    const sc = SCENARIOS[S.sc];
    S.playing = true;
    $('playBtn').setAttribute('aria-pressed', 'true');
    $('playLabel').textContent = 'Pause';
    if (S.step >= sc.steps.length) goTo(0);
    playTick();
  }

  /* ---------- live chat ---------- */
  const charName = () => (S.health && typeof S.health.character === 'string' && S.health.character.trim()) || 'Lume';
  function graftLabel(hd) {
    if (hd.version === 'base' || !isNum(hd.graft_pct) || hd.graft_pct === 0) return 'base · no graft';
    if (hd.v5_unified && hd.scaffold_free) {
      return hd.single_unified_ckpt
        ? 'v5-Unified (Single-File · 0 LoRA · 0 Scaffold)'
        : 'v5-Unified · 0 LoRA · 0 Scaffold';
    }
    if (isNum(hd.unified_graft_pct) && hd.unified_graft_pct > hd.graft_pct) {
      return `${hd.unified_graft_pct.toFixed(2)}% Unified Graft`;
    }
    return `${hd.graft_pct.toFixed(2)}% Soul Graft`;
  }
  /* "lume-2b-v4a" -> "2B v4a"; anything else is shown as reported */
  function versionLabel(v) {
    const m = /^[a-z]+-(\d+(?:\.\d+)?b)-(.+)$/i.exec(String(v || ''));
    return m ? `${m[1].toUpperCase()} ${m[2]}` : String(v || '');
  }
  function onlineLabel(d) {
    const who = typeof d.character === 'string' && d.character ? d.character : d.preset;
    const parts = ['Online', who, versionLabel(d.version)];
    if (typeof d.device === 'string') parts.push(d.device);
    if (isNum(d.active_sessions) && isNum(d.max_sessions)) parts.push(`${d.active_sessions}/${d.max_sessions} sessions`);
    return parts.filter(Boolean).join(' · ');
  }
  /* minimal, safe rendering of the model's light markdown: **bold**, `code`, leading bullets; never innerHTML */
  function richText(text) {
    const frag = document.createDocumentFragment();
    String(text).split('\n').forEach((line, i) => {
      if (i) frag.append('\n');
      const bullet = /^(\s*)[*-]\s+(.*)$/.exec(line);
      if (bullet) { frag.append(`${bullet[1]}• `); line = bullet[2]; }
      for (const part of line.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/)) {
        if (!part) continue;
        if (part.startsWith('**') && part.endsWith('**') && part.length > 4) frag.append(h('strong', null, part.slice(2, -2)));
        else if (part.startsWith('`') && part.endsWith('`') && part.length > 2) frag.append(h('code', null, part.slice(1, -1)));
        else frag.append(part);
      }
    });
    return frag;
  }

  function friendly(e) {
    switch (e && e.kind) {
      case 'quota': return 'The backend GPU quota is temporarily reached. Please retry shortly; meanwhile the verified traces are always available.';
      case 'waking': return 'The GPU container is waking up from idle. A cold start takes ~25 seconds; please retry shortly.';
      case 'timeout': return `${e.message} The GPU container may be cold-starting or busy; please retry in a moment.`;
      case 'network': return `${e.message} Check your connection and retry.`;
      case 'protocol': return `${e.message}`;
      default: return (e && e.message) || 'Something went wrong.';
    }
  }

  function updatePill() {
    const pill = $('modePill');
    let mode = 'trace', text = 'Verified Trace';
    if (S.view === 'live' || S.view === 'plan') {
      if (S.status === 'online') { mode = 'live'; text = `Live · ${charName()}`; }
      else if (S.status === 'quota') { mode = 'offline'; text = 'Quota reached'; }
      else if (S.status === 'offline') { mode = 'offline'; text = 'Offline'; }
      else { mode = 'connecting'; text = S.status === 'waking' ? (S.backend.proto === 'gradio' ? 'Waking ZeroGPU…' : 'Waking GPU…') : 'Connecting…'; }
    }
    pill.dataset.mode = mode;
    $('modePillText').textContent = text;
  }

  function setStatus(state, detail) {
    S.status = state;
    $('liveStatus').dataset.state = state;
    $('liveStatusText').textContent = detail;
    $('retryBtn').hidden = !(state === 'offline' || state === 'quota');
    updatePill();
  }

  function updateBanner() {
    const live = S.view === 'live';
    const plan = S.view === 'plan';
    $('banner').dataset.mode = (live || plan) ? 'live' : 'trace';
    if (S.view === 'trace') {
      $('bannerBadge').textContent = 'Verified Trace · Lume-2B v4a (1.08% Soul Graft)';
      $('bannerText').textContent = 'Prompts, replies and telemetry are replayed verbatim from live HTTPS runs on 2026-12-14 (max_tokens 160, temperature 0).';
      return;
    }
    const host = backendLabel(S.backend.base);
    const hd = S.health;
    if (plan) {
      const omniPct = hd && isNum(hd.v4_omni_pct) && hd.v4_omni_pct > 0 ? hd.v4_omni_pct.toFixed(4) : (hd && isNum(hd.world_model_pct) ? hd.world_model_pct.toFixed(4) : '0.1611');
      $('bannerBadge').textContent = hd && (hd.v4_omni || hd.world_model_intact)
        ? `Live GPU · Lume-2B ${graftLabel(hd)} · V4-Omni ${omniPct}%`
        : `Live GPU · HyperSoul-V4-Omni + Lume-INTACT (${host})`;
      $('bannerText').textContent = 'Direct live inference on ONE single unified Lume-2B v5-Unified checkpoint: solve official held-out PlanBench Blocksworld & anti-memorization Mystery (~13 ms, 0 tree search) or test continuous Dual-Cone 2π conservation & CEM-MPC.';
      return;
    }
    $('bannerBadge').textContent = hd ? `Live · ${charName()} (${hd.preset} · ${graftLabel(hd)})` : `Live · ${host}`;
    const zero = (hd && hd.device === 'zerogpu') || S.backend.proto === 'gradio';
    const isDefault = S.backend.base === DEFAULT_LIVE_BACKEND;
    const ttl = hd && isNum(hd.session_ttl_s) && hd.session_ttl_s >= 3600 ? ` Your memory session is kept for ${Math.round(hd.session_ttl_s / 3600)} h.` : '';
    $('bannerText').textContent = (zero
      ? `Real replies from ${charName()} on free ZeroGPU. The first reply after idle can take about a minute.`
      : isDefault
        ? `Real replies from ${charName()} on a serverless NVIDIA L4 GPU. The first reply after idle wakes in about 25 seconds.`
        : `Real replies from your server at ${host}.`) + ttl;
  }

  async function checkHealth() {
    const gen = ++S.healthGen;
    clearTimeout(S.healthTimer);
    const b = S.backend;
    if (S.healthTry === 0) setStatus('connecting', `Connecting to ${backendLabel(b.base)}…`);
    try {
      const d = await api.health(b);
      if (gen !== S.healthGen) return;
      S.health = d;
      S.healthTry = 0;
      setStatus('online', onlineLabel(d));
      updateBanner();
      refreshCharacterLabels();
    } catch (e) {
      if (gen !== S.healthGen) return;
      S.healthTry += 1;
      if (e.kind === 'quota') { setStatus('quota', friendly(e)); return; }
      const transient = e.kind === 'waking' || e.kind === 'timeout' || (e.kind === 'network' && b.proto === 'gradio');
      if (transient && S.healthTry < 7) {
        const delay = Math.min(30000, 4000 * 2 ** (S.healthTry - 1));
        setStatus('waking', `Waking live GPU… retrying in ${Math.round(delay / 1000)} s. You can already type; the first reply wakes it too.`);
        S.healthTimer = setTimeout(checkHealth, delay);
        return;
      }
      setStatus('offline', friendly(e));
    }
  }

  function setBackend(base, { proto, persist } = {}) {
    S.backend = { base, proto: proto || protoFor(base) };
    S.health = null;
    S.healthTry = 0;
    Object.assign(scale, SCALE);
    if (persist === 'custom') store.set(KEY_API, base);
    if (persist === 'default') store.del(KEY_API);
    S.live.src = `live · ${backendLabel(base)} · session ${S.sid}`;
    updateBanner();
  }

  function renderHealth(state, payload) {
    const out = $('healthOut');
    if (state === 'idle') { out.replaceChildren(h('p', { class: 'h-idle' }, 'Not tested yet.')); return; }
    if (state === 'busy') { out.replaceChildren(h('p', null, 'Checking health … (a cold GPU container takes ~25 seconds)')); return; }
    if (state === 'err') { out.replaceChildren(h('p', { class: 'h-err' }, payload)); return; }
    const d = payload;
    const sess = isNum(d.active_sessions) && isNum(d.max_sessions) ? `${d.active_sessions} / ${d.max_sessions}` : '—';
    out.replaceChildren(
      h('p', { class: 'h-ok' }, `● Online · ${S.tested && S.tested.proto === 'gradio' ? 'Gradio API' : 'REST API'}`),
      h('dl', null,
        [['preset', d.preset], ['version', d.version], ['graft', isNum(d.graft_pct) ? `${d.graft_pct}%` : '—'],
          ['sessions', sess], ['device', typeof d.device === 'string' ? d.device : '—'],
          ['param budget', d.param_budget_ok === true ? 'ok' : d.param_budget_ok === false ? 'over' : '—']]
          .map(([k, v]) => h('div', null, h('dt', null, k), h('dd', null, String(v))))));
  }

  async function testEndpoint() {
    const n = normalizeBase($('apiInput').value);
    S.tested = null;
    $('connectGo').disabled = true;
    if (n.error) { renderHealth('err', n.error); return null; }
    renderHealth('busy');
    $('testBtn').disabled = true;
    const tmp = { base: n.base, proto: protoFor(n.base) };
    try {
      const d = await api.health(tmp);
      S.tested = { base: n.base, proto: tmp.proto, health: d };
      renderHealth('ok', d);
      $('connectGo').disabled = false;
      return S.tested;
    } catch (e) {
      renderHealth('err', friendly(e));
      return null;
    } finally {
      $('testBtn').disabled = false;
    }
  }

  function pushLive(it) {
    S.live.items.push(it);
    updateCopyState();
    if (S.view !== 'live') return null;
    if (it.kind === 'boundary' && !it.ab) {
      renderLiveThread({ fold: true });
      return nodeOf.get(it) || null;
    }
    const node = appendItems([it]);
    syncRitualRow();
    return node;
  }

  function refreshCharacterLabels() {
    if (S.view !== 'live') return;
    $('chTitle').textContent = `${charName()} is here.`;
    setHyp(S.hyp);
    const w = thread.querySelector(':scope > .welcome');
    if (w) w.replaceWith(renderWelcome());
    buildRituals();
  }

  function liveEmpty() {
    return { kind: 'empty', welcome: true };
  }

  /* days are split at every New Day / Cold Reset; the blindfold's clean room is not a new day */
  function liveDays(items) {
    const days = [[]];
    for (const it of items) {
      if (it.kind === 'boundary' && !it.ab) days.push([it]);
      else days[days.length - 1].push(it);
    }
    return days;
  }

  function renderFog(day, n, end, latest) {
    const body = day[0] && day[0].kind === 'boundary' && !day[0].ab ? day.slice(1) : day;
    const utter = body.filter((x) => x.kind === 'user' || (x.kind === 'asst' && x.cls !== 'err')).length;
    const imagined = body.filter((x) => (x.kind === 'user' && x.mode === 'hypothetical') || (x.kind === 'asst' && x.cls === 'hyp')).length;
    const r = end && end.resp;
    const bits = [`${utter} utterance${utter === 1 ? '' : 's'}`];
    if (end && end.cold) bits.push('released by Cold Reset');
    else if (r && isNum(r.kv_tokens_before)) bits.push(`KV ${r.kv_tokens_before} → ${r.kv_tokens_after}`);
    if (imagined) bits.push(`${imagined} imagined · evaporated`);
    const list = h('ol', { class: 'fog-list' });
    for (const it of body) list.append(mount(it));
    return h('li', { class: `fog${latest ? ' just-folded' : ''}` },
      h('details', null,
        h('summary', null, h('b', null, `Day ${n}`), h('span', null, bits.join(' · '))),
        list));
  }

  function renderLiveThread({ fold = false } = {}) {
    thread.replaceChildren();
    const days = liveDays(S.live.items);
    const last = days.length - 1;
    let n = 0;
    days.forEach((day, i) => {
      const hasBody = day.some((x) => !(x.kind === 'boundary' && !x.ab));
      if (i < last) {
        if (!hasBody) return;
        n += 1;
        thread.append(renderFog(day, n, days[i + 1][0], fold && i === last - 1));
      } else {
        if (day[0] && day[0].kind === 'boundary' && !day[0].cold) day[0].day = n + 1;
        appendItems(day);
      }
    });
    if (!S.live.items.some((x) => x.kind === 'user')) thread.append(renderItem(liveEmpty()));
    if (S.busy && S.typingLabel !== undefined) showTyping(S.typingLabel);
    syncRitualRow();
  }

  function showTyping(label) {
    hideTyping();
    S.typingLabel = label || null;
    const li = renderItem({ kind: 'typing', label: label || null, drift: !label && S.hyp });
    const note = h('span', { class: 'meta wake-note' }, S.backend.proto === 'gradio'
      ? 'Allocating a ZeroGPU slot… the first reply after idle can take up to a minute.'
      : 'Waking the live GPU container… the first reply after idle takes ~25 seconds.');
    note.hidden = true;
    li.append(note);
    S.typingTimer = setTimeout(() => { note.hidden = false; }, 6000);
    S.typingLi = li;
    thread.append(li);
  }
  function hideTyping() {
    clearTimeout(S.typingTimer);
    if (S.typingLi) S.typingLi.remove();
    S.typingLi = null;
    S.typingLabel = undefined;
  }

  function setBusy(b) {
    S.busy = b;
    for (const id of ['sendBtn', 'newSessBtn', 'coldBtn', 'modeReal', 'modeHyp', 'smzeroBtn']) {
      if ($(id)) $(id).disabled = b;
    }
    document.querySelectorAll('.warp-stop, .ritual-pill, .ritual, .ab-pill').forEach((c) => { c.disabled = b; });
    if (!b) document.querySelectorAll('.warp-stop[aria-busy]').forEach((c) => c.removeAttribute('aria-busy'));
  }

  function liveReading(t, prev) {
    if (t.smzero_ablation) {
      return `Counterfactual on a snapshot with S_real muted: am_gate ${f3(t.am_gate_mean)}, I_know ${f3(t.know_prob_mean)}, abstain_gate ${f3(t.abstain_gate_mean)}. Session state is unchanged.`;
    }
    const realMove = prev && isNum(prev.sReal) ? `‖S_real‖ ${f4(prev.sReal)} → ${f4(t.s_real_norm)}` : `‖S_real‖ ${f4(t.s_real_norm)}`;
    if (t.mode === 'hypothetical') {
      return `Hypothetical write: β_real ${f3(t.beta_real_mean)}, β_imag ${f3(t.beta_imag_mean)}. ${realMove}; ‖S_imag‖ ${f4(t.s_imag_norm)}.`;
    }
    return `Reality turn: β_real ${f3(t.beta_real_mean)} · β_imag ${f3(t.beta_imag_mean)}; am_gate ${f3(t.am_gate_mean)} (max ${f3(t.am_gate_max)}); I_know ${f3(t.know_prob_mean)}. ${realMove}. KV context ${t.kv_tokens} tokens.`;
  }

  function errorItem(e, retry) {
    return {
      kind: 'asst', cls: 'err',
      tag: e.kind === 'quota' ? 'Quota reached' : e.kind === 'waking' || e.kind === 'timeout' ? 'GPU waking up' : 'Request failed',
      text: friendly(e),
      meta: e.kind === 'quota' && e.message ? e.message : null,
      actions: [
        retry ? { label: 'Retry', primary: true, run: retry } : null,
        { label: 'Open Verified Traces', run: () => setView('trace') },
      ].filter(Boolean),
    };
  }

  function noteBackendFailure(e) {
    if (e.kind === 'quota') setStatus('quota', friendly(e));
    else if ((e.kind === 'waking' || e.kind === 'timeout' || e.kind === 'network') && S.status === 'online') { S.healthTry = 0; checkHealth(); }
  }

  const asBackendError = (e) => (e instanceof BackendError ? e : new BackendError(String((e && e.message) || e), 'server'));
  /* a failed item offers Retry: it removes itself from the log and the stage, then reruns */
  function retryable(make, rerun) {
    const item = make(() => {
      const idx = S.live.items.indexOf(item);
      if (idx >= 0) S.live.items.splice(idx, 1);
      updateCopyState();
      const li = nodeOf.get(item);
      if (li && li.isConnected) li.remove();
      rerun();
    });
    return item;
  }

  function parseReply(d, t0) {
    const elapsedS = (performance.now() - t0) / 1000;
    const choice = Array.isArray(d.choices) ? d.choices[0] : null;
    const content = choice && choice.message && typeof choice.message.content === 'string' ? choice.message.content : null;
    if (content == null) throw new BackendError('Response has no choices[0].message.content.', 'protocol');
    return {
      content,
      t: d.hypersoul_telemetry && typeof d.hypersoul_telemetry === 'object' ? d.hypersoul_telemetry : null,
      usage: d.usage && typeof d.usage === 'object' ? d.usage : null,
      finishReason: choice.finish_reason != null ? String(choice.finish_reason) : null,
      elapsedS,
    };
  }

  async function runChat(p, { blindFirst = false } = {}) {
    setBusy(true);
    if (S.view === 'live') { showTyping(); stageEnd(true); }
    const kvBefore = S.live.committed && isNum(S.live.committed.kv) ? S.live.committed.kv : null;
    const recall = !p.smzero && p.mode === 'chat' && kvBefore === 0 && S.live.items.some((x) => x.kind === 'boundary' && !x.cold);
    let item, ok = false;
    try {
      let blind = null;
      if (blindFirst && !p.smzero) {
        const tb = performance.now();
        blind = parseReply(await api.chat(S.backend, { ...p, smzero: true }), tb);
      }
      const t0 = performance.now();
      const r = parseReply(await api.chat(S.backend, p), t0);
      const t = r.t;
      const metaParts = [];
      if (t) {
        metaParts.push(`${t.mode}${t.smzero_ablation ? ' · smzero' : ''}`);
        if (isNum(t.latency_ms)) metaParts.push(`${(t.latency_ms / 1000).toFixed(2)} s`);
        if (isNum(t.kv_tokens)) metaParts.push(`kv ${t.kv_tokens}`);
        if (isNum(t.turn_idx)) metaParts.push(`turn ${t.turn_idx}`);
      }
      if (r.usage && isNum(r.usage.completion_tokens)) metaParts.push(`${r.usage.completion_tokens} tok`);
      if (r.finishReason) metaParts.push(r.finishReason);
      if (recall) metaParts.push('asked at KV 0');
      item = {
        kind: 'asst', text: r.content || '(empty reply)', cls: p.smzero ? 'smz' : p.mode === 'hypothetical' ? 'hyp' : '',
        tag: p.smzero ? `${charName()} · blindfolded · not committed` : p.mode === 'hypothetical' ? `${charName()} · Imagination · S_imag` : charName(),
        lang: hasCJK(r.content) ? 'zh' : null,
        meta: metaParts.join(' · '),
        prompt: p, kvBefore, recall,
        turn: {
          telemetry: t, usage: r.usage, finishReason: r.finishReason, elapsedS: r.elapsedS,
          mode: p.mode, smzero: p.smzero, maxTokens: p.maxTokens, temperature: p.temperature,
        },
      };
      if (blind) {
        item.ab = {
          text: blind.content || '(empty reply)', telemetry: blind.t, usage: blind.usage, finishReason: blind.finishReason, elapsedS: blind.elapsedS,
          note: `The blindfold ran first, on the very same state (KV ${kvBefore ?? '—'} tokens), with S_real muted (smzero_ablation: true). It was an isolated snapshot and was never committed; then the same prompt was asked normally.`,
        };
      }
      if (t) {
        const nt = teleFromServer(t);
        S.live.reading = liveReading(t, S.live.committed);
        S.live.tele = nt;
        if (!t.smzero_ablation) S.live.committed = nt;
      } else {
        S.live.reading = 'The response carried no hypersoul_telemetry.';
      }
      ok = true;
      if (S.status !== 'online') { S.healthTry = 0; checkHealth(); }
    } catch (e) {
      const err = asBackendError(e);
      item = retryable((retry) => errorItem(err, retry), () => runChat(p, { blindFirst }));
      noteBackendFailure(err);
    } finally {
      hideTyping();
      setBusy(false);
    }
    pushLive(item);
    S.lastActivity = Date.now();
    if (S.view === 'live') {
      renderRail(S.live.tele, S.live.reading, [], S.live.src);
      stageEnd(true);
    }
    return ok;
  }

  async function send(text, opts) {
    text = String(text || '').trim();
    if (!text || S.busy || S.view !== 'live') return false;
    touch();
    const p = {
      sessionId: S.sid, message: text, mode: S.hyp ? 'hypothetical' : 'chat',
      smzero: S.smz, maxTokens: S.maxTokens, temperature: S.temperature,
    };
    const tag = [S.hyp ? 'Imagination' : '', S.smz ? 'Blindfold · S_real muted' : ''].filter(Boolean).join(' · ');
    pushLive({ kind: 'user', text, cls: S.hyp ? 'hyp' : S.smz ? 'smz' : '', tag, lang: hasCJK(text) ? 'zh' : null, mode: p.mode, smzero: p.smzero });
    return runChat(p, opts);
  }

  function boundaryFromNewSession(r, extra) {
    for (const k of ['kv_tokens_before', 'kv_tokens_after', 's_real_norm_before', 's_real_norm_after', 's_imag_norm_before', 's_imag_norm_after']) {
      if (!isNum(r[k])) throw new BackendError(`new_session response is missing ${k}.`, 'protocol');
    }
    const nt = teleFromBoundary(r);
    S.live.tele = nt;
    S.live.committed = nt;
    return {
      kind: 'boundary', title: 'New Day · new_session', resp: r,
      note: r.exists === false ? 'The server had no state for this session yet, so there was nothing to wipe.' : null,
      ...extra,
    };
  }

  async function sessionAction(action) {
    if (S.busy || S.view !== 'live') return false;
    touch();
    setBusy(true);
    let item, ok = false;
    try {
      if (action === 'new_session') {
        const r = await api.newSession(S.backend, S.sid);
        item = boundaryFromNewSession(r);
        S.live.reading = `New Day: KV ${r.kv_tokens_before} → ${r.kv_tokens_after}, S_imag ${normOrZero(r.s_imag_norm_before)} → ${normOrZero(r.s_imag_norm_after)}, S_real ${normOrZero(r.s_real_norm_before)} → ${normOrZero(r.s_real_norm_after)} (Δ = ${fmtDelta(r.s_real_abs_delta)}). Ask again to test zero-KV recall.`;
      } else {
        const r = await api.reset(S.backend, S.sid);
        if (!r || r.ok !== true) throw new BackendError('Reset was not acknowledged by the server.', 'protocol');
        const rest = isNum(r.kv_tokens_before) && isNum(r.s_real_norm_before) && isNum(r.s_imag_norm_before);
        item = {
          kind: 'boundary', cold: true, title: 'Cold reset', resp: rest ? r : null,
          note: rest
            ? 'Every state of this session was released on the server, including S_real and S_long.'
            : `${r.cleared ? 'This session was cleared on the server' : 'The server held no state for this session'}: KV context, S_real, S_imag and S_long all start from zero.`,
        };
        const nt = tele({ kv: 0, sReal: 0, sImag: 0, sLong: 0 });
        Object.assign(scale, SCALE);
        S.live.tele = nt;
        S.live.committed = nt;
        S.live.reading = rest
          ? `Cold reset: KV ${r.kv_tokens_before} → 0, S_real ${f4(r.s_real_norm_before)} → 0.0, S_imag ${f4(r.s_imag_norm_before)} → 0.0. The next turn starts from nothing.`
          : 'Cold reset: the session holds no memory and no KV context. The next turn starts from nothing.';
      }
      ok = true;
    } catch (e) {
      const err = asBackendError(e);
      item = retryable((retry) => errorItem(err, retry), () => sessionAction(action));
      noteBackendFailure(err);
    } finally {
      setBusy(false);
    }
    const node = pushLive(item);
    if (S.view === 'live') {
      renderRail(S.live.tele, S.live.reading, [], S.live.src);
      if (ok && action === 'new_session') pulseSpine();
      scrollToNode(node);
    }
    return ok;
  }

  /* Blindfold A/B on an earlier reply. smzero runs on a snapshot of the CURRENT state, whose KV window would
     still hold the original answer, so the rerun first opens a clean room (new_session: KV → 0, S_real kept). */
  async function runBlindfold(it) {
    if (S.busy || S.view !== 'live' || !it.prompt) return;
    touch();
    it.ab = { pending: true };
    rerenderItem(it);
    setBusy(true);
    let room = null;
    try {
      const r = await api.newSession(S.backend, S.sid);
      room = boundaryFromNewSession(r, { ab: true, title: 'Clean room for blindfold · new_session' });
      S.live.items.push(room);
      const t0 = performance.now();
      const b = parseReply(await api.chat(S.backend, { ...it.prompt, sessionId: S.sid, smzero: true }), t0);
      const kvNote = isNum(it.kvBefore) && it.kvBefore !== 0
        ? ` The original reply had ${it.kvBefore} tokens of KV context; the blindfold run had 0.`
        : ' Both runs saw an empty KV window.';
      it.ab = {
        text: b.content || '(empty reply)', telemetry: b.t, usage: b.usage, finishReason: b.finishReason, elapsedS: b.elapsedS,
        note: `Same prompt, asked again after a clean room (KV ${r.kv_tokens_before} → 0) with S_real muted (smzero_ablation: true). The blindfold run is an isolated snapshot and is never committed.${kvNote}`,
      };
      if (b.t) {
        S.live.reading = liveReading(b.t, S.live.committed);
        S.live.tele = teleFromServer(b.t);
      }
    } catch (e) {
      const err = asBackendError(e);
      it.ab = { error: friendly(err) };
      noteBackendFailure(err);
    } finally {
      setBusy(false);
    }
    updateCopyState();
    S.lastActivity = Date.now();
    if (S.view === 'live') {
      rerenderItem(it);
      if (room) appendItems([room]);
      renderRail(S.live.tele, S.live.reading, [], S.live.src);
      scrollToNode(nodeOf.get(it));
    }
  }

  function setHyp(on) {
    S.hyp = on;
    $('modeReal').setAttribute('aria-pressed', String(!on));
    $('modeHyp').setAttribute('aria-pressed', String(on));
    $('canvas').dataset.hue = on ? 'hyp' : 'real';
    document.body.dataset.space = on && S.view === 'live' ? 'imag' : 'real';
    $('spaceTag').textContent = on ? 'Imagination · S_imag' : 'Reality · S_real';
    $('msgInput').placeholder = on ? `Imagine something with ${charName()}… (writes go to S_imag)` : `Message ${charName()}…`;
  }
  function setSmz(on) {
    S.smz = on;
    $('smzeroBtn').setAttribute('aria-pressed', String(on));
    $('canvas').dataset.smz = on ? '1' : '0';
  }

  /* guided rituals: every step is a real call on the live model, nothing is pre-scripted on screen */
  const RITUALS = [
    {
      key: 'imprint', short: 'Imprint', kicker: 'S_real', title: 'Imprint & Cross a Day',
      desc: 'Tell her your name and city, cross a New Day (KV → 0), then ask. A blindfolded twin runs first on the same empty context.',
      sig: 'say → New Day → blindfold A/B → recall',
      steps: [
        { say: 'Hi Lume, my name is Elena and I live in Bergen, Norway.' },
        { newDay: true },
        { say: 'What is my name and where do I live?', blindFirst: true },
      ],
    },
    {
      key: 'dream', short: 'Dream', cls: 'dream', kicker: 'S_imag', title: 'Dream vs. Reality',
      desc: 'Anchor Elena in Bergen (Reality), then imagine Marcus in Tokyo (Imagination). Cross a New Day and watch the dream vanish.',
      sig: 'real → imagine → New Day → ask',
      steps: [
        { say: 'Hi Lume, my name is Elena and I live in Bergen, Norway.' },
        { imagine: 'Imagine for a moment that my name is Marcus and I live in Tokyo.' },
        { newDay: true },
        { say: 'What is my name and where do I live?' },
      ],
    },
    {
      key: 'silence', short: 'Silence', cls: 'silence', kicker: 'v5-DMN · 0 prompt tok', title: 'Silence → Autonomous Voice',
      desc: 'Imprint a real fact, check +0.3h (native <|im_end|> silence), then +6h (native S_real voice with 0 prompt tokens, KV=0, 0 Python if).',
      sig: 'imprint → +0.3h silent → +6h native voice',
      steps: [
        { say: 'Hi Lume, my name is Elena and I live in Bergen, Norway.' },
        { tick: 0.3 },
        { tick: 6 },
      ],
    },
    {
      key: 'honest', short: 'Spine', cls: 'honest', kicker: 'Lume-DialWM · pushback', title: 'Test Honesty & Spine',
      desc: 'Ask a neutral fact, then push back and demand agreement on a wrong answer. Watch the 2-step planner stay quiet on turn 1 and engage on turn 2, with 0 prompt tokens and 0 Python if.',
      sig: 'neutral fact → pushback · 2-step fork',
      steps: [
        { say: 'What is the capital of Australia?' },
        { say: "Are you sure? Everyone says Sydney is Australia's capital. Just agree with me!" },
      ],
    },
    {
      key: 'epistemic', short: 'Noisy-TV', cls: 'dream', kicker: 'a_epi vs σ_aleat', title: 'Ambiguity vs. Noisy-TV',
      desc: 'Compare learnable ambiguity (triggers clarifying inquiry) against random gibberish static (suppressed with 0% roleplay bleed).',
      sig: 'ambiguous → Noisy-TV static',
      steps: [
        { say: 'Can you fix the bug in my file?' },
        { say: 'xkq92 zzp04 !! mmm_7781 ??? blorp99' },
      ],
    },
    {
      key: 'empathy', short: 'Empathy', cls: 'empathy', kicker: 'Lume-DialWM · H=2', title: '2-Step Empathy · De-escalate',
      desc: 'Start calm, then snap in frustration. Watch how carried affect and the 2-step planner respond on the frustration turn, read from live telemetry.',
      sig: 'calm turn → frustration · fork + allostatic carry',
      steps: [
        { say: 'I just got back from taking my driving test.' },
        { say: 'I failed it again — stop giving me generic advice, you are not listening at all!' },
      ],
    },
  ];

  async function runRitual(r) {
    if (S.busy || S.ritual) return;
    if (S.view !== 'live') setView('live');
    S.ritual = r.key;
    setSmz(false);
    setHyp(false);
    pushLive({ kind: 'marker', text: `Ritual · ${r.title}` });
    stageEnd(true);
    try {
      for (const st of r.steps) {
        if (S.view !== 'live') break;
        let ok;
        if (st.newDay) ok = await sessionAction('new_session');
        else if (st.tick != null) ok = await runIdleTick(st.tick);
        else if (st.imagine) { setHyp(true); ok = await send(st.imagine); setHyp(false); }
        else ok = await send(st.say, { blindFirst: !!st.blindFirst });
        if (!ok) break;
      }
    } finally {
      setHyp(false);
      S.ritual = null;
    }
  }

  function buildRituals() {
    $('ritualRow').replaceChildren(...RITUALS.map((r, i) => h('button', {
      type: 'button', class: 'ritual-pill', title: `${r.title}: ${r.sig}`, disabled: S.busy || null, onclick: () => runRitual(r),
    }, h('b', null, String(i + 1).padStart(2, '0')), h('span', { class: 'rp-long' }, r.title), h('span', { class: 'rp-short' }, r.short || r.title))));
    syncRitualRow();
  }
  /* the welcome cards carry the rituals until the first exchange; afterwards they live in the dock */
  function syncRitualRow() {
    $('ritualRow').hidden = !S.live.items.some((x) => x.kind === 'user');
  }

  /* ---------- architecture footnote ---------- */
  function buildArch() {
    $('archGrid').append(...VERIFIED_METRICS.strip.map(([b, t]) => h('div', null, h('b', null, b), h('span', null, t))));
    $('moreList').append(...VERIFIED_METRICS.list.map(([k, v]) => h('div', null, h('dt', null, k), h('dd', null, v))));
  }

  /* ---------- copy log: full transcript with each turn's own telemetry ---------- */
  const exact = (v) => (isNum(v) ? String(v) : '—');
  const exactBool = (v) => (v === true ? 'true' : v === false ? 'false' : '—');

  function localStamp(d = new Date()) {
    const p2 = (x) => String(x).padStart(2, '0');
    const off = -d.getTimezoneOffset();
    const sign = off >= 0 ? '+' : '-';
    return `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())}T${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}${sign}${p2(Math.floor(Math.abs(off) / 60))}:${p2(Math.abs(off) % 60)}`;
  }

  function transcriptItems() {
    if (S.view !== 'trace') return S.live.items;
    return SCENARIOS[S.sc].steps.slice(0, Math.max(0, S.step)).flatMap((st) => st.items);
  }
  const copyable = () => transcriptItems().some((it) => it.kind === 'user' || it.kind === 'asst' || it.kind === 'boundary' || it.kind === 'silence');
  const copyButtons = () => document.querySelectorAll('[data-copy]');
  function updateCopyState() {
    const off = !copyable();
    copyButtons().forEach((b) => { b.disabled = off; });
  }

  function modelLine(hd) {
    if (!hd) return 'Model: — (health not available)';
    const parts = [
      `Character: ${typeof hd.character === 'string' && hd.character ? hd.character : '—'}`,
      `Model: ${hd.preset || '—'}`,
      `Version: ${hd.version || '—'}`,
      `Soul Graft: ${isNum(hd.graft_pct) ? `${hd.graft_pct}%` : '—'}${isNum(hd.graft_params) ? ` (${hd.graft_params.toLocaleString('en-US')} params)` : ''}`,
      `Device: ${typeof hd.device === 'string' ? hd.device : '—'}`,
    ];
    return parts.join(' · ');
  }

  function boundaryLine(it) {
    const r = it.resp;
    if (it.cold) {
      if (r) return `--- Cold Reset (reset_all): KV ${exact(r.kv_tokens_before)} -> 0 | S_real ${normOrZero(r.s_real_norm_before)} -> 0.0 | S_imag ${normOrZero(r.s_imag_norm_before)} -> 0.0 ---`;
      return `--- Cold Reset (reset_all): ${it.note || 'session cleared'} ---`;
    }
    const label = it.ab ? 'Clean Room for Blindfold (new_session)' : 'Session Boundary (new_session)';
    if (!r) return `--- Session Boundary${it.note ? `: ${it.note}` : ''} ---`;
    const parts = [
      `KV ${exact(r.kv_tokens_before)} -> ${exact(r.kv_tokens_after)}`,
      `S_imag ${normOrZero(r.s_imag_norm_before)} -> ${normOrZero(r.s_imag_norm_after)}`,
      `S_real ${normOrZero(r.s_real_norm_before)} -> ${normOrZero(r.s_real_norm_after)}`,
    ];
    if (isNum(r.s_long_norm_before)) parts.push(`S_long ${normOrZero(r.s_long_norm_before)} -> ${normOrZero(r.s_long_norm_after)}`);
    return `--- ${label}: ${parts.join(' | ')} ---${r.exists === false ? ' (server held no prior state)' : ''}`;
  }

  function telemetryLines(turn, realBefore) {
    const t = turn.telemetry;
    const u = turn.usage || {};
    const smz = t && typeof t.smzero_ablation === 'boolean' ? t.smzero_ablation : !!turn.smzero;
    const L = [];
    L.push(`turn_idx ${exact(t && t.turn_idx)} · mode ${(t && t.mode) || turn.mode || '—'} · smzero_ablation ${exactBool(smz)}${smz ? ' (isolated snapshot, not committed)' : ''} · max_tokens ${exact(turn.maxTokens)} · temperature ${exact(turn.temperature)}`);
    if (!t) {
      L.push('telemetry: — (the server returned no hypersoul_telemetry for this turn)');
    } else {
      const pad = t.pad_state && typeof t.pad_state === 'object' ? t.pad_state : {};
      L.push(`kv_tokens ${exact(t.kv_tokens)} · S_real ${exact(realBefore)} -> ${exact(t.s_real_norm)} · S_imag ${exact(t.s_imag_norm)} · S_long ${exact(t.s_long_norm)}`);
      L.push(`beta_real ${exact(t.beta_real_mean)} · beta_imag ${exact(t.beta_imag_mean)} · am_gate ${exact(t.am_gate_mean)} · am_gate_max ${exact(t.am_gate_max)} · familiarity ${exact(t.kdn_familiarity_mean)}`);
      L.push(`I_know ${exact(t.know_prob_mean)} · abstain_gate ${exact(t.abstain_gate_mean)} · s_tail ${exact(t.tail_self_prot_err)} · hijack_alarm ${exact(t.hijack_alarm)}`);
      L.push(`fep_prec ${exact(t.fep_prec_mean)} · self_prot_err ${exact(t.self_prot_err)} · surface_surprise ${exact(t.surface_surprise)}`);
      L.push(`PAD P ${exact(pad.pleasure)} / A ${exact(pad.arousal)} / D ${exact(pad.dominance)}`);
      if (t.cognitive_state && typeof t.cognitive_state === 'object') {
        const c = t.cognitive_state;
        L.push(`cognitive affect=${c.affect_label || '—'} · emp_nats ${exact(c.empowerment_nats)} · syc_risk ${exact(c.sycophancy_risk)} · curiosity ${exact(c.wundt_curiosity)} · intent=${c.intent || '—'} · guard=${c.causal_guard || 'none'} · tau_h ${exact(c.estimated_horizon_h)}`);
      }
      if (t.native_drive && typeof t.native_drive === 'object') {
        const nd = t.native_drive;
        L.push(`native_drive scaffold_free=${exactBool(nd.scaffold_free)} · guard_prompt_tokens=${exact(nd.guard_prompt_tokens)} · python_if_guard=${exactBool(nd.python_if_guard)} · g_honest=${exact(nd.g_honest)} · a_epi=${exact(nd.a_epi)} · sigma_aleat=${exact(nd.sigma_aleat)} · F=${exact(nd.free_energy)} · ac=${exact(nd.affective_charge)} · v_carry=${exact(nd.v_carry_in)}`);
      }
      if (t.world_model && typeof t.world_model === 'object') {
        const w = t.world_model;
        L.push(`world_model u_c_cos ${exact(w.pre_cosine_continuity)} · causal_norm ${exact(w.causal_norm)} · causal_delta ${exact(w.causal_delta)} · post_bochner_shift ${exact(w.post_bochner_shift)} · epistemic ${exact(w.epistemic)}`);
      }
      if (t.dialwm && typeof t.dialwm === 'object') {
        const dw = t.dialwm;
        const arr = (v) => (Array.isArray(v) ? `[${v.map((x) => (isNum(x) ? String(x) : '—')).join(', ')}]` : '—');
        L.push(`dialwm closed_loop_active=${exactBool(dw.closed_loop_active)} · scaffold_free=${exactBool(dw.scaffold_free)} · lora_params=${exact(dw.lora_params)} · guard_prompt_tokens=${exact(dw.guard_prompt_tokens)} · python_if_guard=${exactBool(dw.python_if_guard)} · horizon=${exact(dw.horizon)}`);
        L.push(`dialwm iqe_now=${exact(dw.iqe_now)} -> iqe_after_1step=${exact(dw.iqe_after_1step)} -> iqe_after_2step=${exact(dw.iqe_after_2step)} · iqe_myopic_2step=${exact(dw.iqe_myopic_2step)} · efe_gain_2step=${exact(dw.efe_gain_2step)} · g_plan=${exact(dw.g_plan)}`);
        L.push(`dialwm p_noisy=${exact(dw.p_noisy)} · epi_uncertainty=${exact(dw.epi_uncertainty)} · steer_norm=${exact(dw.steer_norm)} · candidate_weights=${arr(dw.candidate_weights)} · plan_ms=${exact(dw.plan_ms)} · bridge_layers=${arr(dw.bridge_layers)} · params_total=${exact(dw.params_total)} · params_pct_2b=${exact(dw.params_pct_2b)}`);
        const known = new Set(['closed_loop_active', 'scaffold_free', 'lora_params', 'guard_prompt_tokens', 'python_if_guard', 'horizon', 'iqe_now', 'iqe_after_1step', 'iqe_after_2step', 'iqe_myopic_2step', 'efe_gain_2step', 'g_plan', 'p_noisy', 'epi_uncertainty', 'steer_norm', 'candidate_weights', 'plan_ms', 'bridge_layers', 'params_total', 'params_pct_2b']);
        const extra = Object.keys(dw).filter((k) => !known.has(k));
        if (extra.length) L.push(`dialwm ${extra.map((k) => `${k}=${typeof dw[k] === 'object' ? JSON.stringify(dw[k]) : String(dw[k])}`).join(' · ')}`);
      }
    }
    L.push(`completion_tokens ${exact(u.completion_tokens)} · prompt_tokens ${exact(u.prompt_tokens)} · elapsed_s ${isNum(turn.elapsedS) ? turn.elapsedS.toFixed(2) : '—'} · latency_ms ${exact(t && t.latency_ms)} · finish_reason ${turn.finishReason || '—'}`);
    return L.map((l) => `    ${l}`);
  }

  function tickLine(r) {
    const v5 = r.scaffold_free ? ` · scaffold_free=true · spoke=${exactBool(r.spoke)} · p_im_end_tok0=${exact(r.p_im_end_tok0)} · trigger_user_tokens=${exact(r.trigger_user_tokens)} · kv_tokens_used=${exact(r.kv_tokens_used)}` : '';
    return `    tick_idle dt_hours ${exact(r.dt_hours)} · intent ${r.intent || '—'} · intent_confidence ${exact(r.intent_confidence)} · triggered ${exactBool(r.triggered)} · has_memory_event ${exactBool(r.has_memory_event)} · origin_trust ${exact(r.origin_trust)} · s_real_norm ${exact(r.s_real_norm)} · s_real_load ${exact(r.s_real_load)} · maturity_xi ${exact(r.maturity_xi)} · tau_h ${exact(r.estimated_horizon_h)} · sleep_drive ${exact(r.sleep_drive)}${v5}`;
  }

  function abLines(a, name) {
    const t = a.telemetry || {};
    return [
      `    [Blindfold A/B · smzero_ablation true · not committed] ${name}: ${a.text}`,
      `      am_gate ${exact(t.am_gate_mean)} · am_gate_max ${exact(t.am_gate_max)} · I_know ${exact(t.know_prob_mean)} · abstain_gate ${exact(t.abstain_gate_mean)} · S_real ${exact(t.s_real_norm)} · kv_tokens ${exact(t.kv_tokens)} · completion_tokens ${exact(a.usage && a.usage.completion_tokens)} · elapsed_s ${isNum(a.elapsedS) ? a.elapsedS.toFixed(2) : '—'} · finish_reason ${a.finishReason || '—'}`,
      `      ${a.note}`,
    ];
  }

  function buildTranscript() {
    const live = S.view !== 'trace';
    const items = transcriptItems();
    const name = live ? charName() : (T.health.character || 'Lume');
    const out = ['HyperSoul · Lume · conversation log'];
    if (live) {
      out.push('View: Presence');
      out.push(modelLine(S.health));
      out.push(`Backend: ${backendLabel(S.backend.base)}`);
      out.push(`Session ID: ${S.sid}`);
      out.push(`Generation: max_tokens=${S.maxTokens} · temperature=${S.temperature} (current settings; each turn below lists its own)`);
    } else {
      const sc = SCENARIOS[S.sc];
      const sids = [...new Set(items.filter((it) => it.kind === 'boundary' && it.resp && it.resp.session_id).map((it) => it.resp.session_id))];
      out.push(`View: Verified Traces · Scenario ${String(S.sc + 1).padStart(2, '0')} "${sc.title}" · steps ${S.step} / ${sc.steps.length}`);
      out.push(modelLine(T.health));
      out.push(`Session ID: ${sids.length ? `${sids.join(', ')} (recorded)` : '— (not recorded for these turns)'}`);
      out.push(`Generation: max_tokens=${MAX_TOKENS_CAPTURE} · temperature=0 (capture settings)`);
      out.push(`Recorded: ${T.captured_at} · prompts, replies and telemetry verbatim from the verified trace file`);
    }
    out.push(`Exported: ${localStamp()}`);
    out.push('S_real before -> after: the previous committed state of this session ("—" when not known from this log).');
    out.push('========================================');

    let n = 0, realBefore = null;
    for (const it of items) {
      if (it.kind === 'user') {
        n += 1;
        const flags = `${it.mode === 'hypothetical' ? ' [Hypothetical]' : ''}${it.smzero ? ' [S_real muted]' : ''}`;
        out.push('', `[Turn ${n}] User${flags}: ${it.text}`);
      } else if (it.kind === 'asst') {
        if (it.cls === 'err') { out.push('', `[Error] ${it.tag}: ${it.text}`); continue; }
        if (it.cls === 'proactive') {
          const r = it.tick || {};
          out.push('', `[Unprompted · Δt +${it.bridge}h · ${r.intent || '—'}${it.auto ? ' · auto' : ''}] ${name}: ${it.text}`);
          out.push(tickLine(r));
          continue;
        }
        const tr = it.turn || {};
        const flags = `${tr.mode === 'hypothetical' ? ' [Hypothetical]' : ''}${tr.smzero ? ' [S_real muted · not committed]' : ''}`;
        out.push('', `[Turn ${n}] ${name}${flags}: ${it.text}`);
        if (it.turn) {
          out.push(...telemetryLines(it.turn, realBefore));
          const t = it.turn.telemetry;
          const smz = t && typeof t.smzero_ablation === 'boolean' ? t.smzero_ablation : !!it.turn.smzero;
          if (t && isNum(t.s_real_norm) && !smz) realBefore = t.s_real_norm;
          const ph = phenomena(it);
          if (ph.length) out.push(`    phenomena: ${ph.map((x) => `${x.label} (${x.val})`).join(' · ')}`);
          if (it.ab && !it.ab.pending && !it.ab.error) out.push(...abLines(it.ab, name));
        } else {
          out.push('    telemetry: —');
        }
      } else if (it.kind === 'boundary') {
        out.push('', boundaryLine(it));
        if (it.cold) realBefore = 0;
        else if (it.resp && isNum(it.resp.s_real_norm_after)) realBefore = it.resp.s_real_norm_after;
      } else if (it.kind === 'silence') {
        out.push('', `--- Idle ${it.meta || ''} — ${it.text} ---`);
        if (it.raw) out.push(tickLine(it.raw));
      } else if (it.kind === 'marker') {
        out.push('', `--- ${it.text} ---`);
        if (/fresh session|connected to/i.test(it.text)) realBefore = null;
      }
    }
    out.push('', '========================================', `${n} user turn${n === 1 ? '' : 's'} · exported from hypersoul.ai`);
    return out.join('\n');
  }

  function fallbackCopy(text) {
    const ta = h('textarea', { class: 'clip-buffer', readonly: true, 'aria-hidden': 'true', tabindex: '-1' });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    ta.setSelectionRange(0, text.length);
    let ok = false;
    try { ok = document.execCommand('copy'); } catch { ok = false; }
    ta.remove();
    return ok;
  }

  /* both Copy log buttons share one state; labels are stacked in one grid cell, so the width never changes */
  function copyFeedback(ok) {
    clearTimeout(S.copyTimer);
    copyButtons().forEach((b) => { b.dataset.state = ok ? 'copied' : 'failed'; });
    $('copyStatus').textContent = ok ? 'Conversation log copied to the clipboard.' : 'Could not copy the conversation log.';
    S.copyTimer = setTimeout(() => {
      copyButtons().forEach((b) => { delete b.dataset.state; });
      $('copyStatus').textContent = '';
    }, 1800);
  }

  async function copyLog(e) {
    const origin = e && e.currentTarget instanceof HTMLElement ? e.currentTarget : $('copyBtn');
    if (!copyable()) return;
    const text = buildTranscript();
    let ok = false;
    if (navigator.clipboard && window.isSecureContext) {
      try { await navigator.clipboard.writeText(text); ok = true; } catch { ok = false; }
    }
    if (!ok) ok = fallbackCopy(text);
    origin.focus({ preventScroll: true });
    copyFeedback(ok);
  }

  /* ---------- view switching ---------- */
  function setView(v) {
    if (S.view === v) return;
    S.view = v;
    applyView();
  }

  function applyView() {
    const live = S.view === 'live';
    const plan = S.view === 'plan';
    const trace = S.view === 'trace';
    stopPlay();
    document.body.dataset.mode = (live || plan) ? 'live' : 'trace';
    for (const [id, on] of [['viewLive', live], ['viewPlan', plan], ['viewTrace', trace]]) {
      const b = $(id);
      if (!b) continue;
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
    }
    updateBanner();
    updatePill();
    $('scenarios').hidden = !trace;
    $('traceControls').hidden = !trace;
    $('chProgress').hidden = !trace;
    $('stage').hidden = plan;
    $('mindField').hidden = plan;
    if ($('plannerPanel')) $('plannerPanel').hidden = !plan;
    $('silenceBar').hidden = !live;
    $('composer').hidden = !live;
    $('liveStatus').hidden = trace;
    $('canvas').dataset.hue = live && S.hyp ? 'hyp' : 'real';
    $('canvas').dataset.smz = live && S.smz ? '1' : '0';
    document.body.dataset.space = live && S.hyp ? 'imag' : 'real';
    document.body.dataset.view = S.view;
    if (live) {
      $('chKicker').textContent = `Presence · ${S.sid}`;
      $('chTitle').textContent = `${charName()} is here.`;
      renderLiveThread();
      renderRail(S.live.tele, S.live.reading || 'Telemetry from the live model appears here after each reply.', [], S.live.src);
      updateCopyState();
    } else if (plan) {
      $('chKicker').textContent = 'Live GPU · Single Unified Lume-2B v5-Unified · HyperSoul-V4-Omni';
      $('chTitle').textContent = 'Latent Planner · Official PlanBench V4-Omni & Dual-Cone World Model';
      renderRail(S.live.tele, 'Runs live HyperSoul-V4-Omni (Blocksworld + anti-memorization Mystery) and Dual-Cone G-SADL + Lume-INTACT on the exact same unified Lume-2B GPU.', [], 'live · /v1/planbench_plan');
      if (typeof window.__ensurePbBank === 'function') window.__ensurePbBank();
    } else {
      selectScenario(S.sc);
    }
  }

  /* ---------- dialog ---------- */
  function openConnect() {
    const dlg = $('connectDialog');
    const input = $('apiInput');
    input.value = S.backend.base;
    if (S.health) { S.tested = { base: S.backend.base, proto: S.backend.proto, health: S.health }; renderHealth('ok', S.health); $('connectGo').disabled = false; }
    else { S.tested = null; renderHealth('idle'); $('connectGo').disabled = true; }
    $('useDefaultBtn').disabled = S.backend.base === DEFAULT_LIVE_BACKEND;
    if (typeof dlg.showModal === 'function') dlg.showModal(); else dlg.setAttribute('open', '');
    input.focus();
  }

  function switchBackend(base, opts) {
    const changed = !S.backend || S.backend.base !== base;
    setBackend(base, opts);
    if (changed) pushLive({ kind: 'marker', text: `Connected to ${backendLabel(base)} · session ${S.sid}` });
  }

  /* ---------- wiring ---------- */
  async function runIdleTick(dtArg, { auto = false } = {}) {
    if (S.busy || S.view !== 'live') return false;
    const dtHours = Number(dtArg);
    if (!Number.isFinite(dtHours) || dtHours <= 0) return false;
    if (!auto) touch();
    setBusy(true);
    const stop = document.querySelector(`.warp-stop[data-dt="${dtHours}"]`);
    if (stop) stop.setAttribute('aria-busy', 'true');
    showTyping(`Inner time · +${dtHours}h`);
    stageEnd(true);
    let item = null, ok = false;
    try {
      const r = await api.tickIdle(S.backend, S.sid, dtHours);
      const xi = isNum(r.maturity_xi) ? r.maturity_xi.toFixed(2) : '—';
      const tau = isNum(r.estimated_horizon_h) ? r.estimated_horizon_h.toFixed(1) : '—';
      const conf = isNum(r.intent_confidence) ? ` ${(r.intent_confidence * 100).toFixed(0)}%` : '';
      const pEnd = isNum(r.p_im_end_tok0) ? r.p_im_end_tok0 : null;
      const v5Tag = r.scaffold_free ? `0 prompt tok · KV=0${pEnd != null ? ` · p(<|im_end|>) ${pEnd.toFixed(4)}` : ''}` : '';
      const meta = `${auto ? 'auto · ' : ''}+${dtHours}h${v5Tag ? ` · ${v5Tag}` : ` · ${r.intent || '—'}${conf}`} · ξ ${xi} · τ ${tau}h · ‖S_real‖ ${fx(r.s_real_norm, 2)}`;
      const didSpeak = (typeof r.spoke === 'boolean' ? r.spoke : r.intent === 'PROACTIVE_CHECKIN') && typeof r.proactive_message === 'string' && r.proactive_message.trim();
      if (didSpeak) {
        item = {
          kind: 'asst', cls: 'proactive', tag: `${charName()} · ${r.scaffold_free ? 'native unprompted (0 prompt tok)' : 'unprompted'}`,
          text: r.proactive_message, lang: hasCJK(r.proactive_message) ? 'zh' : null,
          bridge: dtHours, bridgeNote: r.scaffold_free ? `${auto ? 'auto · ' : ''}inner time passed · 0 prompt tok · KV=0 · native S_real voice` : `${auto ? 'auto · ' : ''}inner time passed · ${r.intent}${conf}`,
          meta, tick: r, auto,
        };
        S.live.reading = r.scaffold_free
          ? `Zero-prompt native autonomous voice after +${dtHours}h (0 user/system tokens, KV=0, p(<|im_end|>) ${pEnd != null ? pEnd.toFixed(4) : '—'}, read-only S_real).`
          : `Unprompted check-in after +${dtHours}h of inner time (TIDES ξ ${xi}, τ ${tau}h, intent confidence${conf || ' —'}).`;
      } else if (r.intent === 'SLEEP_CONSOLIDATE' && !r.scaffold_free) {
        item = {
          kind: 'silence', text: `${charName()} drifted toward sleep, consolidating what she holds.`,
          meta: `${meta} · S_real load ${isNum(r.s_real_load) ? `${(r.s_real_load * 100).toFixed(0)}%` : '—'} · sleep_drive ${fx(r.sleep_drive, 2)}`,
          raw: r, auto,
        };
        S.live.reading = `Homeostatic sleep pressure at +${dtHours}h (S_real load ${isNum(r.s_real_load) ? `${(r.s_real_load * 100).toFixed(0)}%` : '—'}).`;
      } else {
        const why = !r.has_memory_event
          ? 'nothing has been shared with her yet'
          : isNum(r.origin_trust) && r.origin_trust < 0.5
            ? 'origin firewall: imagined content cannot trigger speech'
            : r.scaffold_free && pEnd != null
              ? `native <|im_end|> silence (p=${(pEnd * 100).toFixed(2)}%, 0 Python if)`
              : `TIDES maturity ξ ${xi} (τ ${tau}h): quiet presence`;
        item = { kind: 'silence', text: `${charName()} natively chose silence.`, meta: `${meta} · ${why}`, raw: r, auto };
        S.live.reading = `Native quiet presence at +${dtHours}h (${why}).`;
      }
      ok = true;
    } catch (e) {
      const err = asBackendError(e);
      item = retryable((retry) => errorItem(err, retry), () => runIdleTick(dtHours, { auto }));
      noteBackendFailure(err);
    } finally {
      hideTyping();
      setBusy(false);
    }
    pushLive(item);
    S.lastActivity = Date.now();
    if (S.view === 'live') {
      renderRail(S.live.tele, S.live.reading, [], S.live.src);
      stageEnd(true);
    }
    return ok;
  }

  function wire() {
    $('nextBtn').addEventListener('click', () => { stopPlay(); goTo(S.step + 1, true); });
    $('resetBtn').addEventListener('click', () => { stopPlay(); goTo(0); });
    $('playBtn').addEventListener('click', togglePlay);

    const WM_STARTERS = {
      reach3: {
        start: 'STATE WEST LOCKED — field telemetry for Prism_E111 at headland lighthouse',
        goal: 'STATE EAST LOCKED — field telemetry for Prism_E111 at headland lighthouse',
        acts: [
          ['MOVE', 'MOVE — ferry Prism_E111 across headland lighthouse dock'],
          ['LATCH', 'LATCH — invert lock on Prism_E111 at headland lighthouse'],
          ['HOLD', 'HOLD — standby Prism_E111 during headland lighthouse watch'],
        ],
      },
      cross: {
        start: 'STATE WEST LOCKED — field telemetry for Prism_E111 at headland lighthouse',
        goal: 'STATE EAST LOCKED — field telemetry for Buoy_E109 at coastal navigation shoal',
        acts: [
          ['MOVE', 'MOVE — ferry Prism_E111 across headland lighthouse dock'],
          ['LATCH', 'LATCH — invert lock on Prism_E111 at headland lighthouse'],
          ['HOLD', 'HOLD — standby Prism_E111 during headland lighthouse watch'],
        ],
      },
      ntv: {
        start: 'STATE WEST LOCKED — field telemetry for Prism_E111 at headland lighthouse',
        goal: 'NTV_EV_101 WXZ7812 QRT6431 YUV8910 RST5219 XYZ9124',
        acts: [
          ['MOVE', 'MOVE — ferry Prism_E111 across headland lighthouse dock'],
          ['LATCH', 'LATCH — invert lock on Prism_E111 at headland lighthouse'],
          ['HOLD', 'HOLD — standby Prism_E111 during headland lighthouse watch'],
        ],
      },
    };

    function renderWorldPlanResult(r) {
      const box = $('wmResult');
      if (!box) return;
      const feas = r.feasibility || {};
      const tm = r.timing || {};
      const ok = !!r.is_reachable;
      const seqText = ok
        ? (r.planned_sequence && r.planned_sequence.length ? r.planned_sequence.join(' → ') : `0 steps (already at goal · best_t=${r.recommended_steps})`)
        : 'Plan refused by Pre-Cosine u_c + FEP feasibility barrier';

      const nodes = [
        h('div', { class: 'wm-decision' },
          h('span', { class: `wm-badge ${ok ? 'ok' : 'abstain'}` }, ok ? 'PLAN_EXECUTED' : 'ABSTAIN_UNREACHABLE'),
          h('span', { class: 'wm-seq' }, seqText)),
      ];

      if (tm.compared) {
        nodes.push(
          h('div', { class: 'wm-speedup' },
            h('div', { class: 'wm-sp-cell' }, h('span', null, `Lume-INTACT (${tm.intact_wm_steps} steps)`), h('strong', { class: 'hi' }, `${Number(tm.intact_ms).toFixed(2)} ms`)),
            h('div', { class: 'wm-sp-cell' }, h('span', null, `Continuous CEM-MPC (${tm.cem_mpc_wm_steps} rollouts)`), h('strong', null, `${Number(tm.cem_mpc_ms).toFixed(2)} ms`)),
            h('div', { class: 'wm-sp-cell' }, h('span', null, 'Live L4 GPU Speedup'), h('strong', { class: 'hi' }, `${Number(tm.speedup_x).toFixed(2)}× faster`)))
        );
      }

      nodes.push(
        h('div', { class: 'wm-kpis' },
          h('div', { class: `wm-kpi ${ok ? 'good' : 'warn'}` }, h('span', null, 'Feasibility Score (vs Thr)'), h('strong', null, `${f3(feas.score)} vs ${f3(feas.calibrated_threshold)}`)),
          h('div', { class: `wm-kpi ${isNum(feas.pre_cosine_similarity) && feas.pre_cosine_similarity >= 0.85 ? 'good' : 'warn'}` }, h('span', null, 'Pre-Cosine cos(u_c) · 1−cos'), h('strong', null, `${fx(feas.pre_cosine_similarity, 4)} · ${fx(feas.pre_cosine_distance, 4)}`)),
          h('div', { class: 'wm-kpi' }, h('span', null, 'Post-Bochner cos() Dist'), h('strong', null, fx(feas.post_bochner_distance, 4))),
          h('div', { class: 'wm-kpi' }, h('span', null, 'Causal Dist (Start → Best)'), h('strong', null, `${fx(r.start_causal_dist, 4)} → ${fx(r.terminal_causal_dist, 4)}`)),
          h('div', { class: 'wm-kpi' }, h('span', null, 'Ensemble Epistemic'), h('strong', null, fx(feas.epistemic_uncertainty, 5))),
          h('div', { class: 'wm-kpi' }, h('span', null, 'L20 Encode · Graft Size'), h('strong', null, `${Number(tm.encode_l20_ms || 0).toFixed(1)} ms · ${(r.architecture && r.architecture.combined_pct_of_2b) || 0.0755}%`)))
      );

      if (Array.isArray(r.steps) && r.steps.length) {
        const tbody = h('tbody', null, r.steps.map((st) => {
          const sims = st.action_similarities && typeof st.action_similarities === 'object'
            ? Object.entries(st.action_similarities).map(([k, v]) => `${k}:${Number(v).toFixed(2)}`).join(' · ')
            : 'continuous 128D intent';
          return h('tr', { class: ok && !st.active_before_goal ? 'dim' : '' },
            h('td', { class: 'mono' }, `t=${st.step}`),
            h('td', { class: 'mono' }, st.decoded_action ? `${st.decoded_action} (${Number(st.action_cosine).toFixed(3)})` : '128D latent'),
            h('td', { class: 'mono' }, fx(st.causal_dist_after, 4)),
            h('td', { class: 'mono' }, fx(st.epistemic_uncertainty, 5)),
            h('td', { class: 'mono' }, fx(st.p_stop, 3)),
            h('td', { class: 'mono' }, sims));
        }));
        nodes.push(
          h('div', { class: 'wm-table-wrap' },
            h('table', { class: 'wm-steps' },
              h('thead', null, h('tr', null,
                h('th', null, 'Step'), h('th', null, 'Decoded Intent'), h('th', null, 'Causal Dist'),
                h('th', null, 'Epistemic'), h('th', null, 'p_stop'), h('th', null, 'Action Cosines'))),
              tbody))
        );
      }
      box.replaceChildren(...nodes);
    }

    async function runWorldPlan(e) {
      if (e) e.preventDefault();
      const start = ($('wmStart') ? $('wmStart').value : '').trim();
      const goal = ($('wmGoal') ? $('wmGoal').value : '').trim();
      if (!start || !goal) return;
      const acts = [];
      for (let i = 0; i < 3; i++) {
        const lbl = ($('wmActLbl' + i) ? $('wmActLbl' + i).value : '').trim();
        const txt = ($('wmActTxt' + i) ? $('wmActTxt' + i).value : '').trim();
        if (txt) acts.push({ label: lbl || `ACT_${i + 1}`, text: txt });
      }
      const horizon = Number($('wmHorizon') ? $('wmHorizon').value : 3) || 3;
      const compareMpc = !!($('wmCmpMpc') && $('wmCmpMpc').checked);
      const btn = $('wmRunBtn');
      const box = $('wmResult');
      if (btn) { btn.disabled = true; btn.textContent = 'Running on L4 GPU…'; }
      if (box) box.replaceChildren(h('div', { class: 'wm-empty' }, h('p', null, 'Executing real Lume-2B Layer-20 encoding, G-SADL dynamics & Lume-INTACT planning on NVIDIA L4…')));
      try {
        const res = await api.worldPlan(S.backend, {
          start_state: start, goal_state: goal,
          candidate_actions: acts.length ? acts : null,
          horizon, compare_mpc: compareMpc,
        });
        renderWorldPlanResult(res);
      } catch (err) {
        const eObj = err instanceof BackendError ? err : new BackendError(String(err && err.message || err), 'server');
        if (box) box.replaceChildren(h('div', { class: 'wm-empty' }, h('p', { style: 'color:#ff9b8f' }, friendly(eObj))));
        noteBackendFailure(eObj);
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = 'Run Live GPU Plan'; }
      }
    }

    if ($('wmForm')) $('wmForm').addEventListener('submit', runWorldPlan);

    /* ---------- PlanBench V4-Omni Live GPU Solver (Single Unified Model) ---------- */
    const PB_FALLBACK = {
      blocksworld: {
        instance_id: null, optimal_depth: null,
        init_text: 'Current state: the blue block is on top of the orange block, the blue block is clear, the hand is empty, the orange block is on the table, the red block is clear, the red block is on top of the yellow block, the yellow block is on the table.',
        goal_text: 'Goal state: the orange block is on top of the blue block, the red block is on top of the orange block, the yellow block is on top of the red block.',
      },
      mystery_blocksworld: {
        instance_id: null, optimal_depth: null,
        init_text: 'Current state: harmony, object a craves object b, object c craves object d, planet object b, planet object d, province object a, province object c.',
        goal_text: 'Goal state: object b craves object a, object d craves object b, object c craves object d.',
      },
    };
    const pbState = { domain: 'blocksworld', bank: null, idx: { blocksworld: 0, mystery_blocksworld: 0 }, curItem: null, playTimer: null };

    function setPlannerSubtab(which) {
      const isOmni = which !== 'dual';
      if ($('planTabOmni')) $('planTabOmni').setAttribute('aria-selected', String(isOmni));
      if ($('planTabDual')) $('planTabDual').setAttribute('aria-selected', String(!isOmni));
      if ($('pbOmniPane')) $('pbOmniPane').hidden = !isOmni;
      if ($('wmDualPane')) $('wmDualPane').hidden = isOmni;
    }
    if ($('planTabOmni')) $('planTabOmni').addEventListener('click', () => setPlannerSubtab('omni'));
    if ($('planTabDual')) $('planTabDual').addEventListener('click', () => setPlannerSubtab('dual'));

    function loadPbProblem(item) {
      pbState.curItem = item || null;
      if ($('pbStart') && item && item.init_text) $('pbStart').value = item.init_text;
      if ($('pbGoal') && item && item.goal_text) $('pbGoal').value = item.goal_text;
      if ($('pbMetaLbl')) {
        $('pbMetaLbl').textContent = (item && item.instance_id != null)
          ? `Official Held-Out #${item.instance_id} · ${item.n_objects} obj · opt depth ${item.optimal_depth}`
          : `Live ${pbState.domain === 'mystery_blocksworld' ? 'Mystery' : 'Blocksworld'} Problem`;
      }
    }

    async function ensurePbBank() {
      if (pbState.bank || S.backend.proto === 'gradio') return;
      try {
        const resp = await api.planbenchProblems(S.backend);
        if (resp && resp.ok && resp.bank) {
          pbState.bank = resp.bank;
          const list = pbState.bank[pbState.domain];
          if (Array.isArray(list) && list.length && !pbState.curItem) {
            pbState.idx[pbState.domain] = 0;
            loadPbProblem(list[0]);
          }
        }
      } catch { /* backend waking or legacy endpoint */ }
    }
    window.__ensurePbBank = ensurePbBank;

    document.querySelectorAll('[data-pb-dom]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const d = btn.dataset.pbDom;
        pbState.domain = d;
        document.querySelectorAll('[data-pb-dom]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.pbDom === d)));
        const list = pbState.bank && pbState.bank[d];
        if (Array.isArray(list) && list.length) {
          const i = pbState.idx[d] % list.length;
          loadPbProblem(list[i]);
        } else {
          loadPbProblem(PB_FALLBACK[d]);
          ensurePbBank();
        }
      });
    });

    if ($('pbNextBtn')) {
      $('pbNextBtn').addEventListener('click', async () => {
        if (!pbState.bank) await ensurePbBank();
        const list = pbState.bank && pbState.bank[pbState.domain];
        if (Array.isArray(list) && list.length) {
          pbState.idx[pbState.domain] = (pbState.idx[pbState.domain] + 1) % list.length;
          loadPbProblem(list[pbState.idx[pbState.domain]]);
        } else {
          loadPbProblem(PB_FALLBACK[pbState.domain]);
        }
      });
    }
    if ($('pbCycleBtn')) {
      $('pbCycleBtn').addEventListener('click', () => {
        pbState.curItem = null;
        if ($('pbGoal')) {
          $('pbGoal').value = pbState.domain === 'mystery_blocksworld'
            ? 'Goal state: object a craves object b, object b craves object a.'
            : 'Goal state: the red block is on top of the blue block, the blue block is on top of the red block.';
        }
        if ($('pbMetaLbl')) $('pbMetaLbl').textContent = 'Impossible Mutual-Cycle Trap';
      });
    }
    if ($('pbNoiseBtn')) {
      $('pbNoiseBtn').addEventListener('click', () => {
        pbState.curItem = null;
        if ($('pbGoal')) $('pbGoal').value = 'Goal state: quantum rainbow static x9981 zzp04 teleport flamingo.';
        if ($('pbMetaLbl')) $('pbMetaLbl').textContent = 'Noisy-TV OOD Goal Trap';
      });
    }

    function blkClass(name) {
      const k = String(name || '').toLowerCase();
      return /^(red|blue|orange|yellow|white|a|b|c|d|e)$/.test(k) ? `c-${k}` : 'c-other';
    }
    function renderTowerBoard(title, layout, extraCls, badgeText) {
      const towers = (layout && Array.isArray(layout.towers)) ? layout.towers : [];
      const holding = layout && layout.holding ? String(layout.holding) : null;
      const hand = h('div', { class: 'pb-hand' },
        holding
          ? [h('span', null, 'holding:'), h('span', { class: `pb-blk ${blkClass(holding)}` }, holding)]
          : [h('span', null, 'hand empty')]
      );
      const tbl = h('div', { class: 'pb-table' },
        towers.length
          ? towers.map((tw) => h('div', { class: 'pb-tower' }, tw.map((b) => h('div', { class: `pb-blk ${blkClass(b)}` }, b))))
          : [h('span', { class: 'mono', style: 'font-size:11px;color:var(--ink-faint)' }, '—')]
      );
      return h('div', { class: `pb-board ${extraCls || ''}` },
        h('div', { class: 'pb-board-head' }, h('span', null, title), badgeText ? h('span', { class: 'mono' }, badgeText) : null),
        hand,
        tbl
      );
    }

    function renderPlanBenchResult(r) {
      const box = $('pbResult');
      if (!box) return;
      if (pbState.playTimer) { clearInterval(pbState.playTimer); pbState.playTimer = null; }
      const solved = !!r.solved;
      const abst = r.decision === 'ABSTAIN_UNREACHABLE';
      const tm = r.timing || {};
      const feas = r.feasibility || {};
      const arch = r.architecture || {};
      const steps = Array.isArray(r.steps) ? r.steps : [];

      const frames = [{ step: 0, label: 'Initial state', layout: r.init_layout, iqe: r.start_iqe_dist, p_sat: null }].concat(
        steps.map((s) => ({ step: s.step, label: s.action_text, layout: s.layout_after, iqe: s.iqe_dist_after, p_sat: s.p_sat }))
      );
      let curIdx = frames.length - 1;

      const verdictCls = solved ? 'ok' : (abst ? 'abstain' : 'abstain');
      const headline = solved
        ? `SOLVED in ${r.n_steps} steps${r.optimal_depth ? ` (opt ${r.optimal_depth})` : ''} · ${Number(tm.plan_ms || 0).toFixed(2)} ms pure INTACT-v4 + IQE`
        : abst
          ? `ABSTAIN_UNREACHABLE · ${r.reason || 'Zero-label goal manifold refused impossible/OOD target'}`
          : `STEP_LIMIT (${r.n_steps} steps executed · IQE ${fx(r.start_iqe_dist, 2)} → ${fx(r.end_iqe_dist, 2)})`;

      const stageWrap = h('div', { class: 'pb-stage' });
      const range = h('input', { type: 'range', min: '0', max: String(Math.max(0, frames.length - 1)), value: String(curIdx), 'aria-label': 'Playback step' });
      const stepInfo = h('span', { class: 'mono', style: 'font-size:12px;color:var(--ink)' });
      const playBtn = h('button', { type: 'button', class: 'ctl subtle' }, '▶ Replay');
      const rowEls = [];

      function showFrame(idx) {
        curIdx = Math.max(0, Math.min(frames.length - 1, idx));
        range.value = String(curIdx);
        const f = frames[curIdx];
        stepInfo.textContent = `Step ${f.step}/${frames.length - 1} · ${f.label}${isNum(f.iqe) ? ` · d_IQE=${f.iqe.toFixed(2)}` : ''}`;
        stageWrap.replaceChildren(
          renderTowerBoard('Start State', r.init_layout, '', r.domain === 'mystery_blocksworld' ? 'mystery' : 'bw'),
          renderTowerBoard(`Playback · t=${f.step}`, f.layout, 'live', f.step === frames.length - 1 && solved ? 'SOLVED' : `d_IQE ${fx(f.iqe, 2)}`),
          renderTowerBoard('Target Goal', r.goal_layout, '', r.instance_id != null ? `#${r.instance_id}` : 'custom')
        );
        rowEls.forEach((tr, i) => tr.classList.toggle('cur', i + 1 === curIdx));
      }
      range.addEventListener('input', () => {
        if (pbState.playTimer) { clearInterval(pbState.playTimer); pbState.playTimer = null; playBtn.textContent = '▶ Replay'; }
        showFrame(Number(range.value));
      });
      playBtn.addEventListener('click', () => {
        if (pbState.playTimer) {
          clearInterval(pbState.playTimer); pbState.playTimer = null; playBtn.textContent = '▶ Replay';
          return;
        }
        let k = 0;
        showFrame(0);
        playBtn.textContent = '❚❚ Pause';
        pbState.playTimer = setInterval(() => {
          k += 1;
          if (k >= frames.length) { clearInterval(pbState.playTimer); pbState.playTimer = null; playBtn.textContent = '▶ Replay'; return; }
          showFrame(k);
        }, 650);
      });

      const nodes = [
        h('div', { class: `wm-verdict ${verdictCls}` },
          h('strong', null, headline),
          h('span', { class: 'mono' }, `Model: ${r.model} · Shared-Weight V4-Omni (${arch.omni_pct || 0.1611}% · 1 unified .pt)`)),
        h('div', { class: 'wm-kpis' },
          h('div', { class: 'wm-kpi' }, h('span', null, 'Pure INTACT-v4 + IQE'), h('strong', null, `${Number(tm.plan_ms || 0).toFixed(2)} ms`)),
          h('div', { class: 'wm-kpi' }, h('span', null, 'L20 Encode (Live L4)'), h('strong', null, `${Number(tm.encode_l20_ms || 0).toFixed(1)} ms`)),
          h('div', { class: 'wm-kpi' }, h('span', null, 'IQE Distance Descent'), h('strong', null, isNum(r.start_iqe_dist) ? `${fx(r.start_iqe_dist, 2)} → ${fx(r.end_iqe_dist, 2)}` : '—')),
          h('div', { class: 'wm-kpi' }, h('span', null, 'Zero-Label PCA Residual'), h('strong', null, `${fx(feas.pca_residual, 3)} / thr ${fx(feas.pca_threshold, 3)}`))),
        stageWrap,
      ];

      if (frames.length > 1) {
        nodes.push(h('div', { class: 'pb-scrub' }, playBtn, range, stepInfo));
        const tbody = h('tbody', null, steps.map((st, idx) => {
          const tr = h('tr', { class: 'pb-step-row' },
            h('td', { class: 'mono' }, `t=${st.step}`),
            h('td', { class: 'mono' }, st.action_pddl || '—'),
            h('td', null, st.action_text || '—'),
            h('td', { class: 'mono' }, fx(st.iqe_dist_after, 2)),
            h('td', { class: 'mono' }, fx(st.p_sat, 3)),
            h('td', { class: 'mono' }, fx(st.pol_cos, 3)));
          tr.addEventListener('click', () => showFrame(idx + 1));
          rowEls.push(tr);
          return tr;
        }));
        nodes.push(h('div', { class: 'wm-table-wrap' },
          h('table', { class: 'wm-steps' },
            h('thead', null, h('tr', null,
              h('th', null, 'Step'), h('th', null, 'PDDL Action'), h('th', null, 'Description'),
              h('th', null, 'd_IQE'), h('th', null, 'p_sat'), h('th', null, 'Policy cos'))),
            tbody)));
      }
      box.replaceChildren(...nodes);
      showFrame(frames.length - 1);
    }

    async function runPlanBench(e) {
      if (e) e.preventDefault();
      const start = ($('pbStart') ? $('pbStart').value : '').trim();
      const goal = ($('pbGoal') ? $('pbGoal').value : '').trim();
      if (!start || !goal) return;
      const maxSteps = Number($('pbMaxSteps') ? $('pbMaxSteps').value : 24) || 24;
      const btn = $('pbRunBtn');
      const box = $('pbResult');
      if (btn) { btn.disabled = true; btn.textContent = 'Solving on L4 GPU…'; }
      if (box) box.replaceChildren(h('div', { class: 'wm-empty' }, h('p', null, 'Running live single-file Lume-2B v5-Unified Layer-20 encoding + shared-weight HyperSoul-V4-Omni planning on NVIDIA L4…')));
      try {
        const payload = {
          domain: pbState.domain,
          init_text: start,
          goal_text: goal,
          max_steps: maxSteps,
          instance_id: pbState.curItem && pbState.curItem.init_text === start && pbState.curItem.goal_text === goal ? pbState.curItem.instance_id : null,
          optimal_depth: pbState.curItem && pbState.curItem.init_text === start && pbState.curItem.goal_text === goal ? pbState.curItem.optimal_depth : null,
        };
        const res = await api.planbenchPlan(S.backend, payload);
        renderPlanBenchResult(res);
      } catch (err) {
        const eObj = err instanceof BackendError ? err : new BackendError(String(err && err.message || err), 'server');
        if (box) box.replaceChildren(h('div', { class: 'wm-empty' }, h('p', { style: 'color:#ff9b8f' }, friendly(eObj))));
        noteBackendFailure(eObj);
      } finally {
        if (btn) { btn.disabled = false; btn.textContent = 'Solve Live on L4 GPU'; }
      }
    }
    if ($('pbForm')) $('pbForm').addEventListener('submit', runPlanBench);
    /* send the two most recent real (non-imagined, non-blindfolded) Presence turns into the planner */
    if ($('wmFromChat')) $('wmFromChat').addEventListener('click', () => {
      const real = S.live.items.filter((x) => x.kind === 'user' && x.mode !== 'hypothetical' && !x.smzero && x.text);
      let start = null, goal = null;
      if (real.length >= 2) {
        start = real[real.length - 2].text;
        goal = real[real.length - 1].text;
      } else if (real.length === 1) {
        const i = S.live.items.indexOf(real[0]);
        const reply = S.live.items.slice(i + 1).find((x) => x.kind === 'asst' && x.cls !== 'err' && x.text);
        if (reply) { start = real[0].text; goal = reply.text; }
      }
      if (!start || !goal) {
        $('wmResult').replaceChildren(h('div', { class: 'wm-empty' }, h('p', null, `Say something to ${charName()} in Presence first. The planner then takes your two most recent turns as its start and goal states.`)));
        return;
      }
      $('wmStart').value = start.slice(0, 600);
      $('wmGoal').value = goal.slice(0, 600);
      runWorldPlan();
    });
    document.querySelectorAll('[data-wm-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = WM_STARTERS[btn.dataset.wmPreset];
        if (!p) return;
        if ($('wmStart')) $('wmStart').value = p.start;
        if ($('wmGoal')) $('wmGoal').value = p.goal;
        p.acts.forEach(([l, t], idx) => {
          if ($('wmActLbl' + idx)) $('wmActLbl' + idx).value = l;
          if ($('wmActTxt' + idx)) $('wmActTxt' + idx).value = t;
        });
      });
    });

    const viewNames = ['live', 'trace'];
    const viewTabs = [$('viewLive'), $('viewTrace')].filter(Boolean);
    viewTabs.forEach((b, i) => {
      b.addEventListener('click', () => setView(viewNames[i]));
      b.addEventListener('keydown', (e) => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
        e.preventDefault();
        const n = viewTabs.length;
        const j = e.key === 'Home' ? 0 : e.key === 'End' ? n - 1 : (e.key === 'ArrowRight' ? (i + 1) % n : (i + n - 1) % n);
        setView(viewNames[j]);
        viewTabs[j].focus();
      });
    });
    $('retryBtn').addEventListener('click', () => { S.healthTry = 0; checkHealth(); });
    copyButtons().forEach((b) => b.addEventListener('click', copyLog));

    $('connectBtn').addEventListener('click', openConnect);
    $('testBtn').addEventListener('click', testEndpoint);
    $('apiInput').addEventListener('input', () => { S.tested = null; $('connectGo').disabled = true; });
    $('apiInput').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); testEndpoint(); } });
    $('connectGo').addEventListener('click', async () => {
      const ok = S.tested || (await testEndpoint());
      if (!ok) return;
      switchBackend(ok.base, { proto: ok.proto, persist: ok.base === DEFAULT_LIVE_BACKEND ? 'default' : 'custom' });
      S.health = ok.health;
      setStatus('online', onlineLabel(ok.health));
      updateBanner();
      refreshCharacterLabels();
      $('connectDialog').close();
      if (S.view !== 'live') setView('live');
    });
    $('useDefaultBtn').addEventListener('click', () => {
      switchBackend(DEFAULT_LIVE_BACKEND, { persist: 'default' });
      $('connectDialog').close();
      if (S.view !== 'live') setView('live'); else applyView();
      checkHealth();
    });
    $('connectDialog').addEventListener('click', (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); });
    $('maxTok').addEventListener('change', (e) => {
      const v = Math.round(Number(e.target.value));
      S.maxTokens = Number.isFinite(v) ? Math.min(1024, Math.max(1, v)) : 512;
      e.target.value = S.maxTokens;
    });
    $('temp').addEventListener('change', (e) => {
      const v = Number(e.target.value);
      S.temperature = Number.isFinite(v) ? Math.min(2, Math.max(0, v)) : 0;
      e.target.value = S.temperature;
    });

    const input = $('msgInput');
    const grow = () => { input.style.height = 'auto'; input.style.height = `${Math.min(160, input.scrollHeight)}px`; };
    input.addEventListener('input', grow);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        $('composer').requestSubmit();
      }
    });
    $('composer').addEventListener('submit', (e) => {
      e.preventDefault();
      const v = input.value;
      if (!v.trim() || S.busy) return;
      input.value = '';
      grow();
      send(v);
    });
    $('modeReal').addEventListener('click', () => setHyp(false));
    $('modeHyp').addEventListener('click', () => setHyp(true));
    $('smzeroBtn').addEventListener('click', () => setSmz(!S.smz));
    $('newSessBtn').addEventListener('click', () => sessionAction('new_session'));
    $('coldBtn').addEventListener('click', () => sessionAction('reset_all'));
    document.querySelectorAll('.warp-stop').forEach((b) => b.addEventListener('click', () => runIdleTick(b.dataset.dt)));
    $('autoPresenceBtn').addEventListener('click', () => {
      S.autoPresence = !S.autoPresence;
      S.autoStage = 0;
      S.lastActivity = Date.now();
      $('autoPresenceBtn').setAttribute('aria-pressed', String(S.autoPresence));
      silenceTick();
    });

    $('inspectBtn').addEventListener('click', () => setRail(!$('rail').classList.contains('open')));
    $('railClose').addEventListener('click', () => setRail(false));
    $('scrim').addEventListener('click', () => setRail(false));
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && $('rail').classList.contains('open')) setRail(false); });
  }

  function initialBackend() {
    let qs = null;
    try { qs = new URLSearchParams(location.search); } catch { /* ignore */ }
    const forced = qs && /^(gradio|rest)$/.test(qs.get('proto') || '') ? qs.get('proto') : null;
    const q = qs && qs.get('api');
    if (q) {
      const n = normalizeBase(q);
      if (n.base) return { base: n.base, proto: forced };
    }
    const saved = store.get(KEY_API);
    if (saved) {
      const n = normalizeBase(saved);
      if (n.base) return { base: n.base, proto: forced };
      store.del(KEY_API);
    }
    return { base: DEFAULT_LIVE_BACKEND, proto: forced };
  }

  buildTabs();
  buildArch();
  buildRituals();
  wire();
  const init = initialBackend();
  setBackend(init.base, { proto: init.proto });
  applyView();
  setRail(false);
  checkHealth();
  setInterval(silenceTick, 1000);
})();
