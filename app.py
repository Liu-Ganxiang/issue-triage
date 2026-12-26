"""Streamlit front-end for the GitHub Issue triage assistant (MVP)."""
from __future__ import annotations

import json
import random
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage.config import (  # noqa: E402
    FEEDBACK_FILE,
    LABEL_COLOR,
    LABEL_DISPLAY,
    METRICS_FILE,
    RAW_DIR,
    TARGET_LABELS,
)
from triage.data import load_dataset, split_dataset  # noqa: E402
from triage.modeling import fit_model, predict_top_k  # noqa: E402
from triage.retrieval import SimilarityIndex  # noqa: E402
from triage.rules import predict_rule  # noqa: E402

st.set_page_config(
    page_title="IssueTriage · GitHub Issue 分诊台",
    page_icon="🧭",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.8rem; padding-bottom: 2.5rem;}
      .hero {background: linear-gradient(110deg, #182848 0%, #2f5597 55%, #3b82c4 100%);
             color: white; border-radius: 14px; padding: 22px 26px; margin-bottom: 12px;}
      .hero h1 {font-size: 2.0rem; margin: 0 0 6px 0; color: white;}
      .hero p {margin: 0; color: #e8f0ff; font-size: 1.0rem;}
      .pill {display:inline-block; padding:2px 10px; border-radius:999px;
             font-size:.85rem; font-weight:600; margin-right:6px;}
      .muted {color:#6b7280; font-size:.88rem;}
      .box {border:1px solid #e5e7eb; border-radius:10px; padding:14px 16px; background:#fbfcfe;}
      .stTabs [data-baseweb="tab-list"] {gap: 18px;}
      .stTabs [data-baseweb="tab"] {font-weight: 600; font-size: 0.98rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="正在加载数据并训练模型…")
def get_bundle() -> dict:
    df = load_dataset()
    train, test = split_dataset(df)
    model = fit_model(train, text_col="text")
    index = SimilarityIndex().fit(train)
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8")) if METRICS_FILE.exists() else None

    # Pick a high-confidence correct example as the initial demo.
    probs = predict_top_k(model, test["text"].tolist(), k=3)
    rules = [predict_rule(t, b) for t, b in zip(test["title"].tolist(), test["body"].tolist())]
    default_idx = 0
    for i, row in enumerate(test.itertuples(index=False)):
        if probs[i] and probs[i][0][0] == row.label and probs[i][0][1] >= 0.75:
            default_idx = i
            break
    return {
        "df": df,
        "train": train,
        "test": test,
        "model": model,
        "index": index,
        "metrics": metrics,
        "default_idx": default_idx,
        "test_top3": probs,
        "test_rules": rules,
    }


def label_pill(label: str) -> str:
    color = LABEL_COLOR.get(label, "#6b7280")
    return (
        f'<span class="pill" style="background:{color}1a;color:{color};'
        f'border:1px solid {color}66;">{LABEL_DISPLAY.get(label, label)}</span>'
    )


def save_feedback(payload: dict) -> None:
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_metrics(bundle: dict) -> dict | None:
    return bundle["metrics"]


st.markdown(
    """
    <div class="hero">
      <h1>🧭 IssueTriage · GitHub Issue 分诊台</h1>
      <p>新 issue 进来 → 规则先初筛 → 模型给 Top-3 标签建议 → 找出相似历史 issue → 维护者确认。</p>
      <p style="opacity:.82;margin-top:6px;font-size:.9rem;">只做建议，不自动修改 GitHub；没有把握时交给人工。</p>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle = get_bundle()
df, train, test, model, index = (
    bundle["df"],
    bundle["train"],
    bundle["test"],
    bundle["model"],
    bundle["index"],
)
metrics = load_metrics(bundle)

_tab_default = {
    "triage": "🔎 分诊台",
    "verify": "🎯 亲手验一验",
    "eval": "📊 模型评估",
    "exp": "🧪 实验对比",
    "data": "🗂 数据样本",
    "notes": "📚 数据与说明",
}.get(str(st.query_params.get("tab", "triage")), "🔎 分诊台")
tab_triage, tab_verify, tab_eval, tab_exp, tab_samples, tab_data = st.tabs(
    ["🔎 分诊台", "🎯 亲手验一验", "📊 模型评估", "🧪 实验对比", "🗂 数据样本", "📚 数据与说明"],
    default=_tab_default,
)

# ---------------------------------------------------------------------------
# Tab 1: triage console
# ---------------------------------------------------------------------------
with tab_triage:
    st.markdown("### 1. 选一条待分诊的 issue（来自固定测试集）")
    default_idx = int(bundle["default_idx"])
    choice = st.selectbox(
        "测试 issue",
        options=list(range(len(test))),
        index=default_idx,
        format_func=lambda i: f"[{test.iloc[i]['id']}] {test.iloc[i]['title'][:95]}",
        label_visibility="collapsed",
        key="issue_choice",
    )
    issue = test.iloc[int(choice)]
    model_top3 = predict_top_k(model, [issue["text"]], k=3)[0]
    rule = predict_rule(issue["title"], issue["body"])
    neighbours = index.search(issue["text"], top_k=3)

    st.markdown(
        f"**{issue['title']}**  \n"
        f"<span class='muted'>{issue['id']} · {issue['state']} · 创建于 {str(issue['created_at'])[:10]} · "
        f"<a href='{issue['url']}' target='_blank'>在 GitHub 查看</a></span>",
        unsafe_allow_html=True,
    )
    with st.expander("查看 issue 正文（用于分析）", expanded=False):
        body_show = issue["body"].strip() if issue["body"].strip() else "（无正文，仅使用标题）"
        st.text(body_show[:4500] + ("…" if len(body_show) > 4500 else ""))

    col_rule, col_model, col_similar = st.columns([1.03, 1.12, 1.35])

    with col_rule:
        st.markdown("#### ① 规则初筛")
        st.markdown(label_pill(rule.label), unsafe_allow_html=True)
        if rule.covered:
            st.caption(f"命中规则分数：{rule.scores}")
            st.markdown("**命中的关键词/规则**")
            if rule.matched:
                for m in rule.matched[:6]:
                    st.markdown(f"- `{m}`")
        else:
            st.warning("规则未命中，回退到多数类。请人工确认。")
        st.caption("规则可解释、零训练；难覆盖说法多样的 issue。")

    with col_model:
        st.markdown("#### ② 模型建议")
        if model_top3:
            top_label, top_p = model_top3[0]
            st.markdown(label_pill(top_label), unsafe_allow_html=True)
            st.caption(f"Top-1 置信度：{top_p:.1%} · TF-IDF + 逻辑回归")
            for lab, p in model_top3:
                st.markdown(f"`{LABEL_DISPLAY[lab]}` — **{p:.1%}**")
                st.progress(min(max(float(p), 0.0), 1.0))
        st.caption("词 + 字符 n-gram → 逻辑回归；类别不均衡按类加权。")

    with col_similar:
        st.markdown("#### ③ 相似历史 issue")
        if not neighbours:
            st.info("没有找到相似历史 issue。")
        for n in neighbours:
            st.markdown(
                f"**[{n.id} · {n.title}]({n.url})**  \n"
                f"{label_pill(n.label)} <span class='muted'>{n.state} · 相似度 {n.score:.2f}</span>",
                unsafe_allow_html=True,
            )
        st.caption("TF-IDF 余弦相似度；只是检索相似帖，不等于自动判重复。")

    st.divider()
    st.markdown("### 2. 维护者确认")
    st.caption("系统不会自动写回 GitHub。请选择最终标签；确认后会记录到本地反馈文件。")
    default_final = model_top3[0][0] if model_top3 else rule.label
    final_label = st.selectbox(
        "最终标签（可以采纳建议，也可以修改）",
        options=list(TARGET_LABELS),
        index=list(TARGET_LABELS).index(default_final),
        format_func=lambda x: LABEL_DISPLAY[x],
        key=f"final_label_{issue['id']}",
    )
    col_a, col_b = st.columns([1, 3])
    with col_a:
        confirm = st.button("✅ 确认分诊", type="primary", width="stretch")
    with col_b:
        st.caption(f"模型建议：{LABEL_DISPLAY.get(default_final)}；规则建议：{LABEL_DISPLAY.get(rule.label)}")
    if confirm:
        payload = {
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "issue_id": issue["id"],
            "issue_title": issue["title"],
            "rule_label": rule.label,
            "model_top1": default_final,
            "model_top3": [(lab, round(p, 4)) for lab, p in model_top3],
            "final_label": final_label,
            "accepted_model": bool(final_label == default_final),
        }
        save_feedback(payload)
        st.success(f"已记录：{issue['id']} → {LABEL_DISPLAY[final_label]}（反馈已写入 data/feedback.jsonl）")
        st.caption("后续可用这些人工修改做误差分析、补规则或再训练。")

    with st.expander("查看数据集的参考答案（仅用于评估/演示）", expanded=False):
        st.write(f"真实标签：**{LABEL_DISPLAY.get(issue['label'], issue['label'])}**")
        st.write(
            f"模型 Top-1：**{LABEL_DISPLAY.get(default_final)}**；"
            f"规则：**{LABEL_DISPLAY.get(rule.label)}**；"
            f"模型是否正确：{'✅' if default_final == issue['label'] else '❌'}"
        )

# ---------------------------------------------------------------------------
# Tab 2: hands-on verification — choose unseen issues, predict, then reveal
# ---------------------------------------------------------------------------
with tab_verify:
    st.markdown("### 从测试集里自己选数据，看看模型准不准")
    st.caption(
        "训练集 488 条用于学习；这里的 122 条测试样本没有参与训练。"
        "先看预测，再揭晓维护者的历史标注——历史标注是参考，不是绝对真理。"
    )
    all_test_ids = test["id"].tolist()
    if "verify_ids" not in st.session_state:
        # A small deterministic default so the page is useful immediately.
        st.session_state["verify_ids"] = random.Random(2026).sample(
            all_test_ids, min(8, len(all_test_ids))
        )

    vc1, vc2, vc3 = st.columns([1.05, 1.05, 3.0])
    with vc1:
        if st.button("🎲 随机抽 10 条", key="verify_random", width="stretch"):
            st.session_state["verify_ids"] = random.Random().sample(
                all_test_ids, min(10, len(all_test_ids))
            )
            st.rerun()
    with vc2:
        if st.button("🧹 清空选择", key="verify_clear", width="stretch"):
            st.session_state["verify_ids"] = []
            st.rerun()
    with vc3:
        st.caption("自选样本不是随机抽样时，不能把它当作总体准确率；固定 122 条测试集的整体结果见“模型评估”。")

    selected_ids = st.multiselect(
        "选择要验证的测试 issue（可搜索、可多选）",
        options=all_test_ids,
        key="verify_ids",
        placeholder="输入 issue 编号或标题关键词",
        format_func=lambda x: f"[{x}] {test.loc[test['id'] == x, 'title'].iloc[0][:90]}",
    )

    if not selected_ids:
        st.info("请选择至少一条测试 issue。")
    else:
        pos_by_id = {issue_id: i for i, issue_id in enumerate(all_test_ids)}
        selected = test[test["id"].isin(selected_ids)].copy()
        selected["_pos"] = selected["id"].map(pos_by_id)
        selected = selected.sort_values("_pos").reset_index(drop=True)
        selected["_rule"] = [bundle["test_rules"][int(p)] for p in selected["_pos"]]
        selected["_top3"] = [bundle["test_top3"][int(p)] for p in selected["_pos"]]
        selected["_rule_label"] = [r.label for r in selected["_rule"]]
        selected["_rule_covered"] = [r.covered for r in selected["_rule"]]
        selected["_model_top1"] = [t[0][0] if t else "" for t in selected["_top3"]]
        selected["_conf"] = [t[0][1] if t else 0.0 for t in selected["_top3"]]
        selected["_top3_text"] = [
            " · ".join(f"{LABEL_DISPLAY[lab]} {p:.0%}" for lab, p in t)
            for t in selected["_top3"]
        ]
        selected["_rule_text"] = [
            f"{LABEL_DISPLAY[lab]}{'' if ok else '（未命中，回退）'}"
            for lab, ok in zip(selected["_rule_label"], selected["_rule_covered"])
        ]

        reveal = st.toggle(
            "🕵️ 揭晓所选样本的历史标注并计分（先看预测，再对答案）",
            value=False,
            key="verify_reveal",
        )
        st.caption(
            "历史标注是仓库维护者过去贴的标签，是这次检查的参考答案，但不是“客观 bug 判定”。"
        )

        cols = ["Issue", "标题", "规则预测", "模型 Top-1", "置信度"]
        table = pd.DataFrame(
            {
                "Issue": selected["id"],
                "标题": selected["title"],
                "规则预测": selected["_rule_text"],
                "模型 Top-1": [LABEL_DISPLAY[x] for x in selected["_model_top1"]],
                "置信度": [f"{x:.1%}" for x in selected["_conf"]],
            }
        )
        if reveal:
            table["历史标注"] = [LABEL_DISPLAY[x] for x in selected["label"]]
            table["模型"] = [
                "✅" if p == y else "❌" for p, y in zip(selected["_model_top1"], selected["label"])
            ]
            table["规则"] = [
                "✅" if p == y else "❌" for p, y in zip(selected["_rule_label"], selected["label"])
            ]
            cols = cols + ["历史标注", "模型", "规则"]
        table = table[cols]
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "标题": st.column_config.TextColumn("标题", width="large"),
            },
        )
        st.caption("想看每条样本的规则命中细节、Top-3 候选和相似旧帖，回到“🔎 分诊台”选择同一条 issue。")

        if reveal:
            n = len(selected)
            model_correct = int((selected["_model_top1"] == selected["label"]).sum())
            rule_correct = int((selected["_rule_label"] == selected["label"]).sum())
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("已揭晓样本", n)
            mc2.metric("模型 Top-1 正确率", f"{model_correct / n:.1%}", f"{model_correct}/{n}")
            mc3.metric("规则正确率", f"{rule_correct / n:.1%}", f"{rule_correct}/{n}")
            st.caption(
                f"这是你自选 {n} 条的检查结果，不代表总体。"
                "固定 122 条测试集上的整体模型 Top-1 是 87.7%、规则是 68.0%（见“模型评估”页）。"
            )
            wrong = selected[selected["_model_top1"] != selected["label"]]
            if len(wrong):
                st.markdown("**模型在这批自选样本里判断错误的：**")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Issue": wrong["id"],
                            "标题": wrong["title"],
                            "历史标注": [LABEL_DISPLAY[x] for x in wrong["label"]],
                            "模型预测": [LABEL_DISPLAY[x] for x in wrong["_model_top1"]],
                            "置信度": [f"{x:.1%}" for x in wrong["_conf"]],
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.success("这批自选样本里模型 Top-1 全部正确。换一批或点“随机抽 10 条”继续看。")
        else:
            st.info(
                f"已选 {len(selected)} 条。现在只显示预测；打开上方开关后，才会揭晓历史标注并计算这批样本的准确率。"
            )

# ---------------------------------------------------------------------------
# Tab 3: model evaluation
# ---------------------------------------------------------------------------
with tab_eval:
    if not metrics:
        st.warning("还没有评估结果。请先在项目目录运行 `python scripts/train_evaluate.py`。")
    else:
        m = metrics
        st.markdown("### 固定测试集上的结果")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("模型 Accuracy", f"{m['model_full']['accuracy']:.1%}")
        c2.metric("模型 Macro-F1", f"{m['model_full']['macro_f1']:.3f}")
        c3.metric("规则 Accuracy", f"{m['rule']['accuracy']:.1%}")
        c4.metric("规则覆盖率", f"{m['rule']['rule_coverage']:.1%}")
        st.caption(
            f"数据：{m['dataset']['total']} 条 single-label issue；训练 {m['dataset']['train']} / 测试 {m['dataset']['test']}；"
            "按标签分层随机划分，random_state=42。"
        )

        method_rows = []
        for key, name in [
            ("rule", "规则 baseline"),
            ("model_title_only", "模型：只用标题"),
            ("model_full", "模型：标题 + 正文"),
        ]:
            method_rows.append(
                {
                    "方法": name,
                    "Accuracy": round(m[key]["accuracy"], 3),
                    "Macro-F1": round(m[key]["macro_f1"], 3),
                    "说明": {
                        "rule": f"覆盖 {m['rule']['rule_coverage']:.0%}；覆盖样本准确率 {m['rule']['rule_accuracy_on_covered']:.1%}",
                        "model_title_only": "TF-IDF（标题）+ 逻辑回归",
                        "model_full": "TF-IDF（词+字符）+ 逻辑回归",
                    }[key],
                }
            )
        st.markdown("#### 规则 vs 模型")
        st.dataframe(pd.DataFrame(method_rows), hide_index=True, width="stretch")

        st.markdown("#### 模型逐类别表现（标题 + 正文）")
        per_class_rows = []
        for lab in TARGET_LABELS:
            p = m["model_full"]["per_class"][lab]
            per_class_rows.append(
                {
                    "类别": LABEL_DISPLAY[lab],
                    "Precision": round(p["precision"], 3),
                    "Recall": round(p["recall"], 3),
                    "F1": round(p["f1"], 3),
                    "测试样本数": p["support"],
                }
            )
        st.dataframe(pd.DataFrame(per_class_rows), hide_index=True, width="stretch")

        st.markdown("#### 混淆矩阵（行=真实，列=预测）")
        cm = pd.DataFrame(
            m["model_full"]["confusion_matrix"],
            index=[LABEL_DISPLAY[x] for x in TARGET_LABELS],
            columns=[LABEL_DISPLAY[x] for x in TARGET_LABELS],
        )
        st.dataframe(cm, width="stretch")

        st.markdown("#### 模型错误样例（便于讨论“模型到底错在哪”）")
        err_rows = [
            {
                "Issue": e["id"],
                "标题": e["title"],
                "真实标签": LABEL_DISPLAY.get(e["true_label"], e["true_label"]),
                "预测": LABEL_DISPLAY.get(e["predicted"], e["predicted"]),
                "置信度": f"{e['confidence']:.0%}",
            }
            for e in m.get("model_errors", [])
        ]
        if err_rows:
            st.dataframe(pd.DataFrame(err_rows), hide_index=True, width="stretch")
        st.caption("错误样例比单一 Accuracy 更能说明边界：标签歧义、跨仓库术语差异、正文/标题信息量等。")

# ---------------------------------------------------------------------------
# Tab 3: experiments
# ---------------------------------------------------------------------------
with tab_exp:
    if not metrics:
        st.info("请先运行 `python scripts/train_evaluate.py`。")
    else:
        m = metrics
        st.markdown("### 实验 1：标题 vs 标题+正文")
        rows = [
            {"输入": "只用标题", "Accuracy": round(m["model_title_only"]["accuracy"], 3), "Macro-F1": round(m["model_title_only"]["macro_f1"], 3)},
            {"输入": "标题 + 正文", "Accuracy": round(m["model_full"]["accuracy"], 3), "Macro-F1": round(m["model_full"]["macro_f1"], 3)},
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("正文能显著补足“只有标题看不出意图”的 issue；同时也带来更多噪声/模板文本。")

        st.markdown("### 实验 2：换一个仓库，模型还灵吗？（跨仓库迁移）")
        cross_rows = []
        for key, val in m.get("cross_repo", {}).items():
            if "metrics" in val:
                cm = val["metrics"]
                cross_rows.append(
                    {
                        "训练 → 测试": key.replace("->", " → "),
                        "训练条数": val["train_n"],
                        "测试条数": val["test_n"],
                        "Accuracy": round(cm["accuracy"], 3),
                        "Macro-F1": round(cm["macro_f1"], 3),
                        "Documentation F1": round(cm["per_class"]["documentation"]["f1"], 3),
                    }
                )
        if cross_rows:
            st.dataframe(pd.DataFrame(cross_rows), hide_index=True, width="stretch")
            st.caption("只比较两个仓库共有的 bug / enhancement / documentation 三类。跨仓库掉分明显：模型部分学到了仓库术语和模板习惯，而不是通用分诊能力。")

        st.markdown("### 实验 3：相似 issue 检索的弱评估")
        st.metric("同标签命中率 @5", f"{m['retrieval']['same_label_at_5']:.1%}")
        st.caption(
            "这是弱代理指标：看 Top-5 相似 issue 中与查询同标签的比例，不是“重复 issue 检测”的准确率。"
            "真正判断是否重复仍需人工或专门的 duplicate 标注。"
        )

        st.markdown("### 数据分布")
        dist = (
            m["dataset"]["by_repo_label"]
            .items()
        )
        dist_rows = []
        for k, v in dist:
            repo, lab = k.split("|", 1)
            dist_rows.append({"仓库": repo, "标签": LABEL_DISPLAY.get(lab, lab), "数量": v})
        st.dataframe(pd.DataFrame(dist_rows), hide_index=True, width="stretch")
        st.caption("Question 仅来自 scikit-learn；Documentation 大部分来自 Gradio。跨仓库实验因此只比较三类共有的标签。")

# ---------------------------------------------------------------------------
# Tab 4: raw API response vs processed dataset
# ---------------------------------------------------------------------------
with tab_samples:
    st.markdown("### 官方数据长什么样：原始响应 → 处理后样本")
    st.caption(
        "原始响应来自 GitHub REST API（保存在 data/raw/）；处理后数据在 data/processed/issues.jsonl。"
        "每条记录都能通过 GitHub 链接回到原 issue。"
    )

    raw_items = json.loads((RAW_DIR / "gradio_bug.json").read_text(encoding="utf-8"))
    raw_item = next((x for x in raw_items if x.get("number") == 13982), raw_items[0])
    raw_number = int(raw_item["number"])
    raw_view = {
        k: raw_item.get(k)
        for k in ["number", "title", "state", "labels", "created_at", "html_url"]
    }
    raw_view["body"] = (raw_item.get("body") or "")[:1400] + (
        " …" if len(raw_item.get("body") or "") > 1400 else ""
    )
    if isinstance(raw_item.get("user"), dict):
        raw_view["user.login"] = raw_item["user"].get("login")

    st.markdown("#### ① GitHub 官方 API 原始响应（节选）")
    st.json(raw_view)
    st.caption(
        "原始响应还包含 user、avatar_url、comments 等公开字段；"
        "处理后的数据集不保留用户名/头像，只留标题、正文、标签、状态、链接。"
    )

    processed_id = f"gradio#{raw_number}"
    sample_rows = df[df["id"] == processed_id]
    if not sample_rows.empty:
        sample = sample_rows.iloc[0]
        st.markdown("#### ② 进入模型/界面的处理后记录")
        st.json(
            {
                "id": sample["id"],
                "repo": sample["repo"],
                "number": int(sample["number"]),
                "title": sample["title"],
                "body_preview": sample["body"][:700] + (" …" if len(sample["body"]) > 700 else ""),
                "label": sample["label"],
                "raw_labels": sample["raw_labels"],
                "state": sample["state"],
                "created_at": sample["created_at"],
                "url": sample["url"],
            }
        )
        st.caption("`label` 是归一化后的四类标签；原始标签保存在 `raw_labels`，两者可对照。")

    st.markdown("#### ③ 浏览全部 610 条")
    c1, c2, c3 = st.columns([1.2, 2.4, 2.4])
    with c1:
        repo_options = sorted(df["repo"].unique().tolist())
        repo_filter = st.multiselect("仓库", repo_options, default=repo_options, key="data_repo_filter")
    with c2:
        label_filter = st.multiselect(
            "归一化标签",
            list(TARGET_LABELS),
            default=list(TARGET_LABELS),
            format_func=lambda x: LABEL_DISPLAY[x],
            key="data_label_filter",
        )
    with c3:
        st.caption(f"当前显示前 100 条；筛选后 {len(df[df['repo'].isin(repo_filter) & df['label'].isin(label_filter)])} 条")

    view = df[df["repo"].isin(repo_filter) & df["label"].isin(label_filter)].copy()
    view["label_cn"] = view["label"].map(LABEL_DISPLAY)
    show = view[["id", "repo", "label_cn", "state", "created_at", "title", "url"]].head(100)
    show = show.rename(
        columns={
            "id": "Issue",
            "repo": "仓库",
            "label_cn": "标签",
            "state": "状态",
            "created_at": "创建时间",
            "title": "标题",
            "url": "官方链接",
        }
    )
    st.dataframe(
        show,
        hide_index=True,
        width="stretch",
        column_config={
            "官方链接": st.column_config.LinkColumn("官方链接", display_text="打开 GitHub"),
            "创建时间": st.column_config.TextColumn("创建时间", width="small"),
        },
    )
    dl_col1, dl_col2 = st.columns([1, 1])
    with dl_col1:
        st.download_button(
            "下载当前筛选 CSV",
            data=view.drop(columns=["text"], errors="ignore").to_csv(index=False).encode("utf-8-sig"),
            file_name="issue_triage_filtered.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            "下载当前筛选 JSONL",
            data=view.to_json(orient="records", lines=True, force_ascii=False).encode("utf-8"),
            file_name="issue_triage_filtered.jsonl",
            mime="application/x-ndjson",
            width="stretch",
        )
    st.caption(
        "原始文件：`data/raw/*.json`（GitHub API 响应）；处理后文件：`data/processed/issues.jsonl`。"
        "当前没有自动写回 GitHub 的功能。"
    )

# ---------------------------------------------------------------------------
# Tab 4: data & notes
# ---------------------------------------------------------------------------
with tab_data:
    st.markdown("### 数据来源")
    st.markdown(
        """
        - 抽样自 GitHub 公开仓库 **gradio-app/gradio** 和 **scikit-learn/scikit-learn** 的 issue；
        - 只保留 **非 Pull Request** 的 issue；只保留目标四类标签中**恰好一个**的样本，做成单标签基准；
        - 初始标注来自仓库维护者，不是“绝对真理”；标签噪声/多标签是真实问题；
        - 处理后共 610 条：bug 196 / enhancement 174 / documentation 142 / question 98；
        - 处理后的 `data/processed/issues.jsonl` 不包含用户名、头像等个人信息，只留标题、正文、标签、状态、链接。
        """
    )
    st.markdown("### 处理流程")
    st.code(
        """GitHub Issues API
  → data/raw/*.json
  → scripts/prepare_data.py  （清洗 HTML/URL/@、标签映射、去重、单标签筛选）
  → data/processed/issues.jsonl (610 条)
  → 80/20 分层划分
  → 规则 baseline / TF-IDF+LR 模型 / 相似 issue 检索
  → artifacts/metrics.json
  → Streamlit 分诊台""",
        language="text",
    )
    st.markdown("### 运行")
    st.code(
        """# Python 3.11+；虚拟环境不要放在同步盘，也不要提交到 Git
python -m venv .venv
.\\.venv\\Scripts\\activate
pip install -r requirements.txt

python scripts/prepare_data.py
python scripts/train_evaluate.py
streamlit run app.py
""",
        language="bash",
    )
    st.markdown("### 已知局限")
    st.markdown(
        """
        - 这是**建议系统**：不自动修改 GitHub，不自动关闭 issue，不自动修 bug；
        - 610 条是方便演示的小样本，不是生产规模；发布时间/仓库不同，标签分布有偏；
        - Question 仅来自 scikit-learn，Documentation 多来自 Gradio，跨仓库结论受此影响；
        - 随机分层划分可能让近似重复 issue 同时落在训练/测试，真实的模板泄漏需要分组/时间切分进一步验证；
        - 相似 issue 是 TF-IDF 检索，不保证语义等价，也不等同于 duplicate detection；
        - 规则与模型都会犯错；最终应由维护者确认。
        """
    )
    st.info("想调整规则或模型？改 `triage/rules.py` / `triage/modeling.py`，重跑 `scripts/train_evaluate.py` 即可。")
