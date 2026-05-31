"""
P08 · SRE Agent — HuggingFace Space Demo
Local transformers model, no external API calls.
Gradio 5.29.0 + audioop-lts for Python 3.13 compatibility.
"""

import json
import os
import sys

import gradio as gr
from transformers import pipeline

# ── Load model locally ────────────────────────────────────────────────────────
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Loading model {MODEL}...")
pipe = pipeline(
    "text-generation",
    model=MODEL,
    max_new_tokens=512,
    temperature=0.1,
    do_sample=True,
    device_map="cpu",
)
print("Model loaded.")

# ── Import agent (runbook path relative to Space root) ────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from src.agent import SREAgent
from src.tools import TOOLS

agent = SREAgent(pipe)

# ── Sample queries ─────────────────────────────────────────────────────────────
SAMPLE_QUERIES = [
    "What alerts are currently firing?",
    "Check SLO status for auth-service",
    "Get runbook for HighErrorRate alert",
    "Calculate error budget for a 99.9% SLO over 30 days",
    "Check SLO status for payment-service",
    "What critical alerts are firing right now?",
    "Get runbook for CrashLoopBackOff",
    "Check health of https://huggingface.co",
]

# ── Agent state (stored in Gradio state) ──────────────────────────────────────
def run_agent(query: str, state: dict) -> tuple:
    """Run agent on a query. Returns (trace_md, answer_md, state, approve_visible)."""
    if not query.strip():
        return "⚠️ Please enter a query.", "", state, gr.update(visible=False)

    agent_state = agent.run(query)

    # Store state for approval flow
    state["agent_state"] = agent_state
    state["query"] = query

    trace_md = agent_state.to_trace() or "_No tool calls made._"

    if agent_state.pending_approval:
        tool = agent_state.pending_approval["tool"]
        args = agent_state.pending_approval["args"]
        answer_md = f"⚠️ **Approval required** before calling `{tool}({args})`\n\nApprove or reject below."
        return trace_md, answer_md, state, gr.update(visible=True)

    answer_md = f"## ✅ Answer\n\n{agent_state.final_answer}" if agent_state.final_answer else "_Agent did not produce a final answer._"
    return trace_md, answer_md, state, gr.update(visible=False)


def approve_tool(state: dict) -> tuple:
    """User approved the pending tool call."""
    agent_state = state.get("agent_state")
    if not agent_state or not agent_state.pending_approval:
        return "_No pending approval._", "", state, gr.update(visible=False)

    agent_state = agent.approve_and_continue(agent_state)
    state["agent_state"] = agent_state

    trace_md = agent_state.to_trace()
    answer_md = f"## ✅ Answer\n\n{agent_state.final_answer}" if agent_state.final_answer else ""

    if agent_state.pending_approval:
        return trace_md, "⚠️ Another approval needed — see above.", state, gr.update(visible=True)

    return trace_md, answer_md, state, gr.update(visible=False)


def reject_tool(state: dict) -> tuple:
    """User rejected the pending tool call."""
    agent_state = state.get("agent_state")
    if not agent_state:
        return "", "", state, gr.update(visible=False)

    agent_state = agent.reject_and_continue(agent_state)
    state["agent_state"] = agent_state

    trace_md = agent_state.to_trace()
    answer_md = f"## Answer\n\n{agent_state.final_answer}" if agent_state.final_answer else ""
    return trace_md, answer_md, state, gr.update(visible=False)


def clear_all() -> tuple:
    return "", "", "", {}, gr.update(visible=False)


# ── Gradio UI ──────────────────────────────────────────────────────────────────
with gr.Blocks(title="P08 · SRE Agent", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🚨 P08 · SRE Ops Agent with Tools
    **Staff SRE + AI Engineer Portfolio**

    A **ReAct agent** (Reason → Act → Observe) that answers SRE questions using real tools.
    External calls (health checks) require **human-in-the-loop approval** before executing.

    Model: **Qwen2.5-0.5B-Instruct** running locally · No external API calls
    """)

    state = gr.State({})

    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="SRE Query",
                placeholder="What alerts are currently firing?",
                lines=3,
            )
            with gr.Row():
                run_btn = gr.Button("🚀 Run Agent", variant="primary")
                clear_btn = gr.Button("Clear")

            gr.Markdown("**Sample queries:**")
            for q in SAMPLE_QUERIES:
                btn = gr.Button(q, size="sm")
                btn.click(fn=lambda x=q: x, outputs=query_input)

            # ── Human-in-the-loop approval panel ─────────────────────────────
            with gr.Group(visible=False) as approval_panel:
                gr.Markdown("### ⚠️ Human Approval Required")
                gr.Markdown("The agent wants to make an **external HTTP call**. Approve or reject:")
                with gr.Row():
                    approve_btn = gr.Button("✅ Approve", variant="primary")
                    reject_btn = gr.Button("🚫 Reject", variant="stop")

        with gr.Column(scale=3):
            trace_out = gr.Markdown(label="Agent Trace (Reason → Act → Observe)")
            answer_out = gr.Markdown(label="Final Answer")

    # ── Tool reference ────────────────────────────────────────────────────────
    with gr.Accordion("🔧 Available Tools", open=False):
        tool_rows = []
        for name, info in TOOLS.items():
            approval = "⚠️ Requires approval" if info["requires_approval"] else "✅ Auto"
            tool_rows.append([name, info["description"], approval])

        gr.Dataframe(
            value=tool_rows,
            headers=["Tool", "Description", "Approval"],
            interactive=False,
        )

    with gr.Accordion("📖 How ReAct works", open=False):
        gr.Markdown("""
        **ReAct = Reason + Act**

        Each agent step:
        1. 🤔 **Reason** — LLM decides what to do next
        2. 🔧 **Act** — Call a tool to get real data
        3. 👁️ **Observe** — Read tool result
        4. Repeat until confident enough to answer

        **Human-in-the-loop:** The `check_service_health` tool makes real external
        HTTP calls. Before executing, the agent pauses and asks for your approval.
        This is standard SRE practice — automated systems shouldn't make external
        calls without human oversight.

        **SRE Additions:**
        - Tool call latency tracked (ms)
        - Max 5 steps to prevent runaway loops
        - Circuit breaker: tool errors don't crash the agent
        - Audit trail: full trace of every decision
        """)

    gr.Markdown("""
    ---
    [GitHub Repo](https://github.com/amarshiv86/p08-sre-agent) ·
    [Staff SRE Portfolio](https://github.com/amarshiv86)
    """)

    # ── Event handlers ────────────────────────────────────────────────────────
    run_btn.click(
        fn=run_agent,
        inputs=[query_input, state],
        outputs=[trace_out, answer_out, state, approval_panel],
    )
    approve_btn.click(
        fn=approve_tool,
        inputs=[state],
        outputs=[trace_out, answer_out, state, approval_panel],
    )
    reject_btn.click(
        fn=reject_tool,
        inputs=[state],
        outputs=[trace_out, answer_out, state, approval_panel],
    )
    clear_btn.click(
        fn=clear_all,
        outputs=[query_input, trace_out, answer_out, state, approval_panel],
    )

demo.launch()
