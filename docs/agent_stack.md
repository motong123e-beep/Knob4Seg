# Knob4Seg as a tool inside a remote-sensing agent

Knob4Seg is a segmentation model. In an agent system it is one **tool** among
many: the planner decides when to call it, the executor runs it on the right
image, and the result (a mask) is handed back to the language model for
interpretation. This note records the agent-side design and the frameworks we
compared, so the choice is reproducible later.

## 1. Target pipeline

```text
user instruction
      │
      ▼
planner (LLM) ──► router ──► VQA / monitoring model (Qwen3-VL-8B)
      │                 └──► segmentation model (Knob4Seg-2B)
      │                 └──► GIS tools (area, buffer, overlay, zonal statistics)
      ▼
mask overlay + structured prompt ──► analysis model ──► report
```

Design rules:

- image metadata (GSD, CRS, extent, acquisition time) is a **tool input**, not
  something the model should recall;
- numeric results in the report come from tools and are filled back verbatim;
  the model writes interpretation only;
- every tool returns a structured JSON envelope (`status`, `data`, `error`) so
  failures can be retried by the planner.

## 2. Frameworks compared (2026-11)

| Framework | What it is | Fit for this project |
|---|---|---|
| **Earth-Agent** (ICLR 2026) | RS-specific, MCP-based tool server, 104 tools in five kits, Earth-Bench | **RS baseline**: perception/analysis/statistics kits map directly to our tools |
| **DeepSeek Harness** (DSH, 2026-08, MIT) | Runtime/harness: "everything is a plugin" (model adapters, tools, sandbox, agent loop, UI); MCP client; Cordis plugin system | **Project runtime**: plugin hot-swap for Qwen3-VL-8B and Knob4Seg; dev preview, pin a version |
| **AgentScope 1.0** (Alibaba, Apache-2.0) | General multi-agent framework: ReAct, async, MCP (stdio/SSE/HTTP), memory, evaluation, tracing, sandbox, Studio | **Primary backup**: best engineering base for multi-model routing + evaluation |
| **Youtu-Agent** (Tencent) | YAML-configured agent framework on openai-agents; environment/tools/agent layers, MCP, context manager, agent generation, RL recipes | Lightweight alternative when we want config-only changes and open-weight models |
| **JoyAgent-JDGenie** (JD) | Production multi-agent engine: Plan-Execute + ReAct, report/PPT/code agents, memory, MCP | Report-generation reference; heavier stack |
| **Cognitive Kernel-Pro** (Tencent AI Lab) | Python-as-action, main agent + web/file sub-agents, SFT + subgoal-GRPO | Reference for deep-research style report and RL training |
| **DeerFlow** (ByteDance) | Deep-research workflow (LangGraph-style) with search + report | Report/reference only |
| **Tongyi DeepResearch** (Alibaba-NLP) | Web deep-research agent | Report/reference only |
| **Agent TARS** (ByteDance) | GUI / computer-use agent for browser and desktop | Not a fit for backend tool orchestration |

**Decision.** Keep **Earth-Agent** as the remote-sensing baseline because its
toolkit already covers perception, analysis and statistics, and its MCP interface
lets us wrap Qwen3-VL-8B and Knob4Seg as tools without touching the agent loop.
The project runtime is **DeepSeek Harness (DSH)**: every component, including the
agent loop, is a replaceable plugin, so swapping Qwen or Knob4Seg does not touch
the orchestration code; MCP keeps the tool layer portable. **AgentScope 1.0**
remains the general-purpose backup for multi-agent orchestration, evaluation and
tracing under Apache-2.0.

DSH is a 2026 developer preview: pin a version, keep the adapter behind the tool
contract above, and do not depend on plugin-internal APIs.

## 3. Tool contract (planned)

| Tool | Input | Output |
|---|---|---|
| `image_metadata` | image id | GSD, CRS, extent, bands, time |
| `vqa` | image, question | answer text + confidence |
| `detect` | image, category | boxes + scores |
| `segment` | image, instruction, tau | mask (RLE/PNG), gIoU proxy |
| `area` / `buffer` / `overlay` / `zonal_stats` | mask/vector, parameters | numeric result + units |
| `report` | task state | Markdown/HTML with layers and numbers |

`segment` wraps Knob4Seg; `tau` is exposed as a tool parameter so the agent can
trade compute for boundary detail without retraining.

## 4. Evaluation

- **Task level**: success rate on Earth-Bench and ThinkGeo; latency P50/P95.
- **Tool level**: tool selection accuracy, argument accuracy, retry count.
- **Model level**: gIoU/cIoU of the segmentation tool on LaSeRS/RRSIS-D/EarthReason.

The three levels are reported separately; a good report with wrong numbers is a
failure, and a good mask with a wrong tool call is also a failure.

## 5. Fork plan

1. Fork `agentscope-ai/agentscope` to `github.com/motong123e-beep/agentscope`
   (done; the adapter lives in `examples/remote_sensing/` there).
2. Copy `integrations/agentscope/` into `examples/remote_sensing/` as the tool
   layer (metadata, VQA, detection, segment, GIS), and point the config at
   Qwen3-VL-8B and Knob4Seg.
3. Keep this repository's README linked to the fork; the fork is a backup, not a
   replacement for Earth-Agent.

The fork is intentionally **not** vendored into this repository: two copies of a
fast-moving framework diverge quickly. Link, pin a commit, and keep the adapter
in the fork.
