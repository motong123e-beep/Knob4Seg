# AgentScope adapter (backup stack)

This folder is the adapter layer for running Knob4Seg inside **AgentScope 1.0**
(Apache-2.0). It is intentionally small: tools are thin HTTP wrappers around the
models, and the agent framework owns planning, memory, tracing and evaluation.

## Why AgentScope

- MCP client with stdio / SSE / streamable HTTP, so tools can be shared with
  Earth-Agent or any other MCP host;
- multi-agent orchestration (routing, handoff, debate) for the planner;
- built-in evaluation and OpenTelemetry tracing, which we need for the report
  pipeline;
- Apache-2.0 and active maintenance.

Earth-Agent stays the remote-sensing baseline; AgentScope is the general-purpose
backup when we need more control over orchestration.

## Fork and run

```bash
# after GitHub access is available
gh repo fork agentscope-ai/agentscope --clone
# or use the Fork button on https://github.com/agentscope-ai/agentscope

# add this folder to the fork as examples/remote_sensing/
cp -r integrations/agentscope/* <fork>/examples/remote_sensing/
pip install -r <fork>/requirements.txt
```

Then register `rs_tools.py` as a tool group in the AgentScope config and point
`config.example.yaml` at the model endpoints.

## Tool contract

| Tool | Backend | Returns |
|---|---|---|
| `image_metadata` | local catalog JSON | GSD, CRS, extent, bands, time |
| `vqa` | Qwen3-VL-8B service | answer + confidence |
| `detect` | detection service | boxes + scores |
| `segment` | Knob4Seg service | mask path / RLE + score |
| `gis_area` | local computation | area in m² / km² |
| `gis_buffer` | local computation | buffered geometry |

Numbers used in reports must come from `gis_*` tools, not from the language
model; the model only writes interpretation.

## Notes

- Do not copy model weights or the Knob4Seg core into the fork; call the service.
- Pin the AgentScope commit in the fork README so results are reproducible.
- Keep this adapter in the fork, not in this repository: two copies of a
  fast-moving framework diverge quickly.
