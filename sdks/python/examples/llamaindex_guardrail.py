"""Tích hợp ViHallu Guardrail sau bước QueryEngine của LlamaIndex (8 dòng)."""

from vihallu_sdk import FailMode, GuardrailVerdict, PolicyConfig, PolicyPreset, ViHalluClient

guardrail = ViHalluClient(api_key="vh_live_YOUR_KEY", fail_mode=FailMode.FAIL_CLOSED, raise_on_fail_closed=False)

def verified_query(query_engine, question: str) -> str:
    resp = query_engine.query(question)
    context = "\n".join(node.get_content() for node in resp.source_nodes)
    check = guardrail.verify(context=context, prompt=question, response=str(resp), policy=PolicyConfig(preset=PolicyPreset.STRICT))
    return str(resp) if check.verdict == GuardrailVerdict.PASS else f"[Đã chặn ảo giác] {check.claims[0].rewrite_hint if check.claims else ''}"
