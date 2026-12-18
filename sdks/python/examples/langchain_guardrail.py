"""Tích hợp ViHallu Guardrail vào LangChain LCEL (7 dòng)."""

from langchain_core.runnables import RunnableLambda
from vihallu_sdk import FailMode, GuardrailVerdict, ViHalluClient

guardrail = ViHalluClient(api_key="vh_live_YOUR_KEY", fail_mode=FailMode.FAIL_OPEN, timeout=3.0)

def check_hallucination(state: dict) -> str:
    res = guardrail.verify(context=state["context"], prompt=state["question"], response=state["answer"])
    return state["answer"] if res.verdict != GuardrailVerdict.BLOCK_INTRINSIC else "Thông tin chưa được xác thực theo tài liệu nguồn."

# Nối cuối RAG chain: rag_chain | RunnableLambda(check_hallucination)
guardrail_step = RunnableLambda(check_hallucination)
