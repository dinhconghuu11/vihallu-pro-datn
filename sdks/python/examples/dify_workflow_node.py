"""Dify Code Node: Kiểm chứng đầu ra LLM trước khi gửi tới người dùng (8 dòng)."""

from vihallu_sdk import FailMode, ViHalluClient

def main(context: str, query: str, llm_answer: str) -> dict:
    client = ViHalluClient(base_url="http://127.0.0.1:8000", api_key="vh_live_YOUR_KEY", fail_mode=FailMode.FAIL_OPEN, timeout=3.0)
    res = client.verify(context=context, prompt=query, response=llm_answer)
    safe_answer = llm_answer if res.verdict.value != "BLOCK_INTRINSIC" else "Xin lỗi, câu trả lời chưa khớp tài liệu chính thức."
    return {"verdict": res.verdict.value, "final_answer": safe_answer, "context_hash": res.context_hash}
