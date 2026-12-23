"""Tool schemas bound to the agent LLM. The graph nodes run the tools; these bodies never execute.

The docstrings are the tool descriptions the model reads, so they stay in Vietnamese like the rest of the prompt.
"""
from __future__ import annotations

from langchain_core.tools import tool


@tool(parse_docstring=True)
def search_documents(query: str) -> str:
    """Tra tài liệu chính thức của IUH và ngành Khoa học Dữ liệu: môn học, học kỳ, quy chế, học phí, học bổng,
    tốt nghiệp, chứng chỉ, nghề nghiệp, kỹ năng, lương, thị trường việc làm.

    Args:
        query: câu hỏi đầy đủ, độc lập bằng tiếng Việt.
    """
    raise NotImplementedError("run by the search_documents node")


@tool(parse_docstring=True)
def search_web(query: str) -> str:
    """Tìm trên Google thông tin mới hoặc ngoài tài liệu của trường: tin tuyển dụng của một công ty cụ thể,
    sự kiện gần đây, khoá học bên ngoài. Không dùng cho môn học, quy chế, học phí, học bổng, tốt nghiệp của IUH.

    Args:
        query: từ khoá tìm kiếm ngắn, rõ ràng.
    """
    raise NotImplementedError("run by the web_agent node")


@tool(parse_docstring=True)
def ask_user(question: str) -> str:
    """Hỏi lại sinh viên khi câu hỏi về học tập thiếu đối tượng chính nên không tra được, và hội thoại
    cũng không cho biết đối tượng đó.

    Args:
        question: một câu hỏi lại ngắn bằng tiếng Việt, gợi ý 2-3 lựa chọn cụ thể nếu được.
    """
    raise NotImplementedError("run by the clarify node")


@tool(parse_docstring=True)
def reply(answer: str) -> str:
    """Trả lời thẳng sinh viên, không tra tài liệu: chào hỏi, cảm ơn, tâm sự, chuyện vu vơ, hỏi lại điều đã nói
    trong hội thoại.

    Args:
        answer: câu trả lời 1-3 câu bằng tiếng Việt.
    """
    raise NotImplementedError("sent by the respond node")
