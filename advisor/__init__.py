"""Tư vấn cá nhân hoá: bảng nghề – kỹ năng – môn học, hồ sơ sinh viên và thuật toán gợi ý lộ trình.

  mapping.py    bảng liên kết nghề – kỹ năng – học phần (data/structured/career_skill_course_map.json)
  profile.py    hồ sơ sinh viên: chuẩn hoá, kiểm tra theo kế hoạch đúng khoá, trích từ câu chat, gộp qua nhiều lượt
  recommend.py  chấm điểm môn theo khoảng trống kỹ năng và xếp lộ trình theo ràng buộc của kế hoạch đào tạo
Không gọi LLM: kết quả tất định, kiểm tra được bằng rag/verification/roadmap.py.
"""
from .mapping import Mapping, load_mapping

__all__ = ["Mapping", "load_mapping"]
