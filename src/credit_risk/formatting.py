"""Viết số theo kiểu Việt Nam: 1.234,5"""


def vn(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def vn_auto(value: float) -> str:
    """Số nhỏ giữ 3 chữ số lẻ, số lớn làm tròn, từ 10.000 mới tách hàng nghìn. Dùng cho bảng trong notebook."""
    if abs(value) >= 10_000:
        return vn(value, 0)
    return f"{value:.0f}" if abs(value) >= 100 or value == int(value) else vn(value, 3)


def vn_pct(value: float, digits: int = 1) -> str:
    return vn(100 * value, digits) + "%"
