_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn_to_int(s: str) -> int | None:
    """阿拉伯数字或中文数字（≤ 9999）转整数：'二十' → 20，'一百零三' → 103。"""
    if s.isdigit():
        return int(s)
    if all(ch in _CN_DIGITS for ch in s):
        # 逐位简写（Gutenberg 常见）：“二七” = 27，“三〇” = 30，“一一” = 11
        return int("".join(str(_CN_DIGITS[ch]) for ch in s))
    total, cur = 0, 0
    for ch in s:
        if ch in _CN_DIGITS:
            cur = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            if cur == 0:
                cur = 1
            total += cur * _CN_UNITS[ch]
            cur = 0
        else:
            return None
    return total + cur
