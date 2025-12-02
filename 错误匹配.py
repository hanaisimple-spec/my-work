##正则：^[+-]?((0(\.\d+)?)|([1-9]\d*(\.\d+)?))$

import re

# 定义正则模式
pattern = r'^[+-]?((0(\.\d+)?)|([1-9]\d*(\.\d+)?))$'

# 编写一个简单函数用于测试字符串是否匹配
def is_valid_number(s: str) -> bool:
    return bool(re.match(pattern, s))

# 测试
test_strings = ["123", "-10.99", "00.12", "1.43.1", "0", "0.12", "+3.14", "-0.5"]
for s in test_strings:
    print(f"{s:>7} -> {is_valid_number(s)}")