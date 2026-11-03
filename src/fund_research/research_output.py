"""在研究运行器合并评价结果前验证可保存性，避免失败记录被非法结果污染。

json_checked_evaluator包装单参数评价函数：先计算，再要求字典结果可由标准库
json以有限数值和UTF-8写出，最后原样返回。异常继续交给既有运行器留存；不转换
NumPy/Pydantic对象、不删除坏字段、不重试，也不负责模型、文件锁、时限或写盘。
供新研究调用run_attitude_research.main时注入evaluator使用；方法冻结须包含本文件。
旧研究脚本和冻结不修改。该检查覆盖序列化及编码错误，不保证磁盘写入一定成功。
"""

import json
from collections.abc import Callable
from functools import wraps
from typing import TypeVar

T = TypeVar("T")


def json_checked_evaluator(evaluator: Callable[[T], dict]) -> Callable[[T], dict]:
    """计算结果可保存后才交给调用者；失败时不返回可能污染失败输出的字典。"""

    @wraps(evaluator)
    def checked(inputs: T) -> dict:
        result = evaluator(inputs)
        if not isinstance(result, dict):
            raise TypeError("研究评价结果必须是JSON对象")
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        return result

    return checked
