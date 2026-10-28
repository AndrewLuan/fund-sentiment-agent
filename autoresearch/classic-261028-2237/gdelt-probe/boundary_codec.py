# 功能：验证调用者已确定边界的一条 GKG 字节记录；不发现边界、不读取真实文件。
# decode_boundary_record 用 pandas C 引擎检查 27 列和第 20 列内部换行，
# 返回原字段、QUOTE_ALL TSV 字节、内部 LF 数和输入 SHA256；两种表示都须无损往返。
# 本模块供独立验证包装调用；依赖 pandas 与标准 csv，不执行下载、修复或训练。
# 非 UTF-8、禁止字节、边界/字段不符或解析警告均报错；无文件写入或参数降级。

import csv
import hashlib
import io
import warnings

import pandas as pd


def decode_boundary_record(record: bytes, *, expected_internal_lf: int = 4) -> dict:
    if not isinstance(record, bytes):
        raise TypeError("record must be bytes")
    if type(expected_internal_lf) is not int or expected_internal_lf < 0:
        raise ValueError("expected_internal_lf must be a nonnegative integer")
    if not record.endswith(b"\n") or record.endswith(b"\n\n"):
        raise ValueError("record must end with exactly one LF")
    if any(forbidden in record for forbidden in (b"\x1e", b"\x00", b"\r")):
        raise ValueError("record contains forbidden record-separator, NUL, or CR")
    record.decode("utf-8", errors="strict")
    if record.count(b"\t") != 26:
        raise ValueError("record must contain exactly 26 TAB delimiters")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            frame = pd.read_csv(
                io.BytesIO(record[:-1] + b"\x1e"),
                engine="c",
                sep="\t",
                lineterminator="\x1e",
                quoting=csv.QUOTE_NONE,
                dtype=str,
                na_filter=False,
                keep_default_na=False,
                skip_blank_lines=False,
                header=None,
                index_col=False,
                quotechar=None,
                escapechar=None,
                skipinitialspace=False,
                on_bad_lines="error",
                encoding="utf-8",
                encoding_errors="strict",
            )
        except Warning as exc:
            raise ValueError(f"pandas parser warning: {exc}") from exc
    if frame.shape != (1, 27):
        raise ValueError("record must parse to exactly one row and 27 fields")
    fields = frame.iloc[0].tolist()
    if not all(isinstance(field, str) for field in fields):
        raise ValueError("every parsed field must remain a string")
    lf_counts = [field.count("\n") for field in fields]
    if any(count for index, count in enumerate(lf_counts) if index != 19):
        raise ValueError("internal LF is only allowed in field 20 RelatedImages")
    internal_lf_count = sum(lf_counts)
    if internal_lf_count != expected_internal_lf:
        raise ValueError("internal LF count differs from expected_internal_lf")
    if ("\t".join(fields) + "\n").encode("utf-8") != record:
        raise ValueError("parsed fields do not reproduce the original bytes")
    output = io.StringIO(newline="")
    csv.writer(output, delimiter="\t", quoting=csv.QUOTE_ALL, lineterminator="\n").writerow(fields)
    quoted_text = output.getvalue()
    restored = list(
        csv.reader(
            io.StringIO(quoted_text, newline=""),
            delimiter="\t",
            quoting=csv.QUOTE_ALL,
            strict=True,
        )
    )
    if restored != [fields]:
        raise ValueError("QUOTE_ALL representation does not round-trip")
    return {
        "fields": fields,
        "quoted_tsv": quoted_text.encode("utf-8"),
        "internal_lf_count": internal_lf_count,
        "source_sha256": hashlib.sha256(record).hexdigest(),
    }
