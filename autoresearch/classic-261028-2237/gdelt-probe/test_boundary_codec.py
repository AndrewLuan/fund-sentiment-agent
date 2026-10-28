# 功能：用合成单记录核验 boundary_codec 的无损边界契约，不读取真实 GDELT。
# fixture 保留空字段、重复内容、引号和 Unicode；测试验证两种往返及拒绝路径。
# 使用 pandas/标准 csv 的真实解析行为，并以注入 warning 检查失败而非降级。

import csv
import hashlib
import importlib.util
import io
import warnings
from pathlib import Path

import pandas as pd
import pytest

SPEC = importlib.util.spec_from_file_location(
    "boundary_codec", Path(__file__).with_name("boundary_codec.py")
)
codec = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(codec)


@pytest.fixture
def fields():
    values = [f"field-{index}" for index in range(27)]
    values[2] = values[3] = ""
    values[4] = ' 保留空格、"原引号"和🙂 '
    values[5] = values[6] = "重复"
    values[19] = '图一\n"图二"\n\n图四\n图五'
    values[26] = ""
    return values


def as_record(fields):
    return ("\t".join(fields) + "\n").encode("utf-8")


def test_preserves_every_field_and_both_representations(fields):
    original = as_record(fields)
    result = codec.decode_boundary_record(original)
    assert result["fields"] == fields
    assert as_record(result["fields"]) == original
    assert result["internal_lf_count"] == 4
    assert result["source_sha256"] == hashlib.sha256(original).hexdigest()
    quoted = result["quoted_tsv"].decode("utf-8")
    assert quoted.startswith('"field-0"\t"field-1"\t""\t""\t')
    assert quoted.endswith('\t""\n')
    assert list(csv.reader(io.StringIO(quoted, newline=""), delimiter="\t", strict=True)) == [
        fields
    ]
    assert original == as_record(fields)


def test_zero_internal_lf_is_an_explicit_supported_expectation(fields):
    fields[19] = ""
    result = codec.decode_boundary_record(as_record(fields), expected_internal_lf=0)
    assert result["fields"] == fields
    assert result["internal_lf_count"] == 0


@pytest.mark.parametrize(
    "transform,match",
    [
        (lambda b: b[:-1], "exactly one LF"),
        (lambda b: b + b"\n", "exactly one LF"),
        (lambda b: b.replace(b"field-0", b"\xff"), "utf-8"),
        (lambda b: b.replace(b"field-0", b"\x1e"), "forbidden"),
        (lambda b: b.replace(b"field-0", b"\x00"), "forbidden"),
        (lambda b: b.replace(b"field-0", b"\r"), "forbidden"),
        (lambda b: b.replace(b"\t", b"", 1), "26 TAB"),
        (lambda b: b.replace(b"field-0", b"extra\tfield-0"), "26 TAB"),
    ],
)
def test_invalid_bytes_and_delimiters_fail(fields, transform, match):
    with pytest.raises(ValueError, match=match):
        codec.decode_boundary_record(transform(as_record(fields)))


def test_internal_lf_in_another_field_fails_even_when_total_is_four(fields):
    fields[19] = fields[19].replace("\n", "", 1)
    fields[18] += "\n"
    with pytest.raises(ValueError, match="field 20"):
        codec.decode_boundary_record(as_record(fields))


def test_unexpected_internal_lf_count_does_not_change_parameters(fields):
    with pytest.raises(ValueError, match="count differs"):
        codec.decode_boundary_record(as_record(fields), expected_internal_lf=3)


@pytest.mark.parametrize("expected", [True, -1, 4.0])
def test_invalid_expected_count_fails(fields, expected):
    with pytest.raises(ValueError, match="nonnegative integer"):
        codec.decode_boundary_record(as_record(fields), expected_internal_lf=expected)


def test_text_input_is_not_silently_encoded(fields):
    with pytest.raises(TypeError, match="must be bytes"):
        codec.decode_boundary_record(as_record(fields).decode("utf-8"))


def test_bom_stripping_is_detected_as_nonidentical_roundtrip(fields):
    with pytest.raises(ValueError, match="original bytes"):
        codec.decode_boundary_record(b"\xef\xbb\xbf" + as_record(fields))


def test_any_parser_warning_is_a_failure(fields, monkeypatch):
    def warning_reader(*args, **kwargs):
        warnings.warn("synthetic parser diagnostic", UserWarning)
        return pd.DataFrame([fields])

    monkeypatch.setattr(codec.pd, "read_csv", warning_reader)
    with pytest.raises(ValueError, match="pandas parser warning"):
        codec.decode_boundary_record(as_record(fields))
