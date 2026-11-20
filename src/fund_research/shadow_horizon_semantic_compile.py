# 功能概述：单次解析和编译模块，核对受审函数的加载代码与静态语义。
# 代码库关系：供逐建议影子期限协议复用 Python 标准库的 AST 和代码对象。
# 输入输出与副作用：只读取调用方提供的源码字节和函数引用，不执行源码。

import ast
import hashlib
import types


def inspect_functions(raw, filename, module, names):
    """每个模块编译一次，并逐个核对函数对象和模块全局绑定。"""
    source = raw.decode("utf-8")
    tree = ast.parse(source, filename=str(filename))
    compiled = compile(source, str(filename), "exec")
    identities = {}
    for qualified in names:
        node, code, function = tree, compiled, module
        for part in qualified.split("."):
            nodes = [item for item in node.body if getattr(item, "name", None) == part]
            codes = [
                item
                for item in code.co_consts
                if isinstance(item, types.CodeType) and item.co_name == part
            ]
            if len(nodes) != 1 or len(codes) != 1:
                raise ValueError("shadow semantic function unavailable")
            node, code, function = nodes[0], codes[0], getattr(function, part)
        if getattr(function, "__code__", None) != code or getattr(
            function, "__globals__", None
        ) is not vars(module):
            raise ValueError("shadow loaded semantic function differs from source")
        encoded = ast.dump(node, annotate_fields=True, include_attributes=False).encode()
        identities[qualified] = hashlib.sha256(encoded).hexdigest()
    return identities


def archived_functions(raw, names):
    """按内容寻址原件静态重算语义，历史代码不执行。"""
    tree = ast.parse(raw.decode("utf-8"))
    identities = {}
    for qualified in names:
        node = tree
        for part in qualified.split("."):
            nodes = [item for item in node.body if getattr(item, "name", None) == part]
            if len(nodes) != 1:
                raise ValueError("historical semantic function unavailable")
            node = nodes[0]
        encoded = ast.dump(node, annotate_fields=True, include_attributes=False).encode()
        identities[qualified] = hashlib.sha256(encoded).hexdigest()
    return identities


def module_semantic(raw, seeds):
    """固定导入、全局定义及函数调用闭包；动态访问时保守比较全模块。"""
    tree = ast.parse(raw.decode("utf-8"))
    if seeds is not None:
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        top_level = {name.split(".", 1)[0] for name in seeds}
        top_functions = top_level & functions.keys()
        classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
        if top_level - (functions.keys() | classes):
            raise ValueError("shadow semantic seed unavailable")
        keep = set(top_functions)
        retained = [
            node
            for node in tree.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        while True:
            names = {
                item.id
                for root in (*retained, *(functions[name] for name in keep))
                for item in ast.walk(root)
                if isinstance(item, ast.Name)
            }
            expanded = keep | (names & functions.keys())
            if expanded == keep:
                break
            keep = expanded
        dynamic = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id
            in {"getattr", "globals", "locals", "vars", "eval", "exec", "compile", "__import__"}
            for root in (*retained, *(functions[name] for name in keep))
            for node in ast.walk(root)
        )
        if not dynamic:
            tree.body = [
                node
                for node in tree.body
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                or node.name in keep
            ]
    return hashlib.sha256(
        ast.dump(tree, annotate_fields=True, include_attributes=False).encode()
    ).hexdigest()
