"""Tree-sitter naming conventions shared by every grammar, plus syntax helpers built on them.

No language names live here. Grammars name their node kinds with words (class_definition, method_declaration,
struct_item, call_expression, import_spec) and their fields with a small common set (name, receiver, function,
property, source, path, alias). Everything Phase 3 knows about syntax is derived from those words and fields.
"""
from __future__ import annotations

import tree_sitter as ts

# words in a node kind -> symbol kind (first match in this order wins: method_definition is a method)
KIND_WORDS = (("method", "method"), ("constructor", "method"), ("class", "class"), ("record", "class"),
              ("object", "class"), ("interface", "interface"), ("protocol", "interface"), ("struct", "struct"),
              ("union", "struct"), ("enum", "enum"), ("trait", "trait"), ("module", "module"),
              ("namespace", "module"), ("mod", "module"), ("function", "function"), ("type", "type"))
DEFINITION_WORDS = {"definition", "declaration", "item", "spec", "signature", "specifier"}  # *_definition, *_item, ...
NOT_SYMBOL_WORDS = {"parameter", "argument", "pattern"}                  # type_parameter_declaration, ...
CONTAINER_KINDS = {"class", "interface", "struct", "trait", "enum"}       # a function inside one is a method
SCOPE_WORDS = {"impl", "extension"}          # blocks that add methods to a named type without defining it
FUNCTION_VALUE_WORDS = {"function", "lambda", "closure", "arrow"}       # values that make a binding a function
BINDING_FIELDS = (("name", "value"), ("left", "right"))
BINDING_WORDS = {"declarator", "assignment"}           # kinds containing "pattern" are excluded
CALL_WORDS = {"call", "invocation", "new", "creation"}
CALLEE_FIELDS = ("function", "method", "name", "constructor", "type", "macro")
MEMBER_FIELDS = ("property", "attribute", "field")                      # right-hand side of a.b
IMPORT_WORDS = {"import", "include", "using", "use", "require", "imports"}
MODULE_FIELDS = ("source", "path", "module_name", "module", "argument")
STRING_WORDS = {"string", "char", "character", "heredoc"}
CODE_IN_STRING_WORDS = {"interpolation", "substitution"}                # `${x}` / f"{x}" are code
PUBLIC_WORDS = {"public", "export", "pub", "open"}
LOOP_WORDS = {"for", "while", "loop", "until", "foreach", "repeat"}        # for_statement, while_expression, ...
BRANCH_WORDS = {"if", "elif", "case", "catch", "except", "conditional", "ternary", "guard", "when", "switch", "arm"}
# call names that usually mean I/O or a round trip: inside a loop they are an N+1 / repeated-work suspect
IO_WORDS = {"query", "execute", "exec", "fetch", "request", "get", "post", "put", "read", "write", "open", "load",
            "save", "send", "recv", "sleep", "select", "insert", "update", "delete", "find", "connect", "download",
            "upload", "http", "sql", "commit", "invoke", "call"}
PRIVATE_WORDS = {"private", "protected", "internal", "fileprivate", "priv"}
PRIORITY = {"method": 3, "class": 2, "interface": 2, "struct": 2, "enum": 2, "trait": 2, "module": 2,
            "function": 1, "type": 0}


def words(kind: str) -> set[str]:
    return set(kind.split("_"))


def symbol_kind(node_kind: str) -> str | None:
    w = words(node_kind)
    return next((k for word, k in KIND_WORDS if word in w), None)


def is_definition_kind(node_kind: str) -> bool:
    w = words(node_kind)
    return symbol_kind(node_kind) is not None and not w & NOT_SYMBOL_WORDS and (bool(w & DEFINITION_WORDS) or len(w) == 1)


def is_call_kind(node_kind: str) -> bool:
    w = words(node_kind)
    return bool(w & CALL_WORDS) and not w & DEFINITION_WORDS


def is_import_kind(node_kind: str) -> bool:
    return bool(words(node_kind) & IMPORT_WORDS)


def in_expression_or_type(n: ts.Node) -> bool:
    """import-like kinds used inside expressions/types (Rust `use<>` bounds, JS `import(...)`) are not imports."""
    p = n.parent
    return p is not None and bool(words(p.type) & {"expression", "type", "bounds", "arguments", "parameters"})


def text(n: ts.Node | None) -> str:
    return n.text.decode("utf-8", "replace") if n is not None and n.text is not None else ""


def identifier_like(n: ts.Node) -> bool:
    return n.type.endswith("identifier") or n.type.endswith("_name") or n.type == "name"


def is_string(n: ts.Node) -> bool:
    return bool(words(n.type) & STRING_WORDS)


def string_value(n: ts.Node) -> str:
    """Contents of a string literal without quotes; other nodes: their text."""
    if not is_string(n):
        return text(n).strip()
    parts = [text(c) for c in n.named_children if words(c.type) & {"content", "fragment"}]
    return ("".join(parts) if parts else text(n).strip().strip("\"'`<>")).strip()


def callee(call: ts.Node) -> ts.Node | None:
    for f in CALLEE_FIELDS:
        c = call.child_by_field_name(f)
        if c is not None:
            return c
    return call.named_children[0] if call.named_children else None


def final_name(n: ts.Node | None, depth: int = 0) -> ts.Node | None:
    """The identifier a callee expression ends in: a.b.c() -> c, new Foo<T>() -> Foo."""
    if n is None or depth > 8:
        return None
    if identifier_like(n):
        return n
    for f in MEMBER_FIELDS + ("name", "function", "type"):
        c = n.child_by_field_name(f)
        if c is not None:
            return final_name(c, depth + 1)
    named = [c for c in n.named_children if identifier_like(c)]
    return named[0] if named else None


def member_field_of_parent(n: ts.Node) -> bool:
    p = n.parent
    return p is not None and any(
        (c := p.child_by_field_name(f)) is not None and c.start_byte == n.start_byte and c.end_byte == n.end_byte
        for f in MEMBER_FIELDS + ("name",)) and not is_definition_kind(p.type)


def is_function_value(n: ts.Node | None) -> bool:
    w = words(n.type) if n is not None else set()
    return bool(w & FUNCTION_VALUE_WORDS) and not w & (DEFINITION_WORDS | NOT_SYMBOL_WORDS | {"parameters", "type"})
