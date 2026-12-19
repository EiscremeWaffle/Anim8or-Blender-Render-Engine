"""Low-level reader/writer for the Anim8or .an8 text format.

This module has no Blender dependency so it can be tested standalone.

An .an8 file is a tree of chunks::

    name { values... child { ... } ... }

Values are strings ("..."), numbers, bare identifiers (e.g. ``decal``) and
parenthesized groups ``( ... )`` which may nest.
"""

import re

__all__ = ("Chunk", "Ident", "An8ParseError", "parse", "parse_file", "Writer",
           "quote", "fmt_num", "fmt_value")


class Ident(str):
    """A bare identifier value, e.g. ``decal`` in ``blendmode { decal }``."""
    __slots__ = ()


class An8ParseError(ValueError):
    pass


class Chunk:
    __slots__ = ("name", "values", "children")

    def __init__(self, name):
        self.name = name
        self.values = []
        self.children = []

    def get(self, name):
        for c in self.children:
            if c.name == name:
                return c
        return None

    def get_all(self, name):
        return [c for c in self.children if c.name == name]

    def value(self, name, default=None):
        """First value of the first child chunk called ``name``."""
        c = self.get(name)
        if c is None or not c.values:
            return default
        return c.values[0]

    @property
    def label(self):
        """Name of a named chunk: ``object { "x" }`` or ``mesh { name { "x" } }``."""
        if self.values and isinstance(self.values[0], str) and not isinstance(self.values[0], Ident):
            return self.values[0]
        return self.value("name", "")

    def __repr__(self):
        return "Chunk(%r, %d values, %d children)" % (
            self.name, len(self.values), len(self.children))


_TOKEN_RE = re.compile(r'''
    (?P<ws>\s+|/\*.*?\*/|//[^\n]*)
  | (?P<str>"(?:[^"\\]|\\.)*")
  | (?P<num>[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<sym>[{}()])
  | (?P<bad>.)
''', re.S | re.X)

_UNESCAPE_RE = re.compile(r'\\(.)', re.S)


def _error(text, pos, msg):
    line = text.count("\n", 0, pos) + 1
    return An8ParseError("Line %d: %s" % (line, msg))


def parse(text):
    """Parse .an8 text and return a root Chunk whose children are the top-level chunks."""
    root = Chunk("<root>")
    chunks = [root]
    groups = []
    pending_id = None

    def add_value(v):
        if groups:
            groups[-1].append(v)
        else:
            chunks[-1].values.append(v)

    for m in _TOKEN_RE.finditer(text):
        kind = m.lastgroup
        if kind == "ws":
            continue
        tok = m.group()

        if pending_id is not None:
            if tok == "{":
                if groups:
                    raise _error(text, m.start(), "chunk '%s' inside ( )" % pending_id)
                c = Chunk(pending_id)
                chunks[-1].children.append(c)
                chunks.append(c)
                pending_id = None
                continue
            add_value(Ident(pending_id))
            pending_id = None

        if kind == "id":
            pending_id = tok
        elif kind == "num":
            if "." in tok or "e" in tok or "E" in tok:
                add_value(float(tok))
            else:
                add_value(int(tok))
        elif kind == "str":
            add_value(_UNESCAPE_RE.sub(r"\1", tok[1:-1]))
        elif tok == "(":
            groups.append([])
        elif tok == ")":
            if not groups:
                raise _error(text, m.start(), "unmatched ')'")
            add_value(tuple(groups.pop()))
        elif tok == "}":
            if groups:
                raise _error(text, m.start(), "missing ')' before '}'")
            if len(chunks) == 1:
                raise _error(text, m.start(), "unmatched '}'")
            chunks.pop()
        elif tok == "{":
            raise _error(text, m.start(), "'{' without a chunk name")
        else:
            raise _error(text, m.start(), "unexpected character %r" % tok)

    if pending_id is not None:
        add_value(Ident(pending_id))
    # Unclosed chunks at EOF are tolerated so truncated files still load what they can.
    return root


def parse_file(filepath):
    with open(filepath, "rb") as f:
        data = f.read()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return parse(text)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def quote(s):
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def fmt_num(v):
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    s = ("%.6f" % v).rstrip("0").rstrip(".")
    if s in ("", "-0"):
        s = "0"
    return s


def fmt_value(v):
    if isinstance(v, Ident):
        return str(v)
    if isinstance(v, str):
        return quote(v)
    if isinstance(v, (tuple, list)):
        return "(" + " ".join(fmt_value(x) for x in v) + ")"
    return fmt_num(v)


class Writer:
    """Builds indented .an8 text."""

    def __init__(self, depth=0):
        self._lines = []
        self._depth = depth

    def _indent(self):
        return "  " * self._depth

    def open(self, name, *values):
        head = name + " {"
        if values:
            head += " " + " ".join(fmt_value(v) for v in values)
        self._lines.append(self._indent() + head)
        self._depth += 1

    def close(self):
        self._depth -= 1
        self._lines.append(self._indent() + "}")

    def chunk(self, name, *values):
        """A single-line chunk: ``name { v1 v2 }``."""
        inner = " ".join(fmt_value(v) for v in values)
        self._lines.append(self._indent() + name + " { " + inner + (" }" if inner else "}"))

    def comment(self, text):
        self._lines.append(self._indent() + "/* " + text + " */")

    def values(self, items, per_line=4):
        """Write many values (e.g. point tuples) wrapped over several lines."""
        ind = self._indent()
        for i in range(0, len(items), per_line):
            self._lines.append(ind + " ".join(fmt_value(v) for v in items[i:i + per_line]))

    def line(self, text):
        self._lines.append(self._indent() + text)

    def getvalue(self):
        return "\n".join(self._lines) + "\n"
