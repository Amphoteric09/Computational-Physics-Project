import math

NAN = math.nan

def _sqrt(x):
    return math.sqrt(x) if x >= 0 else NAN


FUNCS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "exp": math.exp, "ln": math.log, "log10": math.log10,
    "sqrt": _sqrt, "abs": abs,
}
CONSTS = {"pi": math.pi, "e": math.e}


def _tokenize(s, known):
    toks, i, n = [], 0, len(s)
    known_sorted = sorted(known, key=len, reverse=True)
    while i < n:
        c = s[i]
        if c in " \t\r\n":
            i += 1
        elif c.isdigit() or c == ".":
            j = i
            while j < n and s[j].isdigit():
                j += 1
            if j < n and s[j] == ".":
                j += 1
                while j < n and s[j].isdigit():
                    j += 1
            if not any(ch.isdigit() for ch in s[i:j]):
                raise ValueError("Bad number at position %d" % (i + 1))
            if j < n and s[j] in "eE":                  # scientific notation, only if digits follow
                k = j + 1
                if k < n and s[k] in "+-":
                    k += 1
                if k < n and s[k].isdigit():
                    while k < n and s[k].isdigit():
                        k += 1
                    j = k
            if j < n and s[j] == ".":
                raise ValueError("Bad number near '%s' (position %d)" % (s[i:j + 2], i + 1))
            toks.append(("num", float(s[i:j]), i))
            i = j
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            word = s[i:j]
            if word in known:
                name = word
            else:                                      
                name = next((nm for nm in known_sorted if s.startswith(nm, i)), None)
                if name is None:
                    raise ValueError("Unknown name '%s' at position %d" % (word, i + 1))
            toks.append(("name", name, i))
            i += len(name)
        elif c == "*" and s.startswith("**", i):
            toks.append(("^", "^", i))
            i += 2
        elif c in "+-*/^()":
            toks.append((c, c, i))
            i += 1
        else:
            raise ValueError("Illegal character '%s' at position %d" % (c, i + 1))
    return toks


class _Parser:
    """Recursive-descent parser. Builds a tree of small closures f(values) -> float (no eval)."""

    def __init__(self, toks, varindex):
        self.toks, self.var, self.i = toks, varindex, 0

    def peek(self):
        return self.toks[self.i][0] if self.i < len(self.toks) else None

    def take(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def where(self):
        return "position %d" % (self.toks[self.i][2] + 1) if self.i < len(self.toks) else "end of expression"

    def parse(self):
        if not self.toks:
            raise ValueError("Empty expression")
        node = self.expr()
        if self.i < len(self.toks):
            raise ValueError("Unexpected '%s' at %s" % (self.toks[self.i][1], self.where()))
        return node

    def expr(self):
        left = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()[0]
            right = self.term()
            left = _add(left, right) if op == "+" else _sub(left, right)
        return left

    def term(self):
        left = self.unary()
        while True:
            k = self.peek()
            if k in ("*", "/"):
                self.take()
                right = self.unary()
                left = _mul(left, right) if k == "*" else _div(left, right)
            elif k in ("num", "name", "("):             # implicit multiplication: 2x, 2sin(x), (a)(b)
                if k == "num" and self.toks[self.i - 1][0] == "num":
                    raise ValueError("Missing operator between numbers at %s" % self.where())
                left = _mul(left, self.power())
            else:
                return left

    def unary(self):
        k = self.peek()
        if k == "-":
            self.take()
            return _neg(self.unary())
        if k == "+":
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() == "^":
            self.take()
            return _pow(base, self.unary())            
        return base

    def expect_close(self):
        if self.peek() != ")":
            raise ValueError("Expected ')' at %s" % self.where())
        self.take()

    def atom(self):
        if self.i >= len(self.toks):
            raise ValueError("Expression ends too early")
        kind, val, pos = self.take()
        if kind == "num":
            return lambda v: val
        if kind == "(":
            node = self.expr()
            self.expect_close()
            return node
        if kind == "name":
            if val in FUNCS:
                if self.peek() != "(":
                    raise ValueError("Functions need brackets, e.g. %s(x) (position %d)" % (val, pos + 1))
                self.take()
                arg = self.expr()
                self.expect_close()
                fn = FUNCS[val]
                return lambda v: fn(arg(v))
            if val in self.var:
                idx = self.var[val]
                return lambda v: v[idx]
            c = CONSTS[val]
            return lambda v: c
        raise ValueError("Unexpected '%s' at position %d" % (val, pos + 1))


def _add(a, b): return lambda v: a(v) + b(v)
def _sub(a, b): return lambda v: a(v) - b(v)
def _mul(a, b): return lambda v: a(v) * b(v)
def _div(a, b): return lambda v: a(v) / b(v)
def _neg(a): return lambda v: -a(v)


def _pow(a, b):
    def f(v):
        r = a(v) ** b(v)
        return NAN if isinstance(r, complex) else r     
    return f


class MathFunctionParser:
    @classmethod
    def decode(cls, expr_str, variables=("x",)):
        variables = tuple(variables)
        for name in variables:
            if not name.isidentifier() or name in FUNCS:
                raise ValueError("Bad variable name '%s'" % name)
        known = set(FUNCS) | set(CONSTS) | set(variables)
        tree = _Parser(_tokenize(expr_str, known), {n: i for i, n in enumerate(variables)}).parse()
        nvars = len(variables)

        def f(*args):
            if len(args) != nvars:
                raise TypeError("expected %d argument(s) %s, got %d" % (nvars, variables, len(args)))
            return tree(args)
        f.expression, f.variables = expr_str, variables
        return f

    @classmethod
    def evaluate(cls, expr_str, **values):
        names = tuple(values)
        return cls.decode(expr_str, names)(*[values[k] for k in names])


def evaluate(expr_str, **values):
    return MathFunctionParser.evaluate(expr_str, **values)
