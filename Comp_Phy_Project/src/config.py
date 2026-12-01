from .function_decoder import evaluate
 
TOP_KEYS = {"name", "solver", "scan_theta", "output_dir", "runs"}
NUM_FIELDS = ("gamma0", "lam", "theta_deg", "t_max", "n_steps")
RUN_KEYS = {"run_id"} | set(NUM_FIELDS)
SOLVERS = ("numerical", "analytic")
 
class _JSONReader:
    def __init__(self, text):
        self.s, self.i = text, 0
 
    def fail(self, msg):
        line = self.s.count("\n", 0, self.i) + 1
        col = self.i - (self.s.rfind("\n", 0, self.i) + 1) + 1
        raise ValueError("JSON error at line %d, column %d: %s" % (line, col, msg))
 
    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1
 
    def value(self):
        self.ws()
        if self.i >= len(self.s):
            self.fail("unexpected end of file")
        c = self.s[self.i]
        if c == "{":
            return self.obj()
        if c == "[":
            return self.arr()
        if c == '"':
            return self.string()
        for word, val in (("true", True), ("false", False), ("null", None)):
            if self.s.startswith(word, self.i):
                self.i += len(word)
                return val
        if c in "-0123456789":
            return self.number()
        self.fail("unexpected character '%s'" % c)
 
    def number(self):
        j = self.i
        while j < len(self.s) and self.s[j] in "+-0123456789.eE":
            j += 1
        text = self.s[self.i:j]
        try:
            val = float(text) if any(ch in text for ch in ".eE") else int(text)
        except ValueError:
            self.fail("bad number '%s'" % text)
        self.i = j
        return val
 
    def string(self):
        self.i += 1                                     
        out = []
        esc = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == '"':
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                e = self.s[self.i] if self.i < len(self.s) else ""
                if e in esc:
                    out.append(esc[e])
                elif e == "u":
                    h = self.s[self.i + 1:self.i + 5]
                    try:
                        out.append(chr(int(h, 16)))
                    except ValueError:
                        self.fail("bad \\u escape")
                    self.i += 4
                else:
                    self.fail("bad escape '\\%s'" % e)
            elif c == "\n":
                self.fail("line break inside a string")
            else:
                out.append(c)
            self.i += 1
        self.fail("string is not closed")
 
    def arr(self):
        self.i += 1
        out = []
        self.ws()
        if self.i < len(self.s) and self.s[self.i] == "]":
            self.i += 1
            return out
        while True:
            out.append(self.value())
            self.ws()
            c = self.s[self.i] if self.i < len(self.s) else ""
            self.i += 1
            if c == "]":
                return out
            if c != ",":
                self.i -= 1
                self.fail("expected ',' or ']'")
 
    def obj(self):
        self.i += 1
        out = {}
        self.ws()
        if self.i < len(self.s) and self.s[self.i] == "}":
            self.i += 1
            return out
        while True:
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] != '"':
                self.fail("expected a key in double quotes")
            key = self.string()
            if key in out:
                self.fail("duplicate key '%s'" % key)
            self.ws()
            if self.i >= len(self.s) or self.s[self.i] != ":":
                self.fail("expected ':' after key '%s'" % key)
            self.i += 1
            out[key] = self.value()
            self.ws()
            c = self.s[self.i] if self.i < len(self.s) else ""
            self.i += 1
            if c == "}":
                return out
            if c != ",":
                self.i -= 1
                self.fail("expected ',' or '}'")
 
 
def parse_json(text):
    r = _JSONReader(text)
    val = r.value()
    r.ws()
    if r.i != len(r.s):
        r.fail("extra text after the end of the JSON value")
    return val
 
def _number(key, raw, env):
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError("'%s' must be a number or a text expression, got %r" % (key, raw))
    return float(raw) if not isinstance(raw, str) else float(evaluate(raw, **env))
  
def _check_run(run, index):
    if not isinstance(run, dict):
        raise ValueError("runs[%d] must be an object" % index)
    if "run_id" not in run:
        raise ValueError("runs[%d]: missing 'run_id'" % index)
    rid = str(run["run_id"])
    try:
        unknown = set(run) - RUN_KEYS
        if unknown:
            raise ValueError("unknown key(s) %s (allowed: %s)" % (sorted(unknown), sorted(RUN_KEYS)))
        env, out = {}, {"run_id": rid}
        for key in NUM_FIELDS:
            if key not in run:
                raise ValueError("missing '%s'" % key)
            env[key] = _number(key, run[key], env)
        if env["gamma0"] < 0:
            raise ValueError("gamma0 must be >= 0")
        if env["lam"] <= 0:
            raise ValueError("lam must be > 0")
        if env["t_max"] <= 0:
            raise ValueError("t_max must be > 0")
        if abs(env["n_steps"] - round(env["n_steps"])) > 1e-9 or env["n_steps"] < 2:
            raise ValueError("n_steps must be a whole number >= 2, got %r" % env["n_steps"])
        env["n_steps"] = int(round(env["n_steps"]))
        out.update(env)
        return out
    except (ValueError, ArithmeticError) as e:         
        raise ValueError("run %s: %s" % (rid, e))
 
def validate_config(raw):
    if not isinstance(raw, dict):
        raise ValueError("the config must be a JSON object")
    unknown = set(raw) - TOP_KEYS
    if unknown:
        raise ValueError("unknown config key(s) %s (allowed: %s)" % (sorted(unknown), sorted(TOP_KEYS)))
    runs = raw.get("runs")
    if not isinstance(runs, list) or not runs:
        raise ValueError("'runs' must be a non-empty list")
    solver = raw.get("solver", "numerical")
    if solver not in SOLVERS:
        raise ValueError("'solver' must be one of %s, got %r" % (SOLVERS, solver))
    scan = raw.get("scan_theta", False)
    if not isinstance(scan, bool):
        raise ValueError("'scan_theta' must be true or false")
    out_dir = raw.get("output_dir", "experiments/outputs/")
    if not isinstance(out_dir, str):
        raise ValueError("'output_dir' must be text")
    if out_dir and not out_dir.endswith(("/", "\\")):
        out_dir += "/"
    checked = [_check_run(r, i) for i, r in enumerate(runs)]
    ids = [r["run_id"] for r in checked]
    if len(set(ids)) != len(ids):
        raise ValueError("run_id values must be unique")
    return {"name": str(raw.get("name", "experiment")), "solver": solver, "scan_theta": scan,
            "output_dir": out_dir, "runs": checked}
 
 
def load_config(path):
    with open(path) as f:
        text = f.read()
    return validate_config(parse_json(text))
