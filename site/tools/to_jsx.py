"""Convert the LIMINAL Design page (Main.dc.html) into React: Landing.jsx (markup as JSX), landingLogic.js (the
page's animation/interaction code, unchanged, on a tiny DCLogic base wired to React state) and landing.css."""
import html, json, re, sys
src = open(sys.argv[1], encoding="utf-8").read(); out = sys.argv[2]
helmet = re.search(r"<helmet>(.*?)</helmet>", src, re.S).group(1)
body = re.search(r"</helmet>(.*?)</x-dc>", src, re.S).group(1)
logic = re.search(r'<script type="text/x-dc"[^>]*>(.*?)</script>', src, re.S).group(1)
props = json.loads(re.search(r"data-props='([^']*)'", src).group(1))
defaults = {k: v.get("default") for k, v in props.items() if not k.startswith("$") and isinstance(v, dict)}
css = "\n\n".join(re.findall(r"<style>(.*?)</style>", helmet, re.S)).strip()
links = re.findall(r"<link[^>]*>", helmet)

VOID = {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "track", "wbr"}
KEEP = {"viewBox", "stdDeviation", "gradientUnits", "gradientTransform", "preserveAspectRatio", "textLength",
        "lengthAdjust", "patternUnits", "filterUnits", "clipPathUnits", "markerWidth", "markerHeight", "refX", "refY"}
REN = {"class": "className", "for": "htmlFor", "tabindex": "tabIndex", "colspan": "colSpan", "rowspan": "rowSpan",
       "readonly": "readOnly", "maxlength": "maxLength", "autocomplete": "autoComplete", "onclick": "onClick",
       "xlink:href": "xlinkHref", "xml:space": "xmlSpace", "crossorigin": "crossOrigin"}
HOLE = re.compile(r"\{\{\s*([\w.]+)\s*\}\}")
def camel(n): return re.sub(r"-([a-z])", lambda m: m.group(1).upper(), n)
def rname(n):
    if n in KEEP: return n
    l = n.lower()
    if l in REN: return REN[l]
    if l.startswith(("aria-", "data-")): return l
    return camel(n) if "-" in n else n
def tpl(s):   # a string with {{holes}} -> JS template literal
    s = s.replace("\\", "\\\\").replace("`", "\\`").replace("${", "\\${")
    return "`" + HOLE.sub(lambda m: "${v." + m.group(1) + "}", s) + "`"
def style_obj(s):
    items = []
    for decl in [d for d in re.split(r";(?![^(]*\))", s) if d.strip()]:
        k, _, val = decl.partition(":"); k, val = k.strip(), val.strip()
        key = k if k.startswith("--") else camel(k)
        items.append(f"{json.dumps(key)}: {tpl(val) if HOLE.search(val) else json.dumps(val)}")
    return "{{" + ", ".join(items) + "}}"
def attrs_jsx(raw):
    out = []
    for m in re.finditer(r'([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|\'([^\']*)\'))?', raw):
        name, val = m.group(1), m.group(2) if m.group(2) is not None else m.group(3)
        if val is None: out.append(rname(name)); continue
        val = html.unescape(val); n = rname(name)
        if n == "style": out.append(f"style={style_obj(val)}")
        elif n.startswith("on") and HOLE.fullmatch(val.strip()): out.append(f"{n}={{v.{HOLE.fullmatch(val.strip()).group(1)}}}")
        elif HOLE.search(val): out.append(f"{n}={{{tpl(val)}}}")
        else: out.append(f"{n}={json.dumps(val)}")
    return (" " + " ".join(out)) if out else ""
def text_jsx(t, pre):
    t = html.unescape(t)
    if not pre: t = re.sub(r"\s+", " ", t)
    if not t: return ""
    parts, last = [], 0
    for m in HOLE.finditer(t):
        if m.start() > last: parts.append("{" + json.dumps(t[last:m.start()]) + "}")
        parts.append("{v." + m.group(1) + "}"); last = m.end()
    if last < len(t): parts.append("{" + json.dumps(t[last:]) + "}")
    return "".join(parts)
tok = re.compile(r"<!--.*?-->|</([A-Za-z][\w:-]*)\s*>|<([A-Za-z][\w:-]*)((?:\"[^\"]*\"|'[^']*'|[^'\">])*?)(/?)>|([^<]+)", re.S)
jsx, stack = [], []
for m in tok.finditer(body):
    if m.group(0).startswith("<!--"): continue
    if m.group(1):
        name = m.group(1)
        if name.lower() in VOID: continue
        assert stack and stack[-1] == name, (stack[-5:], name); stack.pop(); jsx.append(f"</{name}>")
    elif m.group(2):
        name, raw, selfc = m.group(2), m.group(3), m.group(4)
        if selfc or name.lower() in VOID: jsx.append(f"<{name}{attrs_jsx(raw)} />")
        else: stack.append(name); jsx.append(f"<{name}{attrs_jsx(raw)}>")
    elif m.group(5) is not None:
        jsx.append(text_jsx(m.group(5), "pre" in stack))
assert not stack, stack
markup = "".join(jsx)

landing = f'''// Generated from the LIMINAL Design page by tools/to_jsx.py, then owned here: edit freely.
import {{ useEffect, useReducer, useRef }} from "react";
import LandingLogic from "./landingLogic";
import "./landing.css";

const DEFAULTS = {json.dumps(defaults)};

export default function Landing() {{
  const [, rerender] = useReducer((n) => n + 1, 0);
  const logic = useRef(null);
  if (!logic.current) logic.current = new LandingLogic(DEFAULTS, rerender);
  useEffect(() => {{
    const l = logic.current;
    l.alive = true;
    l.componentDidMount();
    return () => l.componentWillUnmount();
  }}, []);
  const v = logic.current.renderVals();
  return (
    <>{markup}</>
  );
}}
'''
logic_js = ('''// The landing page's animation and interaction code (pipeline, orbit, pricing, benchmark chart), moved from the
// Design file unchanged. DCLogic is a 10-line stand-in: setState stores state and asks React to re-render.
class DCLogic {
  constructor(props, rerender) { this.props = props || {}; this.state = {}; this._rerender = rerender; }
  setState(patch) { Object.assign(this.state, patch || {}); if (this._rerender) this._rerender(); }
}
''' + logic.strip().replace("class Component extends DCLogic", "export default class LandingLogic extends DCLogic", 1) + "\n")
import os
d = os.path.join(out, "src", "pages", "landing"); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "Landing.jsx"), "w").write(landing)
open(os.path.join(d, "landingLogic.js"), "w").write(logic_js)
open(os.path.join(d, "landing.css"), "w").write("/* Landing page styles (from the Design file). */\n" + css + "\n")
open(os.path.join(out, "fonts.html"), "w").write("\n".join(links))
print("ok", len(markup), "chars of JSX;", len(links), "links; defaults", defaults)
