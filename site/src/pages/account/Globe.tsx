import { geoCentroid, geoGraticule10, geoOrthographic, geoPath } from "d3-geo";
import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { feature } from "topojson-client";
import type { GeometryCollection, Topology } from "topojson-specification";
import text from "world-atlas/countries-110m.json?raw";
import type { Place } from "../../lib/api";
import { countryName, MAP_ID, POINTS } from "../../lib/countries";

const world = JSON.parse(text) as Topology<{ countries: GeometryCollection<{ name: string }> }>;
const CODE = Object.fromEntries(Object.entries(MAP_ID).map(([code, id]) => [id, code]));
const LANDS = feature(world, world.objects.countries).features.map((shape) => {
  const code = CODE[String(shape.id)] ?? (shape.properties.name === "Kosovo" ? "XK" : null);
  return { code, shape, name: code ? countryName(code) : shape.properties.name };
});
const LINES = geoGraticule10(), R = 200;
const middle = (code: string): [number, number] | null => {
  const land = LANDS.find((l) => l.code === code);
  return POINTS[code] ?? (land ? geoCentroid(land.shape) : null);
};

/** Countries by requests, on a globe to turn and click. The list beside it does the same for keyboards and screen readers. */
export default function Globe({ places, picked, pick }: { places: Place[]; picked: string | null; pick: (code: string) => void }) {
  const by = useMemo(() => new Map(places.filter((p) => p.country).map((p) => [p.country!, p])), [places]);
  const top = Math.max(1, ...[...by.values()].map((p) => p.requests)), first = by.keys().next().value ?? "NG";
  const [turn, setTurn] = useState<[number, number]>([-20, -10]), [over, setOver] = useState<string | null>(null);
  const now = useRef(turn), drag = useRef<{ x: number; y: number; from: [number, number]; moved: boolean } | null>(null);
  now.current = turn;

  const target = picked && middle(picked) ? picked : first;
  useEffect(() => {                                        // turn the chosen country, or the busiest one, to the front
    const at = middle(target)!, from = now.current, to: [number, number] = [-at[0], Math.max(-50, Math.min(50, -at[1]))];
    const far = ((to[0] - from[0] + 540) % 360) - 180;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { setTurn(to); return; }
    let frame = 0; const t0 = performance.now();
    const step = (t: number) => {
      const p = Math.min(1, Math.max(0, (t - t0) / 900)), e = 1 - (1 - p) ** 3;
      if (drag.current) return;
      setTurn([from[0] + far * e, from[1] + (to[1] - from[1]) * e]);
      if (p < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target]);

  const globe = geoOrthographic().scale(R).translate([R, R]).rotate(turn).clipAngle(90), path = geoPath(globe).digits(1);
  const front = (at: [number, number]) => path({ type: "Point", coordinates: at }) !== null;
  const shade = (code: string) => { const p = by.get(code); return p ? 0.35 + 0.65 * Math.sqrt(p.requests / top) : 0; };
  const down = (e: PointerEvent) => { drag.current = { x: e.clientX, y: e.clientY, from: turn, moved: false }; };
  const move = (e: PointerEvent<SVGSVGElement>) => {
    const d = drag.current; if (!d) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) < 5) return;
    if (!d.moved) { d.moved = true; e.currentTarget.setPointerCapture(e.pointerId); setOver(null); }
    const per = 115 / e.currentTarget.getBoundingClientRect().width;
    setTurn([d.from[0] + dx * per, Math.max(-80, Math.min(80, d.from[1] - dy * per))]);
  };
  const up = () => { const d = drag.current; setTimeout(() => { if (drag.current === d) drag.current = null; }); };
  const on = (code: string | null) => ({
    onPointerEnter: () => { if (!drag.current?.moved) setOver(code); }, onPointerLeave: () => setOver(null),
    onClick: () => { if (code && by.has(code) && !drag.current?.moved) pick(code); } });
  const read = over ?? picked, place = read ? by.get(read) : undefined;
  return (
    <div className="globe">
      <svg viewBox={`-6 -6 ${2 * R + 12} ${2 * R + 12}`} role="img" aria-label="Globe of requests by country. The list next to it has the same numbers."
        onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
        <defs><radialGradient id="sea" cx="38%" cy="30%" r="80%"><stop offset="0" stopColor="#23203A" /><stop offset=".7" stopColor="#121118" /><stop offset="1" stopColor="#0B0B0E" /></radialGradient></defs>
        <circle className="sea" cx={R} cy={R} r={R} fill="url(#sea)" />
        <path className="lines" d={path(LINES) ?? ""} />
        {LANDS.map((l, i) => {
          const d = path(l.shape), heat = l.code ? shade(l.code) : 0;
          return d && <path key={i} d={d} className={`land${heat ? " hot" : ""}${l.code && l.code === picked ? " on" : ""}`} style={heat ? { fillOpacity: heat } : undefined} {...on(l.code)} />;
        })}
        {[...by.keys()].filter((c) => POINTS[c] && front(POINTS[c])).map((c) => { const [x, y] = globe(POINTS[c])!;
          return <circle key={c} cx={x} cy={y} r={5} className={`land hot${c === picked ? " on" : ""}`} style={{ fillOpacity: shade(c) }} {...on(c)} />; })}
      </svg>
      <p className="under">{read ? <><b>{countryName(read)}</b> {place ? `${place.requests.toLocaleString()} request${place.requests === 1 ? "" : "s"}` : "No requests"}</> : "Drag to turn. Click a lit country to filter."}</p>
    </div>
  );
}
