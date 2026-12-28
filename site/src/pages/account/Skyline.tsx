import type { Day } from "../../lib/api";
import { dayName } from "./shared";

const A = 30, B = 15, TALL = 125;                    // half a tile's width and height, and the tallest tower
const SHADES = ["#46389A", "#5F49CC", "#7C5CF5", "#A48BFF"];
const WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
const pts = (...p: [number, number][]) => p.map((q) => q.join(",")).join(" ");

/** The last 30 days as a city block: a row per week, a column per weekday, and a tower as tall as that day's requests. */
export default function Skyline({ days, active, onPick }: { days: Day[]; active: Day | null; onPick: (d: Day | null) => void }) {
  const weekday = (d: Day) => (new Date(d.date + "T00:00:00Z").getUTCDay() + 6) % 7;   // Monday first
  const shift = days.length ? weekday(days[0]) : 0, weeks = Math.ceil((shift + days.length) / 7);
  const max = Math.max(1, ...days.map((d) => d.requests));
  const plots = days.map((d, i) => {
    const week = Math.floor((shift + i) / 7), wd = (shift + i) % 7, share = d.requests / max;
    return { d, week, wd, x: (week - wd) * A, y: (week + wd) * B, h: d.requests ? Math.max(4, share * TALL) : 0, shade: SHADES[Math.min(3, Math.floor(share * 4))] };
  }).sort((p, q) => p.week + p.wd - q.week - q.wd);                                     // back to front
  const left = -7 * A - 34, width = (weeks + 7) * A + 68, top = -TALL - 24, height = (weeks + 7) * B + TALL + 48;
  return (
    <svg className="skyline" viewBox={`${left} ${top} ${width} ${height}`} aria-hidden="true" onPointerLeave={() => onPick(null)}>
      {plots.map(({ d, x, y, h, shade, week, wd }) => (
        <g key={d.date} className={`plot${active?.date === d.date ? " on" : ""}`} onPointerEnter={() => onPick(d)} onPointerDown={() => onPick(d)}>
          <polygon className="lot" points={pts([x, y], [x + A, y + B], [x, y + 2 * B], [x - A, y + B])} />
          {h > 0 && <g className="tower" style={{ animationDelay: `${(week + wd) * 35}ms` }}>
            {/* 5 units in from the lot's edges, so neighbours stay apart */}
            <polygon fill={shade} points={pts([x - A + 5, y + B], [x, y + 2 * B - 2.5], [x, y + 2 * B - 2.5 - h], [x - A + 5, y + B - h])} />
            <polygon className="dusk" points={pts([x - A + 5, y + B], [x, y + 2 * B - 2.5], [x, y + 2 * B - 2.5 - h], [x - A + 5, y + B - h])} />
            <polygon fill={shade} points={pts([x + A - 5, y + B], [x, y + 2 * B - 2.5], [x, y + 2 * B - 2.5 - h], [x + A - 5, y + B - h])} />
            <polygon className="night" points={pts([x + A - 5, y + B], [x, y + 2 * B - 2.5], [x, y + 2 * B - 2.5 - h], [x + A - 5, y + B - h])} />
            <polygon className="roof" fill={shade} points={pts([x, y + 2.5 - h], [x + A - 5, y + B - h], [x, y + 2 * B - 2.5 - h], [x - A + 5, y + B - h])} />
          </g>}
        </g>))}
      {/* labels sit where a row or column ends */}
      <g className="streets">
        {Array.from({ length: weeks }, (_, w) => {
          const first = days[Math.max(0, w * 7 - shift)];
          return w * 7 + 6 < shift + days.length && <text key={w} x={(w - 6.5) * A - 8} y={(w + 7.5) * B + 12} textAnchor="end">{dayName(first.date)}</text>;
        })}
        {WEEKDAYS.map((n, j) => {
          const end = (weeks - 1) * 7 + j < shift + days.length ? weeks : weeks - 1;    // the last week may stop early
          return <text key={n} x={(end - j - 0.5) * A + 8} y={(end + j + 0.5) * B + 12}>{n}</text>;
        })}
      </g>
    </svg>
  );
}
