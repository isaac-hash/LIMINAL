// Writes src/lib/countries.ts: ISO country codes, the map's id of each, and a point for those too small to be on the map.
// Run in site/: node tools/make_countries.mjs
import { readFileSync, writeFileSync } from "node:fs";
import { geoCentroid } from "d3-geo";
import { feature } from "topojson-client";
const ISO = `AF004 AL008 DZ012 AS016 AD020 AO024 AI660 AQ010 AG028 AR032 AM051 AW533 AU036 AT040 AZ031 BS044 BH048 BD050 BB052 BY112 BE056 BZ084 BJ204 BM060 BT064 BO068 BQ535 BA070 BW072 BV074 BR076 IO086 BN096 BG100 BF854 BI108 CV132 KH116 CM120 CA124 KY136 CF140 TD148 CL152 CN156 CX162 CC166 CO170 KM174 CG178 CD180 CK184 CR188 CI384 HR191 CU192 CW531 CY196 CZ203 DK208 DJ262 DM212 DO214 EC218 EG818 SV222 GQ226 ER232 EE233 SZ748 ET231 FK238 FO234 FJ242 FI246 FR250 GF254 PF258 TF260 GA266 GM270 GE268 DE276 GH288 GI292 GR300 GL304 GD308 GP312 GU316 GT320 GG831 GN324 GW624 GY328 HT332 HM334 VA336 HN340 HK344 HU348 IS352 IN356 ID360 IR364 IQ368 IE372 IM833 IL376 IT380 JM388 JP392 JE832 JO400 KZ398 KE404 KI296 KP408 KR410 KW414 KG417 LA418 LV428 LB422 LS426 LR430 LY434 LI438 LT440 LU442 MO446 MG450 MW454 MY458 MV462 ML466 MT470 MH584 MQ474 MR478 MU480 YT175 MX484 FM583 MD498 MC492 MN496 ME499 MS500 MA504 MZ508 MM104 NA516 NR520 NP524 NL528 NC540 NZ554 NI558 NE562 NG566 NU570 NF574 MK807 MP580 NO578 OM512 PK586 PW585 PS275 PA591 PG598 PY600 PE604 PH608 PN612 PL616 PT620 PR630 QA634 RE638 RO642 RU643 RW646 BL652 SH654 KN659 LC662 MF663 PM666 VC670 WS882 SM674 ST678 SA682 SN686 RS688 SC690 SL694 SG702 SX534 SK703 SI705 SB090 SO706 ZA710 GS239 SS728 ES724 LK144 SD729 SR740 SJ744 SE752 CH756 SY760 TW158 TJ762 TZ834 TH764 TL626 TG768 TK772 TO776 TT780 TN788 TR792 TM795 TC796 TV798 UG800 UA804 AE784 GB826 US840 UM581 UY858 UZ860 VU548 VE862 VN704 VG092 VI850 WF876 EH732 YE887 ZM894 ZW716 AX248 XK---`.split(" ");
const shapes = (n) => { const t = JSON.parse(readFileSync(`node_modules/world-atlas/countries-${n}m.json`)); return feature(t, t.objects.countries).features; };
const big = new Map(shapes(110).map((f) => [f.id, f])), all = new Map(shapes(50).map((f) => [f.id, f]));
const names = new Intl.DisplayNames("en", { type: "region" });
const plain = (s) => s.toLowerCase().normalize("NFD").replace(/[^a-z]/g, "");
const points = {}, odd = [], nowhere = [];
for (const c of ISO) {
  const cc = c.slice(0, 2), id = c.slice(2), at = all.get(id);
  if (at && plain(at.properties.name).slice(0, 5) !== plain(names.of(cc)).slice(0, 5)) odd.push(`${cc}: ${names.of(cc)} / ${at.properties.name}`);
  if (!big.has(id) && id !== "---") { if (at) points[cc] = geoCentroid(at).map((x) => +x.toFixed(1)); else nowhere.push(cc); }
}
Object.assign(points, Object.fromEntries(Object.entries({ GP: [-61.6, 16.2], MQ: [-61, 14.6], RE: [55.5, -21.1], GF: [-53.1, 3.9], YT: [45.2, -12.8], GI: [-5.35, 36.1] }).filter(([k]) => nowhere.includes(k))));
console.log(ISO.length, "codes;", Object.keys(points).length, "points; no place:", nowhere.filter((c) => !points[c]).join(" "));
console.log("map ids without a code:", [...big].filter(([id]) => !ISO.some((c) => c.slice(2) === id)).map(([id, f]) => f.properties.name).join(", "));
console.log("names to check by eye:", odd.join("; "));
console.log("PYTHON", ISO.map((c) => c.slice(0, 2)).sort().join(""));
writeFileSync("src/lib/countries.ts", `// Made by tools/make_countries.mjs; do not edit.
const ISO = "${ISO.join("")}";
/** Every country code, and the id each has on the map. */
export const MAP_ID: Record<string, string> = Object.fromEntries(ISO.match(/.{5}/g)!.map((c) => [c.slice(0, 2), c.slice(2)]));
/** [longitude, latitude] of places too small to be drawn on the map. */
export const POINTS: Record<string, [number, number]> = ${JSON.stringify(points)};

const names = new Intl.DisplayNames(undefined, { type: "region" });
export const countryName = (code: string | null) => (code ? names.of(code) ?? code : "Unknown");
export const COUNTRIES = Object.keys(MAP_ID).map((code) => ({ code, name: countryName(code) })).sort((a, b) => a.name.localeCompare(b.name));
`);
