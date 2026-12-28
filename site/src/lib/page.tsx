import { lazy, type ComponentType } from "react";

/** A page loaded on demand. `preload` fetches it before the first render, so the HTML the build wrote for the page
 *  (tools/prerender.ts) is replaced by the page itself, not by an empty screen. */
export function page(load: () => Promise<{ default: ComponentType }>) {
  let Ready: ComponentType | null = null;
  const Lazy = lazy(load);
  const Page = () => (Ready ? <Ready /> : <Lazy />);
  Page.preload = () => load().then((m) => { Ready = m.default; });
  return Page;
}
