import { lazy, Suspense, useEffect } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import { page } from "./lib/page";
import NotFound from "./pages/NotFound";
import seo from "./seo.json";

const Landing = page(() => import("./pages/landing/Landing"));
const Demo = page(() => import("./pages/demo/Demo"));
const Guide = page(() => import("./pages/guide/Guide"));
const Login = lazy(() => import("./pages/account/Login"));
const AccountLayout = lazy(() => import("./pages/account/AccountLayout"));
const Dashboard = lazy(() => import("./pages/account/Dashboard"));
const History = lazy(() => import("./pages/account/History"));
const Keys = lazy(() => import("./pages/account/Keys"));
const Admin = lazy(() => import("./pages/account/Admin"));

/** The pages whose text is already in the HTML: load them before the first render. */
export const preload = (path: string) => ({ "/": Landing, "/demo": Demo, "/guide": Guide })[path]?.preload();

// One route per page, and its title in seo.json. Pages that need a signed-in user go under AccountLayout, which sends everyone else to /login.
export default function App() {
  const { pathname } = useLocation();
  useEffect(() => { document.title = seo.pages.find((p) => p.path === pathname)?.title ?? "Page not found | LIMINAL"; }, [pathname]);
  return (
    <Suspense fallback={null}>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/demo" element={<Demo />} />
        <Route path="/guide" element={<Guide />} />
        <Route path="/login" element={<Login key="login" mode="login" />} />
        <Route path="/signup" element={<Login key="signup" mode="signup" />} />
        <Route element={<AccountLayout />}>
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/history" element={<History />} />
          <Route path="/keys" element={<Keys />} />
          <Route path="/admin" element={<Admin />} />
        </Route>
        <Route path="*" element={<NotFound />} />
      </Routes>
    </Suspense>
  );
}
