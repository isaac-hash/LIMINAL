import { lazy, Suspense } from "react";
import { Route, Routes } from "react-router-dom";
import NotFound from "./pages/NotFound";

const Landing = lazy(() => import("./pages/landing/Landing"));
const Demo = lazy(() => import("./pages/demo/Demo"));
const Login = lazy(() => import("./pages/account/Login"));
const AccountLayout = lazy(() => import("./pages/account/AccountLayout"));
const Dashboard = lazy(() => import("./pages/account/Dashboard"));
const History = lazy(() => import("./pages/account/History"));
const Keys = lazy(() => import("./pages/account/Keys"));
const Admin = lazy(() => import("./pages/account/Admin"));

// One route per page. Pages that need a signed-in user go under AccountLayout, which sends everyone else to /login.
export default function App() {
  return (
    <Suspense fallback={null}>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/demo" element={<Demo />} />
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
