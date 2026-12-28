import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App, { preload } from "./App";
import "./styles/global.css";

// No StrictMode: the landing page's canvas animations attach once on mount (StrictMode would mount them twice in dev).
const start = () => createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <App />
  </BrowserRouter>,
);
Promise.resolve(preload(location.pathname)).then(start, start);
