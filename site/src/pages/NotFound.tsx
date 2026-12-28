import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <main className="plain">
      <h1>Page not found</h1>
      <p><Link to="/">Back to LIMINAL</Link></p>
    </main>
  );
}
