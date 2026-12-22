import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Session } from "./Session";
import "./styles.css";
import "./studio.css";
import "./listening.css";
import "./search.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Session />
  </StrictMode>,
);
