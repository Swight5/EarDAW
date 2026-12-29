import { createRoot } from "react-dom/client";
import { App } from "./App";
import { begin } from "./studio";
import "./studio.css";

createRoot(document.getElementById("root")!).render(<App />);
void begin();
