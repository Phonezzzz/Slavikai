import React from "react";
import ReactDOM from "react-dom/client";

import App from "./App";
import "./styles/index.css";

import { connectLanguage } from './app/language';

const disconnectLanguage = connectLanguage();
if (import.meta.hot) import.meta.hot.dispose(disconnectLanguage);

const root = document.getElementById("root");
if (!root) {
  throw new Error("Root element not found");
}

ReactDOM.createRoot(root).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
