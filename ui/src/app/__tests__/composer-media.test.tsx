import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeAll, expect, it, vi } from "vitest";
import { Canvas } from "../components/canvas";
beforeAll(() => { Element.prototype.scrollIntoView = vi.fn(); });
afterEach(cleanup);
it("keeps Listen visible without hover and labels mic and attach", () => {
  render(<Canvas sessionId="C" messages={[{ id: "a1", messageId: "a1", role: "assistant", content: "Done answer" }]} />);
  const listen = screen.getByRole("button", { name: "Listen" });
  expect(listen.parentElement?.className).not.toContain("opacity-0");
  expect(screen.getByRole("button", { name: /Microphone unavailable|Start recording/ })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Actions" }));
  expect(screen.getByRole("button", { name: "Add file" })).toBeTruthy();
});
