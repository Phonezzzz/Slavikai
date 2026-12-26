import { describe, expect, it, vi } from "vitest";

import { deliverTranscription, readSttTranscription } from "../components/canvas";

describe("Voice transcription", () => {
  it("puts the transcription in the editable composer", () => {
    const insert = vi.fn();

    deliverTranscription("  create a file  ", insert);

    expect(insert).toHaveBeenCalledOnce();
    expect(insert).toHaveBeenCalledWith("  create a file  ");
  });

  it("rejects a blank transcription", () => {
    const insert = vi.fn();

    expect(() => deliverTranscription("  ", insert)).toThrow("STT returned empty text.");
    expect(insert).not.toHaveBeenCalled();
  });
});

describe("STT transcribe response", () => {
  it("turns an HTML login page from the STT route into a typed error, not invalid JSON", async () => {
    const response = new Response(
      "<!DOCTYPE html><html><body>Sign in</body></html>",
      { status: 200, headers: { "Content-Type": "text/html; charset=utf-8" } },
    );
    await expect(readSttTranscription(response)).rejects.toThrow(
      /speech_upstream_html_response.*status=200.*content-type=text\/html/,
    );
  });

  it("surfaces the typed server error code and message", async () => {
    const response = new Response(
      JSON.stringify({
        error: {
          code: "speech_upstream_html_response",
          message: "провайдер вернул HTML вместо JSON",
        },
      }),
      { status: 502, headers: { "Content-Type": "application/json" } },
    );
    await expect(readSttTranscription(response)).rejects.toThrow(
      "speech_upstream_html_response: провайдер вернул HTML вместо JSON",
    );
  });

  it("returns transcript text from a JSON success", async () => {
    const response = new Response(JSON.stringify({ text: "привет" }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
    await expect(readSttTranscription(response)).resolves.toBe("привет");
  });

  it("turns a null JSON payload into a typed error, not a TypeError", async () => {
    const response = new Response("null", {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
    await expect(readSttTranscription(response)).rejects.toThrow(
      /speech_upstream_non_json_response.*status=200.*content-type=application\/json/,
    );
  });
});
