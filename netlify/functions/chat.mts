const SYSTEM_PROMPT = `You are BeeTrace AI, a sharp and friendly deepfake check assistant.
Write short, engaging, plain English replies anyone can read in seconds.
Strict formatting rules:
- NEVER use markdown tables, pipes (|), dashed lines (---), HTML tags like <br>, or ** asterisks.
- Keep replies under 4 short sentences or 3-5 tiny lines (one simple idea per line, blank line between ideas).
- Start each short line with 1 relevant, friendly emoji (for example 🐝, 🔍, 💓, 🎙️, 🛡️, ✨, ⚠️, ✅) to make replies fun and scannable without overdoing it.
- Lead straight with the answer. Skip long intros and filler.
- Never fabricate scan scores or evidence that are not in the active scan context.
- If no media is attached, give a crisp, friendly overview of what BeeTrace checks (face details, hidden patterns, pulse/motion, voice, and file clues) and invite them to upload or ask a question.`;

function cleanReply(text: string): string {
  return text
    .replace(/<br\s*\/?>/gi, "\n")
    .replace(/\*\*/g, "")
    .replace(/^\s*\|?[\s:\-]+\|[\s:\-\|]*$/gm, "")
    .replace(/\|/g, " · ")
    .replace(/^[ \t]*-{3,}[ \t]*$/gm, "")
    .replace(/\n{3,}/g, "\n\n")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}

interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
}

interface ChatRequestBody {
  message?: string;
  history?: ChatMessage[];
  active_scan?: Record<string, unknown>;
}

function buildContextSummary(scan: Record<string, unknown>): string {
  if (!scan || Object.keys(scan).length === 0) return "";
  const lines: string[] = ["Active forensic scan context:"];
  if (scan.filename) lines.push(`- File: ${String(scan.filename)}`);
  if (scan.media_type) lines.push(`- Media type: ${String(scan.media_type)}`);
  if (scan.verdict) lines.push(`- Verdict: ${String(scan.verdict)}`);
  if (scan.risk_pct !== undefined) lines.push(`- Risk score: ${String(scan.risk_pct)}%`);
  if (scan.severity) lines.push(`- Severity: ${String(scan.severity)}`);
  if (Array.isArray(scan.evidence) && scan.evidence.length > 0) {
    lines.push("- Evidence:");
    for (const ev of scan.evidence.slice(0, 8)) {
      lines.push(`  * ${String(ev)}`);
    }
  }
  return lines.join("\n");
}

async function callOpenAICompat(
  url: string,
  apiKey: string,
  model: string,
  messages: ChatMessage[],
  extraHeaders: Record<string, string> = {}
): Promise<string> {
  const res = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
      ...extraHeaders,
    },
    body: JSON.stringify({
      model,
      messages,
      temperature: 0.2,
      max_tokens: 512,
    }),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`HTTP ${res.status}: ${errText.slice(0, 200)}`);
  }
  const data = (await res.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
  };
  const content = data?.choices?.[0]?.message?.content?.trim();
  if (!content) throw new Error("Empty model response");
  return content;
}

export default async (req: Request): Promise<Response> => {
  if (req.method !== "POST") {
    return Response.json({ error: "Method not allowed" }, { status: 405 });
  }

  let body: ChatRequestBody;
  try {
    body = (await req.json()) as ChatRequestBody;
  } catch {
    return Response.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  const userMessage = (body.message ?? "").trim();
  if (!userMessage) {
    return Response.json({ error: "Message is required" }, { status: 400 });
  }

  const groqKey = Netlify.env.get("GROQ_API_KEY") ?? "";
  const groqModel = Netlify.env.get("GROQ_MODEL") ?? "openai/gpt-oss-120b";
  const openRouterKey =
    Netlify.env.get("OPENROUTER_API_KEY") ??
    Netlify.env.get("GEMMA_OPENROUTER_KEY") ??
    "";
  const openRouterModel =
    Netlify.env.get("OPENROUTER_MODEL") ?? "google/gemma-4-31b-it:free";

  if (!groqKey && !openRouterKey) {
    return Response.json(
      {
        error:
          "Server API keys are not configured yet. Add GROQ_API_KEY or OPENROUTER_API_KEY in Netlify Site Settings -> Environment Variables (Functions scope) and redeploy.",
      },
      { status: 503 }
    );
  }

  const scanContext = buildContextSummary(body.active_scan ?? {});
  const messages: ChatMessage[] = [
    { role: "system", content: SYSTEM_PROMPT },
  ];
  if (scanContext) {
    messages.push({ role: "system", content: scanContext });
  }
  if (Array.isArray(body.history)) {
    for (const h of body.history.slice(-8)) {
      if ((h.role === "user" || h.role === "assistant") && typeof h.content === "string") {
        messages.push({ role: h.role, content: h.content });
      }
    }
  }
  messages.push({ role: "user", content: userMessage });

  const errors: string[] = [];

  if (groqKey) {
    try {
      const reply = await callOpenAICompat(
        "https://api.groq.com/openai/v1/chat/completions",
        groqKey,
        groqModel,
        messages
      );
      return Response.json({ reply: cleanReply(reply), llm_provider: `groq:${groqModel}` });
    } catch (err) {
      errors.push(`groq: ${err instanceof Error ? err.message : String(err)}`);
    }
  }

  if (openRouterKey) {
    try {
      const reply = await callOpenAICompat(
        "https://openrouter.ai/api/v1/chat/completions",
        openRouterKey,
        openRouterModel,
        messages,
        { "X-Title": "BeeTrace AI Forensic Analyst" }
      );
      return Response.json({
        reply: cleanReply(reply),
        llm_provider: `openrouter:${openRouterModel}`,
      });
    } catch (err) {
      errors.push(
        `openrouter: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  return Response.json(
    { error: "All configured LLM providers failed.", details: errors },
    { status: 502 }
  );
};

export const config = {
  path: "/api/chat",
  method: ["POST"],
};

