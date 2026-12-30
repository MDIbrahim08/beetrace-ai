interface AnalyzeRequestBody {
  demo_key?: string;
  filename?: string;
  file_b64?: string;
}

const DEMO_RESULTS: Record<string, {
  filename: string;
  media_type: "image" | "video" | "audio";
  media_url: string | null;
  verdict: string;
  risk_pct: number;
  ai_summary: string;
  evidence: string[];
}> = {
  real_image: {
    filename: "demo_real_portrait.jpg",
    media_type: "image",
    media_url: "/assets/frame_1.jpg",
    verdict: "NO STRONG SIGNAL - DEMO PREVIEW",
    risk_pct: 12.4,
    ai_summary:
      "✦ Demo Preview · Real Image\n\n✓ No strong manipulation signals in this sample preview (12.4% risk).\n· Texture, lighting, and compression look consistent.\n△ Connect the Python backend (BACKEND_URL) on Netlify to run live PyTorch scans on your own uploads.",
    evidence: [
      "Demo mode preview — connect BACKEND_URL for live CNN/ViT inference.",
      "Spatial texture & edge blending appear consistent.",
      "No obvious splicing anomalies in sample preview.",
    ],
  },
  fake_image: {
    filename: "demo_fake_portrait.jpg",
    media_type: "image",
    media_url: "/assets/frame_2.jpg",
    verdict: "POTENTIAL MANIPULATION SIGNAL - DEMO PREVIEW",
    risk_pct: 84.6,
    ai_summary:
      "✦ Demo Preview · Fake Image\n\n△ High manipulation risk in this sample preview (84.6% risk).\n· Edge blending and frequency artifacts triggered alerts.\n→ Connect the Python backend (BACKEND_URL) on Netlify to run live PyTorch scans on your own uploads.",
    evidence: [
      "Demo mode preview — connect BACKEND_URL for live CNN/ViT inference.",
      "Elevated spatial boundary inconsistencies detected in sample preview.",
      "High-frequency spectral anomalies noted.",
    ],
  },
  real_video: {
    filename: "demo_real_video.mp4",
    media_type: "video",
    media_url: "/assets/frame_3.jpg",
    verdict: "NO STRONG SIGNAL - DEMO PREVIEW",
    risk_pct: 16.2,
    ai_summary:
      "✦ Demo Preview · Real Video\n\n✓ Low manipulation risk in this sample preview (16.2% risk).\n· Natural motion and pulse-like cues look steady.\n△ Connect the Python backend (BACKEND_URL) on Netlify to run live video scans.",
    evidence: [
      "Demo mode preview — connect BACKEND_URL for live video inference.",
      "Consistent temporal motion across sample preview.",
    ],
  },
  fake_video: {
    filename: "demo_fake_video.mp4",
    media_type: "video",
    media_url: "/assets/frame_4.jpg",
    verdict: "POTENTIAL MANIPULATION SIGNAL - DEMO PREVIEW",
    risk_pct: 79.8,
    ai_summary:
      "✦ Demo Preview · Fake Video\n\n△ Elevated manipulation risk in this sample preview (79.8% risk).\n· Temporal flicker and irregular pulse cues flagged.\n→ Connect the Python backend (BACKEND_URL) on Netlify to run live video scans.",
    evidence: [
      "Demo mode preview — connect BACKEND_URL for live video inference.",
      "Temporal inconsistency detected in sample preview.",
    ],
  },
  real_audio: {
    filename: "demo_real_voice.wav",
    media_type: "audio",
    media_url: null,
    verdict: "NO STRONG SIGNAL - DEMO PREVIEW",
    risk_pct: 11.0,
    ai_summary:
      "✦ Demo Preview · Real Audio\n\n✓ Natural voice characteristics in this sample preview (11.0% risk).\n· Spectral distribution looks organic.\n△ Connect the Python backend (BACKEND_URL) on Netlify for live audio scans.",
    evidence: [
      "Demo mode preview — connect BACKEND_URL for live audio inference.",
    ],
  },
  fake_audio: {
    filename: "demo_fake_voice.wav",
    media_type: "audio",
    media_url: null,
    verdict: "POTENTIAL MANIPULATION SIGNAL - DEMO PREVIEW",
    risk_pct: 87.3,
    ai_summary:
      "✦ Demo Preview · Fake Audio\n\n△ Synthetic voice cues flagged in this sample preview (87.3% risk).\n· Vocoder-like harmonic smoothing detected.\n→ Connect the Python backend (BACKEND_URL) on Netlify for live audio scans.",
    evidence: [
      "Demo mode preview — connect BACKEND_URL for live audio inference.",
    ],
  },
};

export default async (req: Request): Promise<Response> => {
  if (req.method !== "POST") {
    return Response.json({ error: "Method not allowed" }, { status: 405 });
  }

  let body: AnalyzeRequestBody;
  try {
    body = (await req.json()) as AnalyzeRequestBody;
  } catch {
    return Response.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  // If the Python/PyTorch backend URL is configured, proxy directly to it
  const backendUrl = (Netlify.env.get("BACKEND_URL") ?? "").replace(/\/+$/, "");
  if (backendUrl) {
    try {
      const upstream = await fetch(`${backendUrl}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const text = await upstream.text();
      if (!text.trim() && (upstream.status === 502 || upstream.status === 504)) {
        return Response.json(
          { error: "△ The scanner backend is waking up from sleep. Please try again in ~20 seconds." },
          { status: 503 }
        );
      }
      return new Response(text, {
        status: upstream.status,
        headers: { "Content-Type": "application/json" },
      });
    } catch (err) {
      return Response.json(
        {
          error: `Backend proxy failed: ${err instanceof Error ? err.message : String(err)}`,
        },
        { status: 502 }
      );
    }
  }

  // Safe, clearly labeled preview for Demo Samples until BACKEND_URL is set
  const demoKey = body.demo_key ?? "";
  if (demoKey && DEMO_RESULTS[demoKey]) {
    return Response.json(DEMO_RESULTS[demoKey]);
  }
  if (demoKey) {
    return Response.json(DEMO_RESULTS.real_image);
  }

  // Never fabricate scan scores for real user uploads — return clean JSON 503
  return Response.json(
    {
      error:
        "Live file scanning needs the Python backend connected. Deploy the Dockerfile/render.yaml service and set BACKEND_URL in Netlify Environment Variables — meanwhile, try a Demo Sample or chat with BeeTrace AI!",
    },
    { status: 503 }
  );
};

export const config = {
  path: "/api/analyze",
  method: ["POST"],
};

