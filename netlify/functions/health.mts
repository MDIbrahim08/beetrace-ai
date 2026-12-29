const SECURITY_HEADERS = {
  "Cache-Control": "no-store",
  "X-Content-Type-Options": "nosniff",
  "Referrer-Policy": "no-referrer",
};

export default async (): Promise<Response> => {
  return Response.json(
    {
      ok: true,
      service: "beetrace-ai",
      providers_configured: {
        groq: Boolean(Netlify.env.get("GROQ_API_KEY")),
        openrouter: Boolean(
          Netlify.env.get("OPENROUTER_API_KEY") ||
            Netlify.env.get("GEMMA_OPENROUTER_KEY")
        ),
        backend_proxy: Boolean(Netlify.env.get("BACKEND_URL")),
      },
    },
    { headers: SECURITY_HEADERS }
  );
};

export const config = {
  path: "/api/health",
  method: ["GET"],
};
