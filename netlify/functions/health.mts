export default async (): Promise<Response> => {
  return Response.json({
    ok: true,
    service: "beetrace-ai",
    providers_configured: {
      groq: Boolean(Netlify.env.get("GROQ_API_KEY")),
      openrouter: Boolean(
        Netlify.env.get("OPENROUTER_API_KEY") ||
          Netlify.env.get("GEMMA_OPENROUTER_KEY")
      ),
    },
  });
};

export const config = {
  path: "/api/health",
  method: ["GET"],
};

