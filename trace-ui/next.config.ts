import type { NextConfig } from "next";

const traceApi = process.env.TRACE_API_URL ?? "http://localhost:8091";

const nextConfig: NextConfig = {
  output: "standalone",
  experimental: {
    useTypeScriptCli: false,
    // Gallery folders are proxied to Trace API without forcing users to
    // upload every image separately. Keep this aligned with the API limit.
    proxyClientMaxBodySize: 536_870_912,
  },
  async rewrites() {
    return [
      {
        source: "/backend/:path*",
        destination: `${traceApi}/:path*`,
      },
    ];
  },
};

export default nextConfig;
