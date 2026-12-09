import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The app used to have one page per pipeline stage; old links now open the single page
  // (Next keeps the query string, so ?job=… still opens the same analysis).
  async redirects() {
    return ["collect", "preprocess", "text-mining", "sentiment", "topics", "dashboard", "learn"].map((p) => ({
      source: `/${p}`,
      destination: "/",
      permanent: false,
    }));
  },
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
