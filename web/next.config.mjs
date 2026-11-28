// output: "export" makes `next build` write plain HTML/CSS/JS into out/.
// The site has no server code: everything it shows comes from public/demo_cache.json.
const nextConfig = {
  output: "export",
  images: { unoptimized: true },
};

export default nextConfig;
