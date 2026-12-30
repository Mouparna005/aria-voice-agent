/** @type {import('next').NextConfig} */
const nextConfig = {
  allowedDevOrigins: ['', '*.ngrok-free.app'],
  images: {
    remotePatterns: [
      {
        protocol: 'https',
        hostname: 'api.beasconsultancy.com',
        pathname: '/**',
      },
      {
        protocol: 'http',
        hostname: 'api.beasconsultancy.com',
        pathname: '/**',
      },
      {
        protocol: 'https',
        hostname: '**.beasconsultancy.com',
        pathname: '/**',
      },
      {
        protocol: 'http',
        hostname: '**.beasconsultancy.com',
        pathname: '/**',
      },
    ],
    dangerouslyAllowLocalIP: true,
  },

  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          {
            key: "X-Robots-Tag",
            value: "index, follow",
          },
        ],
      },
      {
        source: "/api/:path*",
        headers: [
          {
            key: "X-Robots-Tag",
            value: "noindex, nofollow",
          },
        ],
      },
    ];
  },
};

export default nextConfig;
