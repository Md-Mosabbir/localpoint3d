import { Inter, JetBrains_Mono, Noto_Sans_Bengali } from "next/font/google";
import "./globals.css";

// next/font downloads the fonts at build time and serves them from our own site (no Google request per visitor).
// Each font becomes a CSS variable that globals.css uses.
const inter = Inter({ subsets: ["latin"], variable: "--font-inter", display: "swap" });
const mono = JetBrains_Mono({ subsets: ["latin"], weight: ["400", "500"], variable: "--font-mono", display: "swap" }); // figures: "77%", "3,000 points"
const bengali = Noto_Sans_Bengali({ subsets: ["bengali"], weight: ["400", "600"], variable: "--font-bengali", display: "swap" });

export const metadata = {
  title: "LocalPoint3D",
  description: "Scan an object in Bangladesh. Find out what it is.",
};

export const viewport = { themeColor: "#0c0c0c" };

export default function RootLayout({ children }) {
  return (
    <html lang="en" className={`${inter.variable} ${mono.variable} ${bengali.variable}`}>
      <body>{children}</body>
    </html>
  );
}
