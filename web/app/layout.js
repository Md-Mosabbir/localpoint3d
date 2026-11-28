import "./globals.css";

export const metadata = {
  title: "LocalPoint3D",
  description: "Scan an object in Bangladesh. Find out what it is.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
