import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ReID Trace — Cross-Camera Person Search",
  description: "Champion-aware person search across a simulated camera gallery.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="vi">
      <body>{children}</body>
    </html>
  );
}
