import type { Metadata, Viewport } from "next";
import { Frame } from "@/components/Frame";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "Interview practice", template: "%s | Interview practice" },
  description: "Practice AI engineering interviews and get every answer scored and explained.",
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f4f7fb" },
    { media: "(prefers-color-scheme: dark)", color: "#0f141e" },
  ],
};

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Frame>{children}</Frame>
      </body>
    </html>
  );
}
