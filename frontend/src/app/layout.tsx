import type { Metadata } from "next";
// Self-hosted fonts (bundled from npm), so builds never depend on Google Fonts.
import "@fontsource-variable/literata/opsz.css";
import "@fontsource-variable/public-sans";
import "./globals.css";

export const metadata: Metadata = {
  title: "ReviewScope",
  description: "Paste a link to a page of reviews and see their sentiment and topics.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className="h-full">
      <body className="min-h-full">
        <main className="mx-auto w-full max-w-5xl px-5 pb-24 pt-16 sm:px-8 sm:pt-24">{children}</main>
      </body>
    </html>
  );
}
