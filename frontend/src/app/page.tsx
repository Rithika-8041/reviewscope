import { Suspense } from "react";
import { Home, Shell } from "@/components/analysis/Home";

// Home reads ?job= from the URL, so it renders inside Suspense.
export default function Page() {
  return (
    <Suspense fallback={<Shell />}>
      <Home />
    </Suspense>
  );
}
