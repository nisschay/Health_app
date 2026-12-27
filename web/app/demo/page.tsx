import type { Metadata } from "next";
import DemoApp from "./DemoApp";

export const metadata: Metadata = {
  title: "Demo | LabTrail",
  description: "Look around LabTrail with made-up people and lab results. No account needed.",
};

export default function DemoPage() {
  return <DemoApp />;
}
