import { Activity } from "lucide-react";

/** The one LabTrail logo: mark plus name. */
export default function Brand() {
  return (
    <span className="flex items-center gap-2 font-semibold tracking-tight">
      <span
        className="flex size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground"
        aria-hidden="true"
      >
        <Activity className="size-4" />
      </span>
      <span>LabTrail</span>
    </span>
  );
}
