import Brand from "../Brand";
import type { Metadata } from "next";
import Link from "next/link";
import BackLink from "./BackLink";

export const metadata: Metadata = {
  title: "Privacy and data | LabTrail",
  description:
    "What LabTrail stores, who processes it, and how to download or delete it.",
};

/** Plain statement of what happens to an uploaded report. Linked from sign-in and the upload form. */
export default function PrivacyPage() {
  return (
    <>
      <header className="border-b">
        <div className="mx-auto flex h-14 max-w-3xl items-center px-6">
          <Link href="/dashboard">
            <Brand />
          </Link>
        </div>
      </header>
      <main className="mx-auto max-w-3xl px-6 py-10 text-[15px] leading-relaxed [&_h2]:mt-8 [&_h2]:mb-2 [&_h2]:text-lg [&_h2]:font-semibold [&_li]:mt-2 [&_p]:text-muted-foreground [&_ul]:list-disc [&_ul]:pl-5 [&_ul]:text-muted-foreground [&_strong]:text-foreground">
        <BackLink />
        <h1 className="mt-4 text-3xl font-semibold tracking-tight">Privacy and your data</h1>
        <p className="mt-1 text-sm">Last updated 3 December 2026</p>

        <h2>Not medical advice</h2>
        <p>
          This app reads lab reports and explains them in plain language. It can
          make mistakes, and it does not diagnose or treat anything. Check every
          result and every decision with a doctor.
        </p>

        <h2>What is stored</h2>
        <ul>
          <li>Your account: email, display name and sign-in times.</li>
          <li>
            The people you add (name, relationship, optional date of birth) and
            the studies you create.
          </li>
          <li>
            For each report: its file name, date and lab, and every test result
            read from it. The PDF itself is not kept after it is read.
          </li>
          <li>
            A cache of what the AI read from each of your reports, so
            re-uploading the same file is fast. It is yours alone, and deleting
            any report, study or person clears it.
          </li>
        </ul>

        <h2>Who processes it</h2>
        <ul>
          <li>
            <strong>Groq</strong> and <strong>Google</strong> (Gemini and Gemma)
            read the text of each uploaded report. The app uses their free tiers
            and tries Groq first. Groq says it does not train on what is sent
            through its API. Under Google&apos;s free tier, Google may use what is
            sent to improve its products and humans may review it.
          </li>
          <li>
            Assistant questions, with the results they are about, go to Groq
            first. A question too long for Groq&apos;s free tier goes to{" "}
            <strong>OpenRouter</strong>, which passes it to Baidu&apos;s ERNIE
            model, and then to Google. Free models on OpenRouter may log what is
            sent and use it to improve their products.
          </li>
          <li>
            Do not upload reports or ask questions you are not comfortable sharing
            on those terms.
          </li>
          <li>
            <strong>Neon</strong> (Postgres) stores the data listed above.
          </li>
          <li>
            <strong>Firebase Authentication</strong> handles sign-in.
          </li>
          <li>
            <strong>Hugging Face</strong> runs the server that reads reports;{" "}
            <strong>Vercel</strong> serves this website.
          </li>
        </ul>

        <h2>Reports for family members</h2>
        <p>
          Upload someone else&apos;s report only with their permission, or as
          their carer.
        </p>

        <h2>Download or delete</h2>
        <p>
          Under <strong>Account and data</strong> in the account menu, you can download
          everything stored about you as one file, or delete your account.
          Deleting removes every report, result, study, profile, saved analysis
          and cached reading, and your sign-in, at once. It cannot be undone.
        </p>
      </main>
    </>
  );
}
