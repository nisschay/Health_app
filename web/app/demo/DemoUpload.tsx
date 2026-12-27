import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader } from "@/components/ui/card";

/** The demo stores nothing and reads no files; this says what would happen with an account. */
export default function DemoUpload() {
  return (
    <Card className="mx-auto w-full max-w-2xl">
      <CardHeader>
        <h1 tabIndex={-1} className="text-xl font-semibold tracking-tight outline-none">
          The demo does not read files
        </h1>
        <CardDescription>With a free account, adding reports works like this:</CardDescription>
      </CardHeader>
      <CardContent>
        <ol className="grid list-decimal gap-2 pl-5 text-sm">
          <li>Choose who the reports are for: yourself, a parent, anyone you look after.</li>
          <li>Drop in the PDFs the lab sent you, up to 20 at a time.</li>
          <li>
            LabTrail reads every result, matches test names between labs, and checks that each value is really printed in
            the report.
          </li>
          <li>Each test joins its own history, compared with the range that lab printed.</li>
        </ol>
      </CardContent>
      <CardFooter className="flex-wrap gap-2">
        <Button asChild>
          <a href="/login?mode=register">Create a free account</a>
        </Button>
        <Button variant="outline" asChild>
          <a href="/demo">Back to the demo</a>
        </Button>
      </CardFooter>
    </Card>
  );
}
