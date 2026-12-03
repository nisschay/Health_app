"use client";
import { useState } from "react";
import { MoreHorizontal, Trash2, Pencil } from "lucide-react";
import { deleteStudy, renameStudy } from "@/lib/api";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";

export default function StudyActions({
  id,
  title,
  count,
  run,
  deleted,
  renamed,
}: {
  id: string;
  title: string;
  count: number;
  run: <T>(f: () => Promise<T>) => Promise<T>;
  deleted: () => Promise<void>;
  renamed: () => Promise<void>;
}) {
  const [dialog, setDialog] = useState<"rename" | "delete" | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [name, setName] = useState(title);
  const open = (d: "rename" | "delete") => {
    setError("");
    setName(title);
    setDialog(d);
  };
  return (
    <>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="ghost" size="icon" aria-label="Study actions">
            <MoreHorizontal />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end">
          <DropdownMenuItem onSelect={() => open("rename")}>
            <Pencil />
            Rename study
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem variant="destructive" onSelect={() => open("delete")}>
            <Trash2 />
            Delete study
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      <Dialog open={dialog !== null} onOpenChange={(o) => !o && !busy && setDialog(null)}>
        <DialogContent>
          {dialog === "rename" ? (
            <form
              className="grid gap-4"
              onSubmit={async (e) => {
                e.preventDefault();
                const next = name.trim();
                if (!next || next === title) return setDialog(null);
                setBusy(true);
                try {
                  await run(() => renameStudy(id, next));
                  await renamed();
                  setDialog(null);
                } catch (err) {
                  setError(err instanceof Error ? err.message : "Could not rename study.");
                } finally {
                  setBusy(false);
                }
              }}
            >
              <DialogHeader>
                <DialogTitle>Rename study</DialogTitle>
              </DialogHeader>
              <div className="grid gap-2">
                <Label htmlFor="study-name">Name</Label>
                <Input id="study-name" value={name} maxLength={60} autoFocus required onChange={(e) => setName(e.target.value)} />
              </div>
              {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
              <DialogFooter>
                <Button type="button" variant="outline" disabled={busy} onClick={() => setDialog(null)}>
                  Cancel
                </Button>
                <Button type="submit" disabled={busy}>
                  {busy ? "Saving..." : "Save"}
                </Button>
              </DialogFooter>
            </form>
          ) : (
            <>
              <DialogHeader>
                <DialogTitle>Delete {title}?</DialogTitle>
                <DialogDescription>
                  This removes this study, its {count} reports and all results in those reports. The person and their
                  other studies stay. This cannot be undone.
                </DialogDescription>
              </DialogHeader>
              {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
              <DialogFooter>
                <Button variant="outline" autoFocus disabled={busy} onClick={() => setDialog(null)}>
                  Cancel
                </Button>
                <Button
                  variant="destructive"
                  disabled={busy}
                  onClick={async () => {
                    setBusy(true);
                    try {
                      await run(() => deleteStudy(id));
                      setDialog(null);
                      await deleted();
                    } catch (e) {
                      setError(e instanceof Error ? e.message : "Could not delete study.");
                    } finally {
                      setBusy(false);
                    }
                  }}
                >
                  {busy ? "Deleting..." : "Delete study"}
                </Button>
              </DialogFooter>
            </>
          )}
        </DialogContent>
      </Dialog>
    </>
  );
}
