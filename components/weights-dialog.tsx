"use client";

import { useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  HardDrive,
  Loader2,
  RefreshCw,
  Upload,
} from "lucide-react";

import {
  DEFAULT_MODEL_URL,
  loadBundledModel,
  loadModelFromBuffer,
} from "@/lib/yolo-onnx";
import type { ModelStatus } from "@/lib/types";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Separator } from "@/components/ui/separator";

interface WeightsDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  modelStatus: ModelStatus;
  onStatusUpdate: (next: ModelStatus) => void;
}

export function WeightsDialog({
  open,
  onOpenChange,
  modelStatus,
  onStatusUpdate,
}: WeightsDialogProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<{
    type: "error" | "success";
    message: string;
  } | null>(null);

  async function handleFileSelect(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".onnx")) {
      setFeedback({
        type: "error",
        message: "Select a YOLOv8n-seg .onnx model file.",
      });
      return;
    }

    setBusy(true);
    setFeedback(null);
    try {
      const buffer = await file.arrayBuffer();
      const updated = await loadModelFromBuffer(buffer, {
        name: file.name,
        source: "uploaded",
      });
      onStatusUpdate(updated);
      setFeedback({
        type: "success",
        message: `Loaded ${file.name} (${updated.sizeMb ?? "?"} MB) via ONNX Runtime ${updated.provider}.`,
      });
    } catch (err) {
      setFeedback({
        type: "error",
        message: err instanceof Error ? err.message : "Failed to load ONNX file.",
      });
    } finally {
      setBusy(false);
    }
  }

  async function handleReloadBundled() {
    setBusy(true);
    setFeedback(null);
    try {
      const updated = await loadBundledModel(DEFAULT_MODEL_URL);
      onStatusUpdate(updated);
      if (updated.loaded) {
        setFeedback({
          type: "success",
          message: `Loaded bundled model from ${DEFAULT_MODEL_URL} (${updated.sizeMb ?? "?"} MB).`,
        });
      } else {
        setFeedback({
          type: "error",
          message: updated.error ?? "Bundled model not found in public/models/best.onnx.",
        });
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>ONNX Model Configuration</DialogTitle>
          <DialogDescription>
            Runs YOLOv8n-seg inference directly in the browser with ONNX Runtime Web.
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 rounded-lg border bg-muted/40 p-3 text-xs">
            <div>
              <p className="text-muted-foreground">Execution Runtime</p>
              <p className="mt-0.5 font-mono font-medium">
                ONNX Runtime Web ({modelStatus.provider})
              </p>
            </div>
            <div>
              <p className="text-muted-foreground">Model Status</p>
              <div className="mt-1">
                <Badge variant={modelStatus.loaded ? "secondary" : "outline"}>
                  {modelStatus.loaded ? "Loaded" : "Not Loaded"}
                </Badge>
              </div>
            </div>
            <div>
              <p className="text-muted-foreground">Default Path</p>
              <p className="mt-0.5 font-mono">public/models/best.onnx</p>
            </div>
            <div>
              <p className="text-muted-foreground">Active Weights</p>
              <p className="mt-0.5 font-mono">
                {modelStatus.loaded
                  ? `${modelStatus.modelName} · ${modelStatus.sizeMb ?? "-"} MB`
                  : "None"}
              </p>
            </div>
          </div>

          {!modelStatus.loaded && (
            <Alert>
              <HardDrive />
              <AlertTitle>ONNX model file required</AlertTitle>
              <AlertDescription>
                Export <code className="font-mono text-xs">best.pt</code> from{" "}
                <code className="font-mono text-xs">notebook/pulmo_lens.ipynb</code> to{" "}
                <code className="font-mono text-xs">best.onnx</code>, then place it in{" "}
                <code className="font-mono text-xs">public/models/best.onnx</code> or
                load it directly from your device below.
              </AlertDescription>
            </Alert>
          )}

          {feedback && (
            <Alert variant={feedback.type === "error" ? "destructive" : "default"}>
              {feedback.type === "error" ? <AlertCircle /> : <CheckCircle2 />}
              <AlertTitle>
                {feedback.type === "error" ? "Load failed" : "Model ready"}
              </AlertTitle>
              <AlertDescription>{feedback.message}</AlertDescription>
            </Alert>
          )}

          <Separator />

          <div className="flex flex-wrap items-center gap-2.5">
            <input
              ref={fileInputRef}
              type="file"
              accept=".onnx"
              className="hidden"
              onChange={handleFileSelect}
            />
            <Button
              type="button"
              size="lg"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
            >
              {busy ? (
                <Loader2 className="animate-spin" data-icon="inline-start" />
              ) : (
                <Upload data-icon="inline-start" />
              )}
              Load .onnx File
            </Button>
            <Button
              type="button"
              size="lg"
              variant="outline"
              disabled={busy}
              onClick={() => void handleReloadBundled()}
            >
              <RefreshCw data-icon="inline-start" />
              Check Bundled Model
            </Button>
          </div>
        </div>

        <DialogFooter showCloseButton />
      </DialogContent>
    </Dialog>
  );
}
