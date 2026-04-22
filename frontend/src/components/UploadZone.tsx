import { useCallback, useRef, useState, type DragEvent } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Image as ImageIcon, Upload, X } from "lucide-react";
import { fileToDataUrl } from "@/lib/face";

type Props = {
  label: string;
  hint: string;
  accent: "cyan" | "purple";
  value: string | null;
  onChange: (dataUrl: string | null) => void;
};

export function UploadZone({ label, hint, accent, value, onChange }: Props) {
  const [drag, setDrag] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    async (file: File | null | undefined) => {
      if (!file || !file.type.startsWith("image/")) return;
      const url = await fileToDataUrl(file);
      onChange(url);
    },
    [onChange],
  );

  const onDrop = useCallback(
    async (event: DragEvent) => {
      event.preventDefault();
      setDrag(false);
      await handleFile(event.dataTransfer.files?.[0]);
    },
    [handleFile],
  );

  const accentColor = accent === "cyan" ? "199 100% 60%" : "270 80% 65%";

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <div>
          <div className="text-xs uppercase tracking-[0.2em] text-muted-foreground">{hint}</div>
          <div className="text-lg font-semibold text-foreground">{label}</div>
        </div>
        {value && (
          <button
            onClick={() => onChange(null)}
            className="flex items-center gap-1 text-xs text-muted-foreground transition-colors hover:text-foreground"
          >
            <X className="size-3.5" /> Clear
          </button>
        )}
      </div>

      <motion.div
        onDragOver={(event) => {
          event.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
        onClick={() => inputRef.current?.click()}
        className="glass neon-border relative aspect-[4/3] cursor-pointer overflow-hidden rounded-2xl transition-all duration-300"
        style={{
          boxShadow: drag
            ? `0 0 0 2px hsl(${accentColor} / 0.6), 0 0 40px hsl(${accentColor} / 0.4)`
            : undefined,
        }}
        whileHover={{ scale: 1.01 }}
        whileTap={{ scale: 0.99 }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(event) => void handleFile(event.target.files?.[0])}
        />

        <AnimatePresence mode="wait">
          {value ? (
            <motion.div
              key="preview"
              initial={{ opacity: 0, scale: 1.05 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0"
            >
              <img src={value} alt={label} className="absolute inset-0 size-full object-cover" />
              <div className="absolute inset-0 bg-gradient-to-t from-background/90 via-background/0 to-background/30" />
              <div className="absolute bottom-3 left-3 flex items-center gap-2 rounded-full bg-background/60 px-3 py-1.5 text-xs text-foreground backdrop-blur-md">
                <span
                  className="size-1.5 rounded-full"
                  style={{
                    background: `hsl(${accentColor})`,
                    boxShadow: `0 0 10px hsl(${accentColor})`,
                  }}
                />
                Uploaded
              </div>
            </motion.div>
          ) : (
            <motion.div
              key="empty"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="absolute inset-0 flex flex-col items-center justify-center gap-3 px-6 text-center"
            >
              <motion.div
                animate={{ y: drag ? -4 : 0, scale: drag ? 1.06 : 1 }}
                className="relative flex size-14 items-center justify-center rounded-2xl"
                style={{
                  background: `linear-gradient(135deg, hsl(${accentColor} / 0.25), hsl(${accentColor} / 0.05))`,
                  border: `1px solid hsl(${accentColor} / 0.3)`,
                  boxShadow: `0 0 30px hsl(${accentColor} / 0.25)`,
                }}
              >
                <Upload className="size-6" style={{ color: `hsl(${accentColor})` }} />
              </motion.div>
              <div>
                <div className="text-sm font-medium text-foreground">
                  {drag ? "Release to upload" : "Drag and drop or click to select"}
                </div>
                <div className="mt-1 flex items-center justify-center gap-1.5 text-xs text-muted-foreground">
                  <ImageIcon className="size-3" />
                  JPG | PNG | WebP - sent only when verification starts
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>
    </div>
  );
}
