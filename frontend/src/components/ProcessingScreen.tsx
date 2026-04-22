import { AnimatePresence, motion } from "framer-motion";
import { Check, Loader2 } from "lucide-react";

export type PipelineStep = {
  id: string;
  label: string;
  status: "pending" | "running" | "done";
};

type Props = {
  steps: PipelineStep[];
  progress: number;
  cnicSrc: string;
  selfieSrc: string;
};

export function ProcessingScreen({ steps, progress, cnicSrc, selfieSrc }: Props) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -20 }}
      transition={{ duration: 0.5 }}
      className="grid gap-8 lg:grid-cols-[1fr_1.2fr]"
    >
      <div className="grid grid-cols-2 gap-4">
        {[
          { src: cnicSrc, label: "ID Document" },
          { src: selfieSrc, label: "Selfie" },
        ].map((panel, index) => (
          <div
            key={index}
            className="glass neon-border relative aspect-[3/4] overflow-hidden rounded-2xl"
          >
            <img src={panel.src} className="absolute inset-0 size-full object-cover" alt={panel.label} />
            <div className="absolute inset-0 bg-gradient-to-b from-transparent via-transparent to-background/80" />
            <div className="scan-line" />
            {[
              "top-3 left-3 border-l-2 border-t-2",
              "top-3 right-3 border-r-2 border-t-2",
              "bottom-3 left-3 border-b-2 border-l-2",
              "bottom-3 right-3 border-b-2 border-r-2",
            ].map((className, cornerIndex) => (
              <div
                key={cornerIndex}
                className={`absolute size-6 ${className}`}
                style={{ borderColor: "hsl(199 100% 70% / 0.9)" }}
              />
            ))}
            <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between text-xs">
              <span className="text-muted-foreground uppercase tracking-[0.2em]">{panel.label}</span>
              <span className="font-mono text-primary text-glow-cyan">SCAN</span>
            </div>
          </div>
        ))}
      </div>

      <div className="glass neon-border rounded-2xl p-8">
        <div className="mb-6 flex items-center justify-between">
          <div>
            <div className="text-xs uppercase tracking-[0.3em] text-muted-foreground">
              Backend Pipeline | Identity Match
            </div>
            <h2 className="mt-1 text-3xl font-bold neon-text">
              Verifying Identity<span className="caret">_</span>
            </h2>
          </div>
          <div className="font-mono text-2xl tabular-nums text-glow-cyan text-primary">
            {progress.toFixed(0)}%
          </div>
        </div>

        <div className="relative h-2 overflow-hidden rounded-full bg-muted">
          <motion.div
            className="absolute inset-y-0 left-0 rounded-full"
            style={{
              background: "linear-gradient(90deg, hsl(199 100% 60%), hsl(270 80% 65%))",
              boxShadow: "0 0 20px hsl(199 100% 60% / 0.7)",
            }}
            animate={{ width: `${progress}%` }}
            transition={{ duration: 0.3 }}
          />
        </div>

        <ul className="mt-8 space-y-4">
          <AnimatePresence>
            {steps.map((step, index) => (
              <motion.li
                key={step.id}
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: index * 0.05 }}
                className="flex items-center gap-4"
              >
                <div
                  className="relative flex size-9 items-center justify-center rounded-full border transition-all"
                  style={{
                    borderColor:
                      step.status === "done"
                        ? "hsl(142 80% 55% / 0.6)"
                        : step.status === "running"
                          ? "hsl(199 100% 60% / 0.6)"
                          : "hsl(232 30% 25%)",
                    background:
                      step.status === "done"
                        ? "hsl(142 80% 55% / 0.15)"
                        : step.status === "running"
                          ? "hsl(199 100% 60% / 0.15)"
                          : "transparent",
                    boxShadow:
                      step.status === "running"
                        ? "0 0 18px hsl(199 100% 60% / 0.5)"
                        : step.status === "done"
                          ? "0 0 18px hsl(142 80% 55% / 0.4)"
                          : undefined,
                  }}
                >
                  {step.status === "done" ? (
                    <Check className="size-4 text-[hsl(142_80%_60%)]" />
                  ) : step.status === "running" ? (
                    <Loader2 className="size-4 animate-spin text-primary" />
                  ) : (
                    <span className="size-1.5 rounded-full bg-muted-foreground" />
                  )}
                </div>
                <div className="flex-1">
                  <div
                    className={`text-sm font-medium ${
                      step.status === "pending" ? "text-muted-foreground" : "text-foreground"
                    }`}
                  >
                    {step.label}
                  </div>
                  <div className="mt-0.5 text-[10px] uppercase tracking-[0.25em] text-muted-foreground/70">
                    {step.status === "done"
                      ? "Complete"
                      : step.status === "running"
                        ? "Processing..."
                        : "Queued"}
                  </div>
                </div>
                {step.status === "running" && (
                  <motion.div
                    className="font-mono text-[10px] text-primary"
                    animate={{ opacity: [0.4, 1, 0.4] }}
                    transition={{ duration: 1.4, repeat: Infinity }}
                  >
                    ...
                  </motion.div>
                )}
              </motion.li>
            ))}
          </AnimatePresence>
        </ul>
      </div>
    </motion.div>
  );
}
