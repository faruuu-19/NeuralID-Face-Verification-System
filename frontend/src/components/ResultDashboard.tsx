import type { ComponentType, CSSProperties } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  Aperture,
  Brain,
  CheckCircle2,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Sun,
  XCircle,
} from "lucide-react";
import { CircularMeter } from "./CircularMeter";
import type { DetectionResult } from "@/lib/face";

type Props = {
  score: number;
  scoreLabel: string;
  rawSimilarity: number;
  distance: number;
  confidence: number;
  threshold: number;
  onThresholdChange: (value: number) => void;
  cnic: { src: string; detection: DetectionResult };
  selfie: { src: string; detection: DetectionResult };
  model: "FaceNet" | "ArcFace";
  onModelChange: (model: "FaceNet" | "ArcFace") => void;
  onReset: () => void;
};

export function ResultDashboard({
  score,
  scoreLabel,
  rawSimilarity,
  distance,
  confidence,
  threshold,
  onThresholdChange,
  cnic,
  selfie,
  model,
  onModelChange,
  onReset,
}: Props) {
  const verified = score >= threshold;

  const risk =
    confidence >= 0.9
      ? { label: "Low Risk", color: "175 41% 50%", icon: ShieldCheck }
      : confidence >= 0.7
        ? { label: "Medium Risk", color: "40 58% 50%", icon: ShieldAlert }
        : { label: "High Risk", color: "16 47% 55%", icon: ShieldAlert };

  const explanations = generateExplanation({
    score,
    threshold,
    verified,
    confidence,
    rawSimilarity,
  });

  const RiskIcon = risk.icon;

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
      className="grid grid-cols-12 gap-6"
    >
      <motion.div
        initial={{ opacity: 0, scale: 0.96 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.05, type: "spring", stiffness: 180, damping: 18 }}
        className={`col-span-12 flex items-center gap-5 rounded-2xl p-6 glass-strong neon-border ${
          verified ? "pulse-ring-green" : "pulse-ring-red"
        }`}
      >
        <div
          className={`flex size-16 items-center justify-center rounded-2xl ${
            verified ? "glow-green" : "glow-red"
          }`}
          style={{
            background: verified
              ? "linear-gradient(135deg, hsl(173 53% 78% / 0.55), hsl(175 41% 65% / 0.25))"
              : "linear-gradient(135deg, hsl(16 47% 70% / 0.45), hsl(339 76% 80% / 0.25))",
            border: verified
              ? "1px solid hsl(175 41% 55% / 0.5)"
              : "1px solid hsl(16 47% 60% / 0.5)",
          }}
        >
          {verified ? (
            <CheckCircle2 className="size-9 text-[hsl(175_41%_38%)]" />
          ) : (
            <XCircle className="size-9 text-[hsl(16_47%_45%)]" />
          )}
        </div>
        <div className="min-w-0 flex-1">
          <div className="text-xs uppercase tracking-[0.3em] text-muted-foreground">
            Verification Result
          </div>
          <div
            className={`mt-1 text-3xl font-bold ${
              verified
                ? "text-[hsl(175_41%_38%)] text-glow-green"
                : "text-[hsl(16_47%_42%)] text-glow-red"
            }`}
          >
            {verified ? "IDENTITY VERIFIED" : "VERIFICATION FAILED"}
          </div>
          <div className="mt-1 text-sm text-muted-foreground">
            {verified
              ? "The backend score cleared the configured decision threshold."
              : "The backend score stayed below the configured decision threshold."}
          </div>
        </div>
        <div className="flex items-center gap-3">
          <RiskBadge risk={risk} icon={RiskIcon} />
          <button
            onClick={onReset}
            className="glass flex items-center gap-2 rounded-full px-4 py-2 text-sm transition-colors hover:bg-[hsl(339_60%_94%)]"
          >
            <RotateCcw className="size-3.5" />
            New Check
          </button>
        </div>
      </motion.div>

      <div className="col-span-12 flex flex-col items-center justify-center rounded-2xl p-6 glass neon-border lg:col-span-5">
        <CircularMeter
          value={score}
          status={verified ? "verified" : "rejected"}
          label={scoreLabel}
        />
        <div className="mt-4 flex items-center gap-2 font-mono text-xs text-muted-foreground">
          <Activity className="size-3.5" />
          Cosine: <span className="text-foreground">{rawSimilarity.toFixed(4)}</span>
          <span className="opacity-50">|</span>
          Distance: <span className="text-foreground">{distance.toFixed(4)}</span>
          <span className="opacity-50">|</span>
          Threshold: <span className="text-foreground">{threshold.toFixed(1)}%</span>
        </div>
      </div>

      <div className="col-span-12 rounded-2xl p-6 glass neon-border lg:col-span-7">
        <div className="flex items-center gap-2 text-xs uppercase tracking-[0.3em] text-muted-foreground">
          <Brain className="size-3.5 text-primary" />
          Score Explanation
        </div>
        <div className="mt-4 space-y-3">
          {explanations.map((item, index) => (
            <motion.div
              key={index}
              initial={{ opacity: 0, x: -8 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: 0.15 + index * 0.08 }}
              className="rounded-xl border border-[hsl(339_40%_88%)] bg-[hsl(336_60%_97%)] p-3"
            >
              <div className="flex items-start gap-3">
                <item.icon className="mt-0.5 size-4" style={{ color: `hsl(${item.color})` }} />
                <div>
                  <div className="text-sm text-foreground">{item.title}</div>
                  <div className="mt-0.5 text-xs text-muted-foreground">{item.body}</div>
                </div>
              </div>
            </motion.div>
          ))}
        </div>

        <div className="mt-6 grid grid-cols-3 gap-3">
          <Metric
            label="Confidence"
            value={`${(confidence * 100).toFixed(1)}%`}
            accent="rose"
          />
          <Metric label="Cosine" value={rawSimilarity.toFixed(4)} accent="lavender" />
          <Metric label="Distance" value={distance.toFixed(4)} accent="mint" />
        </div>
      </div>

      <div className="col-span-12 rounded-2xl p-6 glass neon-border">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <div className="text-xs uppercase tracking-[0.3em] text-muted-foreground">
              Decision Threshold
            </div>
            <div className="mt-1 text-lg font-semibold">
              Live tuning | Result re-evaluates instantly
            </div>
          </div>
          <div className="neon-text font-mono text-3xl tabular-nums">{threshold.toFixed(1)}%</div>
        </div>
        <input
          type="range"
          min={20}
          max={95}
          step={0.5}
          value={threshold}
          onChange={(event) => onThresholdChange(Number(event.target.value))}
          className="neon-slider w-full"
        />
        <div className="mt-2 flex justify-between text-[10px] uppercase tracking-[0.25em] text-muted-foreground">
          <span>Permissive</span>
          <span>Balanced</span>
          <span>Strict</span>
        </div>

        <div className="mt-6 flex items-center gap-3">
          <span className="text-xs uppercase tracking-[0.25em] text-muted-foreground">
            Embedding Model
          </span>
          <div className="ml-auto flex rounded-full p-1 glass">
            {(["FaceNet", "ArcFace"] as const).map((option) => (
              <button
                key={option}
                onClick={() => onModelChange(option)}
                className={`rounded-full px-4 py-1.5 text-xs font-medium transition-all ${
                  model === option
                    ? "text-primary-foreground"
                    : "text-muted-foreground hover:text-foreground"
                }`}
                style={
                  model === option
                    ? {
                        background:
                          "linear-gradient(135deg, hsl(339 76% 70%), hsl(274 50% 78%))",
                        boxShadow: "0 0 18px hsl(339 76% 75% / 0.5)",
                        color: "hsl(322 41% 15%)",
                      }
                    : undefined
                }
              >
                {option}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="col-span-12 rounded-2xl p-6 glass neon-border">
        <div className="mb-4 flex items-center gap-2 text-xs uppercase tracking-[0.3em] text-muted-foreground">
          <Sparkles className="size-3.5 text-primary" />
          Detected Faces | Side-by-Side
        </div>
        <div className="grid gap-6 md:grid-cols-2">
          <FaceCard label="ID Document" detection={cnic.detection} src={cnic.src} accent="rose" />
          <FaceCard label="Selfie" detection={selfie.detection} src={selfie.src} accent="lavender" />
        </div>
      </div>
    </motion.div>
  );
}

function RiskBadge({
  risk,
  icon: Icon,
}: {
  risk: { label: string; color: string };
  icon: ComponentType<{ className?: string }>;
}) {
  return (
    <div
      className="flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-medium"
      style={{
        background: `hsl(${risk.color} / 0.15)`,
        border: `1px solid hsl(${risk.color} / 0.4)`,
        color: `hsl(${risk.color})`,
        boxShadow: `0 0 16px hsl(${risk.color} / 0.25)`,
      }}
    >
      <Icon className="size-3.5" />
      {risk.label}
    </div>
  );
}

function Metric({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent: "rose" | "lavender" | "mint";
}) {
  const colorMap = {
    rose: "339 76% 70%",
    lavender: "274 50% 78%",
    mint: "175 41% 55%",
  } as const;

  const color = colorMap[accent];

  return (
    <div
      className="rounded-xl border p-3"
      style={{
        background: `linear-gradient(135deg, hsl(${color} / 0.10), hsl(${color} / 0.02))`,
        borderColor: `hsl(${color} / 0.2)`,
      }}
    >
      <div className="text-[10px] uppercase tracking-[0.2em] text-muted-foreground">{label}</div>
      <div
        className="mt-1 font-mono text-xl tabular-nums"
        style={{ color: `hsl(${color})`, textShadow: `0 0 14px hsl(${color} / 0.5)` }}
      >
        {value}
      </div>
    </div>
  );
}

function FaceCard({
  label,
  detection,
  src,
  accent,
}: {
  label: string;
  detection: DetectionResult;
  src: string;
  accent: "rose" | "lavender";
}) {
  const color = accent === "rose" ? "339 76% 70%" : "270 80% 65%";

  return (
    <div className="overflow-hidden rounded-2xl border" style={{ borderColor: `hsl(${color} / 0.25)` }}>
      <div className="flex items-center justify-between border-b border-white/5 px-4 py-3">
        <span className="text-xs uppercase tracking-[0.25em] text-muted-foreground">{label}</span>
        <span
          className="rounded-full px-2 py-0.5 font-mono text-[10px]"
          style={{
            background: `hsl(${color} / 0.15)`,
            color: `hsl(${color})`,
            border: `1px solid hsl(${color} / 0.3)`,
          }}
        >
          FACE DETECTED
        </span>
      </div>
      <div className="grid grid-cols-[1fr_auto] items-center gap-4 p-4">
        <div className="relative aspect-square overflow-hidden rounded-xl bg-black/30">
          <img src={src} alt={label} className="absolute inset-0 size-full object-cover" />
        </div>
        <div className="flex flex-col items-center gap-2">
          <div
            className="relative size-28 overflow-hidden rounded-xl"
            style={{
              boxShadow: `0 0 28px hsl(${color} / 0.4)`,
              border: `1px solid hsl(${color} / 0.5)`,
            }}
          >
            <img
              src={detection.croppedDataUrl || src}
              alt="cropped face"
              className="size-full object-cover"
            />
          </div>
          <span className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
            Detected crop
          </span>
        </div>
      </div>
    </div>
  );
}

function generateExplanation({
  score,
  threshold,
  verified,
  confidence,
  rawSimilarity,
}: {
  score: number;
  threshold: number;
  verified: boolean;
  confidence: number;
  rawSimilarity: number;
}) {
  const items: Array<{
    icon: ComponentType<{ className?: string; style?: CSSProperties }>;
    color: string;
    title: string;
    body: string;
  }> = [];

  items.push(
    verified
      ? {
          icon: CheckCircle2,
          color: "142 80% 60%",
          title: "Backend score cleared the threshold",
          body: `Returned score ${score.toFixed(1)}% is above the configured ${threshold.toFixed(1)}% decision boundary.`,
        }
      : {
          icon: XCircle,
          color: "0 90% 65%",
          title: "Backend score stayed below the threshold",
          body: `Returned score ${score.toFixed(1)}% did not reach the configured ${threshold.toFixed(1)}% decision boundary.`,
        },
  );

  if (Math.abs(score - threshold) <= 5) {
    items.push({
      icon: Aperture,
      color: "270 80% 70%",
      title: "Borderline verification",
      body: "The decision margin is narrow, so small threshold changes can flip the verdict.",
    });
  }

  if (confidence >= 0.9) {
    items.push({
      icon: ShieldCheck,
      color: "175 41% 55%",
      title: "High confidence decision",
      body: "The verifier reported a strong margin for the selected model and detector.",
    });
  } else if (confidence < 0.7) {
    items.push({
      icon: Sun,
      color: "40 58% 58%",
      title: "Lower confidence result",
      body: "Retaking cleaner images can improve the stability of the backend score.",
    });
  }

  if (items.length < 3) {
    items.push({
      icon: Activity,
      color: "199 100% 60%",
      title: "Raw cosine signal available",
      body: `The underlying cosine similarity for this pair was ${rawSimilarity.toFixed(4)}.`,
    });
  }

  return items;
}
