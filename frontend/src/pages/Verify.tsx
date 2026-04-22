import { useCallback, useMemo, useState, type ComponentType } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Cpu, Lock, ScanFace, ShieldCheck, Sparkles } from "lucide-react";
import { ProcessingScreen, type PipelineStep } from "@/components/ProcessingScreen";
import { ResultDashboard } from "@/components/ResultDashboard";
import { UploadZone } from "@/components/UploadZone";
import { scoreToPercent, verifyFaces, type VerificationResponse } from "@/lib/face";

type Stage = "upload" | "processing" | "result" | "error";

const PIPELINE: PipelineStep[] = [
  { id: "load", label: "Booting Python verification service", status: "pending" },
  { id: "prepare", label: "Preparing uploaded images", status: "pending" },
  { id: "detect", label: "Detecting faces", status: "pending" },
  { id: "embed", label: "Extracting deep embeddings", status: "pending" },
  { id: "compare", label: "Running SVM pair comparator", status: "pending" },
  { id: "decide", label: "Applying decision threshold", status: "pending" },
];

export function Verify() {
  const [stage, setStage] = useState<Stage>("upload");
  const [cnicSrc, setCnicSrc] = useState<string | null>(null);
  const [selfieSrc, setSelfieSrc] = useState<string | null>(null);

  const [pipeline, setPipeline] = useState<PipelineStep[]>(PIPELINE);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [verification, setVerification] = useState<VerificationResponse | null>(null);

  const [threshold, setThreshold] = useState(60);
  const [model, setModel] = useState<"FaceNet" | "ArcFace">("FaceNet");

  const score = useMemo(
    () => (verification ? scoreToPercent(verification.score) : 0),
    [verification],
  );

  const updateStep = useCallback(
    (id: string, status: PipelineStep["status"]) =>
      setPipeline((prev) => prev.map((step) => (step.id === id ? { ...step, status } : step))),
    [],
  );

  const animateProgress = useCallback((from: number, to: number, duration: number) => {
    return new Promise<void>((resolve) => {
      const start = performance.now();

      const animate = () => {
        const elapsed = performance.now() - start;
        const t = Math.min(1, elapsed / duration);
        setProgress(from + (to - from) * t);

        if (t < 1) {
          requestAnimationFrame(animate);
          return;
        }

        resolve();
      };

      requestAnimationFrame(animate);
    });
  }, []);

  const tick = useCallback(
    async (id: string, from: number, to: number, duration = 450) => {
      updateStep(id, "running");
      await animateProgress(from, to, duration);
      updateStep(id, "done");
    },
    [animateProgress, updateStep],
  );

  const runVerification = useCallback(
    async (selectedModel = model) => {
      if (!cnicSrc || !selfieSrc) return;

      setStage("processing");
      setError(null);
      setVerification(null);
      setProgress(0);
      setPipeline(PIPELINE.map((step) => ({ ...step, status: "pending" })));

      try {
        const verificationPromise = verifyFaces({
          cnicDataUrl: cnicSrc,
          selfieDataUrl: selfieSrc,
          model: selectedModel,
          threshold: threshold / 100,
        });

        await tick("load", 0, 12, 250);
        await tick("prepare", 12, 24, 250);

        updateStep("detect", "running");
        const result = await verificationPromise;

        if (!result.cnicDetection.detected && !result.selfieDetection.detected) {
          throw new Error(
            "No face was detected in either image. Try brighter, front-facing photos.",
          );
        }
        if (!result.cnicDetection.detected) {
          throw new Error("No face detected in the ID document. Try a clearer image.");
        }
        if (!result.selfieDetection.detected) {
          throw new Error("No face detected in the selfie. Try better lighting.");
        }

        setProgress(48);
        updateStep("detect", "done");

        await tick("embed", 48, 74, 420);
        await tick("compare", 74, 92, 320);
        await tick("decide", 92, 100, 240);

        setVerification(result);
        await new Promise((resolve) => setTimeout(resolve, 220));
        setStage("result");
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Verification failed unexpectedly.";
        setError(message);
        setStage("error");
      }
    },
    [cnicSrc, model, selfieSrc, threshold, tick, updateStep],
  );

  const handleModelChange = useCallback(
    (nextModel: "FaceNet" | "ArcFace") => {
      setModel(nextModel);

      if (cnicSrc && selfieSrc) {
        void runVerification(nextModel);
      }
    },
    [cnicSrc, runVerification, selfieSrc],
  );

  const reset = useCallback(() => {
    setStage("upload");
    setCnicSrc(null);
    setSelfieSrc(null);
    setVerification(null);
    setProgress(0);
    setError(null);
    setPipeline(PIPELINE.map((step) => ({ ...step, status: "pending" })));
  }, []);

  return (
    <div className="relative min-h-screen w-full">
      <Header />

      <main className="mx-auto max-w-7xl px-6 pb-24">
        <AnimatePresence mode="wait">
          {stage === "upload" && (
            <motion.section
              key="upload"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              transition={{ duration: 0.5 }}
            >
              <Hero />

              <div className="mt-10 grid gap-6 md:grid-cols-2">
                <UploadZone
                  label="National ID / CNIC"
                  hint="Step 01"
                  accent="cyan"
                  value={cnicSrc}
                  onChange={setCnicSrc}
                />
                <UploadZone
                  label="Live Selfie"
                  hint="Step 02"
                  accent="purple"
                  value={selfieSrc}
                  onChange={setSelfieSrc}
                />
              </div>

              <div className="mt-10 flex flex-col items-center gap-4">
                <motion.button
                  whileHover={{ scale: cnicSrc && selfieSrc ? 1.03 : 1 }}
                  whileTap={{ scale: 0.97 }}
                  disabled={!cnicSrc || !selfieSrc}
                  onClick={() => void runVerification()}
                  className="group relative flex items-center gap-3 rounded-full px-8 py-4 text-base font-semibold transition-all disabled:cursor-not-allowed disabled:opacity-40"
                  style={{
                    background:
                      "linear-gradient(135deg, hsl(199 100% 60%), hsl(270 80% 65%))",
                    boxShadow:
                      cnicSrc && selfieSrc
                        ? "0 0 30px hsl(199 100% 60% / 0.5), 0 0 60px hsl(270 80% 60% / 0.3)"
                        : "none",
                    color: "hsl(232 47% 5%)",
                  }}
                >
                  <ScanFace className="size-5" />
                  Run Verification
                  <span className="text-xs font-mono opacity-70">OK</span>
                </motion.button>
                <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <Lock className="size-3" />
                  Images are sent to the local Python verifier only when you run the check.
                </p>
              </div>

              <FeatureGrid />
            </motion.section>
          )}

          {stage === "processing" && cnicSrc && selfieSrc && (
            <motion.section
              key="processing"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="pt-8"
            >
              <ProcessingScreen
                steps={pipeline}
                progress={progress}
                cnicSrc={cnicSrc}
                selfieSrc={selfieSrc}
              />
            </motion.section>
          )}

          {stage === "result" &&
            verification &&
            cnicSrc &&
            selfieSrc &&
            verification.cnicDetection.croppedDataUrl &&
            verification.selfieDetection.croppedDataUrl && (
              <motion.section key="result" className="pt-4">
                <ResultDashboard
                  score={score}
                  scoreLabel={verification.scoreLabel}
                  rawSimilarity={verification.similarity}
                  distance={verification.distance}
                  confidence={verification.confidence}
                  threshold={threshold}
                  onThresholdChange={setThreshold}
                  cnic={{
                    src: cnicSrc,
                    detection: verification.cnicDetection,
                  }}
                  selfie={{
                    src: selfieSrc,
                    detection: verification.selfieDetection,
                  }}
                  model={model}
                  onModelChange={handleModelChange}
                  onReset={reset}
                />
              </motion.section>
            )}

          {stage === "error" && (
            <motion.section
              key="error"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="mx-auto mt-12 max-w-xl rounded-2xl p-8 text-center glass neon-border"
            >
              <div className="mx-auto flex size-14 items-center justify-center rounded-2xl border border-[hsl(0_90%_60%/0.4)] bg-[hsl(0_90%_60%/0.15)] glow-red">
                <Sparkles className="size-6 text-[hsl(0_90%_70%)]" />
              </div>
              <h3 className="mt-4 text-xl font-semibold">Could not complete verification</h3>
              <p className="mt-2 text-sm text-muted-foreground">{error}</p>
              <button
                onClick={reset}
                className="mt-6 rounded-full px-6 py-2.5 text-sm font-medium transition-colors glass hover:bg-white/5"
              >
                Try Again
              </button>
            </motion.section>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}

function Header() {
  return (
    <header className="mx-auto flex max-w-7xl items-center justify-between px-6 pb-6 pt-8">
      <div className="flex items-center gap-3">
        <div className="relative flex size-10 items-center justify-center rounded-xl glass neon-border">
          <ScanFace className="size-5 text-primary text-glow-cyan" />
          <div className="absolute -right-0.5 -top-0.5 size-2 rounded-full bg-[hsl(142_80%_55%)] glow-green" />
        </div>
        <div>
          <div className="font-semibold tracking-tight">NeuralID</div>
          <div className="text-[10px] uppercase tracking-[0.3em] text-muted-foreground">
            Face Verification System
          </div>
        </div>
      </div>
      <div className="hidden items-center gap-3 sm:flex">
        <Pill icon={Cpu} label="Python Backend" />
        <Pill icon={ShieldCheck} label="SVM Comparator" accent />
      </div>
    </header>
  );
}

function Pill({
  icon: Icon,
  label,
  accent = false,
}: {
  icon: ComponentType<{ className?: string }>;
  label: string;
  accent?: boolean;
}) {
  return (
    <div
      className="glass flex items-center gap-1.5 rounded-full px-3 py-1.5 text-[11px]"
      style={
        accent
          ? {
              borderColor: "hsl(142 80% 55% / 0.4)",
              boxShadow: "0 0 14px hsl(142 80% 55% / 0.2)",
            }
          : undefined
      }
    >
      <Icon className={`size-3 ${accent ? "text-[hsl(142_80%_60%)]" : "text-primary"}`} />
      <span className={accent ? "text-[hsl(142_80%_70%)]" : "text-muted-foreground"}>
        {label}
      </span>
    </div>
  );
}

function Hero() {
  return (
    <div className="pb-2 pt-8 text-center">
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6 }}
        className="glass mb-6 inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-[11px] uppercase tracking-[0.25em] text-muted-foreground"
      >
        <span className="size-1.5 rounded-full bg-primary glow-cyan" />
        Identity Verification v1.0
      </motion.div>
      <motion.h1
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, delay: 0.05 }}
        className="text-5xl font-semibold tracking-tight md:text-6xl"
      >
        Verify identity in
        <br className="hidden md:block" />
        <span className="neon-text"> seconds, not minutes.</span>
      </motion.h1>
      <motion.p
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, delay: 0.15 }}
        className="mx-auto mt-5 max-w-xl text-base text-muted-foreground"
      >
        Upload a national ID and a live selfie. The Python verification backend
        detects faces, extracts deep embeddings, and scores the pair with a learned SVM
        comparator.
      </motion.p>
    </div>
  );
}

function FeatureGrid() {
  const features = [
    {
      icon: Cpu,
      title: "FaceNet and ArcFace ready",
      body: "Switch between embedding backends to compare verification outcomes.",
    },
    {
      icon: ShieldCheck,
      title: "Backend face verification",
      body: "Existing detector, embedder, and SVM comparator stay in charge of the decision.",
    },
    {
      icon: Sparkles,
      title: "Live threshold tuning",
      body: "Adjust the decision boundary instantly on top of the returned backend score.",
    },
  ];

  return (
    <div className="mt-20 grid gap-4 md:grid-cols-3">
      {features.map((feature, index) => (
        <motion.div
          key={feature.title}
          initial={{ opacity: 0, y: 12 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 + index * 0.08 }}
          className="glass rounded-2xl p-5"
        >
          <div className="glass neon-border flex size-10 items-center justify-center rounded-xl">
            <feature.icon className="size-4 text-primary" />
          </div>
          <div className="mt-4 font-semibold">{feature.title}</div>
          <div className="mt-1 text-sm text-muted-foreground">{feature.body}</div>
        </motion.div>
      ))}
    </div>
  );
}
