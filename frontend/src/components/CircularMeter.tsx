import { useEffect, useState } from "react";
import { animate, motion, useMotionValue, useTransform } from "framer-motion";

type Props = {
  value: number;
  status: "verified" | "rejected";
  size?: number;
  label?: string;
};

export function CircularMeter({ value, status, size = 240, label = "Score" }: Props) {
  const stroke = 14;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;

  const motionValue = useMotionValue(0);
  const [display, setDisplay] = useState(0);

  useEffect(() => {
    const controls = animate(motionValue, value, {
      duration: 1.4,
      ease: [0.16, 1, 0.3, 1],
    });
    const unsubscribe = motionValue.on("change", (nextValue) => setDisplay(nextValue));

    return () => {
      controls.stop();
      unsubscribe();
    };
  }, [motionValue, value]);

  const offset = useTransform(
    motionValue,
    (nextValue) => circumference - (nextValue / 100) * circumference,
  );

  const color = status === "verified" ? "142 80% 55%" : "0 90% 60%";

  return (
    <div className="relative" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <defs>
          <linearGradient id="meter-grad-ok" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="hsl(160 90% 50%)" />
            <stop offset="100%" stopColor="hsl(142 80% 55%)" />
          </linearGradient>
          <linearGradient id="meter-grad-bad" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="hsl(340 90% 60%)" />
            <stop offset="100%" stopColor="hsl(0 90% 60%)" />
          </linearGradient>
          <filter id="meter-glow">
            <feGaussianBlur stdDeviation="4" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>

        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          stroke="hsl(232 30% 14%)"
          strokeWidth={stroke}
          fill="none"
        />
        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          stroke={status === "verified" ? "url(#meter-grad-ok)" : "url(#meter-grad-bad)"}
          strokeWidth={stroke}
          fill="none"
          strokeLinecap="round"
          strokeDasharray={circumference}
          style={{ strokeDashoffset: offset }}
          filter="url(#meter-glow)"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <div
          className="font-mono text-5xl font-bold tabular-nums"
          style={{ color: `hsl(${color})`, textShadow: `0 0 20px hsl(${color} / 0.6)` }}
        >
          {display.toFixed(1)}
          <span className="text-2xl opacity-80">%</span>
        </div>
        <div className="mt-2 text-xs uppercase tracking-[0.3em] text-muted-foreground">{label}</div>
      </div>
    </div>
  );
}
