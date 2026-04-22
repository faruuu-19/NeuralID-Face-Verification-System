export type DetectionResult = {
  detected: boolean;
  croppedDataUrl: string | null;
};

export type VerificationResponse = {
  model: string;
  detector: string;
  score: number;
  scoreLabel: string;
  comparatorName: string;
  similarity: number;
  distance: number;
  isSamePerson: boolean;
  threshold: number;
  confidence: number;
  cnicDetection: DetectionResult;
  selfieDetection: DetectionResult;
};

type VerifyFacesArgs = {
  cnicDataUrl: string;
  selfieDataUrl: string;
  model: "FaceNet" | "ArcFace";
  threshold: number;
  detector?: string;
};

export async function verifyFaces({
  cnicDataUrl,
  selfieDataUrl,
  model,
  threshold,
  detector = "MTCNN (recommended)",
}: VerifyFacesArgs): Promise<VerificationResponse> {
  const formData = new FormData();
  formData.append("cnic", await dataUrlToFile(cnicDataUrl, "cnic"));
  formData.append("selfie", await dataUrlToFile(selfieDataUrl, "selfie"));
  formData.append("model", model);
  formData.append("detector", detector);
  formData.append("threshold", threshold.toString());

  const response = await fetch("/api/verify", {
    method: "POST",
    body: formData,
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Verification failed unexpectedly.");
  }

  return payload as VerificationResponse;
}

export function scoreToPercent(score: number): number {
  return Math.max(0, Math.min(100, score * 100));
}

async function dataUrlToFile(dataUrl: string, basename: string): Promise<File> {
  const blob = await dataUrlToBlob(dataUrl);
  const extension = blob.type.includes("png") ? "png" : "jpg";
  return new File([blob], `${basename}.${extension}`, {
    type: blob.type || "image/jpeg",
  });
}

async function dataUrlToBlob(dataUrl: string): Promise<Blob> {
  const response = await fetch(dataUrl);
  return response.blob();
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}
