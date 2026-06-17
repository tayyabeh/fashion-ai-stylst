import { useState } from 'react';
import { tryOnAPI } from '../utils/api';

export type Category = "upper" | "lower" | "overall";

export function useTryOn() {
  const [personFile, setPersonFile] = useState<File | null>(null);
  const [upperFile, setUpperFile] = useState<File | null>(null);
  const [lowerFile, setLowerFile] = useState<File | null>(null);
  const [category, setCategory] = useState<Category>("upper");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Which garments the current category needs
  const needsUpper = category === "upper" || category === "overall";
  const needsLower = category === "lower" || category === "overall";

  const canSubmit =
    !!personFile &&
    (!needsUpper || !!upperFile) &&
    (!needsLower || !!lowerFile);

  const handleTryOn = async () => {
    if (!personFile) {
      setError("Please upload your photo.");
      return;
    }
    if (needsUpper && !upperFile) {
      setError("Please upload a shirt / upper-body item.");
      return;
    }
    if (needsLower && !lowerFile) {
      setError("Please upload pants / lower-body item.");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const resultUrl = await tryOnAPI(
        personFile,
        needsUpper ? upperFile : null,
        needsLower ? lowerFile : null,
      );
      setResult(resultUrl);
    } catch (err: any) {
      setError(
        err.response?.data?.detail ||
        err.message ||
        "Failed to generate try-on. Please try again."
      );
    } finally {
      setLoading(false);
    }
  };

  return {
    personFile,
    upperFile,
    lowerFile,
    category,
    needsUpper,
    needsLower,
    setPersonFile,
    setUpperFile,
    setLowerFile,
    setCategory,
    loading,
    result,
    error,
    setError,
    canSubmit,
    handleTryOn,
    reset: () => {
      setPersonFile(null);
      setUpperFile(null);
      setLowerFile(null);
      setCategory("upper");
      setResult(null);
      setError(null);
    },
  };
}
