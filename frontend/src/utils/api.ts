import axios from 'axios';

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export async function tryOnAPI(
  personFile: File,
  upperFile: File | null,
  lowerFile: File | null,
): Promise<string> {
  const form = new FormData();
  form.append("person", personFile);
  if (upperFile) form.append("upper_clothing", upperFile);
  if (lowerFile) form.append("lower_clothing", lowerFile);

  const res = await axios.post(`${API_BASE}/try-on`, form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    responseType: 'blob',
    timeout: 180000, // Nano Banana Pro can take a while
  });

  return URL.createObjectURL(res.data);
}

export async function extractGarmentAPI(
  personFile: File,
  part: "upper" | "lower",
): Promise<string> {
  const form = new FormData();
  form.append("person", personFile);
  form.append("part", part);

  const res = await axios.post(`${API_BASE}/extract-garment`, form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    responseType: 'blob',
    timeout: 180000,
  });

  return URL.createObjectURL(res.data);
}
