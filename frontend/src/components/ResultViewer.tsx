import { motion } from 'framer-motion';
import { Download, RefreshCw } from 'lucide-react';
import ImageCompare from './ImageCompare';

interface ResultViewerProps {
  personFile: File | null;
  resultUrl: string;
  onReset: () => void;
}

export default function ResultViewer({ personFile, resultUrl, onReset }: ResultViewerProps) {
  const beforeImage = personFile ? URL.createObjectURL(personFile) : null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      className="flex flex-col items-center w-full max-w-4xl mx-auto"
    >
      <div className="mb-6 bg-success/10 text-success px-4 py-1.5 rounded-badge font-medium text-sm flex items-center gap-2">
        <span className="w-2 h-2 rounded-full bg-success"></span>
        Your result is ready!
      </div>

      <ImageCompare beforeImage={beforeImage} afterImage={resultUrl} />

      <div className="flex flex-col sm:flex-row gap-4 mt-8 w-full max-w-md">
        <a
          href={resultUrl}
          download="fashionfit-result.jpg"
          target="_blank"
          rel="noopener noreferrer"
          className="flex-1 flex items-center justify-center gap-2 bg-primary text-white py-3 px-6 rounded-button font-medium hover:bg-primary-dark shadow-button transition-all hover:scale-[1.01]"
        >
          <Download className="w-5 h-5" />
          Download
        </a>
        <button
          onClick={onReset}
          className="flex-1 flex items-center justify-center gap-2 bg-transparent border border-border text-text-primary py-3 px-6 rounded-button font-medium hover:bg-surface hover:shadow-card transition-all"
        >
          <RefreshCw className="w-5 h-5 text-text-secondary" />
          Try another outfit
        </button>
      </div>
    </motion.div>
  );
}
