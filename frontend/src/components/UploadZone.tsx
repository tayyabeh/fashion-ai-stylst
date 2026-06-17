import { useState, useRef, useEffect } from 'react';
import { X } from 'lucide-react';

interface UploadZoneProps {
  label: string;
  icon: React.ReactNode;
  file: File | null;
  onChange: (file: File | null) => void;
}

export default function UploadZone({ label, icon, file, onChange }: UploadZoneProps) {
  const [preview, setPreview] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (file) {
      const objectUrl = URL.createObjectURL(file);
      setPreview(objectUrl);
      return () => URL.revokeObjectURL(objectUrl);
    } else {
      setPreview(null);
    }
  }, [file]);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      onChange(e.dataTransfer.files[0]);
    }
  };

  const handleClick = () => {
    if (!file) fileInputRef.current?.click();
  };

  const handleClear = (e: React.MouseEvent) => {
    e.stopPropagation();
    onChange(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <div className="flex flex-col gap-2">
      <div
        className={`relative w-full h-[320px] rounded-card shadow-card bg-surface transition-all duration-200 cursor-pointer overflow-hidden ${
          !file ? 'p-8 hover:shadow-card-hover group' : ''
        }`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={handleClick}
      >
        {!file ? (
          <div
            className={`w-full h-full rounded-lg border-2 border-dashed flex flex-col items-center justify-center transition-colors duration-200 ${
              isDragging
                ? 'border-primary bg-primary-light'
                : 'border-border group-hover:border-primary group-hover:bg-primary-light/50'
            }`}
          >
            <div className="text-text-secondary group-hover:text-primary mb-4 transition-colors">
              {icon}
            </div>
            <p className="text-text-primary font-medium mb-1">{label}</p>
            <p className="text-text-hint text-sm text-center">
              Drag & drop or click to upload
            </p>
          </div>
        ) : (
          <>
            <img
              src={preview!}
              alt={label}
              className="w-full h-full object-cover"
            />
            <button
              onClick={handleClear}
              className="absolute top-4 right-4 bg-white rounded-full p-1.5 shadow-card hover:scale-110 transition-transform"
              title="Remove image"
            >
              <X className="w-5 h-5 text-text-primary" />
            </button>
          </>
        )}
        <input
          type="file"
          accept="image/jpeg, image/png, image/webp"
          className="hidden"
          ref={fileInputRef}
          onChange={(e) => {
            if (e.target.files && e.target.files[0]) {
              onChange(e.target.files[0]);
            }
          }}
        />
      </div>
      <p className="text-text-hint text-xs text-center px-4">
        {label === 'Your photo'
          ? 'Front-facing, plain background, good lighting, full upper body visible'
          : 'White or clean background, flat-lay or product shot, no model wearing it'}
      </p>
    </div>
  );
}
