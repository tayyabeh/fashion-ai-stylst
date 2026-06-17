import { Sparkles } from 'lucide-react';
import { useEffect, useState } from 'react';

export default function Navbar() {
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const handleScroll = () => {
      setScrolled(window.scrollY > 10);
    };
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  return (
    <header
      className={`sticky top-0 z-50 h-[64px] bg-surface border-b border-border transition-shadow duration-200 ${
        scrolled ? 'shadow-sm' : ''
      }`}
    >
      <div className="max-w-6xl mx-auto px-6 h-full flex items-center justify-between">
        <div className="flex items-center gap-2 cursor-pointer">
          <Sparkles className="w-6 h-6 text-primary" />
          <span className="font-semibold text-text-primary text-lg">FashionFit</span>
        </div>
        <div className="flex items-center gap-6">
          <a
            href="#how-it-works"
            className="text-text-secondary hover:text-text-primary text-sm font-medium transition-colors"
          >
            How it works
          </a>
          <button className="px-5 py-2 rounded-button border border-primary text-primary text-sm font-medium hover:bg-primary-light transition-colors">
            Try Now
          </button>
        </div>
      </div>
    </header>
  );
}
