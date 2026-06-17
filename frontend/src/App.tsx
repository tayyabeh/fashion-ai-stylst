import { User, Shirt, Sparkles } from 'lucide-react';
import Navbar from './components/Navbar';
import UploadZone from './components/UploadZone';
import LoadingCard from './components/LoadingCard';
import ResultViewer from './components/ResultViewer';
import Toast from './components/Toast';
import { useTryOn } from './hooks/useTryOn';

export default function App() {
  const {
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
    reset,
  } = useTryOn();

  return (
    <div className="min-h-screen flex flex-col bg-background">
      <Navbar />

      <main className="flex-1">
        {/* Hero Section */}
        {!result && (
          <section className="pt-[60px] pb-10 px-6 max-w-5xl mx-auto text-center">
            <h1 className="text-display text-text-primary mb-4">Try before you buy.</h1>
            <p className="text-text-secondary text-[1.1rem] max-w-2xl mx-auto mb-12">
              Upload your photo and any clothing item. See yourself wearing it in seconds.
            </p>

            {!loading ? (
              <div className="flex flex-col items-center">
                {/* Category Selection — decides which garments to upload */}
                <div className="flex items-center gap-4 bg-surface border border-border p-2 rounded-full mb-8">
                  {(['upper', 'lower', 'overall'] as const).map((cat) => (
                    <button
                      key={cat}
                      onClick={() => setCategory(cat)}
                      className={`px-6 py-2 rounded-full text-sm font-medium transition-colors ${
                        category === cat
                          ? 'bg-primary text-white'
                          : 'text-text-secondary hover:text-text-primary hover:bg-border'
                      }`}
                    >
                      {cat === 'upper' ? 'Upper Body' : cat === 'lower' ? 'Lower Body' : 'Full Outfit'}
                    </button>
                  ))}
                </div>

                <div className="flex flex-col md:flex-row gap-6 justify-center w-full mb-8 flex-wrap">
                  <div className="w-full md:w-[300px]">
                    <UploadZone
                      label="Your photo"
                      icon={<User className="w-8 h-8" />}
                      file={personFile}
                      onChange={setPersonFile}
                    />
                  </div>
                  {needsUpper && (
                    <div className="w-full md:w-[300px]">
                      <UploadZone
                        label="Shirt / top (flat-lay)"
                        icon={<Shirt className="w-8 h-8" />}
                        file={upperFile}
                        onChange={setUpperFile}
                      />
                    </div>
                  )}
                  {needsLower && (
                    <div className="w-full md:w-[300px]">
                      <UploadZone
                        label="Pants / bottom (flat-lay)"
                        icon={<Shirt className="w-8 h-8" />}
                        file={lowerFile}
                        onChange={setLowerFile}
                      />
                    </div>
                  )}
                </div>

                <button
                  onClick={handleTryOn}
                  disabled={!canSubmit}
                  className={`mt-2 w-[240px] py-[14px] px-8 rounded-button font-medium transition-all duration-200 ${
                    canSubmit
                      ? 'bg-primary text-white hover:bg-primary-dark hover:scale-[1.01] hover:shadow-button'
                      : 'bg-border text-text-hint cursor-not-allowed'
                  }`}
                >
                  Try On Now
                </button>
              </div>
            ) : (
              <div className="mt-8">
                <LoadingCard />
              </div>
            )}
          </section>
        )}

        {/* Result Section */}
        {result && (
          <section className="py-16 px-6">
            <ResultViewer
              personFile={personFile}
              resultUrl={result}
              onReset={reset}
            />
          </section>
        )}

        {/* How It Works Section */}
        {!result && !loading && (
          <section id="how-it-works" className="py-16 px-6 max-w-5xl mx-auto border-t border-border mt-10">
            <h2 className="text-heading text-center text-text-primary mb-10">How it works</h2>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {[
                { icon: User, title: 'Upload your photo', desc: 'A front-facing photo with a clear view of your upper body.' },
                { icon: Shirt, title: 'Add a clothing item', desc: 'Upload a clean product shot of the clothing you want to try.' },
                { icon: Sparkles, title: 'See the result', desc: 'Our AI generates a realistic image of you wearing the item.' }
              ].map((step, i) => (
                <div key={i} className="bg-surface p-6 rounded-card shadow-card flex flex-col items-center text-center">
                  <div className="w-12 h-12 rounded-full bg-primary-light flex items-center justify-center mb-4 text-primary">
                    <step.icon className="w-6 h-6" />
                  </div>
                  <h3 className="text-text-primary font-semibold text-lg mb-2">{step.title}</h3>
                  <p className="text-text-secondary text-sm">{step.desc}</p>
                </div>
              ))}
            </div>
          </section>
        )}
      </main>

      <footer className="bg-background border-t border-border py-6 mt-auto">
        <p className="text-center text-text-hint text-sm">
          FashionFit AI · Powered by Gemini Nano Banana
        </p>
      </footer>

      <Toast message={error} onClose={() => setError(null)} />
    </div>
  );
}
