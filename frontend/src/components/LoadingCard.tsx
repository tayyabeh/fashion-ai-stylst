import { motion } from 'framer-motion';

export default function LoadingCard() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      className="w-full max-w-2xl mx-auto bg-surface rounded-card shadow-card p-10 flex flex-col items-center justify-center text-center"
    >
      <div className="relative w-16 h-16 mb-6">
        <motion.span
          className="absolute block w-full h-full border-4 border-border rounded-full"
        />
        <motion.span
          className="absolute block w-full h-full border-4 border-primary rounded-full border-t-transparent"
          animate={{ rotate: 360 }}
          transition={{
            repeat: Infinity,
            duration: 1,
            ease: "linear"
          }}
        />
      </div>
      <h3 className="text-heading text-text-primary mb-2">Generating your try-on...</h3>
      <p className="text-text-secondary text-body mb-8">This usually takes 20–30 seconds</p>
      
      <div className="w-full max-w-md h-2 bg-border rounded-full overflow-hidden">
        <motion.div
          className="h-full bg-primary"
          initial={{ width: "0%" }}
          animate={{ width: "85%" }}
          transition={{ duration: 25, ease: "easeOut" }}
        />
      </div>
    </motion.div>
  );
}
