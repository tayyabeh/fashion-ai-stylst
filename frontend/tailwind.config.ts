import type { Config } from 'tailwindcss'

export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        primary: 'var(--primary)',
        'primary-dark': 'var(--primary-dark)',
        'primary-light': 'var(--primary-light)',
        surface: 'var(--surface)',
        background: 'var(--background)',
        border: 'var(--border)',
        'text-primary': 'var(--text-primary)',
        'text-secondary': 'var(--text-secondary)',
        'text-hint': 'var(--text-hint)',
        success: 'var(--success)',
        error: 'var(--error)',
        warning: 'var(--warning)',
      },
      fontFamily: {
        sans: ['Inter', 'Google Sans', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        card: '0 1px 3px 1px rgba(60,64,67,.15), 0 1px 2px rgba(60,64,67,.30)',
        'card-hover': '0 4px 8px 3px rgba(60,64,67,.15), 0 1px 3px rgba(60,64,67,.30)',
        button: '0 1px 2px rgba(60,64,67,.30)',
      },
      borderRadius: {
        card: '12px',
        button: '24px',
        input: '8px',
        badge: '20px',
      },
    },
  },
  plugins: [],
} satisfies Config
