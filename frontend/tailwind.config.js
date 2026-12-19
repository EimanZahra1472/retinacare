/** @type {import('tailwindcss').Config} */
// One accent colour (clinical blue); everything else is neutral slate.
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        accent: { 50: "#eef5fb", 100: "#d7e7f5", 200: "#b3d0ea", 600: "#2a6fb0", 700: "#1f5f99", 800: "#184c7a" },
      },
      fontFamily: { sans: ["Inter", "Segoe UI", "system-ui", "sans-serif"] },
    },
  },
  plugins: [],
};
