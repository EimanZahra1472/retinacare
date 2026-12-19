/** @type {import('tailwindcss').Config} */
// Reading-room palette: ink navy, off-white paper, near-black viewers, one amber accent (from the retina).
// The accent is reserved for key actions and labels at or above their threshold.
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: { 50: "#f2f4f7", 100: "#e4e8ee", 200: "#c9d0db", 300: "#a3adbd", 400: "#7b879b", 500: "#5a667b",
               600: "#434e62", 700: "#2f394b", 800: "#1d2636", 900: "#121a28", 950: "#0a101b" },
        paper: { DEFAULT: "#f7f5f0", 2: "#efece4", line: "#e2ddd2" },
        viewer: "#060708",
        // legacy alias for pages not yet redesigned; removed when the redesign is complete
        accent: { 50: "#f2f4f7", 100: "#e4e8ee", 200: "#c9d0db", 600: "#2f394b", 700: "#1d2636", 800: "#121a28" },
        amber: { 50: "#fdf5ea", 100: "#fbe7cc", 200: "#f6cd97", 300: "#f2b062", 400: "#ec943a", 500: "#e07a1f",
                 600: "#c06214", 700: "#974c12", 800: "#733a10" },
      },
      fontFamily: {
        display: ["'Bricolage Grotesque Variable'", "'IBM Plex Sans'", "system-ui", "sans-serif"],
        sans: ["'IBM Plex Sans'", "'Segoe UI'", "system-ui", "sans-serif"],
      },
      keyframes: {
        rise: { from: { opacity: "0", transform: "translateY(6px)" }, to: { opacity: "1", transform: "none" } },
        fill: { from: { transform: "scaleX(0)" }, to: { transform: "scaleX(1)" } },
        fade: { from: { opacity: "0" }, to: { opacity: "1" } },
        breathe: { "0%, 15%": { opacity: "0" }, "45%, 70%": { opacity: "0.7" }, "100%": { opacity: "0" } },
        slide: { from: { transform: "translateX(-100%)" }, to: { transform: "translateX(300%)" } },
        grow: { from: { transform: "scaleY(0)" }, to: { transform: "scaleY(1)" } },
      },
      animation: {
        rise: "rise .45s cubic-bezier(.2,.7,.2,1) both",
        fill: "fill .7s cubic-bezier(.2,.7,.2,1) both",
        fade: "fade .6s ease-out both",
        breathe: "breathe 7s ease-in-out infinite",
        grow: "grow .7s cubic-bezier(.2,.7,.2,1) both",
      },
    },
  },
  plugins: [],
};
