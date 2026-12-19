// Display helper for Grad-CAM colour maps (no model logic).

const loadImg = (src: string) => new Promise<HTMLImageElement>((ok, fail) => {
  const im = new Image(); im.onload = () => ok(im); im.onerror = fail; im.src = src;
});

/**
 * Display only: make the colour map transparent where the original image is black background
 * (outside the fundus), so the viewer's black border stays black. Map values are not changed.
 */
export type Heat = { full: string; clean: string };

export async function clearBackground(originalSrc: string, heat: Blob): Promise<Heat> {
  const heatUrl = URL.createObjectURL(heat);
  const same = { full: heatUrl, clean: heatUrl };
  try {
    const [o, h] = await Promise.all([loadImg(originalSrc), loadImg(heatUrl)]);
    const w = h.naturalWidth, ht = h.naturalHeight;
    const c = document.createElement("canvas"); c.width = w; c.height = ht;
    const g = c.getContext("2d");
    if (!g) return same;
    g.drawImage(o, 0, 0, w, ht);
    const orig = g.getImageData(0, 0, w, ht).data;
    g.clearRect(0, 0, w, ht);
    g.drawImage(h, 0, 0, w, ht);
    const img = g.getImageData(0, 0, w, ht);
    for (let i = 0; i < orig.length; i += 4) {
      if (Math.max(orig[i], orig[i + 1], orig[i + 2]) < 14) img.data[i + 3] = 0;
    }
    g.putImageData(img, 0, 0);
    const out = await new Promise<Blob | null>((ok) => c.toBlob(ok, "image/png"));
    if (!out) return same;
    return { full: heatUrl, clean: URL.createObjectURL(out) };
  } catch {
    return same;
  }
}

