"use client";
import { useEffect, useRef } from "react";

// Draws a flat front view of a cloud on a canvas: x across, y up (clouds are already turned so y is up).
export default function Thumbnail({ points, size = 160 }) {
  const ref = useRef(null);

  useEffect(() => {
    const ctx = ref.current.getContext("2d");
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = "#3a3f47";
    const scale = size * 0.42, centre = size / 2;
    for (const p of points) ctx.fillRect(centre + p[0] * scale, centre - p[1] * scale, 1.4, 1.4);
  }, [points, size]);

  return <canvas ref={ref} width={size} height={size} />;
}
