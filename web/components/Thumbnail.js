"use client";
import { useEffect, useRef } from "react";

// Flat front view of a cloud: x across, y up (clouds are already turned so y is up). Light points on a dark card.
// The canvas is drawn at 2x so it stays sharp on high-resolution screens.
export default function Thumbnail({ points, width = 82, height = 60 }) {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    const ratio = 2;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.fillStyle = "rgba(226, 232, 222, 0.85)";
    const scale = Math.min(width, height) * 0.48, cx = width / 2, cy = height / 2;
    for (const p of points) ctx.fillRect(cx + p[0] * scale, cy - p[1] * scale, 0.8, 0.8);
  }, [points, width, height]);

  return <canvas ref={ref} style={{ width: "100%", height }} />;
}
