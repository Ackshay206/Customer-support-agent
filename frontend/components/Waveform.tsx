"use client";

import { useEffect, useRef } from "react";

type Props = { analyser: AnalyserNode | null; color: string; label: string };

// A live line drawn from an audio analyser: the mic while listening, the speaker while speaking.
export function Waveform({ analyser, color, label }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const samples = new Uint8Array(analyser?.fftSize ?? 2);
    let frame = 0;
    function draw() {
      if (!context) return;
      const { width, height } = context.canvas;
      context.clearRect(0, 0, width, height);
      if (analyser) analyser.getByteTimeDomainData(samples);
      context.beginPath();
      for (let index = 0; index < samples.length; index++) {
        const x = (index / Math.max(samples.length - 1, 1)) * width;
        const y = analyser ? (samples[index] / 255) * height : height / 2;
        if (index === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      }
      context.strokeStyle = color;
      context.lineWidth = 2;
      context.stroke();
      frame = requestAnimationFrame(draw);
    }
    draw();
    return () => cancelAnimationFrame(frame);
  }, [analyser, color]);

  return <canvas ref={canvas} width={280} height={44} role="img" aria-label={label} className="h-11 w-full max-w-[280px]" />;
}
