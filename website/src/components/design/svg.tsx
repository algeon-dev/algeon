import React from 'react';

export const SANS = 'var(--ifm-font-family-base, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif)';

interface Stroke {
  stroke: string;
  strokeWidth?: number;
  dashed?: boolean;
}

function strokeProps({stroke, strokeWidth = 1.4, dashed}: Stroke) {
  return {
    fill: 'none',
    stroke,
    strokeWidth,
    strokeLinecap: 'round',
    strokeLinejoin: 'round',
    strokeDasharray: dashed ? '5 5' : undefined,
  } as const;
}

export function drawLine(x1: number, y1: number, x2: number, y2: number, style: Stroke) {
  return <line x1={x1} y1={y1} x2={x2} y2={y2} {...strokeProps(style)} />;
}

export function drawPath(path: string, style: Stroke) {
  return <path d={path} {...strokeProps(style)} />;
}

export function drawFrame(left: number, top: number, width: number, height: number, radius: number, style: Stroke) {
  return <rect x={left} y={top} width={width} height={height} rx={radius} {...strokeProps(style)} />;
}

const angles = {right: 0, down: 90, left: 180, up: 270};

export function arrowHead(tipX: number, tipY: number, direction: keyof typeof angles | number, style: Stroke) {
  const angle = typeof direction === 'number' ? direction : angles[direction];
  return <path d="M -7 -4 L 0 0 L -7 4" transform={`translate(${tipX} ${tipY}) rotate(${angle})`}
    {...strokeProps({...style, dashed: false})} />;
}
