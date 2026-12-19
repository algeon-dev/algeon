import clsx from 'clsx';
import React, {useId, useLayoutEffect, useRef, useState} from 'react';
import {flushSync} from 'react-dom';
import styles from './styles.module.css';
import {SANS, arrowHead, drawFrame, drawLine, drawPath} from './svg';

/**
 * SVG diagrams use the same width estimates on the server and in the browser.
 * Figures scale down proportionally on narrow viewports.
 *
 * Every figure has an enlarge control that opens the same drawing in a modal
 * dialog at a chosen scale. The dialog renders the SVG again rather than a
 * raster copy, so its text stays selectable, and it pans by native scrolling
 * so a drag keeps selecting text.
 *
 * Shapes:
 * - SystemDiagram: a lane-based DAG (host / GPU swim lanes, fork & merge
 *   edges, optional region underlays for shared invariants).
 * - StackDiagram: a top-down layering with optional boundary dividers.
 * - ArchitectureDiagram: the overview page's fixed component map.
 * - FlowDiagram: a left-to-right pipeline with optional bands and return rails.
 *
 * Nodes carrying a `detail` are clickable (and keyboard-focusable); the
 * selected node's detail renders in an HTML panel under the SVG, so the SVG
 * carries only short labels and notes while the longer text sits in the panel.
 *
 * Colors come from the theme-aware --ag-* tokens in src/css/custom.css, with
 * literal fallbacks so an extracted SVG still renders standalone. Tones are a
 * small fixed palette. Meaning is carried by an adjacent label, so no meaning
 * depends on color alone.
 */

export type Tone = 'plan' | 'gpu' | 'engine' | 'bridge' | 'graph' | 'lake' | 'foreign' | 'reject' | 'plain';

export interface DiagramNode {
  /** Type prefix, rendered in uppercase above the name. */
  kind?: string;
  /** Main label (one line, never wrapped). */
  name: string;
  /** Secondary line(s); pass an array for explicit line breaks. */
  note?: string | string[];
  tone?: Tone;
  /** Small mono source pointer shown in the detail panel header. */
  sub?: string;
  /** Rich content for the detail panel; makes the node clickable. */
  detail?: React.ReactNode;
  /** StackDiagram: labelled dashed divider below this tier. */
  boundary?: string;
}

export const COLOR = {
  border: 'var(--ag-dg-border-strong, #c3c9d4)',
  surface: 'var(--ag-dg-surface, #ffffff)',
  fg: 'var(--ag-dg-fg, #1c1e21)',
  muted: 'var(--ag-dg-fg-muted, #5b6470)',
  subtle: 'var(--ag-dg-fg-subtle, #8a93a2)',
};

// A DataFusion-orange → NVIDIA-green ramp: the closer a component sits to the
// GPU, the greener its tone (see the --ag-design-* tokens in custom.css).
export const TONE: Record<Tone, string> = {
  plan: 'var(--ag-design-df, #f1543f)',
  engine: 'var(--ag-design-algeon, #fbb040)',
  bridge: 'var(--ag-design-bridge, #b5c400)',
  gpu: 'var(--ag-design-gpu, #76b900)',
  graph: 'var(--ag-design-graph, #2fb56b)',
  lake: 'var(--ag-design-lake, #5fb3e4)',
  foreign: 'var(--ag-tone-foreign, #e8716d)',
  reject: 'var(--ag-design-df, #f1543f)',
  plain: 'var(--ag-dg-border-strong, #c3c9d4)',
};

export interface FontSpec {
  size: number;
  lh: number;
  track?: number;
}

const KIND: FontSpec = {size: 10.5, lh: 16, track: 0.08};
const NAME: FontSpec = {size: 15, lh: 23};
const NOTE: FontSpec = {size: 12.5, lh: 18};
export const LABEL: FontSpec = {size: 12, lh: 16, track: 0.01}; // edge / lane / region labels
const PAD_X = 16;
const PAD_Y = 12;
export const EDGE = 2; // stroke bleed margin around the drawing
const EDGE_WIDTH = 1.4;
const SEMIBOLD_WIDTH_FACTOR = 1.1;
const BOX_RADIUS = 8;
const GROUP_RADIUS = 12;

export function textWidth(text: string, {size, track = 0}: FontSpec): number {
  let width = Math.max(0, text.length - 1) * track;
  for (const char of text) {
    if (" ·.,:ilj'".includes(char)) width += 0.3;
    else if ('MWmw'.includes(char)) width += 0.92;
    else if (char >= 'A' && char <= 'Z') width += 0.74;
    else if ('_*()/'.includes(char)) width += 0.45;
    else width += 0.6;
  }
  return width * size;
}

function noteLines(node: DiagramNode): string[] {
  if (!node.note) return [];
  return Array.isArray(node.note) ? node.note : [node.note];
}

/** Font/padding bundle so the same Box renders at compact (Design DAG) or
 * glanceable (Overview/Flow) scale. */
export interface BoxFonts {
  kind: FontSpec;
  name: FontSpec;
  note: FontSpec;
  padX: number;
  padY: number;
}

export const COMPACT_FONTS: BoxFonts = {kind: KIND, name: NAME, note: NOTE, padX: PAD_X, padY: PAD_Y};

export function measureNode(node: DiagramNode, fonts: BoxFonts = COMPACT_FONTS): {w: number; h: number} {
  const notes = noteLines(node);
  const w = Math.max(
    node.kind ? textWidth(node.kind.toUpperCase(), fonts.kind) : 0,
    textWidth(node.name, fonts.name) * SEMIBOLD_WIDTH_FACTOR,
    ...notes.map((line) => textWidth(line, fonts.note)),
  );
  const h = (node.kind ? fonts.kind.lh : 0) + fonts.name.lh + notes.length * fonts.note.lh;
  return {w: Math.ceil(w) + 2 * fonts.padX, h: h + 2 * fonts.padY};
}

export function Box({node, x, y, w, h, selected, onSelect, fonts = COMPACT_FONTS,
  borderColor, borderWidth = 1.2, borderDashed = false}: {
  node: DiagramNode;
  x: number;
  y: number;
  w: number;
  h: number;
  selected?: boolean;
  onSelect?: () => void;
  fonts?: BoxFonts;
  borderColor?: string;
  borderWidth?: number;
  borderDashed?: boolean;
}) {
  const notes = noteLines(node);
  const tone = node.tone ?? 'plain';
  const tinted = tone !== 'plain';
  const toneColor = tinted ? TONE[tone] : COLOR.muted;
  const fill = tinted ? `color-mix(in srgb, ${toneColor} var(--ag-dg-tint, 8%), ${COLOR.surface})` : COLOR.surface;
  const border = borderColor ?? `color-mix(in srgb, ${toneColor} 52%, ${COLOR.border})`;
  const clickable = Boolean(onSelect);
  const contentH = (node.kind ? fonts.kind.lh : 0) + fonts.name.lh + notes.length * fonts.note.lh;
  let lineY = y + (h - contentH) / 2;
  const tx = x + fonts.padX;
  const lines: React.ReactNode[] = [];
  if (node.kind) {
    lines.push(
      <text key="kind" x={tx} y={lineY + fonts.kind.lh * 0.76} fontSize={fonts.kind.size}
        className={styles.nodeKind} letterSpacing={`${fonts.kind.track ?? 0}em`}
        fill={COLOR.muted}>
        {node.kind.toUpperCase()}
      </text>,
    );
    lineY += fonts.kind.lh;
  }
  lines.push(
    <text key="name" x={tx} y={lineY + fonts.name.lh * 0.74} fontSize={fonts.name.size}
      fontWeight={600} fill={COLOR.fg}>
      {node.name}
    </text>,
  );
  lineY += fonts.name.lh;
  notes.forEach((line, i) => {
    lines.push(
      <text key={`note-${i}`} x={tx} y={lineY + fonts.note.lh * 0.74} fontSize={fonts.note.size}
        fill={COLOR.muted}>
        {line}
      </text>,
    );
    lineY += fonts.note.lh;
  });
  return (
    <g
      className={clickable ? styles.nodeClickable : undefined}
      style={{'--node-tone': toneColor} as React.CSSProperties}
      role={clickable ? 'button' : undefined}
      tabIndex={clickable ? 0 : undefined}
      aria-label={clickable ? `${node.name}: show details` : undefined}
      aria-pressed={clickable ? selected : undefined}
      onClick={onSelect}
      onKeyDown={
        clickable
          ? (e: React.KeyboardEvent) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                onSelect?.();
              }
            }
          : undefined
      }>
      <rect className={styles.boxRect} x={x} y={y} width={w} height={h} rx={BOX_RADIUS}
        fill={fill} stroke={selected ? toneColor : border} strokeWidth={selected ? 2.4 : borderWidth}
        strokeDasharray={borderDashed ? '5 5' : undefined} />
      {lines}
    </g>
  );
}

/** Edge label with a surface-colored backing so it stays legible over lines. */
export function BackedLabel({x, y, text, fill = COLOR.muted}: {x: number; y: number; text: string; fill?: string}) {
  const w = textWidth(text, LABEL);
  return (
    <g>
      <rect x={x - w / 2 - 5} y={y - 11} width={w + 10} height={15} rx={4}
        fill={COLOR.surface} opacity={0.92} />
      <text x={x} y={y} fontSize={LABEL.size} fontFamily={SANS} letterSpacing={`${LABEL.track ?? 0}em`}
        textAnchor="middle" fill={fill}>
        {text}
      </text>
    </g>
  );
}

interface FigureCanvas {
  title?: string;
  svgW: number;
  svgH: number;
  children: React.ReactNode;
}

function Canvas({ref, svgW, svgH, maxW, scale, interactive, ariaLabel, title, center, children}: FigureCanvas & {
  ref?: React.Ref<SVGSVGElement>;
  maxW?: number;
  /** Fixed scale for the enlarge dialog; without it the drawing fills its column. */
  scale?: number;
  interactive?: boolean;
  ariaLabel?: string;
  center?: boolean;
}) {
  const titleId = useId();
  const descriptionId = useId();
  // In the dialog's flex viewport, auto margins center a drawing smaller than
  // the viewport and resolve to zero once it overflows, so every edge stays
  // reachable by scrolling.
  const size = scale === undefined
    ? {maxWidth: maxW ?? svgW, margin: center ? '0 auto' : undefined}
    : {width: svgW * scale, height: svgH * scale, flex: 'none', margin: 'auto'};
  return (
    <svg ref={ref} className={styles.canvas} viewBox={`0 0 ${svgW} ${svgH}`} width="100%"
      role={interactive ? 'group' : 'img'} aria-label={title ? undefined : ariaLabel}
      aria-labelledby={title ? `${titleId} ${descriptionId}` : undefined}
      style={{...size, fontFamily: SANS}}>
      {title && <title id={titleId}>{title}</title>}
      {title && <desc id={descriptionId}>{ariaLabel}</desc>}
      {children}
    </svg>
  );
}

function ControlIcon({children}: {children: React.ReactNode}) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
      strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {children}
    </svg>
  );
}

const ZOOM_STEPS = [0.5, 0.75, 1, 1.5, 2, 3, 4];
// Fit enlarges a small drawing at most this much, so a few boxes do not fill a
// large screen.
const FIT_MAX = 2;
// Zoom steps share the curve of the enlarge morph, whose timing lives in
// styles.module.css under the same view-transition name as MORPH_NAME.
const EASE_OUT = 'cubic-bezier(0.16, 1, 0.3, 1)';
const ZOOM_STEP_MS = 220;
const MORPH_NAME = 'figure-enlarge';

const reduceMotion = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Runs `update` as a view transition in which `from` before the update and
 * `to()` after it share one name, so the drawing grows from the page into the
 * dialog, or shrinks back, while everything else crossfades. `update` must
 * commit synchronously. Without the API, or under reduced motion, the update
 * applies at once. */
function morph(from: SVGElement | null, update: () => void, to: () => SVGElement | null) {
  if (!('startViewTransition' in document) || reduceMotion()) {
    update();
    return;
  }
  from?.style.setProperty('view-transition-name', MORPH_NAME);
  let target: SVGElement | null = null;
  const transition = document.startViewTransition(() => {
    from?.style.removeProperty('view-transition-name');
    update();
    target = to();
    target?.style.setProperty('view-transition-name', MORPH_NAME);
  });
  // A newer transition skips this one; its update has still run.
  transition.ready.catch(() => {});
  transition.finished.finally(() => target?.style.removeProperty('view-transition-name'));
}

/** The enlarge dialog: the figure's drawing at a fit-to-screen or stepped
 * scale, with an interactive figure's detail panel underneath. Node selection
 * stays in the figure's state, so the page and the dialog show the same
 * selection. */
function FigureDialog({drawing, interactive, ariaLabel, panel, canvasRef, returnTo, openedByKeyboard, onClosed}: {
  drawing: FigureCanvas;
  interactive?: boolean;
  ariaLabel?: string;
  panel?: React.ReactNode;
  canvasRef: React.RefObject<SVGSVGElement | null>;
  /** The page drawing the dialog's drawing shrinks back into on close. */
  returnTo: () => SVGElement | null;
  /** Whether the viewport shows its focus ring when the dialog opens. */
  openedByKeyboard: boolean;
  onClosed: () => void;
}) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const anchorRef = useRef<{x: number; y: number; rect: DOMRect} | null>(null);
  const pressedBackdropRef = useRef(false);
  const [room, setRoom] = useState<{w: number; h: number} | null>(null);
  const [zoom, setZoom] = useState<number | 'fit'>('fit');

  useLayoutEffect(() => {
    const dialog = dialogRef.current;
    const viewport = viewportRef.current;
    if (!dialog || !viewport) return undefined;
    dialog.showModal();
    // Script focus inherits the ring from a focused control that shows one,
    // as the enlarge button does after Escape closed the dialog, so a mouse
    // reopen would otherwise frame the viewport.
    viewport.focus({preventScroll: true, focusVisible: openedByKeyboard});
    // Border-box sizes include scrollbars, so stepping to a scale that
    // overflows does not change the fitted scale.
    const measure = () => {
      const style = getComputedStyle(viewport);
      setRoom({
        w: viewport.offsetWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight),
        h: viewport.offsetHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom),
      });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(viewport, {box: 'border-box'});
    return () => observer.disconnect();
  }, []);

  const fit = room ? Math.min(room.w / drawing.svgW, room.h / drawing.svgH, FIT_MAX) : 1;
  const scale = zoom === 'fit' ? fit : zoom;
  const zoomOut = [...ZOOM_STEPS].reverse().find((step) => step < scale - 0.01);
  const zoomIn = ZOOM_STEPS.find((step) => step > scale + 0.01);

  const zoomTo = (next: number | 'fit') => {
    const viewport = viewportRef.current;
    const canvas = canvasRef.current;
    if (viewport && canvas) {
      anchorRef.current = {
        x: (viewport.scrollLeft + viewport.clientWidth / 2) / viewport.scrollWidth,
        y: (viewport.scrollTop + viewport.clientHeight / 2) / viewport.scrollHeight,
        rect: canvas.getBoundingClientRect(),
      };
    }
    setZoom(next);
  };

  // A zoom step keeps the point under the viewport's center in place, and the
  // drawing scales there from its previous on-screen box. The animation is a
  // transform on the live SVG, so the viewport clips it and the text stays
  // selectable throughout.
  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    const canvas = canvasRef.current;
    const anchor = anchorRef.current;
    anchorRef.current = null;
    if (!viewport || !canvas || !anchor) return;
    for (const running of canvas.getAnimations()) running.cancel();
    viewport.scrollLeft = anchor.x * viewport.scrollWidth - viewport.clientWidth / 2;
    viewport.scrollTop = anchor.y * viewport.scrollHeight - viewport.clientHeight / 2;
    if (reduceMotion()) return;
    const from = anchor.rect;
    const to = canvas.getBoundingClientRect();
    const dx = from.left + from.width / 2 - (to.left + to.width / 2);
    const dy = from.top + from.height / 2 - (to.top + to.height / 2);
    canvas.animate(
      [{transform: `translate(${dx}px, ${dy}px) scale(${from.width / to.width})`}, {transform: 'none'}],
      {duration: ZOOM_STEP_MS, easing: EASE_OUT},
    );
  }, [scale]);

  // A zoomed drawing overflows the viewport, and a morph would draw its
  // unclipped snapshot over the toolbar, so only a fitted drawing morphs back;
  // otherwise the dialog crossfades out. The Escape keypress makes the focused
  // control match :focus-visible, and the old snapshot would carry that ring
  // out with the dialog, so focus leaves first; close() still returns it to
  // the enlarge button.
  const close = () => {
    dialogRef.current?.querySelector<HTMLElement | SVGElement>(':focus')?.blur();
    morph(zoom === 'fit' ? canvasRef.current : null, () => {
      dialogRef.current?.close();
      flushSync(onClosed);
    }, returnTo);
  };

  // Escape stays animated while the browser lets the page cancel it; when it
  // does not, the native close lands in onClose.
  const onCancel = (e: React.SyntheticEvent<HTMLDialogElement>) => {
    if (!e.cancelable) return;
    e.preventDefault();
    close();
  };

  // Clicks on the backdrop target the dialog itself. A press that starts
  // inside, as a text selection drag does, never closes the dialog even when
  // it is released over the backdrop.
  const onPointerDown = (e: React.PointerEvent<HTMLDialogElement>) => {
    pressedBackdropRef.current = e.target === e.currentTarget;
  };
  const onClick = (e: React.MouseEvent<HTMLDialogElement>) => {
    if (pressedBackdropRef.current && e.target === e.currentTarget) close();
  };

  return (
    <dialog ref={dialogRef} className={styles.zoomDialog} aria-label={ariaLabel ?? 'Diagram'}
      onCancel={onCancel} onClose={onClosed} onPointerDown={onPointerDown} onClick={onClick}>
      <div className={styles.zoomBar}>
        <span className={styles.zoomHint}>Scroll to pan · drag to select text</span>
        <div className={styles.zoomControls}>
          <button type="button" className={styles.zoomButton} aria-label="Zoom out"
            disabled={zoomOut === undefined} onClick={() => zoomOut !== undefined && zoomTo(zoomOut)}>
            <ControlIcon><path d="M5 12h14" /></ControlIcon>
          </button>
          <span className={styles.zoomLevel}>{Math.round(scale * 100)}%</span>
          <button type="button" className={styles.zoomButton} aria-label="Zoom in"
            disabled={zoomIn === undefined} onClick={() => zoomIn !== undefined && zoomTo(zoomIn)}>
            <ControlIcon><path d="M5 12h14" /><path d="M12 5v14" /></ControlIcon>
          </button>
          <button type="button" className={styles.zoomButton} aria-pressed={zoom === 'fit'}
            onClick={() => zoomTo('fit')}>
            Fit
          </button>
          <button type="button" className={styles.zoomButton} aria-label="Close" onClick={close}>
            <ControlIcon><path d="M18 6 6 18" /><path d="m6 6 12 12" /></ControlIcon>
          </button>
        </div>
      </div>
      <div ref={viewportRef} className={clsx(styles.zoomViewport, zoom === 'fit' && styles.zoomFit)} tabIndex={0}>
        {room ? (
          <Canvas ref={canvasRef} {...drawing} scale={scale} interactive={interactive} ariaLabel={ariaLabel} />
        ) : null}
      </div>
      {panel ? <div className={styles.zoomPanel}>{panel}</div> : null}
    </dialog>
  );
}

export function Figure({caption, maxW, interactive, ariaLabel, center, panel, ...drawing}: FigureCanvas & {
  caption?: React.ReactNode;
  /** Displayed width cap in CSS px; defaults to the drawing's own width. */
  maxW?: number;
  interactive?: boolean;
  ariaLabel?: string;
  center?: boolean;
  panel?: React.ReactNode;
}) {
  const pageCanvasRef = useRef<SVGSVGElement>(null);
  const dialogCanvasRef = useRef<SVGSVGElement>(null);
  const [enlarged, setEnlarged] = useState<'keyboard' | 'pointer' | null>(null);
  // Enter and Space on a button dispatch a click whose detail is 0.
  const open = (e: React.MouseEvent) => {
    const via = e.detail === 0 ? 'keyboard' : 'pointer';
    morph(pageCanvasRef.current, () => flushSync(() => setEnlarged(via)), () => dialogCanvasRef.current);
  };
  return (
    <div className={styles.figure}>
      <figure className={clsx(styles.frame, enlarged && styles.frameEnlarged)}>
        <Canvas ref={pageCanvasRef} {...drawing} maxW={maxW} interactive={interactive}
          ariaLabel={ariaLabel} center={center} />
        <button type="button" className={styles.enlarge} aria-label="Enlarge diagram" title="Enlarge"
          aria-haspopup="dialog" onClick={open}>
          <ControlIcon>
            <path d="M15 3h6v6" /><path d="M9 21H3v-6" /><path d="m21 3-7 7" /><path d="m3 21 7-7" />
          </ControlIcon>
        </button>
        {caption ? <figcaption className={styles.caption}>{caption}</figcaption> : null}
      </figure>
      {panel}
      {enlarged ? (
        <FigureDialog drawing={drawing} interactive={interactive}
          ariaLabel={ariaLabel} panel={panel} canvasRef={dialogCanvasRef} returnTo={() => pageCanvasRef.current}
          openedByKeyboard={enlarged === 'keyboard'} onClosed={() => setEnlarged(null)} />
      ) : null}
    </div>
  );
}

/** Orthogonal elbow with rounded bends: right → (down|up) → right. */
function elbowPath(sx: number, sy: number, midX: number, dy: number, dx: number): string {
  const R = 10;
  const vDir = dy > sy ? 1 : -1;
  const r1 = Math.min(R, Math.abs(midX - sx), Math.abs(dy - sy) / 2);
  const r2 = Math.min(R, Math.abs(dx - midX), Math.abs(dy - sy) / 2);
  return [
    `M ${sx} ${sy}`,
    `L ${midX - r1} ${sy}`,
    `Q ${midX} ${sy} ${midX} ${sy + r1 * vDir}`,
    `L ${midX} ${dy - r2 * vDir}`,
    `Q ${midX} ${dy} ${midX + r2} ${dy}`,
    `L ${dx - 1} ${dy}`,
  ].join(' ');
}

function DetailPanel({node}: {node: DiagramNode}) {
  const tone = node.tone ?? 'plain';
  return (
    <div className={styles.panel} aria-live="polite">
      <div className={styles.panelHead}>
        <span className={styles.panelDot} style={{background: TONE[tone]}} />
        <span className={styles.panelName}>{node.name}</span>
        {node.sub ? <span className={styles.panelSub}>{node.sub}</span> : null}
      </div>
      <div className={styles.panelBody}>{node.detail}</div>
    </div>
  );
}

export interface SystemLane {
  id: string;
  /** Short gutter label, e.g. "host" / "gpu". */
  label: string;
  /** Tints the lane band. */
  tone?: Tone;
}

export interface SystemNode extends DiagramNode {
  id: string;
  lane: string;
  col: number;
}

export interface SystemEdge {
  from: string;
  to: string;
  label?: string;
  dashed?: boolean;
}

export interface SystemRegion {
  /** Label drawn inside the region's top-left corner. */
  label: string;
  /** Node ids the region encloses. */
  nodes: string[];
  tone?: Tone;
}

export interface SystemDiagramProps {
  ariaLabel?: string;
  lanes: SystemLane[];
  nodes: SystemNode[];
  edges: SystemEdge[];
  regions?: SystemRegion[];
  caption?: React.ReactNode;
}

const LANE_PAD = 16;
const REGION_HEAD = 30; // space above nodes for the region label
const REGION_FOOT = 12;
const MIN_GAP = 56;

/**
 * A lane-based DAG: nodes on host/GPU swim lanes, orthogonal fork & merge
 * edges, optional region underlays. Nodes with `detail` are clickable and
 * drive the panel below the SVG.
 */
export function SystemDiagram({ariaLabel, lanes, nodes, edges, regions = [], caption}: SystemDiagramProps) {
  const [selectedId, setSelectedId] = useState<string | null>(
    nodes.find((n) => n.detail)?.id ?? null,
  );

  const sizes = new Map(nodes.map((n) => [n.id, measureNode(n)]));
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const nCols = Math.max(...nodes.map((n) => n.col)) + 1;

  const colW: number[] = Array.from({length: nCols}, (_, c) =>
    Math.max(...nodes.filter((n) => n.col === c).map((n) => sizes.get(n.id)!.w)),
  );

  // Gap before each column, sized so edge labels landing there always fit.
  const outCount = new Map<string, number>();
  const inCount = new Map<string, number>();
  edges.forEach((e) => {
    outCount.set(e.from, (outCount.get(e.from) ?? 0) + 1);
    inCount.set(e.to, (inCount.get(e.to) ?? 0) + 1);
  });
  const gap: number[] = Array.from({length: nCols}, () => MIN_GAP);
  edges.forEach((e) => {
    const c = byId.get(e.to)!.col;
    if (!e.label || c === 0) return;
    const straight = byId.get(e.from)!.lane === byId.get(e.to)!.lane;
    // Elbow labels sit at the midpoint of one leg of the gap, so the gap must
    // be roughly twice the label width for the text to clear the target box.
    const lw = Math.ceil(textWidth(e.label, LABEL));
    const need = straight ? lw + 28 : 2 * lw + 48;
    gap[c] = Math.max(gap[c], need);
  });

  // Lane geometry. A lane hosting region nodes gets room above and below its
  // nodes for the region outline.
  const regionLanes = new Set(
    regions.flatMap((r) => r.nodes.map((id) => byId.get(id)!.lane)),
  );
  const laneTop = new Map<string, number>();
  const laneH = new Map<string, number>();
  let y = EDGE;
  lanes.forEach((lane) => {
    const padTop = LANE_PAD + (regionLanes.has(lane.id) ? REGION_HEAD : 0);
    const padBottom = LANE_PAD + (regionLanes.has(lane.id) ? REGION_FOOT : 0);
    const maxH = Math.max(...nodes.filter((n) => n.lane === lane.id).map((n) => sizes.get(n.id)!.h));
    laneTop.set(lane.id, y);
    laneH.set(lane.id, padTop + maxH + padBottom);
    y += padTop + maxH + padBottom;
  });
  const svgH = y + EDGE;

  const gutter = Math.max(...lanes.map((l) => textWidth(l.label.toUpperCase(), KIND))) + 24;
  const colX: number[] = [];
  let x = gutter;
  for (let c = 0; c < nCols; c += 1) {
    if (c > 0) x += gap[c];
    colX.push(x);
    x += colW[c];
  }
  const svgW = x + EDGE + 4;

  const rect = new Map<string, {x: number; y: number; w: number; h: number; cy: number}>();
  nodes.forEach((n) => {
    const s = sizes.get(n.id)!;
    const lane = lanes.find((l) => l.id === n.lane)!;
    const padTop = LANE_PAD + (regionLanes.has(lane.id) ? REGION_HEAD : 0);
    const padBottom = LANE_PAD + (regionLanes.has(lane.id) ? REGION_FOOT : 0);
    const innerH = laneH.get(lane.id)! - padTop - padBottom;
    const nx = colX[n.col] + (colW[n.col] - s.w) / 2;
    const ny = laneTop.get(lane.id)! + padTop + (innerH - s.h) / 2;
    rect.set(n.id, {x: nx, y: ny, w: s.w, h: s.h, cy: ny + s.h / 2});
  });

  const selected = selectedId ? byId.get(selectedId) : undefined;

  return (
    <Figure caption={caption} svgW={svgW} svgH={svgH} interactive
      ariaLabel={ariaLabel ?? 'Interactive system diagram'}
      panel={selected?.detail ? <DetailPanel node={selected} /> : null}>
      {lanes.map((lane) => {
        const top = laneTop.get(lane.id)!;
        const h = laneH.get(lane.id)!;
        return (
          <g key={lane.id}>
            {lane.tone ? (
              <rect x={0} y={top} width={svgW} height={h} fill={TONE[lane.tone]} opacity={0.05} />
            ) : null}
            <text x={10} y={top + h / 2 + 4} fontSize={KIND.size} letterSpacing={`${KIND.track}em`}
              fill={COLOR.muted}>
              {lane.label.toUpperCase()}
            </text>
          </g>
        );
      })}
      {lanes.slice(1).map((lane) => (
        <g key={`sep-${lane.id}`} opacity={0.7}>
          {drawLine(0, laneTop.get(lane.id)!, svgW, laneTop.get(lane.id)!,
            {stroke: COLOR.border, strokeWidth: 1, dashed: true})}
        </g>
      ))}
      {regions.map((region, i) => {
        const rs = region.nodes.map((id) => rect.get(id)!);
        const rx = Math.min(...rs.map((r) => r.x)) - 12;
        const ry = Math.min(...rs.map((r) => r.y)) - REGION_HEAD;
        const rw = Math.max(...rs.map((r) => r.x + r.w)) + 12 - rx;
        const rh = Math.max(...rs.map((r) => r.y + r.h)) + REGION_FOOT - ry;
        const toneColor = TONE[region.tone ?? 'plain'];
        return (
          <g key={`region-${i}`}>
            <rect x={rx} y={ry} width={rw} height={rh} rx={GROUP_RADIUS} fill={toneColor} opacity={0.06} />
            <g opacity={0.7}>
              {drawFrame(rx, ry, rw, rh, GROUP_RADIUS,
                {stroke: toneColor, strokeWidth: 1.2, dashed: true})}
            </g>
            <text x={rx + 14} y={ry + 18} fontSize={LABEL.size} letterSpacing={`${LABEL.track}em`}
              fill={COLOR.muted}>
              {region.label}
            </text>
          </g>
        );
      })}
      {edges.map((e, i) => {
        const a = rect.get(e.from)!;
        const b = rect.get(e.to)!;
        const sx = a.x + a.w;
        const sy = a.cy;
        const dx = b.x;
        const dy = b.cy;
        const connected = selectedId === e.from || selectedId === e.to;
        const stroke = connected && selected ? TONE[selected.tone ?? 'plain'] : COLOR.muted;
        const style = {stroke, strokeWidth: connected ? EDGE_WIDTH + 0.5 : EDGE_WIDTH, dashed: e.dashed};
        const label = (lx: number, ly: number) =>
          e.label ? <BackedLabel x={lx} y={ly} text={e.label} fill={connected && selected ? stroke : COLOR.muted} /> : null;
        if (byId.get(e.from)!.lane === byId.get(e.to)!.lane) {
          return (
            <g key={`edge-${i}`}>
              {drawLine(sx, sy, dx - 1, dy, style)}
              {arrowHead(dx, dy, 'right', style)}
              {label((sx + dx) / 2, sy - 9)}
            </g>
          );
        }
        const midX = (outCount.get(e.from) ?? 0) > 1 ? sx + 22
          : (inCount.get(e.to) ?? 0) > 1 ? dx - 26
          : (sx + dx) / 2;
        const seg1 = Math.abs(midX - sx);
        const seg2 = Math.abs(dx - midX);
        return (
          <g key={`edge-${i}`}>
            {drawPath(elbowPath(sx, sy, midX, dy, dx), style)}
            {arrowHead(dx, dy, 'right', style)}
            {seg2 >= seg1 ? label((midX + dx) / 2, dy - 9) : label((sx + midX) / 2, sy - 9)}
          </g>
        );
      })}
      {nodes.map((n) => {
        const r = rect.get(n.id)!;
        return (
          <Box key={n.id} node={n} x={r.x} y={r.y} w={r.w} h={r.h}
            selected={selectedId === n.id}
            onSelect={n.detail ? () => setSelectedId(n.id) : undefined} />
        );
      })}
    </Figure>
  );
}

export interface StackDiagramProps {
  ariaLabel?: string;
  nodes: DiagramNode[];
  caption?: React.ReactNode;
}

export function StackDiagram({ariaLabel, nodes, caption}: StackDiagramProps) {
  const interactive = nodes.some((n) => n.detail);
  const [selectedIdx, setSelectedIdx] = useState<number>(nodes.findIndex((n) => n.detail));
  const sizes = nodes.map((n) => measureNode(n));
  const boxW = Math.max(400, ...sizes.map((s) => s.w));
  const svgW = boxW + 2 * EDGE;
  const GAP = 14;
  const BOUNDARY_H = 26;
  const parts: React.ReactNode[] = [];
  let y = EDGE;
  nodes.forEach((node, i) => {
    if (i > 0) y += GAP;
    parts.push(
      <Box key={`b${i}`} node={node} x={EDGE} y={y} w={boxW} h={sizes[i].h}
        selected={interactive && selectedIdx === i}
        onSelect={node.detail ? () => setSelectedIdx(i) : undefined} />,
    );
    y += sizes[i].h;
    if (node.boundary) {
      const midY = y + GAP / 2 + BOUNDARY_H / 2;
      const labelW = textWidth(node.boundary, LABEL);
      const gapHalf = labelW / 2 + 12;
      const style = {stroke: TONE.foreign, strokeWidth: 1.2, dashed: true};
      parts.push(
        <g key={`d${i}`}>
          {drawLine(EDGE, midY, svgW / 2 - gapHalf, midY, style)}
          {drawLine(svgW / 2 + gapHalf, midY, svgW - EDGE, midY, style)}
          <text x={svgW / 2} y={midY + LABEL.size * 0.36} fontSize={LABEL.size}
            letterSpacing={`${LABEL.track}em`} textAnchor="middle" fill={COLOR.muted}>
            {node.boundary}
          </text>
        </g>,
      );
      y += GAP + BOUNDARY_H;
    }
  });
  const selected = interactive && selectedIdx >= 0 ? nodes[selectedIdx] : undefined;
  return (
    <Figure caption={caption} svgW={svgW} svgH={y + EDGE} interactive={interactive} center
      ariaLabel={ariaLabel ?? 'Stack diagram'}
      panel={selected?.detail ? <DetailPanel node={selected} /> : null}>
      {parts}
    </Figure>
  );
}

const ARCH_FONTS: BoxFonts = {
  kind: {size: 11, lh: 17, track: 0.08},
  name: {size: 18, lh: 27},
  note: {size: 13, lh: 19},
  padX: 20,
  padY: 15,
};

export function ArchitectureDiagram({caption}: {caption?: React.ReactNode}) {
  const colX = EDGE + 26;

  const top: DiagramNode = {
    kind: 'your query interface',
    name: 'SQL · DataFrame · Flight SQL',
    note: 'embedded in a Rust service · remote ADBC clients',
    tone: 'plain',
  };
  const rule: DiagramNode = {
    kind: 'physical optimizer · native_required',
    name: 'Algeon DataFusion adapter',
    note: 'translates supported operators for the GPU',
    tone: 'engine',
  };
  const gpu: DiagramNode = {
    kind: 'same process · one memory grant',
    name: 'GPU execution',
    note: [
      'cuDF for the relational plan',
      'cugraph_* · cuvs_* · cuml_* UDTFs',
    ],
    tone: 'gpu',
  };
  const out: DiagramNode = {
    kind: 'query result',
    name: 'Arrow batches',
    note: 'returned to the caller',
    tone: 'plain',
  };
  const disk: DiagramNode = {
    kind: 'local files',
    name: 'Local disk',
    note: 'Parquet · read-only',
    tone: 'bridge',
  };
  const source: DiagramNode = {
    kind: 'S3-compatible',
    name: 'Object storage (WIP)',
    note: 'Parquet · read-only',
    tone: 'lake',
  };

  const topSize = measureNode(top, ARCH_FONTS);
  const ruleSize = measureNode(rule, ARCH_FONTS);
  const gpuSize = measureNode(gpu, ARCH_FONTS);
  const outSize = measureNode(out, ARCH_FONTS);
  const diskSize = measureNode(disk, ARCH_FONTS);
  const sourceSize = measureNode(source, ARCH_FONTS);
  const sourceLeft = colX + diskSize.w + 32;

  const topY = EDGE;
  const topBottom = topY + topSize.h;
  const topCy = topY + topSize.h / 2;
  const ruleY = topBottom + 64;
  const ruleBottom = ruleY + ruleSize.h;
  const ruleCy = ruleY + ruleSize.h / 2;
  const gpuY = ruleBottom + 64;
  const gpuBottom = gpuY + gpuSize.h;
  const gpuCy = gpuY + gpuSize.h / 2;
  const outY = ruleCy - outSize.h / 2;
  const outBottom = outY + outSize.h;
  // Storage cards share one baseline even though their heights differ, and
  // one container encloses both: the single KvikIO arrow below rises from
  // the container's top edge. Neither card is its origin.
  const inputY = gpuBottom + 96;
  const inputBottom = inputY + Math.max(diskSize.h, sourceSize.h);
  const diskY = inputBottom - diskSize.h;
  const sourceY = inputBottom - sourceSize.h;
  const storeLeft = colX - 26;
  const storeRight = sourceLeft + sourceSize.w + 26;
  const storeY = inputY - 26;
  const storeBottom = inputBottom + 26;
  const H = Math.ceil(storeBottom) + EDGE;

  // Left-aligned column: the spine runs at the narrowest card's center, so
  // every vertical arrow still lands inside its box.
  const spineX = colX + Math.min(topSize.w, ruleSize.w, gpuSize.w) / 2;
  const topRight = colX + topSize.w;
  const gpuRight = colX + gpuSize.w;
  const outLeft = colX + Math.max(topSize.w, ruleSize.w, gpuSize.w) + 64;
  const outCx = outLeft + outSize.w / 2;
  const outRight = outLeft + outSize.w;
  const R = 12;
  const W = Math.ceil(Math.max(outRight, storeRight) + 8);

  const edge = {stroke: COLOR.muted};

  return (
    <Figure caption={caption} svgW={W} svgH={H} maxW={Math.round(W * 0.9)} center
      ariaLabel="In native_required mode, Algeon translates the DataFusion plan for GPU execution, reads Parquet through KvikIO and returns Arrow batches to the caller.">
      {/* The main query path runs straight down the left column. */}
      {drawLine(spineX, topBottom, spineX, ruleY - 1, edge)}
      {arrowHead(spineX, ruleY, 'down', edge)}
      {drawLine(spineX, ruleBottom, spineX, gpuY - 1, edge)}
      {arrowHead(spineX, gpuY, 'down', edge)}

      {drawPath([
        `M ${gpuRight} ${gpuCy}`,
        `L ${outCx - R} ${gpuCy}`,
        `Q ${outCx} ${gpuCy} ${outCx} ${gpuCy - R}`,
        `L ${outCx} ${outBottom + 1}`,
      ].join(' '), edge)}
      {arrowHead(outCx, outBottom, 'up', edge)}
      <BackedLabel x={(gpuRight + outCx) / 2} y={gpuCy - 10} text="GPU results" />

      {/* Both storage cards share one KvikIO read path: a single trunk
          climbs from the storage container's top edge into the GPU. */}
      {drawLine(spineX, storeY, spineX, gpuBottom + 1, edge)}
      {arrowHead(spineX, gpuBottom, 'up', edge)}
      <text x={spineX + 12} y={(storeY + gpuBottom) / 2 + LABEL.size * 0.36}
        fontSize={LABEL.size} fill={COLOR.muted}>
        KvikIO
      </text>

      {/* Results return outside the query path, so the loop is visible
          without crossing any card. */}
      {drawPath([
        `M ${outCx} ${outY}`,
        `L ${outCx} ${topCy + R}`,
        `Q ${outCx} ${topCy} ${outCx - R} ${topCy}`,
        `L ${topRight + 1} ${topCy}`,
      ].join(' '), edge)}
      {arrowHead(topRight, topCy, 'left', edge)}

      {/* The storage container groups both inputs under the shared read
          path; cards draw on top of it. */}
      <rect x={storeLeft} y={storeY} width={storeRight - storeLeft}
        height={storeBottom - storeY} rx={GROUP_RADIUS} fill={COLOR.fg} fillOpacity={0.04} />
      {drawFrame(storeLeft, storeY, storeRight - storeLeft, storeBottom - storeY, GROUP_RADIUS,
        {stroke: COLOR.muted, strokeWidth: 1.2, dashed: true})}
      {/* Boxes are last so edge endpoints tuck under their borders. */}
      <Box node={top} x={colX} y={topY} w={topSize.w} h={topSize.h} fonts={ARCH_FONTS} />
      <Box node={rule} x={colX} y={ruleY} w={ruleSize.w} h={ruleSize.h} fonts={ARCH_FONTS}
        borderColor={TONE.engine} borderWidth={2.2} />
      <Box node={gpu} x={colX} y={gpuY} w={gpuSize.w} h={gpuSize.h} fonts={ARCH_FONTS} />
      <Box node={out} x={outLeft} y={outY} w={outSize.w} h={outSize.h} fonts={ARCH_FONTS} />
      <Box node={disk} x={colX} y={diskY} w={diskSize.w} h={diskSize.h} fonts={ARCH_FONTS} />
      <Box node={source} x={sourceLeft} y={sourceY} w={sourceSize.w} h={sourceSize.h}
        fonts={ARCH_FONTS} borderDashed />
    </Figure>
  );
}

export const FLOW_FONTS: BoxFonts = {
  kind: ARCH_FONTS.kind,
  name: {size: 17, lh: 26},
  note: ARCH_FONTS.note,
  padX: 18,
  padY: 14,
};
const FL_MIN_GAP = 72;
const FL_BAND_PAD = 18;
const FL_BAND_HEAD = 34; // space inside a band for its corner label
const FL_BAND_FOOT = 14;
const FL_RAIL_DROP = 34;
export interface FlowNode extends DiagramNode {
  id: string;
  /** Label line(s) drawn on the arrow leading into this node. */
  edgeLabel?: string | string[];
}

export interface FlowGroup {
  /** Corner label, rendered in uppercase. */
  label: string;
  /** Contiguous node ids the band encloses. */
  nodes: string[];
  tone?: Tone;
}

export interface FlowReturn {
  from: string;
  to: string;
  /** Label on the return rail. */
  label?: string;
}

export interface FlowDiagramProps {
  ariaLabel?: string;
  nodes: FlowNode[];
  groups?: FlowGroup[];
  returns?: FlowReturn[];
  caption?: React.ReactNode;
}

interface FlowPlaced {x: number; y: number; w: number; h: number; cx: number; cy: number}

interface FlowContext {
  nodes: FlowNode[];
  groups: FlowGroup[];
  returns: FlowReturn[];
  groupOf: Map<string, FlowGroup>;
  sizes: Map<string, {w: number; h: number}>;
  selectedId: string | null;
  select: (id: string) => void;
}

interface FlowLayout {svgW: number; svgH: number; body: React.ReactNode}

const FLOW_EDGE = {stroke: COLOR.muted};

const edgeLines = (n: FlowNode): string[] =>
  !n.edgeLabel ? [] : Array.isArray(n.edgeLabel) ? n.edgeLabel : [n.edgeLabel];

function flowBand(g: FlowGroup, i: number, bx: number, by: number, bw: number, bh: number) {
  const toneColor = TONE[g.tone ?? 'gpu'];
  return (
    <g key={`band-${i}`}>
      <rect x={bx} y={by} width={bw} height={bh} rx={GROUP_RADIUS} fill={toneColor} opacity={0.06} />
      <g opacity={0.7}>
        {drawFrame(bx, by, bw, bh, GROUP_RADIUS,
          {stroke: toneColor, strokeWidth: 1.2, dashed: true})}
      </g>
      <text x={bx + 16} y={by + 20} fontSize={KIND.size} letterSpacing={`${KIND.track}em`}
        fill={COLOR.muted}>
        {g.label.toUpperCase()}
      </text>
    </g>
  );
}

function flowBoxes(ctx: FlowContext, placed: Map<string, FlowPlaced>) {
  return ctx.nodes.map((n) => {
    const p = placed.get(n.id)!;
    return (
      <Box key={n.id} node={n} x={p.x} y={p.y} w={p.w} h={p.h} fonts={FLOW_FONTS}
        selected={ctx.selectedId === n.id}
        onSelect={n.detail ? () => ctx.select(n.id) : undefined} />
    );
  });
}

/** Left to right: boxes sized to their content, labels above the arrows,
 * bands spanning the full height, return rails below the row. */
function layoutFlowRow(ctx: FlowContext): FlowLayout {
  const {nodes, groups, returns, groupOf, sizes} = ctx;
  const rowH = Math.max(...[...sizes.values()].map((s) => s.h));
  const hasBands = groups.length > 0;
  const top = EDGE + 6 + (hasBands ? FL_BAND_HEAD : 0);

  // Each gap is sized to the widest label line above its arrow.
  const placed = new Map<string, FlowPlaced>();
  let x = EDGE + 8 + (hasBands ? FL_BAND_PAD : 0);
  nodes.forEach((n, i) => {
    if (i > 0) {
      const lw = Math.max(0, ...edgeLines(n).map((line) => textWidth(line, LABEL)));
      x += Math.max(FL_MIN_GAP, Math.ceil(lw) + 48);
    }
    const s = sizes.get(n.id)!;
    placed.set(n.id, {x, y: top + (rowH - s.h) / 2, w: s.w, h: s.h, cx: x + s.w / 2, cy: top + rowH / 2});
    x += s.w;
  });
  const rowBottom = top + rowH;
  const railY = rowBottom + FL_RAIL_DROP;
  const contentBottom = returns.length ? railY + LABEL.lh + 6 : rowBottom;
  const svgH = contentBottom + (hasBands ? FL_BAND_FOOT : 0) + EDGE + 6;
  const svgW = x + 8 + (hasBands ? FL_BAND_PAD : 0) + EDGE;

  const body = (
    <>
      {groups.map((g, i) => {
        const members = g.nodes.map((id) => placed.get(id)!);
        const bx = Math.min(...members.map((m) => m.x)) - FL_BAND_PAD;
        const bw = Math.max(...members.map((m) => m.x + m.w)) + FL_BAND_PAD - bx;
        const by = EDGE + 4;
        return flowBand(g, i, bx, by, bw, svgH - EDGE - 4 - by);
      })}
      {nodes.map((n, i) => {
        if (i === 0) return null;
        const a = placed.get(nodes[i - 1].id)!;
        const b = placed.get(n.id)!;
        const sx = a.x + a.w;
        const dx = b.x;
        const cy = a.cy;
        // Center labels on the visible arrow shaft. When the arrow enters a band
        // the previous node is outside of, center the label on the clear space
        // before the band's edge.
        const entersBand = groupOf.has(n.id) && groupOf.get(n.id) !== groupOf.get(nodes[i - 1].id);
        const right = entersBand ? dx - FL_BAND_PAD : dx - 10;
        const mid = (sx + 2 + right) / 2;
        const lines = edgeLines(n);
        return (
          <g key={`edge-${n.id}`}>
            {drawLine(sx + 2, cy, dx - 2, cy, FLOW_EDGE)}
            {arrowHead(dx, cy, 'right', FLOW_EDGE)}
            {lines.map((line, j) => (
              <BackedLabel key={`l-${j}`} x={mid} y={cy - 14 - (lines.length - 1 - j) * LABEL.lh} text={line} />
            ))}
          </g>
        );
      })}
      {returns.map((r, i) => {
        const from = placed.get(r.from)!;
        const to = placed.get(r.to)!;
        const R = 10;
        const dir = to.cx < from.cx ? -1 : 1;
        const d = [
          `M ${from.cx} ${from.y + from.h}`,
          `L ${from.cx} ${railY - R}`,
          `Q ${from.cx} ${railY} ${from.cx + R * dir} ${railY}`,
          `L ${to.cx - R * dir} ${railY}`,
          `Q ${to.cx} ${railY} ${to.cx} ${railY - R}`,
          `L ${to.cx} ${to.y + to.h + 1}`,
        ].join(' ');
        return (
          <g key={`return-${i}`}>
            {drawPath(d, {...FLOW_EDGE, dashed: true})}
            {arrowHead(to.cx, to.y + to.h, 'up', FLOW_EDGE)}
            {r.label ? (
              <text x={(from.cx + to.cx) / 2} y={railY + LABEL.lh} fontSize={LABEL.size}
                letterSpacing={`${LABEL.track}em`} textAnchor="middle" fill={COLOR.muted}>
                {r.label}
              </text>
            ) : null}
          </g>
        );
      })}
      {flowBoxes(ctx, placed)}
    </>
  );
  return {svgW, svgH, body};
}

export function FlowDiagram({ariaLabel, nodes, groups = [], returns = [], caption}: FlowDiagramProps) {
  const interactive = nodes.some((n) => n.detail);
  const [selectedId, setSelectedId] = useState<string | null>(
    nodes.find((n) => n.detail)?.id ?? null,
  );
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const groupOf = new Map<string, FlowGroup>();
  groups.forEach((g) => g.nodes.forEach((id) => groupOf.set(id, g)));
  const sizes = new Map(nodes.map((n) => [n.id, measureNode(n, FLOW_FONTS)]));
  const ctx: FlowContext = {nodes, groups, returns, groupOf, sizes, selectedId, select: setSelectedId};
  const row = layoutFlowRow(ctx);
  const selected = selectedId ? byId.get(selectedId) : undefined;

  return (
    <Figure caption={caption} svgW={row.svgW} svgH={row.svgH} interactive={interactive}
      center ariaLabel={ariaLabel ?? 'Flow diagram'}
      panel={selected?.detail ? <DetailPanel node={selected} /> : null}>
      {row.body}
    </Figure>
  );
}

export default SystemDiagram;
